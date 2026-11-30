// Checks the glottis part (Glottis, GlottisFactory, GeometricGlottis, TwoMassModel,
// TriangularGlottis) against VocalTractLab's C++ through the oracle reference/oracle/glottis.cpp.
// Each test builds a script of operations and runs each operation on the port as it writes it;
// the oracle then runs the script on the C++ code. Every number is asked for to the last bit
// (tolerance 0): the reported lines token by token, every output of every time step (control and
// derived parameters, the tube sections, the aspiration strength, the pressures and the private
// state; NaNs included, bit for bit), and the XML and the printed rows byte for byte. The models
// come from JD3.speaker. The time steps go through a binary file (raw doubles) rather than %.17g
// text: about eleven million numbers.

mod common;

use common::{oracle, scratch, speaker_file};
use std::fmt::Write as _;
use std::path::PathBuf;
use vtl::constants::SAMPLING_RATE;
use vtl::glottis::*;
use vtl::iir::IirFilter;
use vtl::xml::xml_parse_file;

// ----------------------------------------------------------------------------
// Inputs.
// ----------------------------------------------------------------------------

/// The inputs' generator (splitmix64), seeded per test; the oracle has the same one for the
/// random pressures of a chunk.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9007199254740992.0
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform in lo..=hi.
    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi as i64 - lo as i64 + 1) as u64;
        (lo as i64 + (self.next() % span) as i64) as i32
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize]
    }

    /// Any value a parameter might be written with: ordinary, tiny, huge (within %f's buffer
    /// in the C++), signed zeros, infinities, NaN.
    fn wild(&mut self) -> f64 {
        match self.int(0, 9) {
            0 => self.pick(&[0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e100, -1e100, 5e-7, -5e-7]),
            1 => {
                let mag = 10f64.powf(self.range(-12.0, 25.0));
                if self.chance(0.5) {
                    -mag
                } else {
                    mag
                }
            }
            // Values near a rounding edge of %f.
            2 => (self.int(-2_000_000, 2_000_000) as f64 + 0.5) * 1e-6,
            _ => self.range(-1000.0, 1000.0),
        }
    }
}

/// The pressures of a chunk (subglottal, lower glottis, upper glottis, supraglottal).
#[derive(Clone, Copy)]
enum Pressure {
    Steady([f64; 4]),
    /// From the first to the second over the chunk.
    Ramp([f64; 4], [f64; 4]),
    /// Uniform in [lo, hi) from splitmix64 with the seed.
    Random(u64, [(f64, f64); 4]),
    /// A Bernoulli drop to the narrower glottal section, the supraglottal pressure this fraction
    /// of the lung pressure.
    Feedback(f64),
}

/// Pressures around the lung pressure ps, of any of the four kinds.
fn some_pressure(r: &mut Rng, ps: f64) -> Pressure {
    let four = |r: &mut Rng| [ps * r.range(0.8, 1.1), ps * r.range(0.0, 0.9), ps * r.range(-0.3, 0.6), r.range(-3000.0, 3000.0)];
    match r.int(0, 3) {
        0 => Pressure::Steady(four(r)),
        1 => {
            let a = four(r);
            Pressure::Ramp(a, four(r))
        }
        2 => Pressure::Random(
            r.next(),
            [(0.5 * ps, 1.2 * ps), (-0.5 * ps, ps), (-ps, ps), (-5000.0, 5000.0)],
        ),
        _ => Pressure::Feedback(r.range(-0.1, 0.3)),
    }
}

// ----------------------------------------------------------------------------
// One script for the oracle, run on the port as it is written.
// ----------------------------------------------------------------------------

/// A reported line: "R op" and numbers, words and quoted strings.
struct Line(String);

impl Line {
    fn new(op: &str) -> Line {
        Line(format!("R {op}"))
    }
    fn d(mut self, x: f64) -> Line {
        if x.is_nan() {
            // As glibc prints it.
            self.0 += if x.is_sign_negative() { " -nan" } else { " nan" };
        } else {
            write!(self.0, " {x:e}").unwrap();
        }
        self
    }
    fn i(mut self, k: i64) -> Line {
        write!(self.0, " {k}").unwrap();
        self
    }
    fn w(mut self, word: &str) -> Line {
        write!(self.0, " {word}").unwrap();
        self
    }
    fn s(mut self, s: &str) -> Line {
        write!(self.0, " \"{s}\"").unwrap();
        self
    }
    fn end(mut self) -> String {
        self.0.push('\n');
        self.0
    }
}

/// Where a chunk's steps are in the trace, to say which output differs.
struct ChunkInfo {
    start: usize,
    n: usize,
    fields: Vec<String>,
    label: String,
}

struct Case {
    name: String,
    dir: PathBuf,
    script: String,
    g: Option<Box<dyn Glottis>>,
    dt: f64,
    initial_shapes_set: bool,
    prev: [f64; MAX_CONTROL_PARAMS],
    target: [f64; MAX_CONTROL_PARAMS],
    text: String,
    trace: Vec<f64>,
    chunks: Vec<ChunkInfo>,
    files: Vec<String>,
    label: String,
}

fn state(g: &dyn Glottis) -> Vec<f64> {
    let a = g.as_any();
    if let Some(q) = a.downcast_ref::<GeometricGlottis>() {
        vec![q.phase, q.time_s, q.supraglottal_pressure_dpa]
    } else {
        let (pos, buf) = if let Some(q) = a.downcast_ref::<TwoMassModel>() {
            (q.pos, q.relative_displacement_buffer)
        } else {
            let q = a.downcast_ref::<TriangularGlottis>().unwrap();
            (q.pos, q.relative_displacement_buffer)
        };
        let mut v = vec![pos as f64];
        v.extend_from_slice(&buf[0]);
        v.extend_from_slice(&buf[1]);
        v
    }
}

fn state_names(g: &dyn Glottis) -> Vec<String> {
    if g.as_any().is::<GeometricGlottis>() {
        ["phase", "time_s", "supraglottalPressure_dPa"].iter().map(|s| s.to_string()).collect()
    } else {
        let mut v = vec!["pos".to_string()];
        for k in 0..2 {
            for i in 0..4 {
                v.push(format!("relativeDisplacementBuffer[{k}][{i}]"));
            }
        }
        v
    }
}

fn filter_of(g: &dyn Glottis) -> &IirFilter {
    let a = g.as_any();
    if let Some(q) = a.downcast_ref::<GeometricGlottis>() {
        &q.supraglottal_pressure_filter
    } else if let Some(q) = a.downcast_ref::<TwoMassModel>() {
        &q.supraglottal_pressure_filter
    } else {
        &a.downcast_ref::<TriangularGlottis>().unwrap().supraglottal_pressure_filter
    }
}

/// What the oracle's `dump` prints.
fn dump_text(g: &dyn Glottis) -> String {
    let b = g.base();
    let mut t = Line::new("dump")
        .s(g.get_name())
        .i(g.get_aperture_param_index() as i64)
        .d(g.get_aspiration_strength_db())
        .i(b.has_unsaved_changes() as i64)
        .i(b.static_param.len() as i64)
        .i(b.control_param.len() as i64)
        .i(b.derived_param.len() as i64)
        .i(b.shape.len() as i64)
        .end();
    for (kind, ps) in [("static", &b.static_param), ("control", &b.control_param), ("derived", &b.derived_param)] {
        for (i, p) in ps.iter().enumerate() {
            t += &Line::new("p")
                .w(kind)
                .i(i as i64)
                .s(&p.name)
                .s(&p.description)
                .s(&p.cgs_unit)
                .d(p.factor)
                .s(&p.user_unit)
                .d(p.min)
                .d(p.max)
                .d(p.neutral)
                .d(p.x)
                .end();
        }
    }
    for (k, s) in b.shape.iter().enumerate() {
        let mut l = Line::new("shape").i(k as i64).s(&s.name).i(s.control_param.len() as i64);
        for &v in &s.control_param {
            l = l.d(v);
        }
        t += &l.end();
    }
    let mut l = Line::new("saved").i(b.saved_state.static_param.len() as i64);
    for &v in &b.saved_state.static_param {
        l = l.d(v);
    }
    t += &l.i(b.saved_state.shape.len() as i64).end();
    for (k, s) in b.saved_state.shape.iter().enumerate() {
        let mut l = Line::new("savedshape").i(k as i64).s(&s.name).i(s.control_param.len() as i64);
        for &v in &s.control_param {
            l = l.d(v);
        }
        t += &l.end();
    }
    t += &tube_text(g);
    let mut l = Line::new("state");
    for v in state(g) {
        l = l.d(v);
    }
    t += &l.end();
    let f = filter_of(g);
    let mut l = Line::new("filter").i(f.order as i64);
    for &v in f.a.iter().chain(f.b.iter()) {
        l = l.d(v);
    }
    let (pos, input, output) = f.buffer_state();
    l = l.i(pos as i64);
    for &v in input.iter().chain(output.iter()) {
        l = l.d(v);
    }
    t += &l.end();
    t
}

fn tube_text(g: &dyn Glottis) -> String {
    let mut l = [0.0; 2];
    let mut a = [0.0; 2];
    g.get_tube_data(&mut l, &mut a);
    Line::new("tube").d(l[0]).d(l[1]).d(a[0]).d(a[1]).end()
}

impl Case {
    fn new(name: &str) -> Case {
        let dir = scratch("glottis").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Case {
            name: name.to_string(),
            dir,
            script: String::new(),
            g: None,
            dt: 1.0 / SAMPLING_RATE as f64,
            initial_shapes_set: false,
            prev: [0.0; MAX_CONTROL_PARAMS],
            target: [0.0; MAX_CONTROL_PARAMS],
            text: String::new(),
            trace: Vec::new(),
            chunks: Vec::new(),
            files: Vec::new(),
            label: String::new(),
        }
    }

    // The script.

    fn w(&mut self, word: impl std::fmt::Display) {
        write!(self.script, "{word} ").unwrap();
    }

    fn f(&mut self, v: f64) {
        write!(self.script, "{v:e} ").unwrap();
    }

    fn fs(&mut self, v: &[f64]) {
        for &x in v {
            self.f(x);
        }
    }

    /// A name, '_' for ' '.
    fn name(&mut self, s: &str) {
        assert!(!s.contains('_') && !s.is_empty(), "name {s:?} cannot be written");
        let t = s.replace(' ', "_");
        self.w(t);
    }

    fn nl(&mut self) {
        self.script.push('\n');
    }

    fn put(&mut self, line: String) {
        self.text += &line;
    }

    fn model(&self) -> &dyn Glottis {
        self.g.as_deref().unwrap()
    }

    fn model_mut(&mut self) -> &mut dyn Glottis {
        self.g.as_deref_mut().unwrap()
    }

    fn path(&self, file: &str) -> String {
        self.dir.join(file).to_str().unwrap().to_string()
    }

    // The operations.

    fn new_model(&mut self, t: GlottisModel) {
        self.w("new");
        self.w(t as i32);
        self.nl();
        self.g = Some(make_glottis(t));
        let l = Line::new("new").s(self.model().get_name()).end();
        self.put(l);
    }

    fn by_name(&mut self, name: &str) {
        self.w("byname");
        self.name(name);
        self.nl();
        let l = match make_glottis_by_name(name) {
            Ok(g) => {
                self.g = Some(g);
                Line::new("byname").s(self.model().get_name()).end()
            }
            Err(GlottisError::InvalidArgument(m)) => Line::new("exc").s(&m).end(),
            Err(GlottisError::Xml(_)) => Line::new("xmlexc").end(),
        };
        self.put(l);
    }

    /// The k-th glottis model of JD3.speaker.
    fn speaker(&mut self, k: usize) {
        let file = speaker_file().to_str().unwrap().to_string();
        self.w("speaker");
        self.w(&file);
        self.w(k);
        self.nl();
        let root = xml_parse_file(&file, "speaker", None).unwrap();
        let node = &root.get_child_element("glottis_models", 0).unwrap().child_element[k];
        self.g = Some(make_glottis_from_xml(node).unwrap());
        let selected = node.get_attribute_int("selected").unwrap();
        let l = Line::new("speaker").s(self.model().get_name()).i(selected as i64).end();
        self.put(l);
    }

    /// A model from the root <tag> of a file: how 0 by its type, 1 by `name`, 2 by `model`.
    fn node(&mut self, file: &str, tag: &str, how: i32, name: &str, model: GlottisModel) {
        self.w("node");
        self.w(file);
        self.w(tag);
        self.w(how);
        let root = xml_parse_file(file, tag, None).unwrap();
        let made = match how {
            0 => make_glottis_from_xml(&root),
            1 => {
                self.name(name);
                make_glottis_by_name_with_xml(name, &root)
            }
            _ => {
                self.w(model as i32);
                make_glottis_with_xml(model, &root)
            }
        };
        self.nl();
        let l = match made {
            Ok(g) => {
                self.g = Some(g);
                Line::new("node").s(self.model().get_name()).end()
            }
            Err(GlottisError::InvalidArgument(m)) => Line::new("exc").s(&m).end(),
            Err(GlottisError::Xml(_)) => Line::new("xmlexc").end(),
        };
        self.put(l);
    }

    /// read_from_xml on the current model; the oracle reads `file`, the port `rust_file` (the
    /// same text, where the port wrote what the oracle writes).
    fn read(&mut self, file: &str, rust_file: &str, tag: &str) {
        self.w("read");
        self.w(file);
        self.w(tag);
        self.nl();
        let root = xml_parse_file(rust_file, tag, None).unwrap();
        let l = match self.model_mut().read_from_xml(&root) {
            Ok(ok) => Line::new("read").i(ok as i64).end(),
            Err(_) => Line::new("readexc").end(),
        };
        self.put(l);
    }

    fn dump(&mut self) {
        self.w("dump");
        self.nl();
        let t = dump_text(self.model());
        self.put(t);
    }

    fn tube(&mut self) {
        self.w("tube");
        self.nl();
        let t = tube_text(self.model());
        self.put(t);
    }

    fn unsaved(&mut self) {
        self.w("unsaved");
        self.nl();
        let l = Line::new("unsaved").i(self.model().base().has_unsaved_changes() as i64).end();
        self.put(l);
    }

    fn simple(&mut self, op: &str) {
        self.w(op);
        self.nl();
        let g = self.model_mut();
        match op {
            "clear" => g.base_mut().clear_unsaved_changes(),
            "calc" => g.calc_geometry(),
            "reset" => g.reset_motion(),
            "restrict" => {
                restrict_params(&mut g.base_mut().control_param);
                restrict_params(&mut g.base_mut().static_param);
            }
            "store" => g.store_control_params(),
            "restore" => g.restore_control_params(),
            _ => panic!("no op {op}"),
        }
    }

    fn setcp(&mut self, v: &[f64]) {
        self.w("setcp");
        self.w(v.len());
        self.fs(v);
        self.nl();
        for (p, &x) in self.model_mut().base_mut().control_param.iter_mut().zip(v) {
            p.x = x;
        }
    }

    fn setsp(&mut self, v: &[f64]) {
        self.w("setsp");
        self.w(v.len());
        self.fs(v);
        self.nl();
        for (p, &x) in self.model_mut().base_mut().static_param.iter_mut().zip(v) {
            p.x = x;
        }
    }

    fn setrange(&mut self, kind: i32, i: usize, min: f64, max: f64, neutral: f64) {
        self.w("setrange");
        self.w(kind);
        self.w(i);
        self.fs(&[min, max, neutral]);
        self.nl();
        let b = self.model_mut().base_mut();
        let p = if kind == 0 { &mut b.static_param[i] } else { &mut b.control_param[i] };
        p.min = min;
        p.max = max;
        p.neutral = neutral;
    }

    fn editshape(&mut self, k: usize, i: usize, v: f64) {
        self.w("editshape");
        self.w(k);
        self.w(i);
        self.f(v);
        self.nl();
        self.model_mut().base_mut().shape[k].control_param[i] = v;
    }

    fn addshape(&mut self, name: &str, v: &[f64]) {
        self.w("addshape");
        self.name(name);
        self.w(v.len());
        self.fs(v);
        self.nl();
        self.model_mut().base_mut().shape.push(Shape { name: name.to_string(), control_param: v.to_vec() });
    }

    fn renameshape(&mut self, k: usize, name: &str) {
        self.w("renameshape");
        self.w(k);
        self.name(name);
        self.nl();
        self.model_mut().base_mut().shape[k].name = name.to_string();
    }

    fn delshape(&mut self, k: usize) {
        self.w("delshape");
        self.w(k);
        self.nl();
        self.model_mut().base_mut().shape.remove(k);
    }

    fn getshape(&mut self, name: &str) {
        self.w("getshape");
        self.name(name);
        self.nl();
        let b = self.model().base();
        let mut l = Line::new("getshape").i(b.get_shape_index(name) as i64);
        match b.get_shape(name) {
            Some(s) => {
                l = l.i(1).s(&s.name);
                for &v in &s.control_param {
                    l = l.d(v);
                }
            }
            None => l = l.i(0),
        }
        let l = l.end();
        self.put(l);
    }

    /// A file the oracle writes to `file`, the port to `expected-<file>`, compared byte for byte.
    fn expect_file(&mut self, file: &str, text: &str) {
        std::fs::write(self.dir.join(format!("expected-{file}")), text).unwrap();
        self.files.push(file.to_string());
    }

    fn xml(&mut self, indent: i32, selected: bool, file: &str) {
        self.w("xml");
        self.w(indent);
        self.w(selected as i32);
        self.w(file);
        self.nl();
        let mut os = String::new();
        let ok = self.model_mut().write_to_xml(&mut os, indent, selected);
        self.expect_file(file, &os);
        let l = Line::new("xml").i(ok as i64).end();
        self.put(l);
    }

    fn xmlop(&mut self, file: &str) {
        self.w("xmlop");
        self.w(file);
        self.nl();
        let os = self.model_mut().to_xml_string();
        self.expect_file(file, &os);
    }

    fn names(&mut self, file: &str) {
        self.w("names");
        self.w(file);
        self.nl();
        let mut os = String::new();
        self.model().base().print_param_names(&mut os);
        self.expect_file(file, &os);
    }

    fn values(&mut self, file: &str, v: [f64; 9]) {
        self.w("values");
        self.w(file);
        self.fs(&v);
        self.nl();
        let mut os = String::new();
        self.model().base().print_param_values(&mut os, v[0], &v[1..5], v[5], v[6], v[7], v[8]);
        self.expect_file(file, &os);
    }

    fn dt(&mut self, v: f64) {
        self.w("dt");
        self.f(v);
        self.nl();
        self.dt = v;
    }

    fn synthreset(&mut self) {
        self.w("synthreset");
        self.nl();
        self.model_mut().reset_motion();
        self.initial_shapes_set = false;
    }

    fn target(&mut self, v: &[f64]) {
        self.w("target");
        self.w(v.len());
        self.fs(v);
        self.nl();
        self.target[..v.len()].copy_from_slice(v);
    }

    fn targetshape(&mut self, name: &str) {
        self.w("targetshape");
        self.name(name);
        self.nl();
        let found = match self.model().base().get_shape(name) {
            Some(s) => {
                let v = s.control_param.clone();
                self.target[..v.len()].copy_from_slice(&v);
                true
            }
            None => false,
        };
        let l = Line::new("targetshape").i(found as i64).end();
        self.put(l);
    }

    /// Synthesizer::add for the glottis: n samples from the previous target to the new one.
    fn chunk(&mut self, n: i32, p: Pressure) {
        self.w("chunk");
        self.w(n);
        match p {
            Pressure::Steady(a) => {
                self.w(0);
                self.fs(&a);
            }
            Pressure::Ramp(a, b) => {
                self.w(1);
                self.fs(&a);
                self.fs(&b);
            }
            Pressure::Random(seed, r) => {
                self.w(2);
                self.w(seed);
                for (lo, hi) in r {
                    self.fs(&[lo, hi]);
                }
            }
            Pressure::Feedback(s3) => {
                self.w(3);
                self.f(s3);
            }
        }
        self.nl();

        let num = self.model().base().control_param.len();
        if !self.initial_shapes_set {
            self.prev[..num].copy_from_slice(&self.target[..num]);
            self.initial_shapes_set = true;
            return;
        }
        if n < 1 {
            return;
        }

        let g = self.g.as_deref_mut().unwrap();
        let b = g.base();
        let mut fields: Vec<String> = b.control_param.iter().map(|p| format!("control {}", p.name)).collect();
        fields.extend(b.derived_param.iter().map(|p| format!("derived {}", p.name)));
        fields.extend(["length_cm[0]", "length_cm[1]", "area_cm2[0]", "area_cm2[1]", "aspiration", "p[0]", "p[1]", "p[2]", "p[3]"].iter().map(|s| s.to_string()));
        fields.extend(state_names(g));
        self.chunks.push(ChunkInfo { start: self.trace.len(), n: n as usize, fields, label: self.label.clone() });

        let mut rng = Rng(0);
        if let Pressure::Random(seed, _) = p {
            rng = Rng(seed);
        }
        for i in 0..n {
            let ratio = i as f64 / n as f64;
            let ratio1 = 1.0 - ratio;
            for k in 0..num {
                g.base_mut().control_param[k].x = ratio1 * self.prev[k] + ratio * self.target[k];
            }
            g.calc_geometry();
            let mut length_cm = [0.0; 2];
            let mut area_cm2 = [0.0; 2];
            g.get_tube_data(&mut length_cm, &mut area_cm2);
            let asp = g.get_aspiration_strength_db();

            let mut pr = [0.0; 4];
            match p {
                Pressure::Steady(a) => pr = a,
                Pressure::Ramp(a, b) => {
                    for j in 0..4 {
                        pr[j] = a[j] + (b[j] - a[j]) * ratio;
                    }
                }
                Pressure::Random(_, r) => {
                    for j in 0..4 {
                        pr[j] = r[j].0 + (r[j].1 - r[j].0) * rng.unit();
                    }
                }
                Pressure::Feedback(s3) => {
                    let ps = g.base().control_param[PRESSURE].x;
                    let (a1, a2) = (area_cm2[0], area_cm2[1]);
                    let mut a = if a1 < a2 { a1 } else { a2 };
                    if a < 0.0 {
                        a = 0.0;
                    }
                    let b1 = if a1 > 1e-6 { a1 } else { 1e-6 };
                    let b2 = if a2 > 1e-6 { a2 } else { 1e-6 };
                    let (r1, r2) = (a / b1, a / b2);
                    pr = [ps, ps - ps * r1 * r1, ps - ps * r2 * r2, s3 * ps];
                }
            }

            g.inc_time(self.dt, &pr);

            let b = g.base();
            self.trace.extend(b.control_param.iter().map(|p| p.x));
            self.trace.extend(b.derived_param.iter().map(|p| p.x));
            self.trace.extend_from_slice(&length_cm);
            self.trace.extend_from_slice(&area_cm2);
            self.trace.push(asp);
            self.trace.extend_from_slice(&pr);
            self.trace.extend(state(g));
        }
        self.prev[..num].copy_from_slice(&self.target[..num]);
    }

    fn inc(&mut self, p: [f64; 4]) {
        self.w("inc");
        self.fs(&p);
        self.nl();
        let dt = self.dt;
        self.model_mut().inc_time(dt, &p);
        let mut l = Line::new("inc");
        for v in state(self.model()) {
            l = l.d(v);
        }
        let l = l.end();
        self.put(l);
    }

    fn tension(&mut self, f0: f64) {
        self.w("tension");
        self.f(f0);
        self.nl();
        let a = self.model().as_any();
        let q = if let Some(m) = a.downcast_ref::<TwoMassModel>() {
            m.get_tension_parameter(f0)
        } else if let Some(m) = a.downcast_ref::<TriangularGlottis>() {
            m.get_tension_parameter(f0)
        } else {
            0.0
        };
        let l = Line::new("tension").d(q).end();
        self.put(l);
    }

    fn lt(&mut self, q: f64) {
        self.w("lt");
        self.f(q);
        self.nl();
        let a = self.model().as_any();
        let mut length = 0.0;
        let mut th = [0.0; 2];
        if let Some(m) = a.downcast_ref::<TwoMassModel>() {
            m.get_length_and_thickness(q, &mut length, &mut th);
        } else if let Some(m) = a.downcast_ref::<TriangularGlottis>() {
            m.get_length_and_thickness(q, &mut length, &mut th);
        }
        let l = Line::new("lt").d(length).d(th[0]).d(th[1]).end();
        self.put(l);
    }

    fn ocd(&mut self) {
        self.w("ocd");
        self.nl();
        let m = self.model().as_any().downcast_ref::<TriangularGlottis>().unwrap();
        let (mut ol, mut cl, mut ow, mut cz) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
        m.get_open_close_dimensions(&mut ol, &mut cl, &mut ow, &mut cz);
        let l = Line::new("ocd").d(ol[0]).d(ol[1]).d(cl[0]).d(cl[1]).d(ow[0]).d(ow[1]).d(cz[0]).d(cz[1]).end();
        self.put(l);
    }

    fn contact(&mut self, b: [f64; 2], f: [f64; 2], length: f64, thickness: f64) {
        self.w("contact");
        self.fs(&[b[0], b[1], f[0], f[1], length, thickness]);
        self.nl();
        let m = self.model().as_any().downcast_ref::<TriangularGlottis>().unwrap();
        let l = Line::new("contact").d(m.get_contact_area(&b, &f, length, thickness)).end();
        self.put(l);
    }

    // The comparison.

    fn check(self) {
        let script = self.dir.join("script.txt");
        std::fs::write(&script, &self.script).unwrap();
        let out = oracle("glottis", &["run", script.to_str().unwrap(), self.dir.to_str().unwrap()]);

        // The reported lines, token by token: numbers to the last bit, anything else as text.
        let want: Vec<&str> = out.lines().filter(|l| l.starts_with("R ")).collect();
        let got: Vec<&str> = self.text.lines().collect();
        let mut numbers = 0usize;
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            let (gt, wt): (Vec<&str>, Vec<&str>) = (g.split_whitespace().collect(), w.split_whitespace().collect());
            let same = gt.len() == wt.len() && gt.iter().zip(&wt).all(|(a, b)| same_token(a, b));
            assert!(same, "{}: line {} differs\n  port: {}\n  C++:  {}", self.name, k + 1, cut(g), cut(w));
            numbers += gt.iter().filter(|t| t.parse::<f64>().is_ok()).count();
        }
        assert_eq!(got.len(), want.len(), "{}: {} reported lines, the C++ has {}", self.name, got.len(), want.len());

        // Every output of every time step.
        let bytes = std::fs::read(self.dir.join("trace.bin")).unwrap();
        let trace: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(self.trace.len(), trace.len(), "{}: {} step outputs, the C++ has {}", self.name, self.trace.len(), trace.len());
        if let Some(i) = (0..trace.len()).find(|&i| !same_f64(self.trace[i], trace[i])) {
            let c = self.chunks.iter().rev().find(|c| c.start <= i).unwrap();
            let per = c.fields.len();
            let (step, field) = ((i - c.start) / per, (i - c.start) % per);
            panic!(
                "{}: {} step {} of {}: {} is {:e}, the C++ has {:e}",
                self.name, c.label, step, c.n, c.fields[field], self.trace[i], trace[i]
            );
        }

        // The written files, byte for byte.
        for f in &self.files {
            let got = std::fs::read(self.dir.join(format!("expected-{f}"))).unwrap();
            let want = std::fs::read(self.dir.join(f)).unwrap();
            if got != want {
                let (g, w) = (String::from_utf8_lossy(&got), String::from_utf8_lossy(&want));
                let k = g.lines().zip(w.lines()).position(|(a, b)| a != b).unwrap_or(g.lines().count().min(w.lines().count()));
                panic!(
                    "{}: {f} differs at line {}\n  port: {}\n  C++:  {}",
                    self.name,
                    k + 1,
                    g.lines().nth(k).unwrap_or("(end)"),
                    w.lines().nth(k).unwrap_or("(end)")
                );
            }
        }

        let steps: usize = self.chunks.iter().map(|c| c.n).sum();
        eprintln!(
            "{}: {} lines ({} numbers), {} steps ({} outputs), {} files: all to the last bit",
            self.name,
            got.len(),
            numbers,
            steps,
            trace.len(),
            self.files.len()
        );
        // The trace is large: keep only the script for a rerun.
        std::fs::remove_file(self.dir.join("trace.bin")).ok();
    }
}

/// The same bits, NaNs included.
fn same_f64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The same text, or numbers with the same bits. A NaN is printed with its sign on both sides
/// (%.17g shows no payload) and compared as text.
fn same_token(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let nan = |s: &str| s.trim_start_matches('-').eq_ignore_ascii_case("nan");
    if nan(a) || nan(b) {
        return false;
    }
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => same_f64(x, y),
        _ => false,
    }
}

fn cut(s: &str) -> &str {
    &s[..s.len().min(400)]
}

// ----------------------------------------------------------------------------
// Helpers for the cases.
// ----------------------------------------------------------------------------

const MODELS: [GlottisModel; 3] = GlottisModel::ALL;

/// The index of a model in JD3.speaker.
fn speaker_index(t: GlottisModel) -> usize {
    match t {
        GlottisModel::GeometricGlottis => 0,
        GlottisModel::TwoMassModel => 1,
        GlottisModel::TriangularGlottis => 2,
    }
}

fn random_in(r: &mut Rng, p: &[Parameter]) -> Vec<f64> {
    p.iter().map(|q| r.range(q.min, q.max)).collect()
}

fn neutral(p: &[Parameter]) -> Vec<f64> {
    p.iter().map(|q| q.neutral).collect()
}

/// A run of `chunks` chunks of `n` samples toward the current target, each with its own
/// pressures around ps.
fn run_chunks(c: &mut Case, r: &mut Rng, chunks: usize, n: i32, ps: f64) {
    for _ in 0..chunks {
        let p = some_pressure(r, ps);
        c.chunk(n, p);
    }
}

// ----------------------------------------------------------------------------
// The tests.
// ----------------------------------------------------------------------------

/// Every saved shape of each model of JD3.speaker: about 4400 steps from the previous shape
/// to it, ten chunks each of steady, ramped, random and feedback pressures.
fn shapes(t: GlottisModel, seed: u64) {
    let mut c = Case::new(&format!("shapes-{}", t as i32));
    let mut r = Rng(seed);
    c.speaker(speaker_index(t));
    c.dump();
    let names: Vec<String> = c.model().base().shape.iter().map(|s| s.name.clone()).collect();
    let mut prev = names.last().unwrap().clone();
    for s in &names {
        c.label = format!("shape {s}");
        c.synthreset();
        c.targetshape(&prev);
        c.chunk(0, Pressure::Steady([0.0; 4]));
        c.targetshape(s);
        let ps = c.model().base().shape[c.model().base().get_shape_index(s) as usize].control_param[PRESSURE];
        let ps = if ps > 100.0 { ps } else { 8000.0 };
        let steady = |r: &mut Rng| [ps, ps * r.range(0.3, 0.9), ps * r.range(-0.1, 0.4), r.range(-500.0, 1500.0)];
        for _ in 0..10 {
            let a = steady(&mut r);
            c.chunk(110, Pressure::Steady(a));
        }
        for _ in 0..10 {
            let (a, b) = (steady(&mut r), steady(&mut r));
            c.chunk(110, Pressure::Ramp(a, b));
        }
        for _ in 0..10 {
            let seed = r.next();
            c.chunk(110, Pressure::Random(seed, [(0.9 * ps, 1.1 * ps), (0.0, ps), (-0.3 * ps, 0.6 * ps), (-2000.0, 2000.0)]));
        }
        for _ in 0..10 {
            let s3 = r.range(0.0, 0.1);
            c.chunk(110, Pressure::Feedback(s3));
        }
        c.simple("calc");
        c.dump();
        prev = s.clone();
    }
    c.check();
}

#[test]
fn shapes_geometric() {
    shapes(GlottisModel::GeometricGlottis, 101);
}

#[test]
fn shapes_two_mass() {
    shapes(GlottisModel::TwoMassModel, 102);
}

#[test]
fn shapes_triangular() {
    shapes(GlottisModel::TriangularGlottis, 103);
}

/// Random control parameters within their limits (a new target every 220 samples, 5 ms), now
/// and then random static parameters within theirs, other time steps, a reset of the motion and
/// a stored and restored set of control parameters along the way.
fn random(t: GlottisModel, seed: u64) {
    let mut c = Case::new(&format!("random-{}", t as i32));
    let mut r = Rng(seed);
    c.speaker(speaker_index(t));
    for run in 0..8 {
        c.label = format!("run {run}");
        let sp = c.model().base().static_param.clone();
        let cp = c.model().base().control_param.clone();
        if run % 2 == 1 {
            let v = random_in(&mut r, &sp);
            c.setsp(&v);
        } else {
            c.setsp(&neutral(&sp));
        }
        let dt = match run {
            3 => 1.0 / 22050.0,
            5 => 1.0 / 96000.0,
            _ => 1.0 / SAMPLING_RATE as f64,
        };
        c.dt(dt);
        c.synthreset();
        let v = random_in(&mut r, &cp);
        c.target(&v);
        c.chunk(0, Pressure::Steady([0.0; 4]));
        for k in 0..20 {
            let v = random_in(&mut r, &cp);
            c.target(&v);
            let ps = v[PRESSURE];
            let p = some_pressure(&mut r, ps);
            c.chunk(220, p);
            if k == 7 && run % 3 == 0 {
                c.simple("reset");
            }
            if k == 12 {
                c.simple("store");
                let w = random_in(&mut r, &cp);
                c.setcp(&w);
                c.simple("calc");
                c.tube();
                c.simple("restore");
                c.tube();
            }
        }
        c.simple("calc");
        c.dump();
    }
    c.check();
}

#[test]
fn random_geometric() {
    random(GlottisModel::GeometricGlottis, 201);
}

#[test]
fn random_two_mass() {
    random(GlottisModel::TwoMassModel, 202);
}

#[test]
fn random_triangular() {
    random(GlottisModel::TriangularGlottis, 203);
}

/// Edge values: all control parameters at their minimum, at their maximum, each alone at and
/// beyond its limits; each static parameter at its limits, at zero and beyond; time steps of 0
/// and very long ones; huge, zero and non-finite pressures.
fn edges(t: GlottisModel, seed: u64) {
    let mut c = Case::new(&format!("edges-{}", t as i32));
    let mut r = Rng(seed);
    c.speaker(speaker_index(t));
    let sp = c.model().base().static_param.clone();
    let cp = c.model().base().control_param.clone();
    let mins: Vec<f64> = cp.iter().map(|p| p.min).collect();
    let maxs: Vec<f64> = cp.iter().map(|p| p.max).collect();

    // All control parameters at one end, the static ones neutral, at one end, or the other.
    for (k, sv) in [neutral(&sp), sp.iter().map(|p| p.min).collect(), sp.iter().map(|p| p.max).collect()].iter().enumerate() {
        for (e, cv) in [&mins, &maxs].iter().enumerate() {
            c.label = format!("static {k} control {}", ["min", "max"][e]);
            c.setsp(sv);
            c.synthreset();
            c.target(cv);
            c.chunk(0, Pressure::Steady([0.0; 4]));
            let ps = if cv[PRESSURE] > 100.0 { cv[PRESSURE] } else { 8000.0 };
            run_chunks(&mut c, &mut r, 4, 150, ps);
            c.dump();
        }
    }

    // Each control parameter alone at and beyond its limits.
    c.setsp(&neutral(&sp));
    for i in 0..cp.len() {
        let span = cp[i].max - cp[i].min;
        for (e, v) in [cp[i].min, cp[i].max, cp[i].min - span, cp[i].max + span, 0.0].into_iter().enumerate() {
            c.label = format!("control {} value {e}", cp[i].name);
            let mut cv = neutral(&cp);
            c.synthreset();
            c.target(&cv);
            c.chunk(0, Pressure::Steady([0.0; 4]));
            cv[i] = v;
            c.target(&cv);
            c.chunk(100, Pressure::Feedback(0.02));
            c.chunk(100, Pressure::Random(r.next(), [(7000.0, 9000.0), (0.0, 8000.0), (-2000.0, 4000.0), (-1000.0, 1000.0)]));
            c.simple("restrict");
            c.dump();
        }
    }

    // Each static parameter at its limits, at zero and beyond.
    for i in 0..sp.len() {
        let span = sp[i].max - sp[i].min;
        for (e, v) in [sp[i].min, sp[i].max, 0.0, sp[i].min - span, sp[i].max + span].into_iter().enumerate() {
            c.label = format!("static {} value {e}", sp[i].name);
            let mut sv = neutral(&sp);
            sv[i] = v;
            c.setsp(&sv);
            c.synthreset();
            c.target(&neutral(&cp));
            c.chunk(0, Pressure::Steady([0.0; 4]));
            c.chunk(150, Pressure::Feedback(0.05));
            c.chunk(150, Pressure::Steady([8000.0, 5000.0, 1000.0, 200.0]));
            c.dump();
        }
    }
    c.setsp(&neutral(&sp));

    // Time steps of zero, very long ones (for the geometric glottis a phase beyond what an int
    // holds, after 4*pi*2^31), and the shortest.
    let shape = c.model().base().shape[0].control_param.clone();
    for (e, dt) in [0.0, 1e6, 1.0, 1e-9].into_iter().enumerate() {
        c.label = format!("dt {e}");
        c.dt(dt);
        c.synthreset();
        c.target(&shape);
        c.chunk(0, Pressure::Steady([0.0; 4]));
        c.chunk(200, Pressure::Feedback(0.0));
        c.chunk(200, Pressure::Random(r.next(), [(0.0, 9000.0), (0.0, 8000.0), (-2000.0, 4000.0), (-1000.0, 1000.0)]));
        c.dump();
    }
    c.dt(1.0 / SAMPLING_RATE as f64);

    // Huge, zero, and non-finite pressures.
    for (e, p) in [
        [0.0; 4],
        [1e6, -1e6, 1e6, -1e6],
        [-50000.0, -50000.0, -50000.0, 50000.0],
        [8000.0, f64::INFINITY, 0.0, 0.0],
        [8000.0, 0.0, 0.0, f64::NAN],
        [f64::NAN, 1.0, 2.0, 3.0],
    ]
    .into_iter()
    .enumerate()
    {
        c.label = format!("pressure {e}");
        c.synthreset();
        c.target(&shape);
        c.chunk(0, Pressure::Steady([0.0; 4]));
        c.chunk(120, Pressure::Steady(p));
        c.inc(p);
        c.simple("calc");
        c.dump();
    }
    c.check();
}

#[test]
fn edges_geometric() {
    edges(GlottisModel::GeometricGlottis, 301);
}

#[test]
fn edges_two_mass() {
    edges(GlottisModel::TwoMassModel, 302);
}

#[test]
fn edges_triangular() {
    edges(GlottisModel::TriangularGlottis, 303);
}

/// The tension, length and thickness, the open and closed dimensions and the contact area of the
/// two-mass and triangular models, called directly with random and edge inputs.
#[test]
fn helpers() {
    let mut c = Case::new("helpers");
    let mut r = Rng(401);
    for t in [GlottisModel::TwoMassModel, GlottisModel::TriangularGlottis] {
        c.speaker(speaker_index(t));
        let sp = c.model().base().static_param.clone();
        for _ in 0..200 {
            let f0s = [r.range(0.0, 700.0), r.range(-1000.0, 1000.0), 0.0, -0.0, 1e300, f64::NAN];
            let f0 = r.pick(&f0s);
            c.tension(f0);
            let qs = [r.range(0.0, 6.0), r.range(0.04, 0.06), 0.0, -1.0, 1e-300, f64::INFINITY];
            let q = r.pick(&qs);
            c.lt(q);
        }
        // With odd static parameters (dF0 below its guard, a natural F0 far off).
        let mut sv = neutral(&sp);
        let n = sv.len();
        sv[n - 1] = 0.0;
        if t == GlottisModel::TriangularGlottis {
            sv[TriangularGlottis::F0_DIV_Q] = 1e-9;
            sv[TriangularGlottis::NATURAL_F0] = 1000.0;
        } else {
            sv[TwoMassModel::F0_DIV_Q] = -5.0;
        }
        c.setsp(&sv);
        for f0 in [0.0, 100.0, 1000.0, 1e6, -1e6] {
            c.tension(f0);
        }
        c.setsp(&neutral(&sp));

        if t == GlottisModel::TriangularGlottis {
            // The open and closed dimensions for rest displacements of each sign, as the masses
            // move under random pressures.
            let cp = c.model().base().control_param.clone();
            for k in 0..300 {
                if k % 10 == 0 {
                    let mut v = neutral(&cp);
                    let d1 = [r.range(-0.05, 0.3), 0.0, -0.0, 1e-10, -0.01, 0.02];
                    v[TriangularGlottis::REST_DISP_1] = r.pick(&d1);
                    let d2 = [r.range(-0.05, 0.3), 0.0, 1e-10, -0.01, 0.02];
                    v[TriangularGlottis::REST_DISP_2] = r.pick(&d2);
                    c.setcp(&v);
                }
                let p = [r.range(0.0, 10000.0), r.range(-8000.0, 8000.0), r.range(-8000.0, 8000.0), r.range(-2000.0, 2000.0)];
                c.inc(p);
                c.ocd();
                c.simple("calc");
                c.tube();
            }
            for _ in 0..500 {
                let v = |r: &mut Rng| {
                    let o = [r.range(-0.1, 0.1), 0.0, -0.0, 1e-10, -1e-10, r.range(-1.0, 1.0)];
                    r.pick(&o)
                };
                let b = [v(&mut r), v(&mut r)];
                let f = if r.chance(0.2) { b } else { [v(&mut r), v(&mut r)] };
                let lengths = [r.range(0.5, 2.0), 0.0, 1.3];
                let length = r.pick(&lengths);
                let thicknesses = [r.range(0.0, 0.5), 0.0, 0.3];
                let thickness = r.pick(&thicknesses);
                c.contact(b, f, length, thickness);
            }
        }
    }
    c.check();
}

/// Writes text into a scratch file and returns its path.
fn write_scratch(c: &Case, file: &str, text: &str) -> String {
    let p = c.path(file);
    std::fs::write(&p, text).unwrap();
    p
}

/// The <glottis_model> element of the k-th model in JD3.speaker, as text.
fn model_text(k: usize) -> String {
    let text = std::fs::read_to_string(speaker_file()).unwrap();
    let mut from = 0;
    for _ in 0..=k {
        from = text[from..].find("<glottis_model ").unwrap() + from + 1;
    }
    let from = from - 1;
    let to = text[from..].find("</glottis_model>").unwrap() + from + "</glottis_model>".len();
    text[from..to].to_string()
}

/// Reading and writing the models: the three models of JD3.speaker and the default ones in full,
/// their XML (several indents, selected or not, `<<`), the rows of parameter names and values,
/// the shape lookup and the saved state as shapes and parameters change, the XML read back, and
/// broken XML read by the factory and by read_from_xml.
#[test]
fn xml_and_state() {
    let mut c = Case::new("xml");
    let mut r = Rng(501);

    for t in MODELS {
        let k = speaker_index(t);
        c.speaker(k);
        c.dump();
        c.xml(0, k == 0, &format!("speaker-{k}.xml"));
        c.xml(6, false, &format!("speaker-{k}-indent.xml"));
        c.xmlop(&format!("speaker-{k}-op.xml"));
        c.names(&format!("names-{k}.txt"));
        let v = [r.wild(), r.wild(), r.wild(), r.wild(), r.wild(), r.wild(), r.wild(), r.wild(), r.wild()];
        c.values(&format!("values-{k}.txt"), v);
        c.values(&format!("values-{k}-plain.txt"), [12.5, 8000.0, 6000.0, 2000.0, 0.0, 1.0, 0.0, -0.0, 1e-9]);
        let names: Vec<String> = c.model().base().shape.iter().map(|s| s.name.clone()).collect();
        for s in &names {
            c.getshape(s);
        }
        c.getshape("nonexistent");

        // The saved state as parameters and shapes change.
        c.unsaved();
        let sp = c.model().base().static_param.clone();
        let cp = c.model().base().control_param.clone();
        let mut v = neutral(&sp);
        v[0] = sp[0].neutral + 0.01;
        c.setsp(&v);
        c.unsaved();
        c.setsp(&neutral(&sp));
        c.unsaved();
        c.editshape(1, 2, 0.123);
        c.unsaved();
        c.simple("clear");
        c.unsaved();
        c.renameshape(1, "renamed");
        c.unsaved();
        c.simple("clear");
        let w = random_in(&mut r, &cp);
        c.addshape("added", &w);
        c.unsaved();
        c.dump();
        c.xml(2, true, &format!("changed-{k}.xml"));
        c.unsaved();
        c.delshape(0);
        c.unsaved();

        // Odd numbers in the ranges and shapes, written.
        for i in 0..sp.len() {
            let (a, b, n) = (r.wild(), r.wild(), r.wild());
            c.setrange(0, i, a, b, n);
        }
        for i in 0..cp.len() {
            let (a, b, n) = (r.wild(), r.wild(), r.wild());
            c.setrange(1, i, a, b, n);
        }
        let nshapes = c.model().base().shape.len();
        for s in 0..nshapes {
            for i in 0..cp.len() {
                let x = r.wild();
                c.editshape(s, i, x);
            }
        }
        c.xml(0, false, &format!("wild-{k}.xml"));
        c.unsaved();

        // Read back what was written (which declares it saved, and resets and calculates).
        c.speaker(k);
        let file = format!("changed-{k}.xml");
        let (cf, rf) = (c.path(&file), c.path(&format!("expected-{file}")));
        c.read(&cf, &rf, "glottis_model");
        c.dump();
        let file = format!("wild-{k}.xml");
        let (cf, rf) = (c.path(&file), c.path(&format!("expected-{file}")));
        c.read(&cf, &rf, "glottis_model");
        c.dump();

        // Store and restore.
        c.speaker(k);
        c.simple("store");
        let w = random_in(&mut r, &cp);
        c.setcp(&w);
        c.simple("calc");
        c.dump();
        c.simple("restore");
        c.dump();
        c.setcp(&w);
        c.simple("restore"); // nothing stored now
        c.dump();
    }

    // The default models.
    for t in MODELS {
        c.new_model(t);
        c.dump();
        c.xml(0, false, &format!("default-{}.xml", t as i32));
        c.names(&format!("default-names-{}.txt", t as i32));
    }

    // The factory by name.
    for name in ["Geometric glottis", "Two-mass model", "Triangular glottis", "Two-mass", "Bogus glottis"] {
        c.by_name(name);
        c.dump();
    }

    // Broken and odd XML, through the factory and read into a model loaded from JD3.
    let base = [model_text(0), model_text(1), model_text(2)];
    let variants: Vec<(usize, &str, String)> = vec![
        (1, "unknown-static", base[1].replacen("name=\"LRT\"", "name=\"LRX\"", 1)),
        (1, "unknown-control", base[1].replacen("name=\"EAA\" ", "name=\"EAB\" ", 1)),
        (0, "missing-min", base[0].replacen(" min=\"-0.050000\"", "", 1)),
        (0, "missing-neutral", base[0].replacen(" neutral=\"0.450000\"", "", 1)),
        (2, "bad-max", base[2].replacen("max=\"0.300000\"", "max=\"abc\"", 1)),
        (0, "empty-shape-name", base[0].replacen("<shape name=\"modal\">", "<shape name=\"\">", 1)),
        (1, "no-shape-name", base[1].replacen("<shape name=\"open\">", "<shape>", 1)),
        (2, "unknown-shape-param", base[2].replacen("<control_param name=\"XB\"", "<control_param name=\"QQ\"", 3)),
        (0, "bad-shape-value", base[0].replacen("value=\"0.010200\"", "value=\"x1\"", 2)),
        (0, "shape-value-forms", {
            let mut s = base[0].clone();
            for (from, to) in [
                ("value=\"102.216476\"", "value=\"1e2\""),
                ("value=\"7850.264062\"", "value=\"  +7.5e3\""),
                ("value=\"0.020350\"", "value=\".5\""),
                ("value=\"1.222044\"", "value=\"5.\""),
                ("value=\"-10.000000\"", "value=\"-0\""),
            ] {
                s = s.replacen(from, to, 1);
            }
            s
        }),
        (1, "huge-value", base[1].replacen("value=\"0.010000\"", "value=\"1e400\"", 1)),
        (2, "no-shapes", {
            let a = base[2].find("<shapes>").unwrap();
            let b = base[2].find("</shapes>").unwrap() + "</shapes>".len();
            format!("{}{}", &base[2][..a], &base[2][b..])
        }),
        (0, "no-params", {
            let a = base[0].find("<static_params>").unwrap();
            let b = base[0].find("</control_params>").unwrap() + "</control_params>".len();
            format!("{}{}", &base[0][..a], &base[0][b..])
        }),
        (1, "foreign-element", base[1].replacen("<static_params>", "<static_params><foo/>", 1)),
        (1, "subset-of-shape", base[1].replacen("<control_param name=\"F0\" value=\"", "<control_param name=\"PR\" value=\"", 2)),
        (2, "bogus-type", base[2].replacen("type=\"Triangular glottis\"", "type=\"Bogus\"", 1)),
        (2, "no-type", base[2].replacen("type=\"Triangular glottis\"", "", 1)),
    ];
    for (k, what, text) in &variants {
        let file = write_scratch(&c, &format!("broken-{what}.xml"), text);
        c.label = what.to_string();
        c.node(&file, "glottis_model", 0, "", GlottisModel::GeometricGlottis);
        c.dump();
        c.speaker(*k);
        c.read(&file, &file, "glottis_model");
        c.dump();
    }
    // The same node by name and by type, including a mismatched one.
    let file = write_scratch(&c, "two-mass.xml", &base[1]);
    c.node(&file, "glottis_model", 1, "Two-mass model", GlottisModel::GeometricGlottis);
    c.dump();
    c.node(&file, "glottis_model", 2, "", GlottisModel::TwoMassModel);
    c.dump();
    c.node(&file, "glottis_model", 2, "", GlottisModel::TriangularGlottis);
    c.dump();
    c.node(&file, "glottis_model", 1, "No such model", GlottisModel::GeometricGlottis);
    c.dump();

    c.check();
}
