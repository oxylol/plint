// Checks the gestural_score part (Sampa, SegmentSequence, GesturalScore) against VocalTractLab's
// C++ through the oracle reference/oracle/gestural_score.cpp. Each test builds a script of
// operations and runs each operation on the port as it writes it; the oracle then runs the script
// on the C++ code. Every number is asked for to the last bit (tolerance 0): the reported lines
// token by token (every gesture field, every segment label, getParams at any time, the F0
// statistics, the vowel subspace, the context consonants, the constriction areas), the targets
// and every point of every parameter curve and the tube sequence through a binary trace, and the
// written .ges and .seg files byte for byte. The models come from JD3.speaker as Speaker reads
// it (each glottis model of it, and its vocal tract after one calculateAll()).

mod common;

use common::{oracle, scratch, speaker_file, vtl_file};
use std::fmt::Write as _;
use std::path::PathBuf;
use vtl::gestural_score::*;
use vtl::glottis::{make_glottis_from_xml, Glottis};
use vtl::sampa;
use vtl::segment_sequence::{Segment, SegmentSequence};
use vtl::tube::Tube;
use vtl::tube_sequence::TubeSequence;
use vtl::vocal_tract::VocalTract;
use vtl::xml::xml_parse_file;

// ----------------------------------------------------------------------------
// Inputs.
// ----------------------------------------------------------------------------

/// The inputs' generator (splitmix64), seeded per test.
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

    fn pick<T: Clone>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize].clone()
    }
}

// ----------------------------------------------------------------------------
// The models.
// ----------------------------------------------------------------------------

/// The models of a speaker file as Speaker(file) reads them: the glottis models (and which is
/// selected), and the vocal tract, calculated once.
struct Models {
    vt: VocalTract,
    glottis: Vec<Box<dyn Glottis>>,
    selected: usize,
}

fn load_models() -> Models {
    let file = speaker_file();
    let root = xml_parse_file(file.to_str().unwrap(), "speaker", None).expect("JD3.speaker");
    let mut glottis = Vec::new();
    let mut selected = 0;
    for node in root.get_child_element("glottis_models", 0).unwrap().child_element.iter() {
        let g = make_glottis_from_xml(node).unwrap();
        if node.get_attribute_int("selected").unwrap() == 1 {
            selected = glottis.len();
        }
        glottis.push(g);
    }
    let mut vt = VocalTract::from_xml(root.get_child_element("vocal_tract_model", 0).unwrap()).unwrap();
    vt.calculate_all();
    Models { vt, glottis, selected }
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
    fn ds(mut self, v: &[f64]) -> Line {
        for &x in v {
            self = self.d(x);
        }
        self
    }
    fn i(mut self, k: i64) -> Line {
        write!(self.0, " {k}").unwrap();
        self
    }
    fn b(self, k: bool) -> Line {
        self.i(k as i64)
    }
    fn s(mut self, s: &str) -> Line {
        // printf("%s") stops at a NUL.
        let s = &s[..s.find('\0').unwrap_or(s.len())];
        write!(self.0, " \"{s}\"").unwrap();
        self
    }
    fn end(mut self) -> String {
        self.0.push('\n');
        self.0
    }
}

/// A string in the script: "x" and its bytes in hex.
fn hex(s: &str) -> String {
    let mut t = "x".to_string();
    for b in s.bytes() {
        write!(t, "{b:02x}").unwrap();
    }
    t
}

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
    let mut k = s.len().min(400);
    while !s.is_char_boundary(k) {
        k -= 1;
    }
    &s[..k]
}

type Score<'a> = GesturalScore<'a>;

struct Case {
    name: String,
    dir: PathBuf,
    script: String,
    text: String,
    trace: Vec<f64>,
    /// Where each part of the trace starts, and what it is.
    marks: Vec<(usize, String)>,
    /// Files written by both: the C++ writes <name>, the port port-<name>.
    files: Vec<String>,
    seq: SegmentSequence,
    label: String,
}

impl Case {
    fn new(name: &str) -> Case {
        let dir = scratch("gestural_score").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Case {
            name: name.to_string(),
            dir,
            script: String::new(),
            text: String::new(),
            trace: Vec::new(),
            marks: Vec::new(),
            files: Vec::new(),
            seq: SegmentSequence::new(),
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

    fn st(&mut self, s: &str) {
        let h = hex(s);
        self.w(h);
    }

    fn nl(&mut self) {
        self.script.push('\n');
    }

    fn put(&mut self, line: String) {
        self.text += &line;
    }

    fn path(&self, file: &str) -> String {
        self.dir.join(file).to_str().unwrap().to_string()
    }

    fn mark(&mut self, what: String) {
        self.marks.push((self.trace.len(), what));
    }

    /// Writes a file both sides read.
    fn input(&self, file: &str, text: &str) -> String {
        let p = self.path(file);
        std::fs::write(&p, text).unwrap();
        p
    }

    // The models and the score.

    fn speaker(&mut self, m: &Models) {
        self.w("speaker");
        self.w(speaker_file().to_str().unwrap());
        self.nl();
        let l = Line::new("speaker").i(m.glottis.len() as i64).i(m.selected as i64).i(m.vt.shapes.len() as i64);
        self.put(l.end());
    }

    /// The oracle's `score k`; the test makes the port's score itself, with glottis model k.
    fn score(&mut self, k: usize, m: &Models) {
        self.w("score");
        self.w(k);
        self.nl();
        self.put(Line::new("score").s(m.glottis[k].get_name()).end());
    }

    fn vel(&mut self, gs: &mut Score, k: usize, pos: f64, neg: f64) {
        self.w("vel");
        self.w(k);
        self.f(pos);
        self.f(neg);
        self.nl();
        gs.vocal_tract.anatomy.positive_velocity_factor[k] = pos;
        gs.vocal_tract.anatomy.negative_velocity_factor[k] = neg;
    }

    fn neutral(&mut self, gs: &mut Score, k: usize, v: f64) {
        self.w("neutral");
        self.w(k);
        self.f(v);
        self.nl();
        gs.vocal_tract.param[k].neutral = v;
    }

    fn shapename(&mut self, gs: &mut Score, name: &str, new_name: &str) {
        self.w("shapename");
        self.st(name);
        self.st(new_name);
        self.nl();
        let i = gs.vocal_tract.get_shape_index(name) as usize;
        gs.vocal_tract.shapes[i].name = new_name.to_string();
    }

    fn shapeparam(&mut self, gs: &mut Score, name: &str, k: usize, v: f64) {
        self.w("shapeparam");
        self.st(name);
        self.w(k);
        self.f(v);
        self.nl();
        let i = gs.vocal_tract.get_shape_index(name) as usize;
        gs.vocal_tract.shapes[i].param[k] = v;
    }

    fn dump(&mut self, gs: &Score) {
        self.w("dump");
        self.nl();
        for (t, s) in gs.gestures.iter().enumerate() {
            let l = Line::new("seq")
                .i(t as i64)
                .s(&s.name)
                .s(&s.abbr)
                .s(&s.unit)
                .ds(&[s.min_value, s.max_value, s.min_slope, s.max_slope, s.min_tau_s, s.max_tau_s])
                .b(s.nominal_values)
                .i(s.num_gestures() as i64)
                .d(s.get_duration_s());
            self.put(l.end());
            for i in 0..s.num_gestures() {
                let g = s.get_gesture(i).unwrap();
                self.put(gesture_line(t, i, g));
            }
        }
        let l = Line::new("score").d(gs.get_score_duration_s()).i(gs.get_duration_pt() as i64).i(gs.get_pos_pt() as i64);
        self.put(l.end());
    }

    fn load(&mut self, gs: &mut Score, file: &str) {
        self.w("load");
        self.w(file);
        self.nl();
        let mut in_range = false;
        let l = match gs.load_gestures_xml(file, &mut in_range) {
            Ok(ok) => Line::new("load").b(ok).b(in_range),
            Err(_) => Line::new("loadexc"),
        };
        self.put(l.end());
    }

    fn save(&mut self, gs: &Score, file: &str) {
        let p = self.path(file);
        self.w("save");
        self.w(&p);
        self.nl();
        let ok = gs.save_gestures_xml(&self.path(&format!("port-{file}")));
        self.put(Line::new("save").b(ok).end());
        self.files.push(file.to_string());
    }

    fn simple(&mut self, gs: &mut Score, op: &str) {
        self.w(op);
        self.nl();
        match op {
            "clear" => gs.clear(),
            "testscore" => gs.init_test_score(),
            "calc" => gs.calc_curves(),
            "reset" => gs.reset_sequence(),
            _ => panic!("{op}"),
        }
    }

    fn curves(&mut self, gs: &Score) {
        self.w("curves");
        self.nl();
        let ng = gs.glottis.base().control_param.len();
        let l = self.label.clone();
        let targets = |c: &mut Case, what: String, v: &[Target]| {
            c.mark(what);
            c.trace.push(v.len() as f64);
            for t in v {
                c.trace.extend_from_slice(&[t.duration, t.value, t.slope, t.tau_s]);
            }
        };
        for i in 0..VocalTract::NUM_PARAMS {
            targets(self, format!("{l}: tract targets {i} (count, then duration value slope tau)"), &gs.tract_param_targets[i]);
        }
        for i in 0..ng {
            targets(self, format!("{l}: glottis targets {i} (count, then duration value slope tau)"), &gs.glottis_param_targets[i]);
        }
        for i in 0..VocalTract::NUM_PARAMS {
            self.mark(format!("{l}: tract curve {i}, point"));
            self.trace.extend_from_slice(&gs.tract_param_curve[i]);
        }
        for i in 0..ng {
            self.mark(format!("{l}: glottis curve {i}, point"));
            self.trace.extend_from_slice(&gs.glottis_param_curve[i]);
        }
    }

    fn params(&mut self, gs: &Score, t: f64) {
        self.w("params");
        self.f(t);
        self.nl();
        let mut tp = [0.0; VocalTract::NUM_PARAMS];
        let mut gp = [0.0; vtl::glottis::MAX_CONTROL_PARAMS];
        gs.get_params(t, Some(&mut tp), Some(&mut gp));
        let ng = gs.glottis.base().control_param.len();
        self.put(Line::new("params").ds(&tp).ds(&gp[..ng]).end());
    }

    fn f0stat(&mut self, gs: &mut Score) {
        self.w("f0stat");
        self.nl();
        let (a, b, c, d) = gs.get_f0_statistic();
        self.put(Line::new("f0stat").ds(&[a, b, c, d]).end());
    }

    fn change(&mut self, gs: &mut Score, op: &str, x: f64) {
        self.w(op);
        self.f(x);
        self.nl();
        match op {
            "f0offset" => gs.change_f0_offset(x),
            "f0range" => gs.change_f0_range(x),
            "f0slope" => gs.change_f0_target_slope(x),
            "pressure" => gs.change_subglottal_pressure(x),
            "duration" => gs.change_duration(x),
            "tau" => gs.change_time_constants(x),
            _ => panic!("{op}"),
        }
    }

    fn subst(&mut self, gs: &mut Score, a: &str, b: &str) {
        self.w("subst");
        self.st(a);
        self.st(b);
        self.nl();
        gs.substitute_glottal_shapes(a, b);
    }

    fn gesture_args(&mut self, g: &Gesture) {
        self.f(g.duration_s);
        self.f(g.d_val);
        self.f(g.slope);
        self.st(&g.s_val);
        self.f(g.tau_s);
        self.w(g.neutral as i32);
    }

    fn put_gesture(&mut self, gs: &mut Score, t: usize, start: f64, g: &Gesture) {
        self.w("put");
        self.w(t);
        self.f(start);
        self.gesture_args(g);
        self.nl();
        let mut g = g.clone();
        gs.gestures[t].put_gesture(&mut g, start);
        self.put(Line::new("put").d(g.duration_s).end());
    }

    fn append(&mut self, gs: &mut Score, t: usize, g: &Gesture) {
        self.w("append");
        self.w(t);
        self.gesture_args(g);
        self.nl();
        gs.gestures[t].append_gesture(g);
    }

    fn insert(&mut self, gs: &mut Score, t: usize, i: i32, g: &Gesture) {
        self.w("insert");
        self.w(t);
        self.w(i);
        self.gesture_args(g);
        self.nl();
        gs.gestures[t].insert_gesture(g, i);
    }

    fn delete(&mut self, gs: &mut Score, t: usize, i: i32) {
        self.w("delete");
        self.w(t);
        self.w(i);
        self.nl();
        gs.gestures[t].delete_gesture(i);
    }

    fn limit(&mut self, gs: &Score, t: usize, v: [f64; 4]) {
        self.w("limit");
        self.w(t);
        self.fs(&v);
        self.nl();
        let mut g = Gesture { duration_s: v[0], d_val: v[1], slope: v[2], tau_s: v[3], ..Default::default() };
        gs.gestures[t].limit_gesture_params(&mut g);
        self.put(Line::new("limit").ds(&[g.duration_s, g.d_val, g.slope, g.tau_s]).end());
    }

    fn initg(&mut self, gs: &Score, t: usize) {
        self.w("initg");
        self.w(t);
        self.nl();
        let mut g = Gesture { s_val: "something".to_string(), ..Default::default() };
        gs.gestures[t].init_gesture_params(&mut g);
        let l = Line::new("initg").ds(&[g.duration_s, g.d_val, g.slope]).s(&g.s_val).d(g.tau_s).b(g.neutral);
        self.put(l.end());
    }

    fn index(&mut self, gs: &Score, t: usize, pos: f64) {
        self.w("index");
        self.w(t);
        self.f(pos);
        self.nl();
        self.put(Line::new("index").i(gs.gestures[t].get_index_at(pos) as i64).end());
    }

    fn bounds(&mut self, gs: &Score, t: usize, i: i32) {
        self.w("bounds");
        self.w(t);
        self.w(i);
        self.nl();
        let s = &gs.gestures[t];
        let l = Line::new("bounds")
            .d(s.get_gesture_begin_s(i))
            .d(s.get_gesture_end_s(i))
            .b(s.is_valid_index(i))
            .b(s.get_gesture(i).is_some());
        self.put(l.end());
    }

    fn closing(&mut self, gs: &mut Score, t: GestureType, name: &str, b: f64, e: f64, connect: bool) {
        self.w("closing");
        self.w(t as usize);
        self.st(name);
        self.f(b);
        self.f(e);
        self.w(connect as i32);
        self.nl();
        gs.add_closing_gesture(t, name, b, e, connect);
    }

    fn hasclosure(&mut self, gs: &mut Score, t: GestureType, name: &str, gb: f64, ge: f64, tt: f64) {
        self.w("hasclosure");
        self.w(t as usize);
        self.st(name);
        self.fs(&[gb, ge, tt]);
        self.nl();
        let r = gs.has_vocal_tact_closure(t, name, gb, ge, tt);
        self.put(Line::new("hasclosure").b(r).end());
    }

    fn velic(&mut self, gs: &mut Score, b: f64, e: f64) {
        self.w("velic");
        self.fs(&[b, e]);
        self.nl();
        gs.add_velic_opening_gesture(b, e);
    }

    fn hasvelic(&mut self, gs: &mut Score, gb: f64, ge: f64, tt: f64) {
        self.w("hasvelic");
        self.fs(&[gb, ge, tt]);
        self.nl();
        let r = gs.has_velic_opening(gb, ge, tt);
        self.put(Line::new("hasvelic").b(r).end());
    }

    fn create(&mut self, gs: &mut Score, console: bool) {
        self.w("create");
        self.w(console as i32);
        self.nl();
        gs.create_from_segment_sequence(&self.seq, console);
    }

    fn f0conv(&mut self, x: f64) {
        self.w("f0st");
        self.f(x);
        self.w("f0hz");
        self.f(x);
        self.nl();
        self.put(Line::new("f0st").d(GesturalScore::get_f0_st(x)).end());
        self.put(Line::new("f0hz").d(GesturalScore::get_f0_hz(x)).end());
    }

    fn pinv(&mut self, m: &[[f64; 2]]) {
        self.w("pinv");
        self.w(m.len());
        for r in m {
            self.fs(r);
        }
        self.nl();
        let mut inv = vec![0.0; 2 * m.len()];
        GesturalScore::get_pseudo_inverse_nx2(m, &mut inv);
        self.put(Line::new("pinv").ds(&inv).end());
    }

    fn subspace(&mut self, gs: &Score, p: &[f64]) {
        self.w("subspace");
        self.fs(p);
        self.nl();
        let (mut a, mut b, mut c, mut d) = GesturalScore::map_to_vowel_subspace(gs.vocal_tract, p);
        let l = Line::new("subspace").ds(&[a, b, c, d]);
        GesturalScore::limit_vowel_subspace_coord(&mut a, &mut b, &mut c, &mut d);
        self.put(l.ds(&[a, b, c, d]).end());
    }

    fn limitsub(&mut self, v: [f64; 4]) {
        self.w("limitsub");
        self.fs(&v);
        self.nl();
        let [mut a, mut b, mut c, mut d] = v;
        GesturalScore::limit_vowel_subspace_coord(&mut a, &mut b, &mut c, &mut d);
        self.put(Line::new("limitsub").ds(&[a, b, c, d]).end());
    }

    fn ctxcons(&mut self, gs: &Score, name: &str, v: [f64; 4]) {
        self.w("ctxcons");
        self.st(name);
        self.fs(&v);
        self.nl();
        let mut p = [0.0; VocalTract::NUM_PARAMS];
        let ok = GesturalScore::get_context_dependent_consonant(gs.vocal_tract, name, v[0], v[1], v[2], v[3], &mut p);
        self.put(Line::new("ctxcons").b(ok).ds(&p).end());
    }

    fn ctxvowel(&mut self, gs: &Score, c: &str, v: &str) {
        self.w("ctxvowel");
        self.st(c);
        self.st(v);
        self.nl();
        let mut p = [0.0; VocalTract::NUM_PARAMS];
        let ok = GesturalScore::get_context_dependent_consonant_for_vowel(gs.vocal_tract, c, v, &mut p);
        self.put(Line::new("ctxvowel").b(ok).ds(&p).end());
    }

    fn constr(&mut self, gs: &mut Score, t: GestureType, p: &[f64]) {
        self.w("constr");
        self.w(t as usize);
        self.fs(p);
        self.nl();
        let a = GesturalScore::get_constriction_area_cm2(gs.vocal_tract, p, t);
        let x: Vec<f64> = gs.vocal_tract.param.iter().map(|q| q.x).collect();
        self.put(Line::new("constr").d(a).ds(&x).end());
    }

    /// n samples of the score as a tube sequence: getTube(), the sources, incPos(p).
    fn tube(&mut self, gs: &mut Score, n: i32, p: [f64; 4]) {
        self.w("tube");
        self.w(n);
        self.fs(&p);
        self.nl();
        let l = self.label.clone();
        self.mark(format!(
            "{l}: tube sequence ({} numbers a sample: areas, lengths, positions, volumes, articulators of the pharynx-mouth sections, the glottis, the sources, the glottis parameters), number",
            Tube::NUM_PHARYNX_MOUTH_SECTIONS * 5 + 15 + gs.glottis.base().control_param.len()
        ));
        let mut tube = Tube::new();
        for _ in 0..n {
            gs.get_tube(&mut tube);
            for ts in tube.pharynx_mouth_section.iter() {
                self.trace.extend_from_slice(&[ts.area_cm2, ts.length_cm, ts.pos_cm, ts.volume_cm3, ts.articulator as i32 as f64]);
            }
            for ts in tube.glottis_section.iter() {
                self.trace.extend_from_slice(&[ts.area_cm2, ts.length_cm]);
            }
            self.trace.extend_from_slice(&[tube.aspiration_strength_db, tube.teeth_position_cm, tube.tongue_tip_side_elevation]);
            let (mut pressure, mut flow, mut section) = (0.0, 0.0, 0);
            gs.get_pressure_source(&mut pressure, &mut section);
            self.trace.extend_from_slice(&[pressure, section as f64]);
            gs.get_flow_source(&mut flow, &mut section);
            self.trace.extend_from_slice(&[flow, section as f64]);
            for q in gs.glottis.base().control_param.iter() {
                self.trace.push(q.x);
            }
            self.trace.push(gs.get_pos_pt() as f64);
            gs.inc_pos(&p);
        }
    }

    // Sampa and segment sequences.

    fn sampa(&mut self, s: &str) {
        self.w("sampa");
        self.st(s);
        self.nl();
        let l = Line::new("sampa")
            .s(s)
            .i(sampa::get_index(s) as i64)
            .b(sampa::is_phoneme(s))
            .b(sampa::is_vowel(s))
            .b(sampa::is_diphthong(s))
            .b(sampa::is_consonant(s))
            .b(sampa::is_fricative(s))
            .b(sampa::is_plosive(s))
            .b(sampa::is_nasal(s))
            .b(sampa::is_lateral(s))
            .b(sampa::is_alveolar(s))
            .b(sampa::is_voiced(s));
        self.put(l.end());
    }

    fn seg(&mut self, file: &str) {
        self.w("seg");
        self.w(file);
        self.nl();
        let ok = self.seq.read_from_file(file);
        self.put(Line::new("seg").b(ok).end());
    }

    fn segclear(&mut self) {
        self.w("segclear");
        self.nl();
        self.seq.clear();
    }

    fn segdump(&mut self) {
        self.w("segdump");
        self.nl();
        let l = Line::new("segs").i(self.seq.num_segments() as i64).d(self.seq.get_duration_s());
        self.put(l.end());
        for i in 0..self.seq.num_segments() {
            let s = self.seq.get_segment(i).unwrap().clone();
            self.put(segment_text(i, &s));
        }
    }

    fn segwrite(&mut self, file: &str) {
        let p = self.path(file);
        self.w("segwrite");
        self.w(&p);
        self.nl();
        let port = self.path(&format!("port-{file}"));
        let ok = self.seq.write_to_file(&port);
        self.put(Line::new("segwrite").b(ok).end());
        self.files.push(file.to_string());
    }

    fn segmin(&mut self, x: f64) {
        self.w("segmin");
        self.f(x);
        self.nl();
        self.seq.set_min_segment_duration(x);
    }

    fn segesps(&mut self, file: &str) {
        self.w("segesps");
        self.w(file);
        self.nl();
        let ok = self.seq.import_from_esps(file);
        self.put(Line::new("segesps").b(ok).end());
    }

    fn segat(&mut self, t: f64) {
        self.w("segat");
        self.f(t);
        self.nl();
        let k = self.seq.get_index_at(t);
        self.put(Line::new("segat").i(k as i64).end());
    }

    fn segbounds(&mut self, i: i32) {
        self.w("segbounds");
        self.w(i);
        self.nl();
        let s = &self.seq;
        let l = Line::new("segbounds").d(s.get_segment_begin_s(i)).d(s.get_segment_end_s(i)).b(s.is_valid_index(i));
        self.put(l.end());
    }

    fn segiter(&mut self) {
        self.w("segiter");
        self.nl();
        // The returned segment's index (by its address in the sequence), or -1.
        let index = |seq: &SegmentSequence, p: Option<*const Segment>| -> i64 {
            match p {
                Some(p) => (0..seq.num_segments()).find(|&k| std::ptr::eq(seq.get_segment(k).unwrap(), p)).unwrap() as i64,
                None => -1,
            }
        };
        let mut lines = String::new();
        self.seq.reset_iteration();
        loop {
            let (s, a, b) = self.seq.get_next_phone();
            let p = s.map(|s| s as *const Segment);
            let i = index(&self.seq, p);
            lines += &Line::new("phone").i(i).d(a).d(b).end();
            if i == -1 {
                break;
            }
        }
        for (k, unit) in ["syllable", "word", "phrase"].iter().enumerate() {
            self.seq.reset_iteration();
            loop {
                let (s, a, b) = match k {
                    0 => self.seq.get_next_syllable(),
                    1 => self.seq.get_next_word(),
                    _ => self.seq.get_next_phrase(),
                };
                let p = s.map(|s| s as *const Segment);
                let i = index(&self.seq, p);
                lines += &Line::new(unit).i(i).d(a).d(b).end();
                if i == -1 {
                    break;
                }
            }
        }
        self.put(lines);
    }

    fn segappend(&mut self, name: &str, d: f64) {
        self.w("segappend");
        self.st(name);
        self.f(d);
        self.nl();
        self.seq.append_named_segment(name, d);
    }

    fn segset(&mut self, i: i32, k: &str, v: &str) {
        self.w("segset");
        self.w(i);
        self.st(k);
        self.st(v);
        self.nl();
        let ok = self.seq.get_segment_mut(i).unwrap().set_value(k, v);
        self.put(Line::new("segset").b(ok).end());
    }

    fn segtext(&mut self, i: i32) {
        self.w("segtext");
        self.w(i);
        self.nl();
        let t = self.seq.get_segment_mut(i).unwrap().get_text_line();
        self.put(Line::new("segtext").s(&t).end());
    }

    fn segcheck(&mut self, i: i32) {
        self.w("segcheck");
        self.w(i);
        self.nl();
        let t = self.seq.get_segment(i).unwrap().check();
        self.put(Line::new("segcheck").s(&t).end());
    }

    fn segvalue(&mut self, i: i32, k: &str) {
        self.w("segvalue");
        self.w(i);
        self.st(k);
        self.nl();
        let t = self.seq.get_segment(i).unwrap().get_value(k).to_string();
        self.put(Line::new("segvalue").s(&t).end());
    }

    fn seginsert(&mut self, i: i32, j: i32) {
        self.w("seginsert");
        self.w(i);
        self.w(j);
        self.nl();
        let s = self.seq.get_segment(j).unwrap().clone();
        self.seq.insert_segment(&s, i);
    }

    fn segdelete(&mut self, i: i32) {
        self.w("segdelete");
        self.w(i);
        self.nl();
        self.seq.delete_segment(i);
    }

    fn segparse(&mut self, line: &str) {
        self.w("segparse");
        self.st(line);
        self.nl();
        let mut s = Segment::new();
        let ok = s.parse(line);
        self.put(Line::new("segparse").b(ok).end());
        self.put(segment_text(-1, &s));
    }

    // The comparison.

    fn check(self) {
        let script = self.dir.join("script.txt");
        std::fs::write(&script, &self.script).unwrap();
        let out = oracle("gestural_score", &["run", script.to_str().unwrap(), self.dir.to_str().unwrap()]);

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

        // The targets, the curves and the tube sequences, every number. A NaN is any NaN (its
        // payload depends on which operand the compilers put first).
        let bytes = std::fs::read(self.dir.join("trace.bin")).unwrap();
        let trace: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        let same = |a: f64, b: f64| same_f64(a, b) || (a.is_nan() && b.is_nan());
        if let Some(i) = (0..trace.len().min(self.trace.len())).find(|&i| !same(self.trace[i], trace[i])) {
            let (start, what) = self.marks.iter().rev().find(|m| m.0 <= i).unwrap();
            panic!(
                "{}: {} {} is {:e}, the C++ has {:e}",
                self.name,
                what,
                i - start,
                self.trace[i],
                trace[i]
            );
        }
        assert_eq!(self.trace.len(), trace.len(), "{}: {} traced numbers, the C++ has {}", self.name, self.trace.len(), trace.len());

        // The written files, byte for byte.
        for f in &self.files {
            let got = std::fs::read(self.dir.join(format!("port-{f}"))).unwrap();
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

        eprintln!(
            "{}: {} lines ({} numbers), {} traced numbers, {} files: all to the last bit",
            self.name,
            got.len(),
            numbers,
            trace.len(),
            self.files.len()
        );
        // The trace is large: keep only the script for a rerun.
        std::fs::remove_file(self.dir.join("trace.bin")).ok();
    }
}

fn gesture_line(t: usize, i: i32, g: &Gesture) -> String {
    Line::new("g")
        .i(t as i64)
        .i(i as i64)
        .ds(&[g.duration_s, g.d_val, g.slope])
        .s(&g.s_val)
        .d(g.tau_s)
        .b(g.neutral)
        .end()
}

fn segment_text(i: i32, s: &Segment) -> String {
    let mut t = Line::new("s").i(i as i64).d(s.duration_s).end();
    for k in 0..Segment::MAX_LABELS {
        if !s.key[k].is_empty() || !s.value[k].is_empty() {
            t += &Line::new("kv").i(i as i64).i(k as i64).s(&s.key[k]).s(&s.value[k]).end();
        }
    }
    t
}

// ----------------------------------------------------------------------------
// Generators.
// ----------------------------------------------------------------------------

/// The names of the vocal tract's shapes: (vowels, consonants without the "(a)" etc.).
fn shape_names(vt: &VocalTract) -> (Vec<String>, Vec<String>) {
    let mut vowels = Vec::new();
    let mut consonants = Vec::new();
    for s in &vt.shapes {
        if let Some(base) = s.name.strip_suffix("(a)") {
            consonants.push(base.to_string());
        } else if !(s.name.starts_with("ll-") || s.name.starts_with("tt-") || s.name.starts_with("tb-")) {
            vowels.push(s.name.clone());
        }
    }
    (vowels, consonants)
}

/// A number as it might be written in a file: the shortest form, %f, an exponent, a sign,
/// spaces, trailing junk.
fn num_text(r: &mut Rng, x: f64) -> String {
    match r.int(0, 11) {
        0 => format!("{x:.6}"),
        1 => format!("{x:e}"),
        2 => format!(" {x}"),
        3 => format!("{x}xyz"),
        4 if x >= 0.0 => format!("+{x}"),
        5 => format!("{x:.3}"),
        _ => format!("{x}"),
    }
}

/// A value for atof(): any text.
fn wild_value(r: &mut Rng, x: f64) -> String {
    if r.chance(0.08) {
        r.pick(&["nan", "-nan", "inf", "-inf", "0x1.8p-3", "1e400", "-1e400", "1e-400", "abc", "", ".5", "5.", "1e", "0x", "-0"])
            .to_string()
    } else {
        num_text(r, x)
    }
}

/// The text of a random .ges file. The tract tiers never get a NaN duration (the C++ would loop
/// forever); `throwing` allows an attribute the C++ throws on.
fn random_ges(r: &mut Rng, vowels: &[String], consonants: &[String], glottal: &[String], throwing: bool) -> String {
    const TYPES: [&str; 8] = [
        "vowel-gestures",
        "lip-gestures",
        "tongue-tip-gestures",
        "tongue-body-gestures",
        "velic-gestures",
        "glottal-shape-gestures",
        "f0-gestures",
        "lung-pressure-gestures",
    ];
    let mut x = String::from("<gestural_score>\n");
    let mut tiers: Vec<usize> = (0..8).filter(|_| r.chance(0.9)).collect();
    if r.chance(0.2) {
        let t = r.int(0, 7) as usize;
        tiers.push(t); // a tier twice: the second one counts
    }
    if r.chance(0.3) {
        let k = r.int(0, tiers.len() as i32) as usize;
        tiers.insert(k, 99); // an unknown tier
    }
    let mut thrown = !throwing;
    for t in tiers {
        let ty = if t == 99 { "nasal-gestures" } else { TYPES[t] };
        writeln!(x, "  <gesture_sequence type=\"{ty}\" unit=\"\">").unwrap();
        let n = if r.chance(0.1) { r.int(15, 40) } else { r.int(0, 8) };
        for _ in 0..n {
            let t = if t == 99 { 0 } else { t };
            let value = match t {
                0 => {
                    if r.chance(0.85) {
                        r.pick(vowels)
                    } else {
                        r.pick(&["", "xyz", "tt-alveolar-closure(a)", "@"]).to_string()
                    }
                }
                1..=3 => {
                    if r.chance(0.8) {
                        r.pick(consonants)
                    } else {
                        r.pick(&["", "a", "tt-nothing"]).to_string()
                    }
                }
                4 => {
                    let v = if r.chance(0.8) { r.range(-0.1, 1.0) } else { r.range(-1.0, 2.0) };
                    wild_value(r, v)
                }
                5 => {
                    if r.chance(0.85) {
                        r.pick(glottal)
                    } else {
                        r.pick(&["", "breathy-ish", "default"]).to_string()
                    }
                }
                6 => {
                    let v = if r.chance(0.8) { r.range(48.0, 108.0) } else { r.range(0.0, 150.0) };
                    wild_value(r, v)
                }
                _ => {
                    let v = if r.chance(0.8) { r.range(0.0, 16000.0) } else { r.range(-2000.0, 20000.0) };
                    wild_value(r, v)
                }
            };
            let slope = if t == 6 {
                if r.chance(0.7) {
                    r.range(-80.0, 80.0)
                } else {
                    r.range(-200.0, 200.0)
                }
            } else if r.chance(0.9) {
                0.0
            } else {
                r.range(-5.0, 5.0)
            };
            let duration = match r.int(0, 19) {
                0 => r.pick(&[0.0, -0.5, 0.0005, 0.001, 1e-9]),
                1 => r.range(0.4, 1.5),
                2 if t >= 5 && r.chance(0.1) => f64::NAN,
                _ => r.range(0.003, 0.3),
            };
            let tau = match r.int(0, 9) {
                0 => r.pick(&[0.0, -0.01, 0.001, 0.05, 0.1]),
                _ => r.range(0.005, 0.04),
            };
            let neutral = match r.int(0, 19) {
                0 => r.pick(&["2", "-1", " 1", "+1", "1.9", "0x1"]).to_string(),
                1..=4 => "1".to_string(),
                _ => "0".to_string(),
            };
            let mut attrs = vec![
                format!("value=\"{value}\""),
                format!("slope=\"{}\"", num_text(r, slope)),
                format!("duration_s=\"{}\"", num_text(r, duration)),
                format!("time_constant_s=\"{}\"", num_text(r, tau)),
                format!("neutral=\"{neutral}\""),
            ];
            if !thrown && r.chance(0.05) {
                // Something the C++ throws on: a missing attribute or one stod/stoi refuses.
                thrown = true;
                let k = r.int(0, 4) as usize;
                if r.chance(0.5) {
                    attrs.remove(k);
                } else if k > 0 {
                    let a = attrs[k].split('=').next().unwrap().to_string();
                    attrs[k] = format!("{a}=\"{}\"", r.pick(&["abc", "", "1e400", "4.9e-324"]));
                }
            }
            if r.chance(0.1) {
                attrs.push("extra=\"1\"".to_string());
            }
            if r.chance(0.2) {
                let (a, b) = (r.int(0, attrs.len() as i32 - 1) as usize, r.int(0, attrs.len() as i32 - 1) as usize);
                attrs.swap(a, b);
            }
            writeln!(x, "    <gesture {} />", attrs.join(" ")).unwrap();
        }
        if r.chance(0.05) {
            x += "    <other value=\"a\" />\n";
        }
        x += "  </gesture_sequence>\n";
    }
    x += "</gestural_score>\n";
    x
}

/// Times to ask getParams for: random ones over the score and beyond, the curve points
/// themselves, and points just next to them.
fn some_times(r: &mut Rng, dur: f64, n: usize) -> Vec<f64> {
    let mut v = vec![0.0, -0.001, -1.0, dur, dur + 0.01, 59.9975, 60.0, 100.0];
    for _ in 0..n {
        let t = match r.int(0, 5) {
            0 => r.int(0, (dur * 400.0) as i32 + 4) as f64 / 400.0,
            1 => {
                let t = r.int(0, (dur * 400.0) as i32 + 4) as f64 * 0.0025;
                f64::from_bits(t.to_bits() + r.int(0, 2) as u64)
            }
            _ => r.range(0.0, dur + 0.05),
        };
        v.push(t);
    }
    v
}

/// The case's `score k` and the port's score with glottis model k of the models.
macro_rules! with_score {
    ($m:ident, $c:ident, $k:expr, $gs:ident) => {
        $c.score($k, &$m);
        let Models { vt, glottis, .. } = &mut $m;
        #[allow(unused_mut)]
        let mut $gs = GesturalScore::new(vt, glottis[$k].as_mut());
    };
}

/// Everything about the score now: its gestures, a written .ges, the targets and curves, the
/// parameters at some times and the F0 statistics.
fn look(c: &mut Case, gs: &mut Score, r: &mut Rng, file: &str, f0: bool) {
    c.dump(gs);
    c.save(gs, file);
    c.curves(gs);
    let dur = gs.get_score_duration_s();
    for t in some_times(r, dur, 30) {
        c.params(gs, t);
    }
    if f0 {
        c.f0stat(gs);
        c.curves(gs);
    }
}

// ----------------------------------------------------------------------------
// Sampa.
// ----------------------------------------------------------------------------

/// Every SAMPA phoneme and some symbols that are not, through every classification.
#[test]
fn sampa_symbols() {
    let mut c = Case::new("sampa");
    let mut syms: Vec<String> = sampa::PHONEME.iter().map(|s| s.to_string()).collect();
    for s in ["", "6_low", "a ", " a", "A", "aa", "a:a", "Q", "@@", ":", "i:66", "\u{fc}", "X", "H", "ts ", "dz", "tS6"] {
        syms.push(s.to_string());
    }
    for s in syms {
        c.sampa(&s);
    }
    c.check();
}

// ----------------------------------------------------------------------------
// Segment sequences.
// ----------------------------------------------------------------------------

/// The example .seg files: read, every label, the positions, the iteration by phones, syllables,
/// words and phrases, the text lines, the checks, written again (byte for byte), and the
/// minimum segment durations.
#[test]
fn segment_files() {
    let mut r = Rng(11);
    let mut c = Case::new("segment_files");
    for (k, f) in ["examples/apfelsine.seg", "test/resources/example01.seg"].iter().enumerate() {
        let file = vtl_file(f).to_str().unwrap().to_string();
        c.seg(&file);
        c.segdump();
        c.segiter();
        let n = c.seq.num_segments();
        let dur = c.seq.get_duration_s();
        for _ in 0..50 {
            let t = r.range(-0.1, dur + 0.1);
            c.segat(t);
        }
        for i in -1..=n {
            c.segbounds(i);
            let t = c.seq.get_segment_begin_s(i);
            c.segat(t);
            let t = c.seq.get_segment_end_s(i);
            c.segat(t);
        }
        for i in 0..n {
            c.segcheck(i);
            for key in ["name", "duration_s", "", "start_of_syllable", "word_orthographic", "nothing"] {
                c.segvalue(i, key);
            }
        }
        c.segwrite(&format!("written{k}.seg"));
        c.segdump();
        for i in 0..n {
            c.segtext(i);
        }
        for m in [0.0, 0.03, 0.05, 0.08, 0.2, 1.0] {
            c.seg(&file);
            c.segmin(m);
            c.segdump();
        }
    }
    // A missing file.
    let missing = c.path("no-such-file.seg");
    c.seg(&missing);
    c.segdump();
    c.check();
}

/// A random label line: fixed and free keys, spaces and tabs, missing '=' or ';', empty keys and
/// values, repeated keys, durations in every form atof() reads.
fn random_seg_line(r: &mut Rng) -> String {
    const KEYS: [&str; 16] = [
        "name",
        "duration_s",
        "start_of_syllable",
        "word_accent",
        "phrase_accent",
        "pitch_target_offset_st",
        "pitch_target_slope_st_s",
        "start_of_word",
        "word_orthographic",
        "word_canonic",
        "part_of_speech",
        "start_of_phrase",
        "start_of_sentence",
        "sentence_type",
        "free_key",
        "x y",
    ];
    let mut line = String::new();
    let n = r.int(0, 8);
    for _ in 0..n {
        let key = if r.chance(0.1) { format!("k{}", r.int(0, 300)) } else { r.pick(&KEYS).to_string() };
        let value = if key == "duration_s" {
            let x = r.range(0.0, 0.3);
            wild_value(r, x)
        } else if key.starts_with("start_of") {
            r.pick(&["1", "0", " 1", "1 ", ""]).to_string()
        } else {
            r.pick(&["a", "aI", "?", "", "Haus", "N", "value with spaces", "@", "1", "  padded  "]).to_string()
        };
        let sp = |r: &mut Rng| r.pick(&["", " ", "  ", "\t", " \t "]).to_string();
        let (a, b, c2, d) = (sp(r), sp(r), sp(r), sp(r));
        if r.chance(0.05) {
            write!(line, "{a}{key}{b}{value}{c2};").unwrap(); // no '='
        } else if r.chance(0.05) {
            write!(line, "{a}{key}{b}={c2}{value}{d}").unwrap(); // no ';'
        } else {
            write!(line, "{a}{key}{b}={c2}{value}{d};").unwrap();
        }
    }
    if r.chance(0.1) {
        line.push('\r');
    }
    if r.chance(0.05) {
        line.push_str("   ");
    }
    line
}

/// Random label lines through Segment::parse, and random .seg files (long lines up to the 2046
/// bytes the C++ reads, empty lines, no final newline) read, iterated, changed and written.
#[test]
fn segment_random() {
    let mut r = Rng(12);
    let mut c = Case::new("segment_random");
    for _ in 0..300 {
        let line = random_seg_line(&mut r);
        c.segparse(&line);
    }
    for k in 0..40 {
        let mut text = String::new();
        let n = r.int(0, 30);
        for _ in 0..n {
            let mut line = random_seg_line(&mut r);
            if r.chance(0.03) {
                // As long as the C++ reads a line in one piece.
                let pad = 2046usize.saturating_sub(line.len() + 30);
                line = format!("name = {}; duration_s = 0.1; {line}", "a".repeat(pad));
                line.truncate(2046);
            }
            text += &line;
            text.push('\n');
        }
        if r.chance(0.3) {
            text.pop();
        }
        let file = c.input(&format!("random{k}.seg"), &text);
        if k % 10 == 0 {
            c.segclear();
            c.segdump();
        }
        c.seg(&file);
        c.segdump();
        c.segiter();
        let n = c.seq.num_segments();
        for _ in 0..5 {
            let t = r.range(-0.1, 2.0);
            c.segat(t);
        }
        for i in [-1, 0, n / 2, n - 1, n] {
            c.segbounds(i);
        }
        for i in 0..n {
            c.segcheck(i);
        }
        // Changes: appended, inserted and deleted segments, values set.
        for _ in 0..r.int(0, 6) {
            match r.int(0, 4) {
                0 => {
                    let name = r.pick(&["a", "", "pf", "x y"]);
                    let x = r.range(0.0, 0.2);
                    let d = vtl::xml::c_atof(&wild_value(&mut r, x));
                    c.segappend(name, d);
                }
                1 if c.seq.num_segments() > 0 => {
                    let n = c.seq.num_segments();
                    let (i, j) = (r.int(-1, n), r.int(0, n - 1));
                    c.seginsert(i, j);
                }
                2 => {
                    let i = r.int(-1, c.seq.num_segments());
                    c.segdelete(i);
                }
                3 if c.seq.num_segments() > 0 => {
                    let i = r.int(0, c.seq.num_segments() - 1);
                    let key = r.pick(&["name", "word_accent", "k7", "nothing", ""]);
                    let value = r.pick(&["1", "", "b", "a=b", "c;d"]);
                    c.segset(i, key, value);
                    c.segcheck(i);
                }
                _ => {}
            }
        }
        c.segdump();
        c.segwrite(&format!("written{k}.seg"));
        c.segdump();
        let m = r.pick(&[0.0, 0.02, 0.05, 0.1, -0.1, 0.3]);
        c.segmin(m);
        c.segdump();
    }
    c.check();
}

/// ESPS/waves+ label files (the Berlin Emotion database's), with the oddities of the C++ reading
/// (a token keeps its value from the line before when a line has fewer).
#[test]
fn segment_esps() {
    let mut r = Rng(13);
    let mut c = Case::new("segment_esps");
    for k in 0..12 {
        let mut text = String::new();
        for _ in 0..r.int(0, 3) {
            text += r.pick(&["signal ph\n", "type 0\n", "color 121\n", "comment created\n", "\n"]);
        }
        if k != 3 {
            text += r.pick(&["#\n", "# \n", "  #  extra\n"]);
        }
        let mut t = 0.0;
        for _ in 0..r.int(0, 25) {
            t += r.range(0.01, 0.2);
            let name = r.pick(&["a", "+b", "-c", "?", "aI", "<p:>", "*", "x"]);
            let line = match r.int(0, 9) {
                0 => String::new(),
                1 => format!("{t}"),
                2 => format!("  {t}  121"),
                3 => format!("{t} 121 {name} extra tokens here"),
                _ => format!("    {t:.6}  121 {name}"),
            };
            text += &line;
            text.push('\n');
        }
        if k == 5 {
            text += &format!("{} 121 long\n", "9".repeat(1100)); // longer than 1022 bytes
            text += "  3.0 121 after\n";
        }
        if r.chance(0.3) {
            text.pop();
        }
        let file = c.input(&format!("esps{k}.lab"), &text);
        c.segesps(&file);
        c.segdump();
    }
    let missing = c.path("no-such-file.lab");
    c.segesps(&missing);
    c.segdump();
    c.check();
}

// ----------------------------------------------------------------------------
// The gestural score without creating one from segments.
// ----------------------------------------------------------------------------

/// The new score (its test score, the curves before any calcCurves()), the example .ges files
/// with each glottis model of JD3.speaker: every gesture, the written file, the targets and every
/// point of every curve, getParams() at random times and on the curve points, the F0 statistics.
#[test]
fn ges_files() {
    let mut m = load_models();
    let mut r = Rng(21);
    let mut c = Case::new("ges_files");
    c.speaker(&m);
    for k in 0..m.glottis.len() {
        with_score!(m, c, k, gs);
        c.label = format!("glottis {k}, new score");
        c.dump(&gs);
        c.curves(&gs);
        c.simple(&mut gs, "calc");
        c.label = format!("glottis {k}, test score");
        look(&mut c, &mut gs, &mut r, &format!("test{k}.ges"), true);
        for (j, f) in ["examples/ala.ges", "test/resources/example01.ges"].iter().enumerate() {
            c.label = format!("glottis {k}, {f}");
            c.load(&mut gs, vtl_file(f).to_str().unwrap());
            look(&mut c, &mut gs, &mut r, &format!("file{k}-{j}.ges"), true);
        }
        c.simple(&mut gs, "clear");
        c.label = format!("glottis {k}, cleared");
        look(&mut c, &mut gs, &mut r, &format!("clear{k}.ges"), true);
    }
    c.check();
}

/// Random .ges files (fixed seed): random gestures in every tier, values, slopes, durations and
/// time constants in and out of range and in odd forms, neutral flags, missing, repeated and
/// unknown tiers, attributes the C++ throws on; and files that do not parse.
#[test]
fn ges_random() {
    let mut m = load_models();
    let mut r = Rng(22);
    let mut c = Case::new("ges_random");
    let (vowels, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    for k in 0..m.glottis.len() {
        let glottal: Vec<String> = m.glottis[k].base().shape.iter().map(|s| s.name.clone()).collect();
        with_score!(m, c, k, gs);
        for j in 0..25 {
            let text = random_ges(&mut r, &vowels, &consonants, &glottal, j % 4 == 3);
            let file = c.input(&format!("random{k}-{j}.ges"), &text);
            c.label = format!("glottis {k}, random score {j}");
            c.load(&mut gs, &file);
            let f0 = gs.get_score_duration_s() < 59.0;
            look(&mut c, &mut gs, &mut r, &format!("written{k}-{j}.ges"), f0);
        }
        // Files that do not parse, and none.
        let bad = ["<gestural_score>\n  <gesture_sequence type=\"f0-gestures\" unit=\"st\">\n", "<other/>\n", ""];
        for (j, text) in bad.iter().enumerate() {
            let file = c.input(&format!("bad{k}-{j}.ges"), text);
            c.load(&mut gs, &file);
            c.dump(&gs);
        }
        let missing = c.path("no-such-file.ges");
        c.load(&mut gs, &missing);
        c.dump(&gs);
    }
    c.check();
}

/// A long score: more than 1023 gesture boundaries in the tract tiers (the C++ keeps 1023
/// slices) and more than 60 s (the curves end at 24000 points).
#[test]
fn ges_long() {
    let mut m = load_models();
    let mut r = Rng(23);
    let mut c = Case::new("ges_long");
    let (vowels, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    c.simple(&mut gs, "clear");
    for t in 0..4 {
        for _ in 0..330 {
            let g = Gesture {
                duration_s: r.range(0.01, 0.05),
                d_val: 0.0,
                slope: 0.0,
                s_val: if t == 0 { r.pick(&vowels) } else { r.pick(&consonants) },
                tau_s: 0.012,
                neutral: r.chance(0.3),
            };
            c.append(&mut gs, t, &g);
        }
    }
    for (t, v) in [(6usize, 80.0), (7, 8000.0)] {
        for _ in 0..50 {
            let g = Gesture {
                duration_s: r.range(0.5, 2.0),
                d_val: v + r.range(-5.0, 5.0),
                slope: 0.0,
                s_val: String::new(),
                tau_s: 0.02,
                neutral: false,
            };
            c.append(&mut gs, t, &g);
        }
    }
    c.simple(&mut gs, "calc");
    c.label = "long score".to_string();
    look(&mut c, &mut gs, &mut r, "long.ges", false);
    c.check();
}

/// putGesture() (at gesture boundaries, inside, beyond the end, before the start, with tiny
/// durations), appendGesture(), insertGesture(), deleteGesture(), limitGestureParams(),
/// initGestureParams(), getIndexAt() and the gesture bounds, on every tier.
#[test]
fn gesture_sequences() {
    let mut m = load_models();
    let mut r = Rng(24);
    let mut c = Case::new("gesture_sequences");
    let (vowels, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    c.load(&mut gs, vtl_file("test/resources/example01.ges").to_str().unwrap());
    for t in 0..8 {
        c.initg(&gs, t);
        for _ in 0..10 {
            let v = [r.range(-0.5, 4000.0), r.range(-200.0, 20000.0), r.range(-100.0, 100.0), r.range(-0.1, 0.1)];
            c.limit(&gs, t, v);
        }
    }
    for step in 0..400 {
        let t = r.int(0, 7) as usize;
        let n = gs.gestures[t].num_gestures();
        let dur = gs.gestures[t].get_duration_s();
        let g = Gesture {
            duration_s: match r.int(0, 9) {
                0 => r.pick(&[0.0, -0.1, 0.0005, 0.001]),
                _ => r.range(0.002, 0.3),
            },
            d_val: r.range(-1.0, 100.0),
            slope: r.range(-10.0, 10.0),
            s_val: match t {
                0 => r.pick(&vowels),
                1..=3 => r.pick(&consonants),
                _ => r.pick(&["modal", "", "voiceless-plosive"]).to_string(),
            },
            tau_s: r.range(0.005, 0.04),
            neutral: r.chance(0.2),
        };
        match r.int(0, 9) {
            0 => c.append(&mut gs, t, &g),
            1 => {
                let i = r.int(-1, n);
                c.insert(&mut gs, t, i, &g);
            }
            2 => {
                let i = r.int(-1, n);
                c.delete(&mut gs, t, i);
            }
            3 if n > 0 => {
                // At a boundary, or a hair beside it.
                let i = r.int(0, n - 1);
                let b = gs.gestures[t].get_gesture_begin_s(i);
                let b = f64::from_bits(b.to_bits().wrapping_add(r.int(-1, 1) as i64 as u64));
                c.put_gesture(&mut gs, t, b, &g);
            }
            _ => {
                let start = r.range(-0.1, dur + 0.3);
                c.put_gesture(&mut gs, t, start, &g);
            }
        }
        for _ in 0..2 {
            let p = r.range(-0.05, dur + 0.05);
            c.index(&gs, t, p);
            let i = r.int(-1, n + 1);
            c.bounds(&gs, t, i);
        }
        if step % 20 == 19 {
            c.dump(&gs);
        }
        if step % 100 == 99 {
            c.simple(&mut gs, "calc");
            c.label = format!("step {step}");
            c.curves(&gs);
        }
    }
    c.check();
}

/// The change functions (F0 offset, range and target slopes with the mean kept, the lung
/// pressure, the duration, the time constants, glottal shapes substituted), with factors inside
/// and outside their limits, each followed by the score, the curves and the F0 statistics.
#[test]
fn ges_changes() {
    let mut m = load_models();
    let mut r = Rng(25);
    let mut c = Case::new("ges_changes");
    let (vowels, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    for k in 0..m.glottis.len() {
        let glottal: Vec<String> = m.glottis[k].base().shape.iter().map(|s| s.name.clone()).collect();
        with_score!(m, c, k, gs);
        for j in 0..6 {
            if j < 2 {
                let f = ["examples/ala.ges", "test/resources/example01.ges"][j];
                c.load(&mut gs, vtl_file(f).to_str().unwrap());
            } else {
                let text = random_ges(&mut r, &vowels, &consonants, &glottal, false);
                let file = c.input(&format!("random{k}-{j}.ges"), &text);
                c.load(&mut gs, &file);
            }
            if gs.get_score_duration_s() >= 59.0 {
                continue;
            }
            for step in 0..8 {
                let u = r.unit();
                let (op, x) = match r.int(0, 6) {
                    0 => ("f0offset", r.pick(&[-10.0 + 20.0 * u, 50.0, -50.0, 0.0])),
                    1 => ("f0range", r.pick(&[0.2 + 2.8 * u, 0.0, -1.0, 10.0])),
                    2 => ("f0slope", r.pick(&[-30.0 + 60.0 * u, 200.0, -200.0])),
                    3 => ("pressure", r.pick(&[0.2 + 2.8 * u, 0.0, -1.0, 5.0])),
                    4 => ("duration", r.pick(&[0.3 + 2.7 * u, 0.1, 5.0, 0.25, 4.0])),
                    5 => ("tau", r.pick(&[0.3 + 2.7 * u, 0.01, 100.0])),
                    _ => ("subst", 0.0),
                };
                if op == "subst" {
                    let a = r.pick(&glottal);
                    let b = r.pick(&["modal", "breathy", "nothing", ""]);
                    c.subst(&mut gs, &a, b);
                } else {
                    c.change(&mut gs, op, x);
                }
                c.dump(&gs);
                if step % 3 == 2 {
                    c.label = format!("glottis {k}, score {j}, after {op} {x}");
                    c.curves(&gs);
                }
                if gs.get_score_duration_s() < 59.0 {
                    c.f0stat(&mut gs);
                }
            }
            c.save(&gs, &format!("changed{k}-{j}.ges"));
        }
    }
    c.check();
}

/// The vocal tract's data that the curves use, changed: the direction-dependent velocity factors
/// (also 0 and negative), the neutral values, shape parameters, and the shapes /a/ and schwa
/// missing.
#[test]
fn ges_tract_data() {
    let mut m = load_models();
    let mut r = Rng(26);
    let mut c = Case::new("ges_tract_data");
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    let file = vtl_file("test/resources/example01.ges").to_str().unwrap().to_string();
    for p in 0..VocalTract::NUM_PARAMS {
        let (a, b) = match p % 4 {
            0 => (r.range(0.3, 3.0), r.range(0.3, 3.0)),
            1 => (0.0, 1e-4),
            2 => (-2.0, 0.5),
            _ => (1.0, r.range(0.5, 2.0)),
        };
        c.vel(&mut gs, p, a, b);
    }
    for p in [VocalTract::HX, VocalTract::VO, VocalTract::TCX, VocalTract::TS3] {
        let v = r.range(-1.0, 1.0);
        c.neutral(&mut gs, p, v);
    }
    c.shapeparam(&mut gs, "a", VocalTract::TCX, 1.5);
    c.shapeparam(&mut gs, "tt-alveolar-closure(i)", VocalTract::TTY, 0.7);
    c.load(&mut gs, &file);
    c.label = "velocities and neutrals".to_string();
    look(&mut c, &mut gs, &mut r, "vel.ges", true);
    // Without /a/: the vowel subspace collapses to zero.
    c.shapename(&mut gs, "a", "a-gone");
    c.simple(&mut gs, "calc");
    c.label = "without /a/".to_string();
    c.curves(&gs);
    // Without schwa, and vowels that do not exist: the neutral tract.
    c.shapename(&mut gs, "@", "@-gone");
    c.simple(&mut gs, "calc");
    c.label = "without /a/ and schwa".to_string();
    c.curves(&gs);
    let p: Vec<f64> = gs.vocal_tract.shapes[0].param.to_vec();
    c.subspace(&gs, &p);
    c.ctxvowel(&gs, "tt-alveolar-closure", "nothing");
    c.check();
}

// ----------------------------------------------------------------------------
// The vowel subspace, the context consonants and the constriction areas.
// ----------------------------------------------------------------------------

/// Every shape of JD3.speaker mapped into the vowel subspace (and random parameter sets), the
/// limits of the subspace coordinates, every consonant interpolated at random coordinates and in
/// the context of every vowel shape, and the pseudo-inverse of random N x 2 matrices.
#[test]
fn vowel_subspace_and_consonants() {
    let mut m = load_models();
    let mut r = Rng(31);
    let mut c = Case::new("subspace");
    let (vowels, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    let shapes: Vec<Vec<f64>> = gs.vocal_tract.shapes.iter().map(|s| s.param.to_vec()).collect();
    for p in &shapes {
        c.subspace(&gs, p);
    }
    for _ in 0..100 {
        let p: Vec<f64> = (0..VocalTract::NUM_PARAMS)
            .map(|i| {
                let q = &gs.vocal_tract.param[i];
                let (lo, hi) = (q.min - 0.5, q.max + 0.5);
                r.range(lo, hi)
            })
            .collect();
        c.subspace(&gs, &p);
    }
    for _ in 0..200 {
        let v = [r.range(-0.5, 1.5), r.range(-0.5, 1.5), r.range(-0.5, 1.5), r.range(-0.5, 1.5)];
        c.limitsub(v);
    }
    for v in [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5], [2.0, -1.0, -1.0, 2.0]] {
        c.limitsub(v);
    }
    let mut names = consonants.clone();
    names.extend(["tt-nothing", "", "a", "ll-labial-closure(a)"].map(String::from));
    for name in &names {
        for _ in 0..5 {
            let v = [r.range(-0.2, 1.2), r.range(-0.2, 1.2), r.range(-0.2, 1.2), r.range(-0.2, 1.2)];
            c.ctxcons(&gs, name, v);
        }
        for v in vowels.iter().chain(["nothing".to_string()].iter()) {
            c.ctxvowel(&gs, name, v);
        }
    }
    for n in 1..=20 {
        let mut mx: Vec<[f64; 2]> = (0..n).map(|_| [r.range(-2.0, 2.0), r.range(-2.0, 2.0)]).collect();
        c.pinv(&mx);
        // Singular: the columns the same.
        for row in mx.iter_mut() {
            row[1] = row[0];
        }
        c.pinv(&mx);
    }
    c.pinv(&[[0.0, 0.0]]);
    c.check();
}

/// The constriction area of every shape of JD3.speaker for every gesture type, and of random
/// parameter sets (each with the vocal tract calculated for it, and its parameters after).
#[test]
fn constriction_areas() {
    let mut m = load_models();
    let mut r = Rng(32);
    let mut c = Case::new("constriction");
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    let shapes: Vec<Vec<f64>> = gs.vocal_tract.shapes.iter().map(|s| s.param.to_vec()).collect();
    for p in &shapes {
        for t in GestureType::ALL {
            c.constr(&mut gs, t, p);
        }
    }
    for _ in 0..40 {
        let p: Vec<f64> = (0..VocalTract::NUM_PARAMS)
            .map(|i| {
                let q = &gs.vocal_tract.param[i];
                let (lo, hi) = (q.min - 0.3, q.max + 0.3);
                r.range(lo, hi)
            })
            .collect();
        let t = r.pick(&GestureType::ALL);
        c.constr(&mut gs, t, &p);
    }
    c.check();
}

/// atof(), which reads the segment durations and the numeric gesture values: decimal, hex,
/// infinities and NaNs, overflow and underflow (where it returns what strtod returns), junk.
#[test]
fn atof_strings() {
    let mut r = Rng(34);
    let mut c = Case::new("atof");
    let mut v: Vec<String> = [
        "", " ", "abc", "0", "-0", "+0", "1", "-1", ".5", "5.", ".", "-.", "1e", "1e+", "1e-2", "1E2", " \t\n 7",
        "0x", "0x1", "0X1P4", "0x1.8p-3", "0x.8", "0xg", "0x1p", "0x1p-1074", "0x1p-1075", "0x1.8p-1074", "0x3p-1076",
        "0x1p-1022", "0x1.fffffffffffffp-1023", "0x1p1023", "0x1p1024", "-0x1p1024", "0x1.fffffffffffff8p1023",
        "inf", "-inf", "INF", "infinity", "infinit", "nan", "-nan", "NaN", "nan(123)", "nanx", "1e400", "-1e400",
        "1e-400", "-1e-400", "4.9e-324", "2.4703282292062328e-324", "2.4703282292062327e-324", "5e-324",
        "2.2250738585072011e-308", "2.2250738585072014e-308", "1.7976931348623157e308", "1.7976931348623159e308",
        "0.07xyz", "--1", "+-1", "1,5", "12345678901234567890123456789", "0.000000000000000000000000000001",
        "3.0000000000000000000000000000001", "9007199254740993", "1e-7",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for _ in 0..300 {
        let x = f64::from_bits(r.next());
        let s = match r.int(0, 3) {
            0 => format!("{x:e}"),
            1 => format!("{x}"),
            2 => format!("{:.6}", r.range(-1000.0, 1000.0)),
            _ => format!("{}e{}", r.range(0.0, 10.0), r.int(-330, 330)),
        };
        v.push(s);
    }
    for s in &v {
        c.w("atof");
        c.st(s);
        c.nl();
        c.put(Line::new("atof").d(vtl::xml::c_atof(s)).end());
    }
    c.check();
}

/// The F0 conversions between Hz and semitones.
#[test]
fn f0_conversions() {
    let mut r = Rng(33);
    let mut c = Case::new("f0");
    for x in [0.0, -1.0, 0.5, 1.0, 2.0, 100.0, 440.0, 1e6, 48.0, 108.0, f64::INFINITY, f64::NEG_INFINITY, -0.0] {
        c.f0conv(x);
    }
    for _ in 0..500 {
        let x = r.range(-20.0, 600.0);
        c.f0conv(x);
    }
    c.check();
}

// ----------------------------------------------------------------------------
// Creating the score from a segment sequence, closures and velic openings.
// ----------------------------------------------------------------------------

/// hasVocalTactClosure(), addClosingGesture(), hasVelicOpening() and addVelicOpeningGesture()
/// on their own, at random times and with every consonant.
#[test]
fn closures_and_velic_openings() {
    let mut m = load_models();
    let mut r = Rng(41);
    let mut c = Case::new("closures");
    let (_, consonants) = shape_names(&m.vt);
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    c.load(&mut gs, vtl_file("examples/ala.ges").to_str().unwrap());
    let types = [GestureType::LipGesture, GestureType::TongueTipGesture, GestureType::TongueBodyGesture];
    for _ in 0..60 {
        let t = r.pick(&types);
        let name = r.pick(&consonants);
        let gb = r.range(-0.05, 0.6);
        let ge = gb + r.range(-0.01, 0.2);
        let tt = r.range(0.0, 0.7);
        c.hasclosure(&mut gs, t, &name, gb, ge, tt);
        let (gb, ge, tt) = (r.range(-0.05, 0.6), r.range(0.0, 0.7), r.range(0.0, 0.7));
        c.hasvelic(&mut gs, gb, ge, tt);
    }
    c.dump(&gs);
    for step in 0..12 {
        let t = r.pick(&types);
        let name = r.pick(&consonants);
        let b = r.range(0.0, 0.5);
        let e = b + r.range(-0.01, 0.15);
        let connect = r.chance(0.3);
        c.closing(&mut gs, t, &name, b, e, connect);
        let b = r.range(0.0, 0.5);
        let e = b + r.range(-0.01, 0.2);
        c.velic(&mut gs, b, e);
        c.dump(&gs);
        if step % 4 == 3 {
            c.simple(&mut gs, "calc");
            c.label = format!("closures {step}");
            c.curves(&gs);
        }
    }
    c.check();
}

/// A segment sequence file from (name, duration) pairs.
fn seg_text(segments: &[(String, f64)]) -> String {
    let mut t = String::new();
    for (n, d) in segments {
        writeln!(t, "name = {n}; duration_s = {d};").unwrap();
    }
    t
}

/// The score made from a segment sequence, looked at: every gesture, the written .ges (byte for
/// byte), the targets and the curves.
fn create_and_look(c: &mut Case, gs: &mut Score, file: &str, out: &str, label: &str) {
    c.seg(file);
    c.create(gs, false);
    c.label = label.to_string();
    c.dump(gs);
    c.save(gs, out);
    c.simple(gs, "calc");
    c.curves(gs);
}

/// createFromSegmentSequence() on the example .seg files, with each glottis model.
#[test]
fn create_from_example_segments() {
    let mut m = load_models();
    let mut c = Case::new("create_examples");
    c.speaker(&m);
    for k in 0..m.glottis.len() {
        with_score!(m, c, k, gs);
        for (j, f) in ["examples/apfelsine.seg", "test/resources/example01.seg"].iter().enumerate() {
            let file = vtl_file(f).to_str().unwrap().to_string();
            create_and_look(&mut c, &mut gs, &file, &format!("created{k}-{j}.ges"), &format!("glottis {k}, {f}"));
        }
    }
    c.check();
}

/// createFromSegmentSequence() on random sequences of German SAMPA phonemes (fixed seed):
/// affricates, diphthongs, pauses and labels that are not SAMPA, short and long durations, and
/// the edges (no segments, only pauses, one phoneme, phonemes of 1 ms or less).
#[test]
fn create_from_random_segments() {
    let mut m = load_models();
    let mut r = Rng(42);
    let mut c = Case::new("create_random");
    c.speaker(&m);
    let k = m.selected;
    with_score!(m, c, k, gs);
    let seg = |v: &[(&str, f64)]| -> Vec<(String, f64)> { v.iter().map(|&(n, d)| (n.to_string(), d)).collect() };
    let mut sequences: Vec<Vec<(String, f64)>> = vec![
        vec![],
        seg(&[("", 0.3)]),
        seg(&[("", 0.1), ("<p:>", 0.2)]),
        seg(&[("a", 0.2)]),
        seg(&[("t", 0.1)]),
        seg(&[("", 0.1), ("p", 0.1), ("a", 0.001), ("k", 0.1)]),
        seg(&[("S", 0.1), ("t", 0.08), ("r", 0.05), ("aU", 0.3), ("s", 0.1)]),
        seg(&[("m", 0.0005)]),
    ];
    for _ in 0..60 {
        let mut s = Vec::new();
        if r.chance(0.7) {
            s.push((String::new(), r.range(0.02, 0.3)));
        }
        for _ in 0..r.int(1, 14) {
            let name = if r.chance(0.08) {
                r.pick(&["", "_", "<p:>", "#", "Q", "aa"]).to_string()
            } else {
                r.pick(&sampa::PHONEME).to_string()
            };
            let d = match r.int(0, 14) {
                0 => r.range(0.001, 0.015),
                1 => r.range(0.3, 0.6),
                _ => r.range(0.03, 0.2),
            };
            s.push((name, d));
        }
        if r.chance(0.7) {
            s.push((String::new(), r.range(0.02, 0.3)));
        }
        sequences.push(s);
    }
    for (j, s) in sequences.iter().enumerate() {
        let file = c.input(&format!("random{j}.seg"), &seg_text(s));
        create_and_look(&mut c, &mut gs, &file, &format!("created{j}.ges"), &format!("sequence {j}"));
    }
    // Once more with the console output, and over the score made before (the F0 gestures stay).
    c.create(&mut gs, true);
    c.dump(&gs);
    c.check();
}

// ----------------------------------------------------------------------------
// Where the port does not follow the C++ (the C++ never returns there).
// ----------------------------------------------------------------------------

/// A NaN duration in a tract tier: the C++ calcCurves() loops forever looking for the next
/// gesture boundary; the port stops slicing there.
#[test]
fn port_nan_duration_in_a_tract_tier_ends() {
    let mut m = load_models();
    let k = m.selected;
    let Models { vt, glottis, .. } = &mut m;
    let mut gs = GesturalScore::new(vt, glottis[k].as_mut());
    let g = Gesture { duration_s: f64::NAN, s_val: "a".to_string(), tau_s: 0.012, ..Default::default() };
    gs.gestures[GestureType::VowelGesture as usize].append_gesture(&g);
    gs.calc_curves();
    // The slices up to the end of the tiers that have one: the test score's vowel (0.6 s).
    assert_eq!(gs.tract_param_targets[0].len(), 1);
    assert_eq!(gs.tract_param_targets[0][0].duration, 0.6);
}

/// A line of more than 2046 bytes in a .seg file: the C++ reads its first 2046 bytes and then
/// loops forever (getline() fails without reaching the end of the file); the port reads the
/// same bytes and stops there.
#[test]
fn port_long_seg_line_ends_the_reading() {
    let dir = scratch("gestural_score").join("port_long_line");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("long.seg");
    let long = format!("name = a; duration_s = 0.1; word_orthographic = {};", "x".repeat(3000));
    std::fs::write(&file, format!("name = b; duration_s = 0.2;\n{long}\nname = c; duration_s = 0.3;\n")).unwrap();
    let mut seq = SegmentSequence::new();
    assert!(seq.read_from_file(file.to_str().unwrap()));
    assert_eq!(seq.num_segments(), 2);
    let s = seq.get_segment(1).unwrap();
    assert_eq!(s.value[Segment::NAME_INDEX], "a");
    assert_eq!(s.get_value("word_orthographic").len(), 2046 - "name = a; duration_s = 0.1; word_orthographic = ".len());
}

/// The F0 statistics of a score longer than 60 s: the C++ reads past the end of the F0 curve;
/// the port panics.
#[test]
#[should_panic]
fn port_f0_statistic_beyond_60_s_panics() {
    let mut m = load_models();
    let k = m.selected;
    let Models { vt, glottis, .. } = &mut m;
    let mut gs = GesturalScore::new(vt, glottis[k].as_mut());
    let g = Gesture { duration_s: 70.0, d_val: 80.0, tau_s: 0.012, ..Default::default() };
    gs.gestures[GestureType::F0Gesture as usize].append_gesture(&g);
    gs.get_f0_statistic();
}

/// The score as a tube sequence: getTube() for every sample (the tube between the 2.5 ms points,
/// the glottis), the sources and incPos(), from a reset, with each glottis model.
#[test]
fn tube_sequence() {
    let mut m = load_models();
    let mut c = Case::new("tube_sequence");
    c.speaker(&m);
    for k in 0..m.glottis.len() {
        with_score!(m, c, k, gs);
        c.load(&mut gs, vtl_file("examples/ala.ges").to_str().unwrap());
        c.simple(&mut gs, "reset");
        c.label = format!("glottis {k}, ala.ges");
        c.tube(&mut gs, 3000, [8000.0, 7000.0, 500.0, 100.0]);
        c.dump(&gs);
        c.tube(&mut gs, 500, [0.0, 0.0, 0.0, 0.0]);
        c.simple(&mut gs, "reset");
        c.tube(&mut gs, 300, [5000.0, 4000.0, 1000.0, -200.0]);
    }
    c.check();
}
