// Checks the synth part (Speaker.cpp, Synthesizer.cpp, VocalTractLabApi.cpp) against VocalTractLab's
// C++ through the oracle reference/oracle/synth.cpp. Every number is compared to the last bit
// (tolerance 0, NaN equal to NaN), every file byte for byte.
//
// - Speaker: JD3.speaker (and copies with another glottis model selected) read and saved.
// - The API through scripts of calls that run in one process on each side (the oracle's `api`
//   command, and the interpreter `rust_api` below), so state carried from call to call is carried
//   the same way: the constants and parameter infos, the shape and tube functions on every shape
//   of JD3 and on random parameters, transfer functions with all options, the incremental
//   synthesis (vtlSynthesisAddTract, AddTube, vtlSynthBlock) on random smooth tracks (fixed seed)
//   with each of the three glottis models, vtlApiTest, the glottis and TDS calls.
// - Sound, the main check: tract sequence files made by the C++ (vtlGesturalScoreToTractSequence
//   on every .ges of VocalTractLab's examples and test resources, after
//   vtlSegmentSequenceToGesturalScore for the .seg files, and the TractSequence.seq that comes with
//   it), synthesized with vtlTractSequenceToAudio by both: every sample and the WAV bytes.
// - The gestural score functions: vtlGesturalScoreToAudio for every score (every sample and the
//   WAV), vtlGesturalScoreToTractSequence and vtlSegmentSequenceToGesturalScore (the files byte
//   for byte), vtlGetGesturalScoreDuration, failures, all in one process; the tube sequence file
//   of a score and its synthesis.
// - synthesizeStaticPhoneme and copySignal.
//
// The timing comparison is an ignored test: `cargo test --release -p vtl --test synth -- --ignored`.

mod common;

use common::{assert_close, oracle, scratch, speaker_file, vtl_file};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use vtl::api::{SpectrumType, TdsTubeInput, TransferFunctionOptions, Vtl};
use vtl::signal::Signal16;
use vtl::speaker::Speaker;
use vtl::gestural_score::GesturalScore;
use vtl::synthesizer::Synthesizer;
use vtl::tds::TdsModel;
use vtl::tl_model::RadiationType;
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;

const NP: usize = VocalTract::NUM_PARAMS;
const NT: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;

// ----------------------------------------------------------------------------
// Helpers.
// ----------------------------------------------------------------------------

/// The inputs' generator (splitmix64), seeded per test.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

fn dir() -> PathBuf {
    scratch("synth")
}

fn path_str(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// The raw doubles of an oracle output file.
fn read_f64s(path: &Path) -> Vec<f64> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_bytes(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A number for a script: the shortest text that reads back as the same double.
fn num(x: f64) -> String {
    format!("{x:?}")
}

fn nums(xs: &[f64]) -> String {
    xs.iter().map(|&x| num(x)).collect::<Vec<_>>().join(" ")
}

/// JD3.speaker with the glottis model k selected (0 is JD3 itself).
fn speaker_with_glottis(k: usize) -> String {
    if k == 0 {
        return path_str(&speaker_file());
    }
    let text = std::fs::read_to_string(speaker_file()).unwrap();
    let names = ["Geometric glottis", "Two-mass model", "Triangular glottis"];
    let mut t = text.replace(
        &format!("type=\"{}\" selected=\"1\"", names[0]),
        &format!("type=\"{}\" selected=\"0\"", names[0]),
    );
    t = t.replace(&format!("type=\"{}\" selected=\"0\"", names[k]), &format!("type=\"{}\" selected=\"1\"", names[k]));
    assert_ne!(t, text);
    let p = dir().join(format!("JD3-glottis{k}.speaker"));
    std::fs::write(&p, t).unwrap();
    path_str(&p)
}

// ----------------------------------------------------------------------------
// The example scores.
// ----------------------------------------------------------------------------

/// The example scores: (name, .ges file in the scratch folder). The .seg files are made into
/// scores by the C++ API.
struct Scores {
    list: Vec<(String, String)>,
}

impl Scores {
    fn ges(&self, name: &str) -> &str {
        &self.list.iter().find(|(n, _)| n == name).unwrap().1
    }
    fn seq(&self, name: &str) -> String {
        path_str(&dir().join(format!("{name}.seq")))
    }
}

const SEG_FILES: [(&str, &str); 2] = [("apfelsine", "examples/apfelsine.seg"), ("example01-seg", "test/resources/example01.seg")];

/// Makes (once per test run) the scores of the .seg files, and for every score its tract
/// sequence file, each with a fresh C++ process.
fn scores() -> &'static Scores {
    static S: OnceLock<Scores> = OnceLock::new();
    S.get_or_init(|| {
        let d = dir();
        let sp = path_str(&speaker_file());
        let mut list = vec![
            ("ala".to_string(), path_str(&vtl_file("examples/ala.ges"))),
            ("example01".to_string(), path_str(&vtl_file("test/resources/example01.ges"))),
        ];
        for (name, seg) in SEG_FILES {
            let ges = path_str(&d.join(format!("{name}.ges")));
            let out = run_cpp(&format!("prep-{name}"), &format!("init {sp}\nseg2ges {} {ges}\nclose\n", path_str(&vtl_file(seg))));
            assert_eq!(out, vec![0.0, 0.0, 0.0], "vtlSegmentSequenceToGesturalScore({seg})");
            list.push((name.to_string(), ges));
        }
        // The .ges files of VocalTractLab's folders are copied to the scratch folder.
        let mut out = Vec::new();
        for (name, ges) in list {
            let ges_copy = path_str(&d.join(format!("{name}.ges")));
            if ges != ges_copy {
                std::fs::copy(&ges, &ges_copy).unwrap();
            }
            let seq = path_str(&d.join(format!("{name}.seq")));
            let r = run_cpp(&format!("prep-seq-{name}"), &format!("init {sp}\nges2tract {ges_copy} {seq}\nclose\n"));
            assert_eq!(r, vec![0.0, 0.0, 0.0], "vtlGesturalScoreToTractSequence({name})");
            out.push((name, ges_copy));
        }
        Scores { list: out }
    })
}

// ----------------------------------------------------------------------------
// The API scripts: the oracle runs them on the C++ API, rust_api on Vtl.
// ----------------------------------------------------------------------------

/// Runs a script through the oracle's `api` and returns its numbers.
fn run_cpp(name: &str, script: &str) -> Vec<f64> {
    let d = dir();
    let s = d.join(format!("{name}.txt"));
    let o = d.join(format!("{name}.bin"));
    std::fs::write(&s, script).unwrap();
    oracle("synth", &["api", &path_str(&s), &path_str(&o)]);
    read_f64s(&o)
}

struct Tokens<'a> {
    t: Vec<&'a str>,
    i: usize,
}

impl<'a> Tokens<'a> {
    fn s(&mut self) -> &'a str {
        self.i += 1;
        self.t[self.i - 1]
    }
    fn d(&mut self) -> f64 {
        self.s().parse().unwrap()
    }
    fn n(&mut self) -> i32 {
        self.d() as i32
    }
    fn ds(&mut self, k: usize) -> Vec<f64> {
        (0..k).map(|_| self.d()).collect()
    }
    fn opts(&mut self) -> Option<TransferFunctionOptions> {
        let first = self.s();
        if first == "d" {
            return None;
        }
        let spectrum_type = if first.parse::<f64>().unwrap() as i32 == 1 { SpectrumType::Pu } else { SpectrumType::Uu };
        let radiation_type = RadiationType::from_i32(self.n()).unwrap();
        let mut b = || self.n() != 0;
        Some(TransferFunctionOptions {
            spectrum_type,
            radiation_type,
            boundary_layer: b(),
            heat_conduction: b(),
            soft_walls: b(),
            hagen_resistance: b(),
            inner_length_corrections: b(),
            lumped_elements: b(),
            paranasal_sinuses: b(),
            piriform_fossa: b(),
            static_pressure_drops: b(),
        })
    }
}

#[derive(Default)]
struct Out {
    v: Vec<f64>,
}

impl Out {
    fn put(&mut self, x: f64) {
        self.v.push(x);
    }
    fn all(&mut self, x: &[f64]) {
        self.v.extend_from_slice(x);
    }
    fn ints(&mut self, x: &[i32]) {
        self.v.extend(x.iter().map(|&i| i as f64));
    }
    fn str(&mut self, s: &str) {
        self.put(s.len() as f64);
        self.v.extend(s.bytes().map(|b| b as f64));
    }
}

/// A file the Rust side writes: the C++ side's name with ".rs".
fn rs(path: &str) -> String {
    format!("{path}.rs")
}

/// Runs a script on the Rust API: its numbers, and where each command's start (for messages).
fn rust_api(script: &str) -> (Vec<f64>, Vec<(usize, String)>) {
    let mut t = Tokens { t: script.split_whitespace().collect(), i: 0 };
    let mut o = Out::default();
    let mut starts = Vec::new();
    let mut vtl: Option<Vtl> = None;

    while t.i < t.t.len() {
        let c = t.s();
        starts.push((o.v.len(), format!("{c} (token {})", t.i)));
        if c == "init" {
            match Vtl::initialize(t.s()) {
                Ok(v) => {
                    vtl = Some(v);
                    o.put(0.0);
                }
                Err(e) => o.put(e as f64),
            }
            continue;
        }
        if c == "apitest" {
            // vtlApiTest closes the API (the C++ one is global).
            vtl = None;
            let a = Vtl::api_test(t.s()).unwrap();
            o.put(0.0);
            o.put(a.len() as f64);
            o.all(&a);
            continue;
        }
        let v = vtl.as_mut().unwrap_or_else(|| panic!("{c}: not initialized"));
        let ng = v.get_constants().num_glottis_params as usize;
        match c {
            "close" => {
                o.put(vtl.take().unwrap().close() as f64);
            }
            "save" => {
                let r = v.save_speaker(&rs(t.s()));
                o.put(if r.is_ok() { 0.0 } else { 1.0 });
            }
            "autoroot" => {
                let b = t.n() != 0;
                v.calc_tongue_root_automatically(b);
                o.put(0.0);
            }
            "constants" => {
                let k = v.get_constants();
                o.put(0.0);
                o.ints(&[
                    k.audio_sampling_rate,
                    k.num_tube_sections,
                    k.num_vocal_tract_params,
                    k.num_glottis_params,
                    k.num_audio_samples_per_tract_state,
                ]);
                o.put(k.internal_sampling_rate);
            }
            "tractinfo" | "glottisinfo" => {
                let p = if c == "tractinfo" { v.get_tract_param_info() } else { v.get_glottis_param_info() };
                o.put(0.0);
                o.str(&p.names);
                o.str(&p.descriptions);
                o.str(&p.units);
                o.all(&p.min);
                o.all(&p.max);
                o.all(&p.standard);
            }
            "staticinfo" => {
                let p = v.get_glottis_static_param_info();
                o.put(0.0);
                o.put(p.min.len() as f64);
                o.str(&p.names);
                o.all(&p.min);
                o.all(&p.max);
                o.all(&p.standard);
            }
            "tractparams" => match v.get_tract_params(t.s()) {
                Ok(p) => {
                    o.put(0.0);
                    o.all(&p);
                }
                Err(e) => o.put(e as f64),
            },
            "glottisparams" => match v.get_glottis_params(t.s()) {
                Ok(p) => {
                    o.put(0.0);
                    o.all(&p);
                }
                Err(e) => o.put(e as f64),
            },
            "tube" | "fasttube" => {
                let p = t.ds(NP);
                let d = if c == "tube" { v.tract_to_tube(&p) } else { v.fast_tract_to_tube(&p) };
                o.put(0.0);
                o.all(&d.length_cm);
                o.all(&d.area_cm2);
                o.ints(&d.articulator);
                o.all(&[d.incisor_pos_cm, d.tongue_tip_side_elevation, d.velum_opening_cm2]);
            }
            "fulltube" => {
                let p = t.ds(NP);
                let d = v.tract_to_full_tube(&p);
                o.put(0.0);
                for a in [&d.length_cm, &d.area_cm2, &d.volume_cm3, &d.wall_mass_cgs, &d.wall_stiffness_cgs, &d.wall_resistance_cgs] {
                    o.all(a);
                }
                o.ints(&d.articulator);
                o.all(&[
                    d.incisor_pos_cm,
                    d.tongue_tip_side_elevation,
                    d.velum_opening_cm2,
                    d.piriform_fossa_length_cm,
                    d.piriform_fossa_volume_cm3,
                ]);
            }
            "limited" => {
                let p = t.ds(NP);
                let l = v.input_tract_to_limited_tract(&p);
                o.put(0.0);
                o.all(&l);
            }
            "tf" => {
                let n = t.n();
                let opts = t.opts();
                let p = t.ds(NP);
                let (m, ph) = v.get_transfer_function(&p, n, opts.as_ref());
                o.put(0.0);
                o.all(&m);
                o.all(&ph);
            }
            "tli" => {
                let n = t.n();
                let opts = t.opts();
                let freq = t.n();
                let p = t.ds(NP);
                match v.get_tl_intermediate_values(&p, n, opts.as_ref(), freq) {
                    Ok(r) => {
                        o.put(0.0);
                        for m in [&r.matrix_a, &r.matrix_b, &r.matrix_c, &r.matrix_d] {
                            o.v.extend(m.iter().map(|z| z.real()));
                            o.v.extend(m.iter().map(|z| z.imag()));
                        }
                        for z in [r.fossa_input_impedance, r.nose_radiation_impedance, r.mouth_radiation_impedance] {
                            o.all(&[z.real(), z.imag()]);
                        }
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "crosssections" => {
                let p = t.ds(NP);
                let (a, pos, art) = v.get_cross_sections(&p);
                o.put(0.0);
                o.all(&a);
                o.all(&pos);
                o.ints(&art);
            }
            "profiles" => {
                let k = t.n();
                let p = t.ds(NP);
                match v.get_profiles(&p, k) {
                    Ok(r) => {
                        o.put(0.0);
                        o.all(&r.upper);
                        o.all(&r.lower);
                        o.all(&r.centerline_info);
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "centerline" => {
                let p = t.ds(NP);
                let d = v.get_centerline(&p);
                o.put(0.0);
                o.all(&d);
            }
            "outlines" => {
                let p = t.ds(NP);
                let (d, sizes) = v.get_outlines(&p);
                o.put(0.0);
                o.ints(&sizes);
                o.all(&d);
            }
            "ribs" | "widths" => {
                let p = t.ds(NP);
                let d = if c == "ribs" { v.get_tongue_rib_data(&p) } else { v.get_tongue_width_bounds(&p) };
                o.put(0.0);
                o.put(VocalTract::NUM_TONGUE_RIBS as f64);
                o.all(&d);
            }
            "vertices" => {
                let s = t.n();
                let p = t.ds(NP);
                match v.get_surface_vertices(&p, s) {
                    Ok((d, nr, np)) => {
                        o.put(0.0);
                        o.put(nr as f64);
                        o.put(np as f64);
                        o.all(&d);
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "cuts" => {
                let k = t.n();
                let p = t.ds(NP);
                match v.get_cuts(&p, k) {
                    Ok(d) => {
                        o.put(0.0);
                        o.put((d.len() / 8) as f64);
                        o.all(&d);
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "reset" => {
                v.synthesis_reset();
                o.put(0.0);
            }
            "addtract" => {
                let n = t.n();
                let p = t.ds(NP);
                let g = t.ds(ng);
                match v.synthesis_add_tract(n, &p, &g) {
                    Ok(a) => {
                        o.put(0.0);
                        o.all(&a);
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "addtube" => {
                let n = t.n();
                let len = t.ds(NT);
                let area = t.ds(NT);
                let art: Vec<i32> = t.ds(NT).iter().map(|&x| x as i32).collect();
                let (inc, vel, ttse) = (t.d(), t.d(), t.d());
                let g = t.ds(ng);
                match v.synthesis_add_tube(n, &len, &area, &art, inc, vel, ttse, &g) {
                    Ok(a) => {
                        o.put(0.0);
                        o.all(&a);
                    }
                    Err(e) => o.put(e as f64),
                }
            }
            "block" => {
                let frames = t.n();
                let step = t.n();
                let tp = t.ds(frames as usize * NP);
                let gp = t.ds(frames as usize * ng);
                let a = v.synth_block(&tp, &gp, frames, step, true);
                o.put(0.0);
                o.all(&a);
            }
            "tractseq" | "ges2audio" => {
                let file = t.s();
                let wav = t.s();
                let wav = if wav == "-" { String::new() } else { rs(wav) };
                let r = if c == "tractseq" {
                    v.tract_sequence_to_audio(file, &wav)
                } else {
                    v.gestural_score_to_audio(file, &wav, true)
                };
                match r {
                    Ok(a) => {
                        o.put(0.0);
                        o.put(a.len() as f64);
                        o.all(&a);
                    }
                    Err(e) => {
                        o.put(e as f64);
                        o.put(0.0);
                    }
                }
            }
            "ges2tract" => {
                let ges = t.s();
                let seq = t.s();
                let r = v.gestural_score_to_tract_sequence(ges, &rs(seq));
                o.put(if let Err(e) = r { e as f64 } else { 0.0 });
            }
            "seg2ges" => {
                let seg = t.s();
                let ges = t.s();
                let r = v.segment_sequence_to_gestural_score(seg, &rs(ges), true);
                o.put(if let Err(e) = r { e as f64 } else { 0.0 });
            }
            "gesdur" => {
                match v.get_gestural_score_duration(t.s()) {
                    Ok((na, ngs)) => o.all(&[0.0, na as f64, ngs as f64]),
                    Err(e) => o.all(&[e as f64, -1.0, -1.0]),
                }
            }
            "gcalc" | "ginc" => {
                let mut dt = 0.0;
                let mut p = [0.0; 4];
                if c == "ginc" {
                    dt = t.d();
                    p.copy_from_slice(&t.ds(4));
                }
                let g = t.ds(ng);
                let s = if c == "gcalc" { v.glottis_calc_geometry(&g) } else { v.glottis_inc_time(dt, &p, &g) };
                o.put(0.0);
                o.put(s.derived_params.len() as f64);
                o.all(&s.derived_params);
                o.all(&s.tube_length_cm);
                o.all(&s.tube_area_cm2);
            }
            "greset" => {
                v.glottis_reset_motion();
                o.put(0.0);
            }
            "tdsopt" => {
                let b: Vec<bool> = (0..7).map(|_| t.n() != 0).collect();
                v.tds_set_options(b[0], b[1], b[2], b[3], b[4], b[5], b[6]);
                o.put(0.0);
            }
            "tdsreset" => {
                v.tds_reset_motion();
                o.put(0.0);
            }
            "fossa" => {
                let (l, vol) = (t.d(), t.d());
                v.set_fossa_dims(l, vol);
                o.put(0.0);
            }
            "tdsrun" => {
                let len = t.ds(NT);
                let area = t.ds(NT);
                let art: Vec<i32> = t.ds(NT).iter().map(|&x| x as i32).collect();
                let (inc, vel, ttse) = (t.d(), t.d(), t.d());
                let filtering = t.n() != 0;
                let section = t.n();
                let amp = t.d();
                let input = TdsTubeInput {
                    length_cm: &len,
                    area_cm2: &area,
                    articulator: &art,
                    incisor_pos_cm: inc,
                    velum_opening_cm2: vel,
                    tongue_tip_side_elevation: ttse,
                };
                let s = v.tds_set_tube_and_run(&input, filtering, section, amp);
                o.put(0.0);
                for a in [&s.area, &s.length, &s.r0, &s.r1, &s.l, &s.c, &s.d, &s.e, &s.alpha, &s.beta, &s.pressure] {
                    o.all(a);
                }
                o.all(&s.branch_current);
                o.all(&[s.mouth_flow, s.nostril_flow, s.skin_flow]);
            }
            _ => panic!("unknown command {c}"),
        }
    }
    (o.v, starts)
}

/// Runs the script on both sides and asks for the same numbers, to the last bit.
fn compare(name: &str, script: &str) -> Vec<f64> {
    let want = run_cpp(name, script);
    let (got, starts) = rust_api(script);
    if got.len() == want.len() {
        if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits() && !(got[i].is_nan() && want[i].is_nan())) {
            let (start, cmd) = starts.iter().rev().find(|(s, _)| *s <= i).unwrap();
            eprintln!("{name}: first difference in {cmd}, number {} of it", i - start);
        }
    } else {
        eprintln!("{name}: {} numbers, the C++ has {}; commands: {:?}", got.len(), want.len(), &starts[..starts.len().min(20)]);
    }
    assert_close(name, &got, &want, 0.0);
    want
}

/// Asks for the same bytes in the C++ file and the Rust one (".rs").
fn same_file(path: &str) {
    let want = read_bytes(path);
    let got = read_bytes(&rs(path));
    assert!(!want.is_empty(), "{path}: the C++ wrote nothing");
    if got != want {
        let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        panic!("{path}: differs at byte {i} of {} (Rust {} bytes)", want.len(), got.len());
    }
}

/// The JD3 shapes, the info for random parameters and the limits.
fn jd3() -> Vtl {
    Vtl::initialize(&path_str(&speaker_file())).unwrap()
}

/// Random vocal tract parameters, some beyond the limits.
fn random_tract(rng: &mut Rng, v: &Vtl) -> Vec<f64> {
    let info = v.get_tract_param_info();
    (0..NP)
        .map(|i| {
            let (lo, hi) = (info.min[i], info.max[i]);
            let w = hi - lo;
            rng.range(lo - 0.1 * w, hi + 0.1 * w)
        })
        .collect()
}

/// A random smooth track of n frames: tract parameters that swing between (a little beyond) their
/// limits, f0 and pressure that rise, vary and fall, the other glottis parameters around neutral.
fn smooth_track(rng: &mut Rng, v: &Vtl, n: usize) -> (Vec<f64>, Vec<f64>) {
    let ti = v.get_tract_param_info();
    let gi = v.get_glottis_param_info();
    let ng = gi.min.len();
    let wave = |rng: &mut Rng| (rng.range(30.0, 160.0), rng.range(0.0, 6.3), rng.range(0.3, 1.1));
    let tw: Vec<_> = (0..NP).map(|_| wave(rng)).collect();
    let gw: Vec<_> = (0..ng).map(|_| wave(rng)).collect();
    let mut tract = Vec::with_capacity(n * NP);
    let mut glottis = Vec::with_capacity(n * ng);
    for f in 0..n {
        for i in 0..NP {
            let (period, phase, amp) = tw[i];
            let mid = 0.5 * (ti.min[i] + ti.max[i]);
            let half = 0.5 * (ti.max[i] - ti.min[i]);
            tract.push(mid + amp * half * (std::f64::consts::TAU * f as f64 / period + phase).sin());
        }
        let envelope = ((f as f64 / 20.0).min(1.0)).min(((n - 1 - f) as f64 / 20.0).min(1.0));
        for k in 0..ng {
            let (period, phase, amp) = gw[k];
            let s = (std::f64::consts::TAU * f as f64 / period + phase).sin();
            let x = match k {
                0 => 130.0 + 40.0 * amp * s,
                1 => envelope * (8000.0 + 2000.0 * s),
                _ => {
                    let half = 0.5 * (gi.max[k] - gi.min[k]);
                    (gi.standard[k] + 0.3 * amp * half * s).clamp(gi.min[k], gi.max[k])
                }
            };
            glottis.push(x);
        }
    }
    (tract, glottis)
}

// ----------------------------------------------------------------------------
// Speaker.
// ----------------------------------------------------------------------------

#[test]
fn speaker_save_byte_for_byte() {
    for k in 0..3 {
        let sp = speaker_with_glottis(k);
        let out = path_str(&dir().join(format!("speaker-{k}.xml")));
        oracle("synth", &["speaker", &sp, &out]);
        let mut s = Speaker::from_file(&sp).unwrap();
        assert_eq!(s.get_selected_glottis(), k);
        s.save(&rs(&out)).unwrap();
        same_file(&out);
    }
}

/// vtlSaveSpeaker after loading, after switching the automatic tongue root off, and with
/// another glottis model selected.
#[test]
fn save_speaker() {
    let p: Vec<String> = (0..3).map(|k| path_str(&dir().join(format!("saved-{k}.speaker")))).collect();
    let s = format!(
        "init {}\nsave {}\nautoroot 0\nsave {}\nclose\ninit {}\nsave {}\nclose\n",
        path_str(&speaker_file()),
        p[0],
        p[1],
        speaker_with_glottis(2),
        p[2]
    );
    compare("save-speaker", &s);
    for f in p.iter() {
        same_file(f);
    }
    assert_ne!(read_bytes(&p[0]), read_bytes(&p[1]));
}

#[test]
fn speaker_errors() {
    assert!(Speaker::from_file("/nonexistent/file.speaker").is_err());
    let bad = dir().join("bad.speaker");
    std::fs::write(&bad, "<speaker><glottis_models></glottis_models></speaker>").unwrap();
    assert!(Speaker::from_file(&path_str(&bad)).is_err());
    assert!(Vtl::initialize(&path_str(&bad)).is_err());
}

// ----------------------------------------------------------------------------
// Information, shapes and tubes.
// ----------------------------------------------------------------------------

#[test]
fn info_and_shapes() {
    let v = jd3();
    let sp = path_str(&speaker_file());
    let mut s = format!("init {sp}\nconstants\ntractinfo\nglottisinfo\nstaticinfo\n");
    for name in ["nothing", "a", "i", "u", "tt-alveolar-closure(a)", "default"] {
        let _ = writeln!(s, "tractparams {name}\nglottisparams {name}");
    }
    for g in v.selected_glottis().base().shape.iter() {
        let _ = writeln!(s, "glottisparams {}", g.name);
    }
    // Every shape of JD3: the tube, the tube without restoring, the full tube, the limited
    // parameters, the transfer function, and what the shape functions read.
    for (k, shape) in v.vocal_tract.shapes.iter().enumerate() {
        let p = nums(&shape.param);
        let _ = writeln!(s, "tractparams {}", shape.name);
        let _ = writeln!(s, "tube {p}\nfasttube {p}\nfulltube {p}\nlimited {p}");
        let _ = writeln!(s, "tf 512 d {p}");
        let _ = writeln!(s, "crosssections {p}\ncenterline {p}\noutlines {p}\nribs {p}\nwidths {p}");
        let cl = [0, 37, 64, 100, 128][k % 5];
        let _ = writeln!(s, "profiles {cl} {p}\ncuts {cl} {p}");
        let _ = writeln!(s, "vertices {} {p}", k % VocalTract::NUM_SURFACES);
    }
    s.push_str("close\n");
    let out = compare("info-and-shapes", &s);
    assert!(out.len() > 100_000);
}

#[test]
fn shapes_on_random_parameters() {
    let v = jd3();
    let sp = path_str(&speaker_file());
    let mut rng = Rng(11);
    let mut s = format!("init {sp}\n");
    for k in 0..60 {
        let p = nums(&random_tract(&mut rng, &v));
        let _ = writeln!(s, "tube {p}\nfasttube {p}\nlimited {p}\nfulltube {p}\ncrosssections {p}\ncenterline {p}");
        let cl = (k * 13) % 129;
        let _ = writeln!(s, "profiles {cl} {p}\ncuts {cl} {p}\noutlines {p}\nribs {p}\nwidths {p}");
        if k % 6 == 0 {
            for surface in 0..VocalTract::NUM_SURFACES {
                let _ = writeln!(s, "vertices {surface} {p}");
            }
        }
    }
    // Out of range.
    let p = nums(&v.vocal_tract.shapes[0].param);
    let _ = writeln!(s, "profiles -1 {p}\nprofiles 129 {p}\ncuts -1 {p}\ncuts 129 {p}\nvertices -1 {p}\nvertices 99 {p}");
    // The automatic tongue root off and on again, and a tube in between.
    let _ = writeln!(s, "autoroot 0\ntube {p}\nlimited {p}\nautoroot 1\ntube {p}");
    s.push_str("close\n");
    compare("random-shapes", &s);
}

#[test]
fn transfer_functions() {
    let v = jd3();
    let sp = path_str(&speaker_file());
    let mut rng = Rng(12);
    let mut s = format!("init {sp}\n");
    let shapes: Vec<_> = ["a", "i", "u", "tt-alveolar-fricative(a)", "ll-labial-closure(a)"]
        .iter()
        .map(|n| nums(&v.get_tract_params(n).unwrap()))
        .collect();
    for (k, p) in shapes.iter().enumerate() {
        for n in [8, 16, 512, 1024, 4096] {
            let _ = writeln!(s, "tf {n} d {p}");
        }
        // Every radiation type, both spectrum types, each option off in turn.
        for spectrum in 0..2 {
            for radiation in 0..4 {
                let _ = writeln!(s, "tf 256 {spectrum} {radiation} 1 0 1 0 0 1 1 1 1 {p}");
            }
        }
        for off in 0..9 {
            let mut b = [1, 0, 1, 0, 0, 1, 1, 1, 1];
            b[off] = 1 - b[off];
            let bs: Vec<String> = b.iter().map(|x| x.to_string()).collect();
            let _ = writeln!(s, "tf 512 {} 3 {} {p}", k % 2, bs.join(" "));
        }
        let _ = writeln!(s, "tli 512 d {} {p}", 5 + 40 * k);
        let _ = writeln!(s, "tli 256 1 2 0 1 1 1 0 0 1 0 1 {} {p}", 17 * k);
        let _ = writeln!(s, "tli 512 d 256 {p}\ntli 512 d -1 {p}");
    }
    for _ in 0..10 {
        let p = nums(&random_tract(&mut rng, &v));
        let _ = writeln!(s, "tf 1024 1 3 1 0 1 0 0 1 1 1 1 {p}");
    }
    s.push_str("close\n");
    compare("transfer-functions", &s);
}

// ----------------------------------------------------------------------------
// Incremental synthesis.
// ----------------------------------------------------------------------------

/// vtlSynthBlock and vtlSynthesisAddTract on random smooth tracks, and vtlSynthesisAddTube, with
/// the given glottis model selected.
fn incremental(k: usize, seed: u64) {
    let sp = speaker_with_glottis(k);
    let v = Vtl::initialize(&sp).unwrap();
    let ng = v.get_constants().num_glottis_params as usize;
    let mut rng = Rng(seed);
    let mut s = format!("init {sp}\nconstants\n");

    // A block of 300 frames, 110 samples apart.
    let (tp, gp) = smooth_track(&mut rng, &v, 300);
    let _ = writeln!(s, "block 300 110 {} {}", nums(&tp), nums(&gp));

    // The same with frames of different lengths, through vtlSynthesisAddTract.
    let (tp, gp) = smooth_track(&mut rng, &v, 200);
    s.push_str("reset\n");
    for f in 0..200 {
        let n = if f == 0 { 0 } else { [110, 220, 1, 37, 441][f % 5] };
        let _ = writeln!(s, "addtract {n} {} {}", nums(&tp[f * NP..(f + 1) * NP]), nums(&gp[f * ng..(f + 1) * ng]));
    }
    // No samples after the first (nothing happens), and samples in the first call after a
    // reset (the error).
    let _ = writeln!(s, "addtract 0 {} {}", nums(&tp[..NP]), nums(&gp[..ng]));
    let _ = writeln!(s, "reset\naddtract 110 {} {}", nums(&tp[..NP]), nums(&gp[..ng]));

    // Tubes: random smooth area functions, with a closure now and then.
    s.push_str("reset\n");
    let mut area = [2.0; NT];
    for f in 0..120 {
        for (i, a) in area.iter_mut().enumerate() {
            *a = (*a * rng.range(0.85, 1.18)).clamp(0.05, 6.0);
            if f % 40 > 30 && (25..29).contains(&i) {
                *a = 0.0;
            }
        }
        let len: Vec<f64> = (0..NT).map(|_| rng.range(0.35, 0.45)).collect();
        let art: Vec<f64> = (0..NT).map(|i| [1.0, 1.0, 2.0, 3.0, 4.0, 0.0][(i * 7 + f) % 6]).collect();
        let n = if f == 0 { 0 } else { 110 };
        let g: Vec<f64> = (0..ng).map(|i| gp[(f % 200) * ng + i]).collect();
        let _ = writeln!(
            s,
            "addtube {n} {} {} {} {} {} {} {}",
            nums(&len),
            nums(&area),
            nums(&art),
            num(rng.range(14.0, 16.0)),
            num(if f % 30 < 10 { rng.range(0.0, 0.5) } else { 0.0 }),
            num(rng.range(-1.0, 1.0)),
            nums(&g)
        );
    }
    s.push_str("close\n");
    let out = compare(&format!("incremental-{k}"), &s);
    let audible = out.iter().filter(|x| x.abs() > 0.01).count();
    assert!(audible > 10_000, "glottis {k}: the syntheses are nearly silent");
}

#[test]
fn incremental_geometric_glottis() {
    incremental(0, 21);
}

#[test]
fn incremental_two_mass_model() {
    incremental(1, 22);
}

#[test]
fn incremental_triangular_glottis() {
    incremental(2, 23);
}

#[test]
fn api_test() {
    let sp = path_str(&speaker_file());
    // Twice, and after other calls in the same process.
    let s = format!("apitest {sp}\ninit {sp}\nconstants\nclose\napitest {sp}\n");
    let out = compare("apitest", &s);
    assert_eq!(out[1], 17640.0);
}

// ----------------------------------------------------------------------------
// The glottis and the time-domain simulation.
// ----------------------------------------------------------------------------

#[test]
fn glottis_calls() {
    let mut rng = Rng(31);
    for k in 0..3 {
        let sp = speaker_with_glottis(k);
        let v = Vtl::initialize(&sp).unwrap();
        let info = v.get_glottis_param_info();
        let ng = info.min.len();
        let mut s = format!("init {sp}\nstaticinfo\nglottisinfo\n");
        for step in 0..400 {
            let g: Vec<f64> = (0..ng)
                .map(|i| match i {
                    0 => rng.range(80.0, 250.0),
                    1 => rng.range(0.0, 12000.0),
                    _ => rng.range(info.min[i], info.max[i]),
                })
                .collect();
            if step % 50 == 0 {
                let _ = writeln!(s, "greset\ngcalc {}", nums(&g));
            }
            let p = [rng.range(0.0, 10000.0), rng.range(0.0, 8000.0), rng.range(0.0, 4000.0), rng.range(-500.0, 2000.0)];
            let _ = writeln!(s, "ginc {} {} {}", num([1.0 / 44100.0, 1e-5, 2e-4][step % 3]), nums(&p), nums(&g));
        }
        s.push_str("close\n");
        compare(&format!("glottis-{k}"), &s);
    }
}

#[test]
fn tds_calls() {
    let sp = path_str(&speaker_file());
    let mut rng = Rng(41);
    let mut s = format!("init {sp}\n");
    let mut area = [2.0; NT];
    for step in 0..600 {
        if step % 150 == 0 {
            let b: Vec<String> = (0..7).map(|i| (((step / 150) >> (i % 3)) & 1 ^ (i & 1)).to_string()).collect();
            let _ = writeln!(s, "tdsreset\ntdsopt {}", b.join(" "));
            let _ = writeln!(s, "fossa {} {}", num(rng.range(2.0, 3.5)), num(rng.range(1.0, 2.5)));
        }
        for a in area.iter_mut() {
            *a = (*a * rng.range(0.97, 1.03)).clamp(0.01, 5.0);
        }
        if (200..260).contains(&step) {
            area[30] = 0.0;
        }
        let len: Vec<f64> = (0..NT).map(|_| 0.4).collect();
        let art: Vec<f64> = (0..NT).map(|i| [1.0, 2.0, 3.0, 4.0][i % 4]).collect();
        let section = [0, 10, 22, -1][step % 4];
        let _ = writeln!(
            s,
            "tdsrun {} {} {} 15 {} 0 {} {section} {}",
            nums(&len),
            nums(&area),
            nums(&art),
            num(if step % 100 < 30 { 0.3 } else { 0.0 }),
            (step % 7 != 0) as i32,
            num(rng.range(0.0, 8000.0))
        );
    }
    s.push_str("close\n");
    compare("tds", &s);
}

// ----------------------------------------------------------------------------
// Sound: tract sequences, gestural scores, tube sequences.
// ----------------------------------------------------------------------------

/// vtlTractSequenceToAudio for one file: every sample and the WAV bytes.
fn tract_sequence(name: &str, seq: &str) {
    let sp = path_str(&speaker_file());
    let wav = path_str(&dir().join(format!("{name}.wav")));
    let out = compare(&format!("seq-{name}"), &format!("init {sp}\ntractseq {seq} {wav}\nclose\n"));
    // [init, tractseq, samples, audio..., close]
    assert_eq!(out[1], 0.0, "{name}: vtlTractSequenceToAudio failed");
    assert!(out[2] > 10_000.0, "{name}: {} samples", out[2]);
    assert!(out[3..out.len() - 1].iter().any(|x| x.abs() > 0.02), "{name}: silent");
    same_file(&wav);
}

#[test]
fn sound_tract_sequence_ala() {
    tract_sequence("ala", &scores().seq("ala"));
}

#[test]
fn sound_tract_sequence_example01() {
    tract_sequence("example01", &scores().seq("example01"));
}

#[test]
fn sound_tract_sequence_apfelsine() {
    tract_sequence("apfelsine", &scores().seq("apfelsine"));
}

#[test]
fn sound_tract_sequence_example01_seg() {
    tract_sequence("example01-seg", &scores().seq("example01-seg"));
}

#[test]
fn sound_tract_sequence_shipped() {
    tract_sequence("shipped", &path_str(&vtl_file("test/resources/TractSequence.seq")));
}

/// Several syntheses in one process, with the other glottis models, and failures.
#[test]
fn sound_tract_sequences_in_one_process() {
    let sc = scores();
    let d = dir();
    let ala = sc.seq("ala");
    let apf = sc.seq("apfelsine");

    // A file for another glottis model, one cut short, one without states, a missing one.
    let text = std::fs::read_to_string(&ala).unwrap();
    let other = path_str(&d.join("ala-two-mass.seq"));
    std::fs::write(&other, text.replace("Geometric glottis", "Two-mass model")).unwrap();
    let short = path_str(&d.join("ala-short.seq"));
    let lines: Vec<&str> = text.lines().collect();
    std::fs::write(&short, lines[..lines.len() - 41].join("\n")).unwrap();
    let empty = path_str(&d.join("ala-empty.seq"));
    std::fs::write(&empty, lines[..7].join("\n")).unwrap();

    let sp = path_str(&speaker_file());
    let s = format!(
        "init {sp}\ntractseq {ala} -\ntractseq {apf} -\ntractseq {other} -\ntractseq {short} -\n\
         tractseq {empty} -\ntractseq /nonexistent.seq -\ntractseq {ala} /nonexistent/dir/x.wav\n\
         tube {p}\ntractseq {apf} -\nclose\n\
         init {two}\ntractseq {other} -\nclose\n",
        p = nums(&jd3().get_tract_params("a").unwrap()),
        two = speaker_with_glottis(1),
    );
    compare("seq-one-process", &s);
}

/// vtlGetGesturalScoreDuration, vtlGesturalScoreToAudio (every sample, the WAV bytes) and
/// vtlGesturalScoreToTractSequence (the file) for one score.
fn gestural_score(name: &str) {
    let sc = scores();
    let sp = path_str(&speaker_file());
    let ges = sc.ges(name);
    let wav = path_str(&dir().join(format!("{name}-ges.wav")));
    let seq = path_str(&dir().join(format!("{name}-ges.seq")));
    let s = format!("init {sp}\ngesdur {ges}\nges2audio {ges} {wav}\nges2tract {ges} {seq}\nclose\n");
    let out = compare(&format!("ges-{name}"), &s);
    // [init, gesdur 3, ges2audio, samples, audio..., ges2tract, close]
    assert_eq!(&out[..5], &[0.0, 0.0, out[2], out[3], 0.0], "{name}: a call failed");
    assert_eq!(out[5], out[2], "{name}: the samples and the duration disagree");
    assert!(out[6..out.len() - 2].iter().any(|x| x.abs() > 0.02), "{name}: silent");
    same_file(&wav);
    same_file(&seq);
}

#[test]
fn gestural_score_ala() {
    gestural_score("ala");
}

#[test]
fn gestural_score_example01() {
    gestural_score("example01");
}

#[test]
fn gestural_score_apfelsine() {
    gestural_score("apfelsine");
}

#[test]
fn gestural_score_example01_seg() {
    gestural_score("example01-seg");
}

/// vtlSegmentSequenceToGesturalScore (the files byte for byte), failures, and syntheses after
/// them, in one process (making a score from segments calculates the vocal tract).
#[test]
fn gestural_scores_in_one_process() {
    let sc = scores();
    let d = dir();
    let sp = path_str(&speaker_file());

    // A score with a value out of range.
    let ala = sc.ges("ala");
    let text = std::fs::read_to_string(ala).unwrap();
    let range = path_str(&d.join("ala-range.ges"));
    let t = text.replacen("value=\"80.000000\"", "value=\"200.000000\"", 1);
    assert_ne!(t, text);
    std::fs::write(&range, t).unwrap();
    let broken = path_str(&d.join("ala-broken.ges"));
    std::fs::write(&broken, &text[..text.len() / 2]).unwrap();

    let mut s = format!("init {sp}\n");
    let mut made = Vec::new();
    for (name, seg) in SEG_FILES {
        let ges = path_str(&d.join(format!("{name}-again.ges")));
        let _ = writeln!(s, "seg2ges {} {ges}", path_str(&vtl_file(seg)));
        made.push(ges);
    }
    let _ = writeln!(
        s,
        "ges2audio {ala} -\ngesdur {range}\nges2audio {range} -\nges2tract {range} {x}\n\
         gesdur /nonexistent.ges\nges2audio /nonexistent.ges -\nges2tract /nonexistent.ges {x}\n\
         gesdur {broken}\nges2audio {broken} -\n\
         seg2ges /nonexistent.seg {x}\nges2audio {ala} /nonexistent/dir/x.wav\n\
         seg2ges {seg} {again}\ntractseq {seq} -\nclose",
        x = path_str(&d.join("never.txt")),
        seg = path_str(&vtl_file("examples/apfelsine.seg")),
        again = made[0],
        seq = sc.seq("ala"),
    );
    compare("ges-one-process", &s);
    for ges in made.iter() {
        same_file(ges);
    }
    // The scores made again are the ones the test started with.
    assert_eq!(read_bytes(&made[0]), read_bytes(sc.ges("apfelsine")));
}

#[test]
fn tube_sequences() {
    let sc = scores();
    let sp = path_str(&speaker_file());
    for name in ["ala", "apfelsine"] {
        let ges = sc.ges(name);
        let file = path_str(&dir().join(format!("{name}.tubes")));
        oracle("synth", &["tubeseq", &sp, ges, &file]);

        // The file (the oracle loads the score and calculates its curves first, as here).
        let mut speaker = Speaker::from_file(&sp).unwrap();
        let k = speaker.selected_glottis;
        let mut gs = GesturalScore::new(&mut speaker.vocal_tract, &mut *speaker.glottis_models[k]);
        let mut in_range = true;
        assert_eq!(gs.load_gestures_xml(ges, &mut in_range), Ok(true));
        gs.calc_curves();
        assert!(Synthesizer::gestural_score_to_tube_sequence_file(&mut gs, &rs(&file)));
        same_file(&file);

        // Its synthesis.
        let out = path_str(&dir().join(format!("{name}.tubes.bin")));
        oracle("synth", &["tubeaudio", &sp, &file, &out]);
        let want = read_f64s(Path::new(&out));
        let mut speaker = Speaker::from_file(&sp).unwrap();
        let mut tds = TdsModel::new();
        let mut audio = Vec::new();
        let ok = Synthesizer::synthesize_tube_sequence(&file, &mut *speaker.glottis_models[k], &mut tds, &mut audio);
        let mut got = vec![ok as i32 as f64];
        got.extend_from_slice(&audio);
        assert_close(&format!("tube sequence {name}"), &got, &want, 0.0);
        assert!(audio.len() > 10_000);
    }
}

#[test]
fn static_phonemes() {
    let sp = path_str(&speaker_file());
    for (shape, short, const_f0) in [("a", 1, 0), ("i", 0, 1), ("tt-alveolar-fricative(i)", 1, 1), ("u", 0, 0)] {
        let out = path_str(&dir().join(format!("static-{shape}.bin")));
        oracle("synth", &["static", &sp, shape, &short.to_string(), &const_f0.to_string(), &out]);
        let want = read_f64s(Path::new(&out));

        let mut speaker = Speaker::from_file(&sp).unwrap();
        let k = speaker.selected_glottis;
        let vt = &mut speaker.vocal_tract;
        let i = vt.get_shape_index(shape) as usize;
        let p = vt.shapes[i].param;
        vt.set_params(&p);
        vt.calculate_all();
        let mut tds = TdsModel::new();
        let mut audio = Vec::new();
        Synthesizer::synthesize_static_phoneme(&mut *speaker.glottis_models[k], vt, &mut tds, short == 1, const_f0 == 1, &mut audio);
        let mut got = audio.clone();
        got.extend(vt.param.iter().map(|q| q.x));
        got.push(vt.incisor_pos_cm);
        assert_close(&format!("static {shape}"), &got, &want, 0.0);
    }
}

#[test]
fn copy_signal() {
    let mut rng = Rng(51);
    let x: Vec<f64> = (0..5000)
        .map(|i| match i % 50 {
            0 => 1.0,
            1 => -1.0,
            2 => 1.5,
            3 => -2.0,
            4 => f64::NAN,
            5 => 1e10,
            _ => rng.range(-1.2, 1.2),
        })
        .collect();
    let inp = dir().join("copy-in.bin");
    std::fs::write(&inp, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    for (start, length) in [(0, 5000), (100, 6000), (3000, 4000), (-7, 5003)] {
        let out = dir().join("copy-out.bin");
        oracle("synth", &["copy", &path_str(&inp), &start.to_string(), &length.to_string(), &path_str(&out)]);
        let want = read_f64s(&out);
        let mut s = Signal16::new(length);
        Synthesizer::copy_signal(&x, &mut s, start);
        let got: Vec<f64> = s.x.iter().map(|&v| v as f64).collect();
        assert_close(&format!("copySignal({start}, {length})"), &got, &want, 0.0);
    }
}

#[test]
fn parse_text_line() {
    let mut v = [0.0; 4];
    assert!(Synthesizer::parse_text_line(b"1 2.5 -3e2 4", 4, &mut v));
    assert_eq!(v, [1.0, 2.5, -300.0, 4.0]);
    assert!(!Synthesizer::parse_text_line(b"1 2 3", 4, &mut v));
    assert!(Synthesizer::parse_text_line(b"  7\t8 ", 2, &mut v));
    assert_eq!(&v[..2], &[7.0, 8.0]);
    assert!(!Synthesizer::parse_text_line(b"1 x", 2, &mut v));
    assert!(!Synthesizer::parse_text_line(b"1e999", 1, &mut v));
    assert!(Synthesizer::parse_text_line(b"1.5.5", 2, &mut v));
    assert_eq!(&v[..2], &[1.5, 0.5]);
    assert!(Synthesizer::parse_text_line(b"5. .5", 2, &mut v));
    assert_eq!(&v[..2], &[5.0, 0.5]);
}

// ----------------------------------------------------------------------------
// Timing.
// ----------------------------------------------------------------------------

/// vtlGesturalScoreToAudio of example01 in both (the best of two). Run with --release.
#[test]
#[ignore]
fn time_example01() {
    let sc = scores();
    let sp = path_str(&speaker_file());
    let ges = sc.ges("example01");
    let text = oracle("synth", &["time", &sp, ges, "2"]);
    let line = text.lines().rev().find(|l| l.starts_with("R ")).expect("the oracle's timing");
    let f: Vec<f64> = line[2..].split_whitespace().map(|w| w.parse().unwrap()).collect();
    let (n, cpp_ms) = (f[0], f[1]);

    let mut best = f64::MAX;
    let mut samples = 0;
    let mut v = jd3();
    for _ in 0..2 {
        let t0 = std::time::Instant::now();
        let a = v.gestural_score_to_audio(ges, "", false).unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
        samples = a.len();
    }
    assert_eq!(samples as f64, n);
    eprintln!(
        "example01, {:.2} s of audio: C++ {:.0} ms, Rust {:.0} ms ({:.2}x)",
        n / 44100.0,
        cpp_ms,
        best,
        best / cpp_ms
    );
}
