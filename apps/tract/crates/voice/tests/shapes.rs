// The checks of the English shapes in speaker/tract.speaker (made by fit_shapes).

use voice::fit::{bark, Evaluator, Params, NUM_PARAMS, PHONATION_GLOTTIS_AREA_CM2};
use voice::shapes::{all_specs, ShapeSpec, CONSONANTS, CONTEXTS, VOWELS};
use voice::{jd3_speaker_path, lpc, sustain, tract_speaker_path};
use vtl::api::Vtl;
use vtl::gestural_score::{GesturalScore, Gesture, GestureType};
use vtl::speaker::Speaker;
use vtl::vocal_tract::VocalTract;

fn tract() -> Speaker {
    Speaker::from_file(&tract_speaker_path()).expect("speaker/tract.speaker loads")
}

fn jd3() -> Speaker {
    Speaker::from_file(&jd3_speaker_path()).expect("JD3.speaker loads")
}

fn shape(vt: &VocalTract, name: &str) -> Params {
    let k = vt.get_shape_index(name);
    assert!(k >= 0, "no shape {name} in tract.speaker");
    vt.shapes[k as usize].param
}

fn specs() -> Vec<ShapeSpec> {
    all_specs(&jd3().vocal_tract)
}

fn new_shape_names() -> Vec<String> {
    let mut names: Vec<String> = VOWELS.iter().map(|v| format!("en-{v}")).collect();
    for (base, _, _) in CONSONANTS {
        for c in CONTEXTS {
            names.push(format!("{base}({c})"));
        }
    }
    names
}

#[test]
fn the_speaker_file_loads_and_keeps_jd3_as_it_is() {
    let t = tract();
    let j = jd3();
    assert_eq!(t.vocal_tract.anatomy, j.vocal_tract.anatomy);
    assert_eq!(t.vocal_tract.param, j.vocal_tract.param);
    for s in &j.vocal_tract.shapes {
        assert_eq!(shape(&t.vocal_tract, &s.name), s.param, "JD3's shape {} changed", s.name);
    }
    assert_eq!(t.selected_glottis, j.selected_glottis);
    assert_eq!(t.glottis_models.len(), j.glottis_models.len());
    for (a, b) in t.glottis_models.iter().zip(&j.glottis_models) {
        assert_eq!(a.get_name(), b.get_name());
        assert_eq!(a.base().shape, b.base().shape);
        assert_eq!(a.base().static_param, b.base().static_param);
        assert_eq!(a.base().control_param.iter().map(|p| p.neutral).collect::<Vec<_>>(),
                   b.base().control_param.iter().map(|p| p.neutral).collect::<Vec<_>>());
    }
    // And the API takes it.
    assert!(Vtl::initialize(&tract_speaker_path()).is_ok());
    // Every new shape is there, and nothing else.
    let names = new_shape_names();
    for n in &names {
        assert!(t.vocal_tract.get_shape_index(n) >= 0, "{n} is missing");
    }
    assert_eq!(t.vocal_tract.shapes.len(), j.vocal_tract.shapes.len() + names.len());
    assert_eq!(names.len(), specs().len());
}

#[test]
fn every_new_shape_is_inside_the_limits_with_the_velum_closed() {
    let t = tract();
    let vt = &t.vocal_tract;
    let mut vtl = Vtl::initialize(&tract_speaker_path()).unwrap();
    for n in new_shape_names() {
        let p = shape(vt, &n);
        for k in 0..NUM_PARAMS {
            let q = &vt.param[k];
            assert!(p[k] >= q.min && p[k] <= q.max, "{n}: {} = {} outside [{}, {}]", q.name, p[k], q.min, q.max);
        }
        // VO <= 0 is a closed port (the model clamps it); the laterals' (u) variants keep JD3's
        // own -0.0904, the rest are at -0.1.
        assert!(p[VocalTract::VO] <= 0.0, "{n}: the velum is open (VO = {})", p[VocalTract::VO]);
        assert_eq!(vtl.tract_to_tube(&p).velum_opening_cm2, 0.0, "{n}: the velic port is open");
    }
}

/// Every new shape makes a tube, without a closure, with open lips, and with the tongue where the
/// shape puts it (the model did not have to push a free tongue parameter back inside the tract).
#[test]
fn every_new_shape_makes_an_open_tube() {
    let t = tract();
    let mut vtl = Vtl::initialize(&tract_speaker_path()).unwrap();
    let mut ev = Evaluator::new(&t.vocal_tract);
    for spec in specs() {
        let p = shape(&t.vocal_tract, &spec.name);
        let tube = vtl.tract_to_tube(&p);
        let min_area = tube.area_cm2.iter().cloned().fold(f64::INFINITY, f64::min);
        let a = ev.evaluate(&p);
        let c = &spec.problems[0].constraints;
        assert!(!a.info.is_closure, "{}: a closure", spec.name);
        assert!(min_area >= 0.95 * c.min_area_cm2, "{}: min area {min_area:.3} cm^2", spec.name);
        assert!(a.lip_area_cm2 >= 0.95 * c.min_lip_area_cm2, "{}: lip area {:.3} cm^2", spec.name, a.lip_area_cm2);
        assert_eq!(a.formants.len(), 5, "{}: not five formants below 7 kHz", spec.name);
        let free = &spec.problems[0].free;
        for k in voice::fit::TONGUE_PARAMS {
            if free[k] {
                assert!(a.correction_cm[k] < 0.05, "{}: {} moved {:.3} cm back inside", spec.name, t.vocal_tract.param[k].name, a.correction_cm[k]);
            }
        }
    }
}

#[test]
fn every_vowel_is_within_5_percent_of_its_target() {
    let t = tract();
    let mut ev = Evaluator::new(&t.vocal_tract);
    let mut bad = Vec::new();
    println!("{:8} {:20} {:20} {}", "vowel", "target F1-F3", "tube F1-F3", "error %");
    for spec in specs().iter().filter(|s| s.is_vowel) {
        let target = &spec.problems[0].target;
        let f = ev.evaluate(&shape(&t.vocal_tract, &spec.name)).formants;
        let err: Vec<f64> = (0..3).map(|k| 100.0 * (f[k] / target.formants[k] - 1.0)).collect();
        println!(
            "{:8} {:5.0} {:5.0} {:5.0}    {:5.0} {:5.0} {:5.0}    {:+.1} {:+.1} {:+.1}",
            spec.name, target.formants[0], target.formants[1], target.formants[2], f[0], f[1], f[2], err[0], err[1], err[2]
        );
        if err.iter().any(|e| e.abs() > 5.0) {
            bad.push(spec.name.clone());
        }
    }
    assert!(bad.is_empty(), "more than 5% off: {bad:?}");
}

/// What makes each consonant the consonant, within 10% of its target: /ɹ/'s low F3, /w/'s low
/// F1 and F2, /j/'s low F1, /l/'s F2 (low for the dark one).
#[test]
fn every_consonant_has_its_defining_formants() {
    let t = tract();
    let mut ev = Evaluator::new(&t.vocal_tract);
    let mut bad = Vec::new();
    for spec in specs().iter().filter(|s| !s.is_vowel) {
        let target = &spec.problems[0].target;
        let f = ev.evaluate(&shape(&t.vocal_tract, &spec.name)).formants;
        println!("{:34} target {:?} tube {:?}", spec.name, target.formants.map(|x| x.round()), f.iter().map(|x| x.round()).collect::<Vec<_>>());
        for k in 0..3 {
            if target.weights[k] >= 1.0 && (f[k] / target.formants[k] - 1.0).abs() > 0.10 {
                bad.push(format!("{} F{}", spec.name, k + 1));
            }
        }
    }
    assert!(bad.is_empty(), "more than 10% off: {bad:?}");
}

/// The names work in GesturalScore: the vowels are vowel shapes, each consonant has its three
/// context variants, and a score with them gives their parameters.
#[test]
fn the_gestural_score_finds_the_new_shapes() {
    let mut t = tract();
    let mut vt = (*t.vocal_tract).clone();
    for v in VOWELS {
        assert!(vt.is_vowel_shape_name(&format!("en-{v}")));
    }
    let mut params = [0.0; NUM_PARAMS];
    for (base, _, _) in CONSONANTS {
        assert!(!vt.is_vowel_shape_name(base));
        assert!(GesturalScore::get_context_dependent_consonant_for_vowel(&vt, base, "en-AA", &mut params), "{base}");
    }

    // /ɑɹɑ/ as a score: the vowel tier en-AA, the tongue tip tier the approximant in the middle.
    let expected_vowel = shape(&vt, "en-AA");
    let mut expected_r = [0.0; NUM_PARAMS];
    GesturalScore::get_context_dependent_consonant_for_vowel(&vt, "tt-postalveolar-approximant", "en-AA", &mut expected_r);
    let glottis = &mut t.glottis_models[t.selected_glottis];
    let mut gs = GesturalScore::new(&mut vt, &mut **glottis);
    gs.clear();
    let tau = GesturalScore::DEFAULT_TIME_CONSTANT_S;
    let g = |d: f64, name: &str| Gesture { duration_s: d, d_val: 0.0, slope: 0.0, s_val: name.to_string(), tau_s: tau, neutral: false };
    gs.gestures[GestureType::VowelGesture as usize].append_gesture(&g(0.8, "en-AA"));
    gs.gestures[GestureType::TongueTipGesture as usize].put_gesture(&mut g(0.3, "tt-postalveolar-approximant"), 0.3);
    gs.calc_curves();
    let at = |gs: &GesturalScore, t: f64| {
        let mut p = [0.0; NUM_PARAMS];
        gs.get_params(t, Some(&mut p), None);
        p
    };
    let p1 = at(&gs, 0.25);
    let p2 = at(&gs, 0.58);
    for k in 0..NUM_PARAMS {
        if k == VocalTract::TRX || k == VocalTract::TRY {
            continue; // calculated by the model
        }
        assert!((p1[k] - expected_vowel[k]).abs() < 1e-3, "vowel, param {k}: {} vs {}", p1[k], expected_vowel[k]);
        assert!((p2[k] - expected_r[k]).abs() < 1e-3, "approximant, param {k}: {} vs {}", p2[k], expected_r[k]);
    }
}

/// The time-domain model and the transfer function agree on the same tube: with the glottis
/// closed, the peaks of the time-domain model's impulse response are within 2% of the tube's
/// F1-F3 for every vowel.
#[test]
fn the_time_domain_model_has_the_tube_formants() {
    let t = tract();
    let mut ev = Evaluator::new(&t.vocal_tract);
    for v in VOWELS {
        let name = format!("en-{v}");
        ev.set_shape(&shape(&t.vocal_tract, &name));
        let (tube, _, _) = ev.formants_at(0.0);
        let peaks = sustain::impulse_formants(&ev.vocal_tract, 0.0);
        for k in 0..3 {
            let near = peaks.iter().cloned().min_by(|a, b| (a - tube[k]).abs().partial_cmp(&(b - tube[k]).abs()).unwrap()).unwrap();
            assert!((near / tube[k] - 1.0).abs() < 0.02, "{name} F{}: time domain {near:.0}, tube {:.0}", k + 1, tube[k]);
        }
    }
}

/// Six vowels sustained by the time-domain synthesis (a vibrating glottis, F0 sweeping 80-130 Hz):
/// their LPC formants are those of the tube the fit used, F1 within 8% (LPC's F1 on a voice
/// moves with F0 by about that), F2 and F3 within 5%.
#[test]
fn sustained_vowels_sound_with_the_tube_formants() {
    let t = tract();
    let glottis = &t.glottis_models[t.selected_glottis];
    let mut ev = Evaluator::new(&t.vocal_tract);
    let opts = sustain::SustainOptions::default();
    for name in ["en-IY", "en-AE", "en-AA", "en-UW", "en-ER", "en-AX"] {
        let p = shape(&t.vocal_tract, name);
        let audio = sustain::sustain(&t.vocal_tract, &**glottis, &p, &opts);
        let fa = lpc::formants(&audio, sustain::SAMPLING_RATE, 0.2, opts.duration_s - 0.15, &lpc::LpcOptions::default());
        let ft = ev.evaluate(&p).formants;
        println!("{name}: tube {:?} audio {:?}", ft.iter().map(|x| x.round()).collect::<Vec<_>>(), fa.iter().map(|x| x.round()).collect::<Vec<_>>());
        for (k, tol) in [(0, 0.08), (1, 0.05), (2, 0.05)] {
            assert!((fa[k] / ft[k] - 1.0).abs() < tol, "{name} F{}: audio {:.0}, tube {:.0}", k + 1, fa[k], ft[k]);
        }
    }
    assert!(PHONATION_GLOTTIS_AREA_CM2 > 0.0);
}

/// The fit is deterministic: the same problem gives the same shape, on one thread or three.
#[test]
fn the_fit_is_reproducible() {
    let j = jd3();
    let spec = &voice::shapes::vowel_specs(&j.vocal_tract)[0];
    let template = Evaluator::new(&j.vocal_tract);
    let opts = voice::fit::CmaOptions { lambda: 8, sigma0: 0.1, max_generations: 4, tol_x: 1e-9, stall_generations: 100, seed: 7 };
    let jobs = vec![0usize, 0, 0];
    let run = |threads| voice::fit::run_parallel(&jobs, threads, &template, |ev, _| voice::fit::fit(&spec.problems[0], ev, &opts).params);
    let one = run(1);
    let three = run(3);
    assert_eq!(one, three);
    assert_eq!(one[0], one[1]);
    assert!(bark(1000.0) > 8.0);
}
