// The checks of the English shapes in speaker/tract.speaker (the average American man's), in
// speaker/ultron-all.speaker (the vowels fitted to the actor's own, for the character's longer
// throat) and in speaker/ultron.speaker (the vowels half of the way between the two: the file the
// character speaks with), all made by fit_shapes. The checks run on the men's file and on
// Ultron's, each with the tube it was fitted with.

use voice::fit::{bark, Evaluator, Params, NUM_PARAMS, PHONATION_GLOTTIS_AREA_CM2};
use voice::shapes::{all_specs_for, new_shape_names, ShapeSpec, CONSONANTS, VOWELS};
use voice::targets::Fit;
use voice::{jd3_speaker_path, lpc, sustain};
use vtl::api::Vtl;
use vtl::gestural_score::{GesturalScore, Gesture, GestureType};
use vtl::speaker::Speaker;
use vtl::vocal_tract::VocalTract;

const FITS: [Fit; 2] = [Fit::Men, Fit::Ultron];

fn load(path: &str, fit: Fit) -> Speaker {
    let mut s = Speaker::from_file(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    s.vocal_tract.tube_length_scale = fit.tube_length_scale();
    s
}

/// The speaker file the fit's voice speaks with, its tube as long as that voice's.
fn speaker(fit: Fit) -> Speaker {
    load(&fit.speaker_path(), fit)
}

/// The speaker file with the shapes as fitted to the targets (for the men the same file).
fn fitted(fit: Fit) -> Speaker {
    load(&fit.fitted_path(), fit)
}

fn jd3() -> Speaker {
    Speaker::from_file(&jd3_speaker_path()).expect("JD3.speaker loads")
}

fn shape(vt: &VocalTract, name: &str) -> Params {
    let k = vt.get_shape_index(name);
    assert!(k >= 0, "no shape {name} in the speaker file");
    vt.shapes[k as usize].param
}

/// The specs of the shapes the fit makes: every new shape for the men, the vowels for Ultron
/// (whose consonants are the men's shapes: `ultrons_consonants_are_the_mens`).
fn specs(fit: Fit) -> Vec<ShapeSpec> {
    let mut j = jd3();
    j.vocal_tract.tube_length_scale = fit.tube_length_scale();
    all_specs_for(&j.vocal_tract, fit)
}

#[test]
fn the_speaker_file_loads_and_keeps_jd3_as_it_is() {
    for fit in FITS {
        the_speaker_file_keeps_jd3(fit);
    }
}

fn the_speaker_file_keeps_jd3(fit: Fit) {
    let t = speaker(fit);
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
    assert!(Vtl::initialize(&fit.speaker_path()).is_ok());
    // Every new shape is there, and nothing else.
    let names = new_shape_names();
    for n in &names {
        assert!(t.vocal_tract.get_shape_index(n) >= 0, "{n} is missing");
    }
    assert_eq!(t.vocal_tract.shapes.len(), j.vocal_tract.shapes.len() + names.len());
    assert_eq!(specs(fit).len(), if fit == Fit::Men { names.len() } else { VOWELS.len() });
}

/// The Ultron fit is made for the character's throat, and its consonants are the men's.
#[test]
fn ultrons_throat_is_the_characters_and_its_consonants_are_the_mens() {
    assert_eq!(Fit::Ultron.tube_length_scale(), voice::Character::ultron().tube_length_scale);
    assert_eq!(Fit::Men.tube_length_scale(), voice::Character::plain().tube_length_scale);
    let (u, m) = (speaker(Fit::Ultron), speaker(Fit::Men));
    for (base, _, _) in CONSONANTS {
        for c in voice::shapes::CONTEXTS {
            let name = format!("{base}({c})");
            assert_eq!(shape(&u.vocal_tract, &name), shape(&m.vocal_tract, &name), "{name}");
        }
    }
    // and its vowels are not
    assert_ne!(shape(&u.vocal_tract, "en-IH"), shape(&m.vocal_tract, "en-IH"));
}

/// speaker/ultron.speaker has every vowel the share ULTRON_SHARE of the way from the men's shape
/// to the one fitted to his vowel, parameter by parameter (TRX and TRY are the model's own).
#[test]
fn ultron_speaks_with_vowels_part_of_the_way() {
    let q = voice::targets::ULTRON_SHARE;
    assert!(q > 0.0 && q < 1.0);
    let (u, m, all) = (speaker(Fit::Ultron), speaker(Fit::Men), fitted(Fit::Ultron));
    for v in VOWELS {
        let name = format!("en-{v}");
        let (pu, pm, pa) = (shape(&u.vocal_tract, &name), shape(&m.vocal_tract, &name), shape(&all.vocal_tract, &name));
        for k in 0..NUM_PARAMS {
            if k == VocalTract::TRX || k == VocalTract::TRY {
                continue;
            }
            let want = pm[k] + q * (pa[k] - pm[k]);
            assert!((pu[k] - want).abs() < 1e-4, "{name}, {}: {} vs {want}", u.vocal_tract.param[k].name, pu[k]);
        }
    }
}

#[test]
fn every_new_shape_is_inside_the_limits_with_the_velum_closed() {
    for fit in FITS {
        every_new_shape_is_inside_the_limits(fit);
    }
}

fn every_new_shape_is_inside_the_limits(fit: Fit) {
    every_new_shape_of_the_file_is_inside_the_limits(&fit.speaker_path(), fit);
    every_new_shape_of_the_file_is_inside_the_limits(&fit.fitted_path(), fit);
}

fn every_new_shape_of_the_file_is_inside_the_limits(path: &str, fit: Fit) {
    let t = load(path, fit);
    let vt = &t.vocal_tract;
    let mut vtl = Vtl::initialize(path).unwrap();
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
    for fit in FITS {
        every_new_shape_is_open(fit);
    }
}

fn every_new_shape_is_open(fit: Fit) {
    every_new_shape_of_the_file_is_open(&fit.speaker_path(), fit);
    every_new_shape_of_the_file_is_open(&fit.fitted_path(), fit);
}

fn every_new_shape_of_the_file_is_open(path: &str, fit: Fit) {
    let t = load(path, fit);
    let mut vtl = Vtl::initialize(path).unwrap();
    let mut ev = Evaluator::new(&t.vocal_tract);
    for spec in specs(fit) {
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
    for fit in FITS {
        every_vowel_is_on_target(fit);
    }
}

fn every_vowel_is_on_target(fit: Fit) {
    let t = fitted(fit);
    let mut ev = Evaluator::new(&t.vocal_tract);
    let mut bad = Vec::new();
    println!("{fit:?}\n{:8} {:20} {:20} {}", "vowel", "target F1-F3", "tube F1-F3", "error %");
    for spec in specs(fit).iter().filter(|s| s.is_vowel) {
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
    assert!(bad.is_empty(), "{fit:?}: more than 5% off: {bad:?}");
}

/// What makes each consonant the consonant, within 10% of its target: /ɹ/'s low F3, /w/'s low
/// F1 and F2, /j/'s low F1, /l/'s F2 (low for the dark one).
#[test]
fn every_consonant_has_its_defining_formants() {
    let fit = Fit::Men;
    let t = speaker(fit);
    let mut ev = Evaluator::new(&t.vocal_tract);
    let mut bad = Vec::new();
    for spec in specs(fit).iter().filter(|s| !s.is_vowel) {
        let target = &spec.problems[0].target;
        let f = ev.evaluate(&shape(&t.vocal_tract, &spec.name)).formants;
        println!("{:34} target {:?} tube {:?}", spec.name, target.formants.map(|x| x.round()), f.iter().map(|x| x.round()).collect::<Vec<_>>());
        for k in 0..3 {
            if target.weights[k] >= 1.0 && (f[k] / target.formants[k] - 1.0).abs() > 0.10 {
                bad.push(format!("{} F{}", spec.name, k + 1));
            }
        }
    }
    assert!(bad.is_empty(), "{fit:?}: more than 10% off: {bad:?}");
}

/// The names work in GesturalScore: the vowels are vowel shapes, each consonant has its three
/// context variants, and a score with them gives their parameters.
#[test]
fn the_gestural_score_finds_the_new_shapes() {
    for fit in FITS {
        the_gestural_score_finds_the_shapes(fit);
    }
}

fn the_gestural_score_finds_the_shapes(fit: Fit) {
    let mut t = speaker(fit);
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
    for fit in FITS {
        the_time_domain_model_agrees(fit);
    }
}

fn the_time_domain_model_agrees(fit: Fit) {
    let t = speaker(fit);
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
    for fit in FITS {
        sustained_vowels_have_the_tube_formants(fit);
    }
}

fn sustained_vowels_have_the_tube_formants(fit: Fit) {
    let t = speaker(fit);
    let glottis = &t.glottis_models[t.selected_glottis];
    let mut ev = Evaluator::new(&t.vocal_tract);
    let opts = sustain::SustainOptions::default();
    for name in ["en-IY", "en-AE", "en-AA", "en-UW", "en-ER", "en-AX"] {
        let p = shape(&t.vocal_tract, name);
        let audio = sustain::sustain(&t.vocal_tract, &**glottis, &p, &opts);
        let fa = lpc::formants(&audio, sustain::SAMPLING_RATE, 0.2, opts.duration_s - 0.15, &lpc::LpcOptions::default());
        let ft = ev.evaluate(&p).formants;
        println!("{fit:?} {name}: tube {:?} audio {:?}", ft.iter().map(|x| x.round()).collect::<Vec<_>>(), fa.iter().map(|x| x.round()).collect::<Vec<_>>());
        for (k, tol) in [(0, 0.08), (1, 0.05), (2, 0.05)] {
            assert!((fa[k] / ft[k] - 1.0).abs() < tol, "{fit:?} {name} F{}: audio {:.0}, tube {:.0}", k + 1, fa[k], ft[k]);
        }
    }
    assert!(PHONATION_GLOTTIS_AREA_CM2 > 0.0);
}

/// Ultron's vowels stay apart. His own lie closer together than the average man's, and with
/// all of that taken over the recogniser lost the words (SHAPES.md), so the file he speaks with
/// goes half of the way. In the tube as the character speaks with it, over F1-F3 in Bark:
/// every monophthong's nearest neighbour is at least 0.4 Bark away (the men's nearest pair,
/// /ɛ/ and /æ/, is 0.40), and the mean distance over all pairs is at least 85% of the men's.
#[test]
fn ultrons_vowels_stay_apart() {
    const MONOPHTHONGS: [&str; 11] = ["IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "AX", "ER"];
    let distances = |sp: &Speaker| -> Vec<Vec<f64>> {
        let mut vt = (*sp.vocal_tract).clone();
        vt.tube_length_scale = Fit::Ultron.tube_length_scale();
        let mut ev = Evaluator::new(&vt);
        let z: Vec<Vec<f64>> = MONOPHTHONGS
            .iter()
            .map(|v| ev.evaluate(&shape(&vt, &format!("en-{v}"))).formants.iter().take(3).map(|f| bark(*f)).collect())
            .collect();
        z.iter()
            .map(|a| z.iter().map(|b| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()).collect())
            .collect()
    };
    let (u, m) = (distances(&speaker(Fit::Ultron)), distances(&speaker(Fit::Men)));
    let n = MONOPHTHONGS.len();
    let mean = |d: &Vec<Vec<f64>>| {
        let mut sum = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                sum += d[i][j];
            }
        }
        sum / (n * (n - 1) / 2) as f64
    };
    let nearest = |d: &Vec<Vec<f64>>, i: usize| {
        (0..n).filter(|&j| j != i).map(|j| (d[i][j], MONOPHTHONGS[j])).fold((f64::INFINITY, ""), |a, b| if b.0 < a.0 { b } else { a })
    };
    for (i, v) in MONOPHTHONGS.iter().enumerate() {
        let (nu, nm) = (nearest(&u, i), nearest(&m, i));
        println!("{v:3} nearest: Ultron {} {:.2} Bark, men {} {:.2} Bark", nu.1, nu.0, nm.1, nm.0);
        assert!(nu.0 >= 0.4, "en-{v} is {:.2} Bark from en-{}", nu.0, nu.1);
    }
    println!("mean over all pairs: Ultron {:.2} Bark, men {:.2} Bark", mean(&u), mean(&m));
    assert!(mean(&u) >= 0.85 * mean(&m), "the vowels are {:.0}% as far apart as the men's", 100.0 * mean(&u) / mean(&m));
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
