// The switches of parallel::Options that give up the last bits of the samples for speed
// (Plint's own, off unless asked for; nothing here is compared with the C++):
//
// - fast_solver: the TdsModel solves its equations with SolverType::LeavesFirst. The flows are
//   the same up to rounding, and a whole score sounds the same far below what 16 bits can hold.
// - geometry_step 2: the vocal tract is calculated for every second frame, the tubes between
//   interpolated. The sound stays the sound, but not sample for sample: closures and releases
//   move by up to about a millisecond, and with them the noise.
//
// With neither, the samples are the sequential path's to the last bit: tests/parallel.rs.

mod common;

use common::{speaker_file, vtl_file};
use vtl::api::Vtl;
use vtl::parallel::{self, Frame, Options};
use vtl::synthesizer::Synthesizer;
use vtl::tds::{SolverType, TdsModel};
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;

fn jd3() -> Vtl {
    Vtl::initialize(speaker_file().to_str().unwrap()).unwrap()
}

fn example01() -> String {
    vtl_file("test/resources/example01.ges").to_str().unwrap().to_string()
}

/// example01 with the given options (and with or without the noise sources).
fn render(options: &Options, noise: bool) -> Vec<f64> {
    let mut v = jd3();
    v.tds_model.options.generate_noise_sources = noise;
    v.gestural_score_to_audio_parallel(&example01(), "", false, options).unwrap()
}

fn power(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum()
}

/// The signal-to-difference ratio in dB.
fn sdr_db(exact: &[f64], other: &[f64]) -> f64 {
    assert_eq!(exact.len(), other.len());
    let d: f64 = exact.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum();
    10.0 * (power(exact) / d.max(1e-300)).log10()
}

#[test]
fn exact_unless_asked() {
    let o = Options::threads(3);
    assert!(o.is_exact());
    assert_eq!((o.geometry_step, o.fast_solver), (1, false));
    assert!(Options::default().is_exact());
    assert!(!Options { geometry_step: 2, ..o }.is_exact());
    assert!(!Options { fast_solver: true, ..o }.is_exact());
}

/// One time step from the same state: the flows of LeavesFirst are Cholesky's up to rounding,
/// for a tube at rest under pressure and for one with a closure and a narrow glottis.
#[test]
fn leaves_first_solves_the_same_equations() {
    for case in 0..2 {
        let mut tube = Tube::new();
        if case == 1 {
            let n = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
            let length = [0.4; Tube::NUM_PHARYNX_MOUTH_SECTIONS];
            let mut area = [0.0; Tube::NUM_PHARYNX_MOUTH_SECTIONS];
            for (i, a) in area.iter_mut().enumerate() {
                *a = if i == n - 6 { 0.0 } else { 0.3 + 4.0 * (i as f64 / n as f64) };
            }
            let articulator = [vtl::tube::Articulator::Tongue; Tube::NUM_PHARYNX_MOUTH_SECTIONS];
            tube.set_pharynx_mouth_geometry(&length, &area, &articulator, 15.0, 0.0);
            tube.set_glottis_area(0.02);
            tube.set_velum_opening(0.5);
        }

        let mut models = [TdsModel::new(), TdsModel::new()];
        models[1].options.solver_type = SolverType::LeavesFirst;
        let mut worst = 0.0f64;
        for step in 0..400 {
            for m in models.iter_mut() {
                m.set_tube(&tube, false);
                m.set_flow_source(0.0, -1);
                m.set_pressure_source(8000.0, Tube::FIRST_TRACHEA_SECTION as i32);
                m.proceed_time_step("");
            }
            let scale = models[0].flow_vector.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(scale > 0.0, "case {case}, step {step}: no flow");
            for (a, b) in models[0].flow_vector.iter().zip(models[1].flow_vector.iter()) {
                worst = worst.max((a - b).abs() / scale);
            }
        }
        // 400 steps apart, each model with its own rounding: still equal to ten digits.
        assert!(worst < 1e-10, "case {case}: the flows differ by {worst:e} of the largest");
        assert!(worst > 0.0, "case {case}: the same bits? LeavesFirst was not used");
    }
}

/// A whole score with the fast solver: the difference is far below anything audible (16-bit
/// audio has 98 dB).
#[test]
fn fast_solver_keeps_the_samples() {
    let exact = render(&Options::threads(3), true);
    let fast = render(&Options { fast_solver: true, ..Options::threads(3) }, true);
    let sdr = sdr_db(&exact, &fast);
    let peak = exact.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let largest = exact.iter().zip(&fast).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("fast_solver: signal-to-difference {sdr:.1} dB, largest difference {:.1} dB below the peak", -20.0 * (largest / peak).log10());
    assert!(sdr > 110.0, "signal-to-difference {sdr:.1} dB");
    assert!(largest < 1e-5 * peak, "largest difference {largest:e}, peak {peak:e}");
    // The switch is for the time of the synthesis only.
    let mut v = jd3();
    v.gestural_score_to_audio_parallel(&example01(), "", false, &Options { fast_solver: true, ..Options::threads(2) }).unwrap();
    assert_eq!(v.tds_model.options.solver_type, SolverType::CholeskyFactorization);
}

/// A whole score with the vocal tract calculated for every second frame. Without the noise
/// sources (whose random numbers turn any small difference into another noise) the samples stay
/// close; with them the level stays.
#[test]
fn geometry_step_keeps_the_sound() {
    let two = Options { geometry_step: 2, ..Options::threads(3) };

    let exact = render(&Options::threads(3), false);
    let stepped = render(&two, false);
    let sdr = sdr_db(&exact, &stepped);
    eprintln!("geometry_step 2 without noise: signal-to-difference {sdr:.1} dB");
    assert!(sdr > 15.0, "without noise: signal-to-difference {sdr:.1} dB");

    let exact = render(&Options::threads(3), true);
    let stepped = render(&two, true);
    let level_db = 10.0 * (power(&stepped) / power(&exact)).log10();
    eprintln!("geometry_step 2: signal-to-difference {:.1} dB, level {level_db:+.2} dB", sdr_db(&exact, &stepped));
    assert!(level_db.abs() < 1.0, "level {level_db:+.2} dB");

    // Deterministic: the same on any number of threads.
    let again = render(&Options { geometry_step: 2, ..Options::threads(1) }, true);
    assert!(stepped.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()), "1 thread and 3 threads differ");
}

/// Which frames are calculated and which interpolated; the first and the last always are.
#[test]
fn geometry_step_frames() {
    let mut v = jd3();
    let k = v.selected_glottis;
    let np = VocalTract::NUM_PARAMS;
    let neutral: Vec<f64> = v.vocal_tract.param.iter().map(|p| p.neutral).collect();
    let glottis: Vec<f64> = v.glottis[k].base().control_param.iter().map(|p| p.neutral).collect();
    for (n, step, interpolated) in [(1usize, 2usize, 0usize), (2, 2, 0), (10, 1, 0), (10, 2, 4), (11, 2, 5), (11, 3, 6), (12, 4, 8), (5, 8, 3)] {
        let frames: Vec<Frame> = (0..n)
            .map(|i| {
                let mut tract = neutral.clone();
                tract[VocalTract::JA] -= 0.3 * i as f64;
                assert_eq!(tract.len(), np);
                Frame::new(&tract, &glottis, if i == 0 { 0 } else { Synthesizer::NUM_CHUNCK_SAMPLES })
            })
            .collect();
        for threads in [1, 3] {
            let mut synth = Synthesizer::new();
            synth.init(&mut *v.glottis[k], &mut v.tds_model);
            let mut samples = 0;
            let stats = parallel::synthesize_frames(
                &mut synth,
                &mut *v.glottis[k],
                &mut v.vocal_tract,
                &mut v.tds_model,
                &frames,
                &Options { geometry_step: step, ..Options::threads(threads) },
                &mut |part| {
                    samples += part.len();
                    std::ops::ControlFlow::Continue(())
                },
            );
            assert_eq!((stats.frames, stats.interpolated), (n, interpolated), "{n} frames, step {step}, {threads} threads");
            assert_eq!(samples, (n - 1) * Synthesizer::NUM_CHUNCK_SAMPLES as usize);
            // The vocal tract is left with the last frame.
            assert_eq!(v.vocal_tract.param[VocalTract::JA].x.to_bits(), v.vocal_tract.param[VocalTract::JA].limited_x.to_bits());
            let mut last = (*v.vocal_tract).clone();
            last.set_params(&frames[n - 1].tract_params);
            last.calculate_all();
            assert_eq!(v.vocal_tract.param[VocalTract::JA].x.to_bits(), last.param[VocalTract::JA].x.to_bits());
        }
    }
}
