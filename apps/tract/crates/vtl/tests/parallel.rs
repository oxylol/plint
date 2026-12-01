// Checks parallel.rs: the synthesis on several threads makes the same samples, bit for bit, as the
// sequential Rust path (which tests/synth.rs checks against the C++), and leaves the models in the
// same state. No C++ is needed here: the reference is the Rust port's own sequential path.
//
// - Every example score (VocalTractLab's ala.ges and example01.ges, and the scores of apfelsine.seg
//   and example01.seg, made here by the port) through vtlGesturalScoreToAudio, and their tract
//   sequences (made by the port) and the shipped TractSequence.seq through vtlTractSequenceToAudio,
//   on 1, 2, 3 and 4 threads; broken tract sequence files too.
// - Random smooth tracks with extreme shapes through vtlSynthBlock and the frames themselves: on
//   these the center line often misses the upper incisors, so the incisor position is carried from
//   frame to frame (asserted, frame by frame, with a check of its own). With Guess::Nothing every
//   such frame must be computed again (asserted: exactly those); smaller windows.
// - Streaming: the blocks join up to the same samples; a sink that stops gets a prefix.
// - The state left: two syntheses in a row in one Vtl, and the vocal tract after each.
//
// Timing (ignored): cargo test --release -p vtl --test parallel -- --ignored --nocapture

mod common;

use common::{assert_close, scratch, speaker_file, vtl_file};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;
use vtl::api::Vtl;
use vtl::gestural_score::GesturalScore;
use vtl::parallel::{self, Frame, Guess, Options};
use vtl::synthesizer::Synthesizer;
use vtl::vocal_tract::VocalTract;

const NP: usize = VocalTract::NUM_PARAMS;
const THREADS: [usize; 4] = [1, 2, 3, 4];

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

fn path_str(p: &std::path::Path) -> String {
    p.to_str().unwrap().to_string()
}

fn jd3() -> Vtl {
    Vtl::initialize(&path_str(&speaker_file())).unwrap()
}

/// The example scores and their tract sequence files, made once per test run by the port:
/// (name, .ges, .seq).
fn examples() -> &'static [(String, String, String)] {
    static S: OnceLock<Vec<(String, String, String)>> = OnceLock::new();
    S.get_or_init(|| {
        let d = scratch("parallel");
        let mut v = jd3();
        let mut list = vec![
            ("ala".to_string(), path_str(&vtl_file("examples/ala.ges"))),
            ("example01".to_string(), path_str(&vtl_file("test/resources/example01.ges"))),
        ];
        for (name, seg) in [("apfelsine", "examples/apfelsine.seg"), ("example01-seg", "test/resources/example01.seg")] {
            let ges = path_str(&d.join(format!("{name}.ges")));
            v.segment_sequence_to_gestural_score(&path_str(&vtl_file(seg)), &ges, false).unwrap();
            list.push((name.to_string(), ges));
        }
        list.into_iter()
            .map(|(name, ges)| {
                let seq = path_str(&d.join(format!("{name}.seq")));
                v.gestural_score_to_tract_sequence(&ges, &seq).unwrap();
                (name, ges, seq)
            })
            .collect()
    })
}

fn example(name: &str) -> &'static (String, String, String) {
    examples().iter().find(|e| e.0 == name).unwrap()
}

/// What the synthesis leaves in the vocal tract, as text that differs when any bit differs.
fn vt_state(vt: &VocalTract) -> String {
    let p: Vec<(f64, f64)> = vt.param.iter().map(|p| (p.x, p.limited_x)).collect();
    let tongue: Vec<_> = vt.surface[VocalTract::TONGUE].vertex.iter().map(|v| v.coord).collect();
    let lips: Vec<_> = vt.surface[VocalTract::UPPER_LIP].vertex.iter().map(|v| v.coord).collect();
    format!(
        "{p:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {tongue:?} {lips:?}",
        vt.incisor_pos_cm,
        vt.nasal_port_pos_cm,
        vt.nasal_port_area_cm2,
        vt.center_line_length,
        vt.center_line,
        vt.cross_section,
        vt.tube_section,
        vt.tongue_rib
    )
}

/// The frames whose center line does not cross the upper incisors (so that they keep the incisor
/// position of the frame before), found with a check of the test's own.
fn keeping_frames(vt: &VocalTract, frames: &[Frame]) -> Vec<usize> {
    let mut vt = vt.clone();
    let mut keep = Vec::new();
    for (k, f) in frames.iter().enumerate() {
        vt.set_params(&f.tract_params);
        vt.incisor_pos_cm = f64::NAN;
        vt.calculate_all();
        if vt.incisor_pos_cm.is_nan() {
            keep.push(k);
        }
    }
    keep
}

/// A smooth track of n frames with extreme shapes: every tract parameter swings between (a little
/// beyond) its limits, LP, JX and JA around low_centre of their range (retracted lips and a low,
/// back jaw make the center line miss the incisors); f0 and pressure rise, vary and fall.
fn extreme_track(rng: &mut Rng, v: &Vtl, n: usize, low_centre: f64) -> (Vec<f64>, Vec<f64>) {
    let ti = v.get_tract_param_info();
    let gi = v.get_glottis_param_info();
    let ng = gi.min.len();
    let wave = |rng: &mut Rng| (rng.range(30.0, 160.0), rng.range(0.0, 6.3), rng.range(0.5, 1.2));
    let tw: Vec<_> = (0..NP).map(|_| wave(rng)).collect();
    let gw: Vec<_> = (0..ng).map(|_| wave(rng)).collect();
    let low = [VocalTract::LP, VocalTract::JX, VocalTract::JA];
    let mut tract = Vec::with_capacity(n * NP);
    let mut glottis = Vec::with_capacity(n * ng);
    for f in 0..n {
        for i in 0..NP {
            let (period, phase, amp) = tw[i];
            let s = (std::f64::consts::TAU * f as f64 / period + phase).sin();
            let (lo, hi) = (ti.min[i], ti.max[i]);
            let x = if low.contains(&i) {
                lo + (hi - lo) * (low_centre + 0.25 * amp * s)
            } else {
                0.5 * (lo + hi) + amp * 0.5 * (hi - lo) * s
            };
            tract.push(x);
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

/// vtlSynthBlock's frames.
fn block_frames(tract: &[f64], glottis: &[f64], ng: usize, step: i32) -> Vec<Frame> {
    (0..tract.len() / NP)
        .map(|i| Frame::new(&tract[i * NP..], &glottis[i * ng..], if i == 0 { 0 } else { step }))
        .collect()
}

// ----------------------------------------------------------------------------
// Example scores and tract sequences.
// ----------------------------------------------------------------------------

/// vtlGesturalScoreToAudio of one score, sequential and on 1-4 threads: the samples and the
/// vocal tract after.
fn gestural_score(name: &str) {
    let (_, ges, _) = example(name);
    let mut v = jd3();
    let want = v.gestural_score_to_audio(ges, "", false).unwrap();
    let want_state = vt_state(&v.vocal_tract);
    assert!(want.len() > 10_000 && want.iter().any(|x| x.abs() > 0.02), "{name}: no sound");
    for t in THREADS {
        let mut v = jd3();
        let got = v.gestural_score_to_audio_parallel(ges, "", false, &Options::threads(t)).unwrap();
        assert_close(&format!("{name}, {t} threads"), &got, &want, 0.0);
        assert_eq!(vt_state(&v.vocal_tract), want_state, "{name}, {t} threads: the vocal tract after");
    }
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

/// vtlTractSequenceToAudio of one file, sequential and on 1-4 threads: the result, the samples and
/// the vocal tract after.
fn tract_sequence(what: &str, seq: &str, threads: &[usize]) {
    let mut v = jd3();
    let want = v.tract_sequence_to_audio(seq, "");
    let want_state = vt_state(&v.vocal_tract);
    for &t in threads {
        let mut v = jd3();
        let got = v.tract_sequence_to_audio_parallel(seq, "", &Options::threads(t));
        match (&got, &want) {
            (Ok(g), Ok(w)) => assert_close(&format!("{what}, {t} threads"), g, w, 0.0),
            _ => assert_eq!(got, want, "{what}, {t} threads"),
        }
        assert_eq!(vt_state(&v.vocal_tract), want_state, "{what}, {t} threads: the vocal tract after");
    }
}

#[test]
fn tract_sequences() {
    for (name, _, seq) in examples() {
        tract_sequence(name, seq, &THREADS);
    }
    tract_sequence("shipped", &path_str(&vtl_file("test/resources/TractSequence.seq")), &THREADS);
}

/// Broken files: cut short (the states before are synthesized, then an error), another glottis
/// model, no states, missing.
#[test]
fn tract_sequences_broken() {
    let d = scratch("parallel");
    let (_, _, ala) = example("ala");
    let text = std::fs::read_to_string(ala).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let short = path_str(&d.join("ala-short.seq"));
    std::fs::write(&short, lines[..lines.len() - 41].join("\n")).unwrap();
    let other = path_str(&d.join("ala-two-mass.seq"));
    std::fs::write(&other, text.replace("Geometric glottis", "Two-mass model")).unwrap();
    let empty = path_str(&d.join("ala-empty.seq"));
    std::fs::write(&empty, lines[..7].join("\n")).unwrap();
    for (what, f) in [("short", short.as_str()), ("other glottis", &other), ("empty", &empty), ("missing", "/nonexistent.seq")] {
        tract_sequence(what, f, &[1, 3]);
    }
}

// ----------------------------------------------------------------------------
// Extreme tracks: the incisor position carried from frame to frame.
// ----------------------------------------------------------------------------

#[test]
fn extreme_tracks() {
    let mut total_keeping = 0;
    for (seed, n, low_centre) in [(1u64, 300usize, 0.2), (2, 200, 0.3), (3, 200, 0.4)] {
        let mut rng = Rng(seed);
        let v0 = jd3();
        let ng = v0.get_glottis_param_info().min.len();
        let (tract, glottis) = extreme_track(&mut rng, &v0, n, low_centre);
        let frames = block_frames(&tract, &glottis, ng, 110);
        let keep = keeping_frames(&v0.vocal_tract, &frames);
        total_keeping += keep.len();
        // Stretches of frames that keep it (frame k keeps it and k-1 too), not only single ones.
        let runs = keep.windows(2).filter(|w| w[1] == w[0] + 1).count();
        eprintln!("seed {seed}: {} of {n} frames keep the incisor position ({runs} after another that does)", keep.len());
        assert!(keep.len() >= 10 && runs >= 5, "seed {seed}: the track does not hit the case enough");

        // The sequential reference: vtlSynthBlock.
        let mut v = jd3();
        let want = v.synth_block(&tract, &glottis, n as i32, 110, false);
        let want_state = vt_state(&v.vocal_tract);

        for t in THREADS {
            // vtlSynthBlock on t threads.
            let mut v = jd3();
            let got = v.synth_block_parallel(&tract, &glottis, n as i32, 110, false, &Options::threads(t));
            assert_close(&format!("seed {seed}, {t} threads"), &got, &want, 0.0);
            assert_eq!(vt_state(&v.vocal_tract), want_state, "seed {seed}, {t} threads: the vocal tract after");

            // The frames themselves, with both guesses and smaller windows.
            for (guess, window) in [(Guess::Latest, 64), (Guess::Nothing, 64), (Guess::Latest, 1), (Guess::Latest, 3)] {
                let mut v = jd3();
                v.synthesis_reset();
                let opts = Options { threads: t, window, guess, ..Options::threads(t) };
                let mut got = Vec::new();
                let k = v.selected_glottis;
                let stats = parallel::synthesize_frames(
                    &mut v.synthesizer,
                    &mut *v.glottis[k],
                    &mut v.vocal_tract,
                    &mut v.tds_model,
                    &frames,
                    &opts,
                    &mut |part| {
                        got.extend_from_slice(part);
                        ControlFlow::Continue(())
                    },
                );
                let what = format!("seed {seed}, {opts:?}");
                assert_close(&what, &got, &want, 0.0);
                assert_eq!(vt_state(&v.vocal_tract), want_state, "{what}: the vocal tract after");
                assert_eq!(stats.frames, n, "{what}");
                assert!(stats.recomputed <= keep.len(), "{what}: {stats:?}");
                if guess == Guess::Nothing {
                    // Every frame that keeps the position is made from no guess and computed
                    // again, and only those (but the first, which the calling thread computes
                    // in order).
                    let after_head = keep.iter().filter(|&&k| k >= parallel::HEAD_FRAMES).count();
                    assert_eq!(stats.recomputed, after_head, "{what}: {stats:?}");
                }
                if guess == Guess::Latest && window == 64 {
                    eprintln!("  {what}: {stats:?}");
                }
                if t == 1 && guess == Guess::Latest {
                    // The calling thread alone always guesses right.
                    assert_eq!(stats.recomputed, 0, "{what}: {stats:?}");
                }
            }
        }
    }
    assert!(total_keeping > 0);
}

// ----------------------------------------------------------------------------
// Streaming and the state left.
// ----------------------------------------------------------------------------

#[test]
fn streaming() {
    let (_, ges, _) = example("apfelsine");
    let want = jd3().gestural_score_to_audio(ges, "", false).unwrap();
    for t in [1, 3] {
        // Every block, in order.
        let mut v = jd3();
        let k = v.selected_glottis;
        let mut gs = GesturalScore::new(&mut v.vocal_tract, &mut *v.glottis[k]);
        let mut in_range = true;
        assert_eq!(gs.load_gestures_xml(ges, &mut in_range), Ok(true));
        let mut blocks: Vec<Vec<f64>> = Vec::new();
        let stats = Synthesizer::stream_gestural_score(&mut gs, &mut v.tds_model, false, &Options::threads(t), &mut |b| {
            blocks.push(b.to_vec());
            ControlFlow::Continue(())
        });
        assert!(blocks.iter().all(|b| b.len() == Synthesizer::NUM_CHUNCK_SAMPLES as usize));
        assert_eq!(stats.frames, blocks.len() + 1);
        assert_close(&format!("streamed, {t} threads"), &blocks.concat(), &want, 0.0);

        // Stopped after 25 blocks.
        let mut v = jd3();
        let k = v.selected_glottis;
        let mut gs = GesturalScore::new(&mut v.vocal_tract, &mut *v.glottis[k]);
        assert_eq!(gs.load_gestures_xml(ges, &mut in_range), Ok(true));
        let mut got = Vec::new();
        let mut n = 0;
        let stats = Synthesizer::stream_gestural_score(&mut gs, &mut v.tds_model, false, &Options::threads(t), &mut |b| {
            got.extend_from_slice(b);
            n += 1;
            if n == 25 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(n, 25);
        assert_eq!(stats.frames, 26);
        assert_close(&format!("stopped, {t} threads"), &got, &want[..got.len()], 0.0);
    }
}

/// Two syntheses in a row in one Vtl, then the shape functions: as in the sequential path.
#[test]
fn state_left() {
    let (_, ges, _) = example("ala");
    let (_, _, seq) = example("apfelsine");
    let a = jd3().get_tract_params("a").unwrap();

    let run = |par: bool| -> (Vec<f64>, Vec<f64>, String, Vec<f64>) {
        let mut v = jd3();
        let o = Options::threads(3);
        let x = if par { v.gestural_score_to_audio_parallel(ges, "", false, &o) } else { v.gestural_score_to_audio(ges, "", false) };
        let y = if par { v.tract_sequence_to_audio_parallel(seq, "", &o) } else { v.tract_sequence_to_audio(seq, "") };
        let state = vt_state(&v.vocal_tract);
        let tube = v.tract_to_tube(&a);
        let mut t = tube.length_cm.to_vec();
        t.extend_from_slice(&tube.area_cm2);
        t.extend(tube.articulator.iter().map(|&a| a as f64));
        t.extend([tube.incisor_pos_cm, tube.tongue_tip_side_elevation, tube.velum_opening_cm2]);
        (x.unwrap(), y.unwrap(), state, t)
    };
    let want = run(false);
    let got = run(true);
    assert_close("first synthesis", &got.0, &want.0, 0.0);
    assert_close("second synthesis", &got.1, &want.1, 0.0);
    assert_eq!(got.2, want.2, "the vocal tract after");
    assert_close("a tube after", &got.3, &want.3, 0.0);
}

// ----------------------------------------------------------------------------
// Timing.
// ----------------------------------------------------------------------------

/// example01 on 1-4 threads: seconds of computing per second of audio (the best of three), and the
/// time to the first block when streamed. Run with --release.
#[test]
#[ignore]
fn time_example01() {
    let (_, ges, _) = example("example01");
    let best = |f: &mut dyn FnMut() -> usize| {
        let mut best = f64::MAX;
        let mut n = 0;
        for _ in 0..3 {
            let t0 = Instant::now();
            n = f();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        (best, n)
    };

    let mut v = jd3();
    let (seq_s, n) = best(&mut || v.gestural_score_to_audio(ges, "", false).unwrap().len());
    let audio_s = n as f64 / 44100.0;
    eprintln!("example01: {audio_s:.2} s of audio, {} cores", std::thread::available_parallelism().unwrap());
    eprintln!("sequential:  {:.2} s, {:.3} s per s of audio ({:.2}x real time)", seq_s, seq_s / audio_s, audio_s / seq_s);

    // The geometry alone, and the clone of a vocal tract.
    let vt = (*v.vocal_tract).clone();
    let t0 = Instant::now();
    let mut c = vt.clone();
    let clone_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tract = {
        let p = PathBuf::from(&example("example01").2);
        let text = std::fs::read_to_string(p).unwrap();
        let lines: Vec<String> = text.lines().map(String::from).collect();
        (0..).map_while(|s| lines.get(8 + 2 * s + 1).cloned()).collect::<Vec<_>>()
    };
    let t0 = Instant::now();
    let mut tube = vtl::tube::Tube::new();
    for line in &tract {
        let p: Vec<f64> = line.split_whitespace().map(|w| w.parse().unwrap()).collect();
        c.set_params(&p);
        c.calculate_all();
        c.get_tube(&mut tube);
    }
    let geo_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "geometry alone: {:.2} s ({:.3} s per s of audio, {:.2} ms a frame); a vocal tract clone {clone_ms:.2} ms",
        geo_s,
        geo_s / audio_s,
        geo_s * 1000.0 / tract.len() as f64
    );

    for t in THREADS {
        let o = Options::threads(t);
        let mut v = jd3();
        let (s, m) = best(&mut || v.gestural_score_to_audio_parallel(ges, "", false, &o).unwrap().len());
        assert_eq!(m, n);

        // Streaming: the time from the call to the first block, and the stats.
        let mut first = f64::MAX;
        let mut stats = Default::default();
        for _ in 0..3 {
            let mut v = jd3();
            let k = v.selected_glottis;
            let mut gs = GesturalScore::new(&mut v.vocal_tract, &mut *v.glottis[k]);
            let mut in_range = true;
            gs.load_gestures_xml(ges, &mut in_range).unwrap();
            let t0 = Instant::now();
            let mut at = None;
            stats = Synthesizer::stream_gestural_score(&mut gs, &mut v.tds_model, false, &o, &mut |_| {
                at.get_or_insert_with(|| t0.elapsed().as_secs_f64());
                ControlFlow::Continue(())
            });
            first = first.min(at.unwrap());
        }
        eprintln!(
            "{t} thread{}: {:.2} s, {:.3} s per s of audio ({:.2}x real time); first block after {:.1} ms; {stats:?}",
            if t == 1 { " " } else { "s" },
            s,
            s / audio_s,
            audio_s / s,
            first * 1000.0
        );
    }
}
