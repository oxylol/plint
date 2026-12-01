//! Where the time of a render goes, stage by stage, each alone so `perf stat` and `perf record`
//! can look at one thing. Every stage prints its CPU time per second of audio and a hash of what
//! it made (the bits of the samples or of the tubes): the same hash before and after a change
//! means the same bits. `synth` and `render` also say how long the calling thread (the
//! acoustics) was busy: on a box with other work, the wall time cannot go below that, and
//! without other work it is little more (plus the first score, for `render`).
//!
//! ```text
//! speed dump "text" FRAMES      the frames of every chunk into a file (the scores are built here)
//! speed score "text" [reps]     the scores alone (plan and chunk_frames)
//! speed geometry FRAMES [reps]  calculate_all + get_tube for every frame, one thread
//! speed acoustics FRAMES [reps] the tubes first (not timed), then glottis and TdsModel alone
//! speed synth FRAMES [threads]  parallel::synthesize_frames per chunk, as render does
//! speed render "text" [threads] Voice::render_stream, with the time to the first block
//! speed diff FRAMES|"text" [threads]  each switch of parallel::Options against the exact samples
//! ```
//!
//! `cargo run --release -p voice --example speed -- …`. `TRACT_GEOMETRY_STEP` and the other
//! switches of `voice::render::parallel_options` apply to `synth` and `render`.

use std::ops::ControlFlow;
use std::time::Instant;
use vtl::glottis::MAX_CONTROL_PARAMS;
use vtl::parallel::{self, Frame};
use vtl::synthesizer::Synthesizer;
use vtl::tds::TdsModel;
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;

const NP: usize = VocalTract::NUM_PARAMS;
const RATE: f64 = 44100.0;

/// FNV-1a over the bits of the numbers.
struct Hash(u64);

impl Hash {
    fn new() -> Hash {
        Hash(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, x: f64) {
        for b in x.to_bits().to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn add_tube(&mut self, t: &Tube) {
        for i in 0..Tube::NUM_SECTIONS {
            let s = t.section(i);
            for x in [s.pos_cm, s.area_cm2, s.length_cm, s.volume_cm3, s.wall_mass_cgs, s.wall_stiffness_cgs, s.wall_resistance_cgs] {
                self.add(x);
            }
            self.add(s.articulator as i32 as f64);
        }
        self.add(t.teeth_position_cm);
        self.add(t.aspiration_strength_db);
        self.add(t.tongue_tip_side_elevation);
    }
}

/// The CPU time of this thread so far, s (Linux: /proc/thread-self/schedstat).
fn cpu_s() -> f64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()))
        .map(|ns| ns / 1e9)
        .unwrap_or(0.0)
}

fn write_frames(path: &str, chunks: &[Vec<Frame>]) {
    let mut out: Vec<u8> = Vec::new();
    out.extend((chunks.len() as u64).to_le_bytes());
    for c in chunks {
        out.extend((c.len() as u64).to_le_bytes());
        for f in c {
            for x in f.tract_params.iter().chain(f.glottis_params.iter()) {
                out.extend(x.to_bits().to_le_bytes());
            }
            out.extend((f.num_samples as i64).to_le_bytes());
        }
    }
    std::fs::write(path, out).unwrap();
}

fn read_frames(path: &str) -> Vec<Vec<Frame>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut pos = 0;
    let u64_at = |pos: &mut usize| {
        let v = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        v
    };
    let n = u64_at(&mut pos) as usize;
    let mut chunks = Vec::with_capacity(n);
    for _ in 0..n {
        let m = u64_at(&mut pos) as usize;
        let mut frames = Vec::with_capacity(m);
        for _ in 0..m {
            let mut f = Frame { tract_params: [0.0; NP], glottis_params: [0.0; MAX_CONTROL_PARAMS], num_samples: 0 };
            for x in f.tract_params.iter_mut().chain(f.glottis_params.iter_mut()) {
                *x = f64::from_bits(u64_at(&mut pos));
            }
            f.num_samples = u64_at(&mut pos) as i64 as i32;
            frames.push(f);
        }
        chunks.push(frames);
    }
    chunks
}

fn audio_s(chunks: &[Vec<Frame>]) -> f64 {
    chunks.iter().flatten().map(|f| f.num_samples as f64).sum::<f64>() / RATE
}

fn build_chunks(voice: &voice::Voice, text: &str) -> Vec<Vec<Frame>> {
    let plan = voice::render::plan(text, &voice::RenderOptions::default()).unwrap();
    let (mut vt, mut glottis) = voice.models();
    plan.chunks
        .iter()
        .map(|c| voice::render::chunk_frames(&mut vt, &mut *glottis, &plan, c, &voice.score_options))
        .collect()
}

/// The tubes of a chunk, as synthesize_frames() makes them in order.
fn tubes(vt: &mut VocalTract, frames: &[Frame], hash: &mut Hash) -> Vec<Tube> {
    let mut tube = Tube::new();
    frames
        .iter()
        .map(|f| {
            for (p, &x) in vt.param.iter_mut().zip(&f.tract_params) {
                p.x = x;
            }
            vt.calculate_all();
            vt.get_tube(&mut tube);
            hash.add_tube(&tube);
            tube.clone()
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("");
    let arg = args.get(1).cloned().unwrap_or_default();
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let voice = voice::Voice::load(&voice::Voice::default_speaker()).unwrap();
    match mode {
        "dump" => {
            let chunks = build_chunks(&voice, &arg);
            write_frames(&args[2], &chunks);
            println!("{}: {} chunks, {} frames, {:.2} s of audio", args[2], chunks.len(), chunks.iter().map(Vec::len).sum::<usize>(), audio_s(&chunks));
        }
        "score" => {
            let reps = n.max(1);
            let (c0, t0) = (cpu_s(), Instant::now());
            let mut chunks = Vec::new();
            for _ in 0..reps {
                chunks = build_chunks(&voice, &arg);
            }
            let (cpu, wall) = ((cpu_s() - c0) / reps as f64, t0.elapsed().as_secs_f64() / reps as f64);
            let a = audio_s(&chunks);
            let mut h = Hash::new();
            for f in chunks.iter().flatten() {
                f.tract_params.iter().chain(f.glottis_params.iter()).for_each(|&x| h.add(x));
            }
            println!("score: {a:.2} s of audio, cpu {cpu:.3} s ({:.3} per s), wall {wall:.3} s, hash {:016x}", cpu / a, h.0);
        }
        "geometry" => {
            let chunks = read_frames(&arg);
            let reps = n.max(1);
            let a = audio_s(&chunks);
            let (mut vt, _) = voice.models();
            let mut h = Hash::new();
            let (c0, t0) = (cpu_s(), Instant::now());
            for _ in 0..reps {
                h = Hash::new();
                for frames in &chunks {
                    tubes(&mut vt, frames, &mut h);
                }
            }
            let (cpu, wall) = ((cpu_s() - c0) / reps as f64, t0.elapsed().as_secs_f64() / reps as f64);
            let frames = chunks.iter().map(Vec::len).sum::<usize>();
            println!(
                "geometry: {a:.2} s of audio, cpu {cpu:.3} s ({:.3} per s, {:.3} ms a frame), wall {wall:.3} s, hash {:016x}",
                cpu / a,
                cpu * 1000.0 / frames as f64,
                h.0
            );
        }
        "acoustics" => {
            let chunks = read_frames(&arg);
            let reps = n.max(1);
            let a = audio_s(&chunks);
            let (mut vt, mut glottis) = voice.models();
            let mut th = Hash::new();
            let all: Vec<Vec<Tube>> = chunks.iter().map(|f| tubes(&mut vt, f, &mut th)).collect();
            let mut h = Hash::new();
            let mut part = Vec::new();
            let (c0, t0) = (cpu_s(), Instant::now());
            for _ in 0..reps {
                h = Hash::new();
                let mut tds = TdsModel::new();
                for (frames, tubes) in chunks.iter().zip(&all) {
                    let mut synth = Synthesizer::new();
                    synth.init(&mut *glottis, &mut tds);
                    for (f, t) in frames.iter().zip(tubes) {
                        part.clear();
                        synth.add_tube(&mut *glottis, &mut tds, &f.glottis_params, t, f.num_samples, &mut part);
                        part.iter().for_each(|&x| h.add(x));
                    }
                }
            }
            let (cpu, wall) = ((cpu_s() - c0) / reps as f64, t0.elapsed().as_secs_f64() / reps as f64);
            println!("acoustics: {a:.2} s of audio, cpu {cpu:.3} s ({:.3} per s), wall {wall:.3} s, hash {:016x}", cpu / a, h.0);
        }
        "synth" => {
            let chunks = read_frames(&arg);
            let a = audio_s(&chunks);
            let threads = if n == 0 { parallel::default_threads() } else { n };
            let popts = voice::render::parallel_options(threads);
            let (mut vt, mut glottis) = voice.models();
            let mut tds = TdsModel::new();
            let mut h = Hash::new();
            let mut stats = parallel::Stats::default();
            let (c0, t0) = (cpu_s(), Instant::now());
            for frames in &chunks {
                let mut synth = Synthesizer::new();
                synth.init(&mut *glottis, &mut tds);
                let s = parallel::synthesize_frames(&mut synth, &mut *glottis, &mut vt, &mut tds, frames, &popts, &mut |part| {
                    part.iter().for_each(|&x| h.add(x));
                    ControlFlow::Continue(())
                });
                stats.frames += s.frames;
                stats.recomputed += s.recomputed;
                stats.helped += s.helped;
                stats.interpolated += s.interpolated;
            }
            let (cpu, wall) = (cpu_s() - c0, t0.elapsed().as_secs_f64());
            println!(
                "synth on {threads}: {a:.2} s of audio, wall {wall:.3} s ({:.3} per s), the calling thread busy {cpu:.3} s ({:.3} per s), {stats:?}, hash {:016x}",
                wall / a,
                cpu / a,
                h.0
            );
        }
        "diff" => {
            // The samples with each switch against the exact ones: the signal-to-difference
            // ratio over the whole text and the largest difference against the peak.
            let chunks = if std::path::Path::new(&arg).is_file() { read_frames(&arg) } else { build_chunks(&voice, &arg) };
            let threads = if n == 0 { parallel::default_threads() } else { n };
            let synth_all = |popts: &parallel::Options| -> Vec<f64> {
                let (mut vt, mut glottis) = voice.models();
                let mut tds = TdsModel::new();
                // Without the noise sources (their random numbers make two renders that differ
                // a little differ a lot wherever there is noise): what is left is the tube's.
                if std::env::var_os("TRACT_DIFF_NO_NOISE").is_some() {
                    tds.options.generate_noise_sources = false;
                }
                let mut out = Vec::new();
                for frames in &chunks {
                    let mut synth = Synthesizer::new();
                    synth.init(&mut *glottis, &mut tds);
                    parallel::synthesize_frames(&mut synth, &mut *glottis, &mut vt, &mut tds, frames, popts, &mut |part| {
                        out.extend_from_slice(part);
                        ControlFlow::Continue(())
                    });
                }
                out
            };
            let exact = synth_all(&parallel::Options::threads(threads));
            let peak = exact.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let power: f64 = exact.iter().map(|x| x * x).sum();
            println!("{:.2} s of audio, peak {:.4}", exact.len() as f64 / RATE, peak);
            let variants = [
                ("geometry_step 2", parallel::Options { geometry_step: 2, ..parallel::Options::threads(threads) }),
                ("geometry_step 3", parallel::Options { geometry_step: 3, ..parallel::Options::threads(threads) }),
                ("geometry_step 4", parallel::Options { geometry_step: 4, ..parallel::Options::threads(threads) }),
                ("fast_solver", parallel::Options { fast_solver: true, ..parallel::Options::threads(threads) }),
                ("geometry_step 2 + fast_solver", parallel::Options { geometry_step: 2, fast_solver: true, ..parallel::Options::threads(threads) }),
            ];
            for (name, popts) in variants {
                let other = synth_all(&popts);
                assert_eq!(other.len(), exact.len());
                let diff: f64 = exact.iter().zip(&other).map(|(a, b)| (a - b) * (a - b)).sum();
                let max = exact.iter().zip(&other).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                // The worst 50 ms: the signal-to-difference ratio of each window with signal.
                let w = (0.05 * RATE) as usize;
                let mut worst = f64::INFINITY;
                for (a, b) in exact.chunks(w).zip(other.chunks(w)) {
                    let p: f64 = a.iter().map(|x| x * x).sum();
                    let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
                    if p > 1e-4 * power * a.len() as f64 / exact.len() as f64 && d > 0.0 {
                        worst = worst.min(10.0 * (p / d).log10());
                    }
                }
                println!(
                    "{name}: signal-to-difference {:.1} dB, worst 50 ms {:.1} dB, largest difference {:.1} dB below the peak",
                    10.0 * (power / diff.max(1e-300)).log10(),
                    worst,
                    -20.0 * (max.max(1e-300) / peak).log10()
                );
            }
        }
        "render" => {
            let opts = voice::RenderOptions { threads: n, ..Default::default() };
            let mut h = Hash::new();
            let mut samples = 0usize;
            let mut first = None;
            let (c0, t0) = (cpu_s(), Instant::now());
            voice
                .render_stream(&arg, &opts, |part| {
                    first.get_or_insert_with(|| t0.elapsed().as_secs_f64());
                    samples += part.len();
                    part.iter().for_each(|&x| h.add(x));
                    ControlFlow::Continue(())
                })
                .unwrap();
            let (cpu, wall) = (cpu_s() - c0, t0.elapsed().as_secs_f64());
            let a = samples as f64 / RATE;
            println!(
                "render on {}: {a:.2} s of audio, wall {wall:.3} s ({:.3} per s), the calling thread busy {cpu:.3} s ({:.3} per s), first audio {:.0} ms, hash {:016x}",
                if n == 0 { parallel::default_threads() } else { n },
                wall / a,
                cpu / a,
                first.unwrap_or(0.0) * 1000.0,
                h.0
            );
        }
        _ => eprintln!("speed dump|score|geometry|acoustics|synth|render … (see the head of examples/speed.rs)"),
    }
}
