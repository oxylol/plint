//! From text to audio: prosody's performance (phones in time, F0 and loudness at 400 Hz), the
//! English gestural score of each stretch between pauses, its parameter curves, and the
//! synthesis on several threads, with F0 replaced frame by frame by prosody's track and the
//! lung pressure scaled by its loudness.
//!
//! The timeline of the audio is the performance's, `LEAD_S` later (the first gestures start
//! before the first phone). It is cut into chunks at the pauses (at least `CHUNK_GAP_S`): each
//! chunk is its own score, from the middle of the pause before it to the middle of the pause
//! after it, synthesised from a reset state (the lung pressure is 0 at its ends). That keeps
//! scores far below VTL's limits (60 s of curves, 1024 slices), the closure searches short, and
//! the first audio early: the first chunk is synthesised while the rest is still text.

use crate::score::{self, ScoreOptions, ScorePhone};
use crate::{PlanPhone, RenderError, RenderOptions, Voice};
use prosody::reply::{self, Part};
use prosody::{song, speech, Performance};
use std::ops::{ControlFlow, Range};
use vtl::gestural_score::GesturalScore;
use vtl::glottis::geometric::GeometricGlottis;
use vtl::glottis::{FREQUENCY, MAX_CONTROL_PARAMS, PRESSURE};

/// The folds' abduction at the vocal processes, lower and upper edge (the geometric glottis).
const LOWER_END_X: usize = GeometricGlottis::LOWER_END_X;
const UPPER_END_X: usize = GeometricGlottis::UPPER_END_X;
use vtl::parallel::{self, Frame};
use vtl::synthesizer::Synthesizer;
use vtl::tds::TdsModel;
use vtl::vocal_tract::VocalTract;

pub const SAMPLE_RATE: u32 = vtl::constants::SAMPLING_RATE as u32;
/// Samples per synthesis frame (VTL's 110, about 2.5 ms).
pub const FRAME_SAMPLES: usize = Synthesizer::NUM_CHUNCK_SAMPLES as usize;
/// Silence before the first phone, s.
pub const LEAD_S: f64 = 0.1;
/// After the last phone, s.
pub const TAIL_S: f64 = 0.3;
/// A pause at least this long ends a chunk.
pub const CHUNK_GAP_S: f64 = 0.15;
/// A chunk longer than this is cut at a word boundary (scores stop at 60 s of curves).
pub const MAX_CHUNK_S: f64 = 30.0;
/// ... or with more phones than this (VTL's score has at most 1024 slices, the stretches
/// between any two gesture boundaries of the five tract tiers: about 3 a phone).
pub const MAX_CHUNK_PHONES: usize = 250;
/// Output gain on VTL's samples: speech at the speaking pressure peaks near -8 dBFS (times the
/// character's own gain, `Voice::gain`).
pub const GAIN: f64 = 4.0;
/// Above this the samples are bent softly towards 1 (loud singing), so they never clip.
pub const SOFT_LIMIT: f64 = 0.9;
/// Fades at the chunk boundaries (which are in pauses), samples.
const FADE_SAMPLES: usize = 220;

/// What will be said and sung, before any audio.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The phones on the audio's timeline.
    pub phones: Vec<PlanPhone>,
    /// The same for the score, in seconds of audio.
    pub score_phones: Vec<ScorePhone>,
    /// F0 (after the pitch shift) and loudness per 2.5 ms of audio.
    pub f0_hz: Vec<f32>,
    pub level_db: Vec<f32>,
    pub chunks: Vec<Chunk>,
    pub total_samples: usize,
}

/// A stretch of audio made from one score.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub samples: Range<usize>,
    /// Its phones (indexes into `score_phones`).
    pub phones: Range<usize>,
}

impl RenderError {
    fn from_song(e: prosody::song::SongError) -> RenderError {
        RenderError { message: e.to_string(), line: Some(e.pos.line), column: Some(e.pos.column) }
    }
}

/// The speech settings for the options.
pub fn speech_params(opts: &RenderOptions) -> speech::Params {
    let mut sp = speech::Params::default();
    if opts.rate > 0.0 {
        sp.rate = (sp.rate as f64 * opts.rate) as f32;
    }
    sp
}

/// A word's text from a lyric token ("Dai-sy," gives "daisy").
fn lyric_word(token: &str) -> String {
    token
        .replace('-', "")
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

/// The performance of a reply, as prosody::reply::render makes it, with each phone's word and
/// whether it is sung.
pub fn perform(text: &str, opts: &RenderOptions) -> Result<(Performance, Vec<String>, Vec<bool>), RenderError> {
    let sp = speech_params(opts);
    let so = song::Params::default();
    let parts = reply::parse(text).map_err(RenderError::from_song)?;
    let mut out = Performance::default();
    let mut words: Vec<String> = Vec::new();
    let mut sung: Vec<bool> = Vec::new();
    let mut after_song = false;
    for part in &parts {
        let (perf, w) = match part {
            Part::Speech(t) => {
                let u = speech::analyse(t, &sp);
                let perf = speech::render(&u, &sp);
                let texts: Vec<&str> = u.words().map(|w| w.text.as_str()).collect();
                let w: Vec<String> =
                    perf.phones.iter().map(|p| texts.get(p.phone.word).copied().unwrap_or("").to_string()).collect();
                (perf, w)
            }
            Part::Song(s) => {
                let perf = song::render(s, &so).map_err(RenderError::from_song)?;
                let mut by_syllable: Vec<String> = Vec::new();
                for it in &s.items {
                    if let song::Item::Word { text, groups, .. } = it {
                        for _ in 0..groups.len() {
                            by_syllable.push(lyric_word(text));
                        }
                    }
                }
                let w: Vec<String> =
                    perf.phones.iter().map(|p| by_syllable.get(p.syllable).cloned().unwrap_or_default()).collect();
                (perf, w)
            }
        };
        if perf.phones.is_empty() {
            continue;
        }
        let gap = if after_song { reply::AFTER_SONG_MS } else { 0.0 };
        let is_song = matches!(part, Part::Song(_));
        sung.extend(std::iter::repeat(is_song).take(perf.phones.len()));
        words.extend(w);
        out.append(perf, gap);
        after_song = is_song;
    }
    Ok((out, words, sung))
}

fn round_frames(t_s: f64) -> usize {
    ((t_s * SAMPLE_RATE as f64 / FRAME_SAMPLES as f64).round().max(0.0) as usize) * FRAME_SAMPLES
}

fn ceil_frames(t_s: f64) -> usize {
    ((t_s * SAMPLE_RATE as f64 / FRAME_SAMPLES as f64).ceil().max(0.0) as usize) * FRAME_SAMPLES
}

/// The plan of a text: phones, tracks and chunks.
pub fn plan(text: &str, opts: &RenderOptions) -> Result<Plan, RenderError> {
    let (perf, words, sung) = perform(text, opts)?;
    let pitch = 2f64.powf(opts.pitch_st / 12.0);
    let lead_frames = (LEAD_S * prosody::FRAME_RATE).round() as usize;

    let mut phones = Vec::with_capacity(perf.phones.len());
    let mut score_phones = Vec::with_capacity(perf.phones.len());
    for (k, p) in perf.phones.iter().enumerate() {
        let b = p.start_ms / 1000.0 + LEAD_S;
        let e = p.end_ms / 1000.0 + LEAD_S;
        phones.push(PlanPhone {
            symbol: p.phone.symbol.as_str().to_string(),
            ipa: p.phone.symbol.ipa().to_string(),
            word: words[k].clone(),
            start_ms: b * 1000.0,
            dur_ms: (e - b) * 1000.0,
            sung: sung[k],
        });
        score_phones.push(ScorePhone {
            sym: p.phone.symbol,
            stress: p.phone.stress,
            position: p.phone.position,
            word: p.phone.word,
            sung: sung[k],
            begin_s: b,
            end_s: e,
        });
    }
    // Phones that touch within a millisecond are made to touch exactly.
    for k in 1..score_phones.len() {
        let prev_end = score_phones[k - 1].end_s;
        if (score_phones[k].begin_s - prev_end).abs() < 0.001 {
            score_phones[k].begin_s = prev_end;
        }
    }

    let total_samples = match score_phones.last() {
        Some(p) => ceil_frames(p.end_s + TAIL_S),
        None => 0,
    };

    // The chunks: cut in the middle of the pauses.
    let mut cuts: Vec<(usize, usize)> = Vec::new(); // (sample, first phone after)
    let mut chunk_start_s = 0.0;
    let mut chunk_first = 0usize;
    let mut last_word_cut: Option<(usize, f64)> = None;
    for k in 1..score_phones.len() {
        let gap = score_phones[k].begin_s - score_phones[k - 1].end_s;
        if gap >= CHUNK_GAP_S {
            let at = 0.5 * (score_phones[k].begin_s + score_phones[k - 1].end_s);
            cuts.push((round_frames(at), k));
            chunk_start_s = at;
            chunk_first = k;
            last_word_cut = None;
            continue;
        }
        // A word starts here (in a song, any syllable: its words are numbered per lyric token).
        let (a, b) = (&perf.phones[k - 1], &perf.phones[k]);
        let new_word = if sung[k] { b.syllable != a.syllable } else { b.phone.word != a.phone.word };
        if new_word || sung[k] != sung[k - 1] {
            last_word_cut = Some((k, score_phones[k].begin_s));
        }
        if score_phones[k].end_s - chunk_start_s > MAX_CHUNK_S || k - chunk_first >= MAX_CHUNK_PHONES {
            // No pause for too long: cut at the last word boundary (or here). Audible, but
            // only a reply of 30 s or 250 phones without a comma comes here.
            let (kk, t) = last_word_cut.filter(|&(kk, _)| kk > chunk_first).unwrap_or((k, score_phones[k].begin_s));
            cuts.push((round_frames(t), kk));
            chunk_start_s = t;
            chunk_first = kk;
            last_word_cut = None;
        }
    }
    let mut chunks = Vec::new();
    let mut s0 = 0;
    let mut p0 = 0;
    for &(s, p) in &cuts {
        chunks.push(Chunk { samples: s0..s, phones: p0..p });
        s0 = s;
        p0 = p;
    }
    if !score_phones.is_empty() {
        chunks.push(Chunk { samples: s0..total_samples, phones: p0..score_phones.len() });
    }

    // The tracks on the audio's timeline.
    let n_frames = ((total_samples as f64 / SAMPLE_RATE as f64) * prosody::FRAME_RATE).ceil() as usize + 1;
    let get = |v: &[f32], i: usize| -> f32 {
        if v.is_empty() {
            0.0
        } else {
            v[i.min(v.len() - 1)]
        }
    };
    let mut f0_hz = Vec::with_capacity(n_frames);
    let mut level_db = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let j = i.saturating_sub(lead_frames);
        f0_hz.push((get(&perf.f0_hz, j) as f64 * pitch) as f32);
        level_db.push(get(&perf.level_db, j));
    }
    if perf.f0_hz.is_empty() {
        f0_hz.fill(100.0);
    }
    Ok(Plan { phones, score_phones, f0_hz, level_db, chunks, total_samples })
}

/// A track value at a time (s on the audio's timeline), interpolated linearly.
fn track_at(v: &[f32], t_s: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let x = (t_s * prosody::FRAME_RATE).max(0.0);
    let i = x.floor() as usize;
    if i + 1 >= v.len() {
        return v[v.len() - 1] as f64;
    }
    let u = x - i as f64;
    v[i] as f64 * (1.0 - u) + v[i + 1] as f64 * u
}

/// What a living voice does that a score does not say: no two periods are alike. Set by the
/// character (`Voice::quality`); all zero leaves the frames as the score and prosody give them.
#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    /// Jitter: the pitch wanders at random from one 2.5 ms frame to the next, this much of
    /// itself (standard deviation; 0.01 is 1%), smoothed over about a period. Random, where
    /// the glottis model's own "double pulsing" makes every second pulse different, which is
    /// heard (and seen, as a line halfway between the harmonics) as a machine's roughness.
    pub jitter: f64,
    /// Shimmer: the same for the lung pressure.
    pub shimmer: f64,
    /// The folds give way when he speaks softly and close up when he leans on a word: cm of
    /// abduction (both edges) per dB below the loudness track's 0.
    pub soft_cm_per_db: f64,
}

impl Quality {
    pub fn none() -> Quality {
        Quality { jitter: 0.0, shimmer: 0.0, soft_cm_per_db: 0.0 }
    }
}

/// The share of the jitter a sung note keeps.
const SUNG_JITTER: f64 = 0.3;

/// A small deterministic source of normal numbers (the same text gives the same samples).
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Roughly normal, mean 0 and deviation 1 (twelve uniforms).
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// The frames of one chunk: the score's parameters every 110 samples, with prosody's F0 and the
/// lung pressure scaled by the loudness.
pub fn chunk_frames(
    vt: &mut VocalTract,
    glottis: &mut dyn vtl::glottis::Glottis,
    plan: &Plan,
    chunk: &Chunk,
    score_opts: &ScoreOptions,
) -> Vec<Frame> {
    chunk_frames_with(vt, glottis, plan, chunk, score_opts, &Quality::none())
}

/// As `chunk_frames`, with the character's voice quality over it.
pub fn chunk_frames_with(
    vt: &mut VocalTract,
    glottis: &mut dyn vtl::glottis::Glottis,
    plan: &Plan,
    chunk: &Chunk,
    score_opts: &ScoreOptions,
    quality: &Quality,
) -> Vec<Frame> {
    let t0 = chunk.samples.start as f64 / SAMPLE_RATE as f64;
    let dur_s = (chunk.samples.end - chunk.samples.start) as f64 / SAMPLE_RATE as f64;
    let phones: Vec<ScorePhone> = plan.score_phones[chunk.phones.clone()]
        .iter()
        .map(|p| ScorePhone { begin_s: p.begin_s - t0, end_s: p.end_s - t0, ..p.clone() })
        .collect();
    let num_glottis = glottis.base().control_param.len();
    score::apply_speeds(vt, score_opts);
    let mut gs = GesturalScore::new(vt, glottis);
    score::build(&mut gs, &phones, dur_s, score_opts);
    gs.calc_curves();
    if let Some(dir) = std::env::var_os("TRACT_DUMP_SCORE") {
        // The score of each chunk as a .ges file, named by the chunk's start (for VTL's GUI).
        let path = std::path::Path::new(&dir).join(format!("chunk-{:07}.ges", chunk.samples.start));
        gs.save_gestures_xml(path.to_str().unwrap_or("chunk.ges"));
    }
    let n = (chunk.samples.end - chunk.samples.start) / FRAME_SAMPLES;
    let mut frames = Vec::with_capacity(n + 1);
    let mut tract = [0.0; VocalTract::NUM_PARAMS];
    let mut gp = [0.0; MAX_CONTROL_PARAMS];
    // The wander of pitch and pressure: white noise through a one-pole filter over the frames
    // (half of the last value kept: about a period at his pitch), back to deviation 1.
    let live = *quality != Quality::none();
    let mut noise = Noise(0x7261_6374 ^ (chunk.samples.start as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
    const KEEP: f64 = 0.5;
    let unit = (1.0 - KEEP * KEEP).sqrt();
    let (mut wander_f0, mut wander_p) = (0.0, 0.0);
    let mut sung_at = 0usize;
    for j in 0..=n {
        let pos_s = (j * FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64;
        gs.get_params(pos_s, Some(&mut tract), Some(&mut gp));
        let t = t0 + pos_s;
        gp[FREQUENCY] = track_at(&plan.f0_hz, t).clamp(40.0, 600.0);
        let level_db = track_at(&plan.level_db, t);
        gp[PRESSURE] *= prosody::pressure_factor(level_db as f32) as f64;
        if live {
            wander_f0 = KEEP * wander_f0 + unit * noise.normal();
            wander_p = KEEP * wander_p + unit * noise.normal();
            // A sung note is held steadier than a spoken one.
            while sung_at < phones.len() && phones[sung_at].end_s < pos_s {
                sung_at += 1;
            }
            let steady = if phones.get(sung_at).is_some_and(|p| p.sung && p.begin_s <= pos_s) { SUNG_JITTER } else { 1.0 };
            gp[FREQUENCY] = (gp[FREQUENCY] * (1.0 + quality.jitter * steady * wander_f0)).clamp(40.0, 600.0);
            gp[PRESSURE] = (gp[PRESSURE] * (1.0 + quality.shimmer * wander_p)).max(0.0);
            let open = (-level_db).clamp(-6.0, 12.0) * quality.soft_cm_per_db;
            gp[LOWER_END_X] += open;
            gp[UPPER_END_X] += open;
        }
        let samples = if j == 0 { 0 } else { FRAME_SAMPLES as i32 };
        frames.push(Frame::new(&tract, &gp[..num_glottis], samples));
    }
    frames
}

/// How the synthesis uses its threads, and the two switches that give up the last bits of the
/// samples for speed (both off unless the environment asks, see `vtl::parallel::Options` and
/// LISTEN.md): `TRACT_GEOMETRY_STEP=2` calculates the vocal tract for every second frame only,
/// `TRACT_FAST_SOLVER=1` solves the acoustics' equations in another order.
pub fn parallel_options(threads: usize) -> parallel::Options {
    let mut o = parallel::Options::threads(threads);
    if let Some(n) = std::env::var("TRACT_GEOMETRY_STEP").ok().and_then(|s| s.trim().parse::<usize>().ok()) {
        o.geometry_step = n.clamp(1, 8);
    }
    if let Ok(s) = std::env::var("TRACT_FAST_SOLVER") {
        o.fast_solver = !matches!(s.trim(), "" | "0" | "off" | "false");
    }
    o
}

/// Synthesises a plan, giving the samples to the sink in blocks as they are made. A second
/// thread builds the next chunk's score while this one synthesises (the scores' closure searches
/// are about a third of the work).
pub fn synthesize(
    voice: &Voice,
    plan: &Plan,
    opts: &RenderOptions,
    sink: &mut dyn FnMut(&[f64]) -> ControlFlow<()>,
) {
    let threads = if opts.threads == 0 { parallel::default_threads() } else { opts.threads };
    let popts = parallel_options(threads);
    let timing = std::env::var_os("TRACT_TIMING").is_some();
    let t_start = std::time::Instant::now();
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<Frame>, std::time::Duration)>(1);
        scope.spawn(move || {
            let mut vt = voice.vocal_tract.clone();
            let mut glottis = voice.glottis();
            for chunk in &plan.chunks {
                let t = std::time::Instant::now();
                let frames = chunk_frames_with(&mut vt, &mut *glottis, plan, chunk, &voice.score_options, &voice.quality);
                if tx.send((frames, t.elapsed())).is_err() {
                    break;
                }
            }
        });
        let mut vt = voice.vocal_tract.clone();
        let mut glottis = voice.glottis();
        let mut tds = TdsModel::new();
        let mut out = Vec::with_capacity(FRAME_SAMPLES);
        let mut first = true;
        let gain = GAIN * voice.gain;
        for (chunk, (frames, t_score)) in plan.chunks.iter().zip(rx) {
            let t = std::time::Instant::now();
            let mut synth = Synthesizer::new();
            synth.init(&mut *glottis, &mut tds);
            let len = chunk.samples.end - chunk.samples.start;
            let mut pos = 0usize;
            let mut stopped = false;
            parallel::synthesize_frames(&mut synth, &mut *glottis, &mut vt, &mut tds, &frames, &popts, &mut |part| {
                if first && timing {
                    eprintln!("first audio after {:.0} ms", t_start.elapsed().as_secs_f64() * 1000.0);
                }
                first = false;
                out.clear();
                for &x in part {
                    let fade = (pos.min(len.saturating_sub(pos + 1)) as f64 / FADE_SAMPLES as f64).min(1.0);
                    out.push(limit(x * gain * fade));
                    pos += 1;
                }
                let r = sink(&out);
                stopped = r.is_break();
                r
            });
            if timing {
                eprintln!(
                    "chunk {:.2} s: score {:.0} ms, synthesis {:.0} ms",
                    len as f64 / SAMPLE_RATE as f64,
                    t_score.as_secs_f64() * 1000.0,
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
            if stopped {
                break;
            }
        }
    });
}

/// The soft limit: the identity up to SOFT_LIMIT, then a tanh knee that never reaches 1.
fn limit(x: f64) -> f64 {
    let a = x.abs();
    if a <= SOFT_LIMIT {
        x
    } else {
        let k = 1.0 - SOFT_LIMIT;
        x.signum() * (SOFT_LIMIT + k * ((a - SOFT_LIMIT) / k).tanh())
    }
}
