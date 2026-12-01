//! A stand-in for the voice, the same shape (`plan`, `synthesize`, `Effect`), for building and
//! testing the server and the page without it: it plans the line with prosody (real phones,
//! timings, pitch and song errors) and hums the pitch quietly during the phones, in blocks of
//! 110 samples as the voice gives them. Its "effect" is its own too, cheap and easy to tell from
//! the dry hum: the hum a little quieter with a steady 1 kHz tone on it. Nothing here is a voice.
//!
//! What makes it slow or fail, for the tests:
//!   TRACT_STANDIN_MS    every render waits this long before its first sample
//!   TRACT_STANDIN_RTF   seconds of work a second of audio (0: as fast as it goes), paced evenly
//! and, written anywhere in the text (they are taken out of it before it is planned):
//!   <standin-rtf=1.3>     the pace of this render
//!   <standin-stall=1500>  this render stops for so many ms halfway through
//!   <standin-panic>       the synthesis panics before its first sample
//!   <standin-panic-mid>   ... or halfway through

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use prosody::reply::{self, Part};
use prosody::song::{self, Item};
use prosody::{speech, Performance};

pub const SAMPLE_RATE: u32 = 44_100;
/// Samples a block, as the voice's synthesis frames.
const BLOCK: usize = 110;
/// The tone the stand-in's effect adds.
const PILOT_HZ: f64 = 1000.0;
const PILOT_LEVEL: f64 = 0.02;

pub struct Voice {
    delay_ms: u64,
    rtf: f64,
}

// the voice's fields, read here or not
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub rate: f64,
    pub pitch_st: f64,
    pub threads: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { rate: 1.0, pitch_st: 0.0, threads: 0 }
    }
}

#[derive(Clone, Debug)]
pub struct PlanPhone {
    pub symbol: String,
    pub ipa: String,
    pub word: String,
    pub start_ms: f64,
    pub dur_ms: f64,
    pub sung: bool,
}

#[derive(Clone, Debug)]
pub struct RenderError {
    pub message: String,
    pub line: Option<usize>,
    pub column: Option<usize>,
}

/// What will be hummed, before any audio (the voice's `render::Plan`, as far as the server reads it).
#[derive(Clone, Debug)]
pub struct Plan {
    pub phones: Vec<PlanPhone>,
    /// F0 per 2.5 ms of audio.
    pub f0_hz: Vec<f32>,
    pub total_samples: usize,
    switches: Switches,
}

/// The `<standin-…>` marks of a text.
#[derive(Clone, Debug, Default)]
struct Switches {
    rtf: Option<f64>,
    stall_ms: u64,
    panic: bool,
    panic_mid: bool,
}

impl Voice {
    pub fn load(speaker_file: &Path) -> Result<Voice, String> {
        std::fs::metadata(speaker_file).map_err(|e| format!("cannot read the speaker file {}: {e}", speaker_file.display()))?;
        let delay_ms = std::env::var("TRACT_STANDIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let rtf = std::env::var("TRACT_STANDIN_RTF").ok().and_then(|v| v.parse().ok()).filter(|r: &f64| r.is_finite() && *r > 0.0).unwrap_or(0.0);
        Ok(Voice { delay_ms, rtf })
    }

    pub fn default_speaker() -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/speaker/tract.speaker"))
    }
}

/// The text without its `<standin-…>` marks, and what they asked for.
fn switches(text: &str) -> (String, Switches) {
    let (mut out, mut sw, mut rest, mut any) = (String::with_capacity(text.len()), Switches::default(), text, false);
    while let Some(at) = rest.find("<standin-") {
        let Some(end) = rest[at..].find('>') else { break };
        let word = &rest[at + "<standin-".len()..at + end];
        match word.split_once('=') {
            None if word == "panic" => sw.panic = true,
            None if word == "panic-mid" => sw.panic_mid = true,
            Some(("rtf", v)) => sw.rtf = v.parse().ok().filter(|r: &f64| r.is_finite() && *r >= 0.0),
            Some(("stall", v)) => sw.stall_ms = v.parse().unwrap_or(0),
            _ => {}
        }
        any = true;
        out.push_str(&rest[..at]);
        rest = &rest[at + end + 1..];
    }
    out.push_str(rest);
    if any && out.trim().is_empty() {
        out = "Stand in.".into(); // a mark alone still needs something to plan
    }
    (out, sw)
}

/// The plan of a text: the phones and the pitch, no audio.
pub fn plan(text: &str, opts: &RenderOptions) -> Result<Plan, RenderError> {
    let (text, switches) = switches(text);
    let parts = reply::parse(&text).map_err(song_error)?;
    let (sp, so) = (speech::Params::default(), song::Params::default());
    let mut perf = Performance::default();
    let mut words: Vec<(String, bool)> = Vec::new();
    let mut after_song = false;
    for part in &parts {
        let (p, part_words, sung) = match part {
            Part::Speech(t) => {
                let u = speech::analyse(t, &sp);
                let w: Vec<String> = u.words().map(|w| w.source.clone()).collect();
                (speech::render(&u, &sp), w, false)
            }
            Part::Song(s) => {
                let w: Vec<String> = s.items.iter().filter_map(|it| match it {
                    Item::Word { text, .. } => Some(text.replace('-', "")),
                    _ => None,
                }).collect();
                (song::render(s, &so).map_err(song_error)?, w, true)
            }
        };
        if p.phones.is_empty() {
            continue;
        }
        // the phones keep their order through append, so their words can be listed first
        words.extend(p.phones.iter().map(|tp| (part_words.get(tp.phone.word).cloned().unwrap_or_default(), sung)));
        perf.append(p, if after_song { reply::AFTER_SONG_MS } else { 0.0 });
        after_song = sung;
    }
    if perf.phones.is_empty() {
        return Err(RenderError { message: "there is nothing to say in this text".into(), line: None, column: None });
    }

    let rate = if opts.rate.is_finite() && opts.rate > 0.0 { opts.rate } else { 1.0 };
    let lift = 2f64.powf(opts.pitch_st / 12.0);
    let phones: Vec<PlanPhone> = perf.phones.iter().zip(&words).map(|(tp, (w, sung))| PlanPhone {
        symbol: tp.phone.symbol.as_str().to_string(),
        ipa: tp.phone.ipa().to_string(),
        word: w.clone(),
        start_ms: tp.start_ms / rate,
        dur_ms: (tp.end_ms - tp.start_ms) / rate,
        sung: *sung,
    }).collect();
    let dur_ms = perf.duration_ms / rate + 150.0;
    let frames = (dur_ms / prosody::FRAME_MS).ceil() as usize;
    let src = &perf.f0_hz;
    let f0_hz: Vec<f32> = (0..frames).map(|i| {
        let j = ((i as f64 * rate).round() as usize).min(src.len().saturating_sub(1));
        src.get(j).map(|&f| (f as f64 * lift) as f32).unwrap_or(0.0)
    }).collect();
    // whole blocks, as the voice's audio is whole synthesis frames
    let total_samples = ((dur_ms / 1000.0 * SAMPLE_RATE as f64) as usize).div_ceil(BLOCK) * BLOCK;
    Ok(Plan { phones, f0_hz, total_samples, switches })
}

/// Hums a plan, giving the samples to the sink in blocks of 110 as they are made; the sink can
/// stop it. A quiet hum on the pitch, only while a phone sounds, with 5 ms edges.
pub fn synthesize(voice: &Voice, plan: &Plan, _opts: &RenderOptions, sink: &mut dyn FnMut(&[f64]) -> ControlFlow<()>) {
    let sw = &plan.switches;
    if sw.panic {
        panic!("the stand-in was asked to panic");
    }
    if voice.delay_ms > 0 {
        std::thread::sleep(Duration::from_millis(voice.delay_ms));
    }
    let rtf = sw.rtf.unwrap_or(voice.rtf);
    let (n, phones, f0_hz) = (plan.total_samples, &plan.phones, &plan.f0_hz);
    let mut start = Instant::now();
    let mut block = Vec::with_capacity(BLOCK);
    let (mut phase, mut amp, mut k) = (0.0f64, 0.0f64, 0usize);
    let edge = 1.0 / (0.005 * SAMPLE_RATE as f64);
    let (mut i, mut stalled) = (0usize, false);
    while i < n {
        if i >= n / 2 {
            if sw.panic_mid {
                panic!("the stand-in was asked to panic halfway");
            }
            if sw.stall_ms > 0 && !stalled {
                stalled = true;
                std::thread::sleep(Duration::from_millis(sw.stall_ms));
                start += Duration::from_millis(sw.stall_ms);
            }
        }
        block.clear();
        for j in i..(i + BLOCK).min(n) {
            let t_ms = j as f64 * 1000.0 / SAMPLE_RATE as f64;
            while k < phones.len() && phones[k].start_ms + phones[k].dur_ms <= t_ms {
                k += 1;
            }
            let on = k < phones.len() && phones[k].start_ms <= t_ms;
            amp = if on { (amp + edge).min(1.0) } else { (amp - edge).max(0.0) };
            let fi = t_ms / prosody::FRAME_MS;
            let (a, b) = (fi.floor() as usize, fi.floor() as usize + 1);
            let fa = *f0_hz.get(a).unwrap_or(&100.0) as f64;
            let fb = *f0_hz.get(b).unwrap_or(&(fa as f32)) as f64;
            let f = fa + (fb - fa) * (fi - fi.floor());
            phase += 2.0 * std::f64::consts::PI * f.clamp(30.0, 1500.0) / SAMPLE_RATE as f64;
            block.push(0.08 * amp * (phase.sin() + 0.3 * (2.0 * phase).sin()));
        }
        i += block.len();
        if rtf > 0.0 {
            // keep to the pace: this much audio is due this long after the start
            let due = start + Duration::from_secs_f64(i as f64 / SAMPLE_RATE as f64 * rtf);
            let now = Instant::now();
            if due > now + Duration::from_millis(2) {
                std::thread::sleep(due - now);
            }
        }
        if sink(&block).is_break() {
            return;
        }
    }
}

/// The stand-in's effect, the shape of `voice::effect::Effect`: one wet sample a dry sample, in
/// blocks cut anywhere. The dry sound a little quieter, with a steady tone on it.
pub struct Effect {
    phase: f64,
    step: f64,
}

impl Effect {
    pub fn new(sample_rate: u32) -> Effect {
        Effect { phase: 0.0, step: 2.0 * std::f64::consts::PI * PILOT_HZ / sample_rate.max(1) as f64 }
    }

    pub fn process(&mut self, dry: &[f64], wet: &mut Vec<f64>) {
        wet.clear();
        for &x in dry {
            self.phase = (self.phase + self.step) % (2.0 * std::f64::consts::PI);
            wet.push(0.7 * x + PILOT_LEVEL * self.phase.sin());
        }
    }
}

fn song_error(e: prosody::song::SongError) -> RenderError {
    RenderError { message: e.to_string(), line: Some(e.pos.line), column: Some(e.pos.column) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_marks_are_taken_out_of_the_text() {
        let (t, s) = switches("Hello <standin-rtf=1.5>there.<standin-stall=200>");
        assert_eq!(t, "Hello there.");
        assert_eq!((s.rtf, s.stall_ms, s.panic, s.panic_mid), (Some(1.5), 200, false, false));
        let (t, s) = switches("<standin-panic>");
        assert!(s.panic && !t.trim().is_empty());
        let (t, s) = switches("<standin-panic-mid> Go on.");
        assert!(s.panic_mid && !s.panic && t == " Go on.");
        assert_eq!(switches("No marks <sing>here</sing>").0, "No marks <sing>here</sing>");
    }

    #[test]
    fn the_hum_comes_in_blocks_and_can_be_stopped() {
        let v = Voice { delay_ms: 0, rtf: 0.0 };
        let o = RenderOptions::default();
        let p = plan("There are no strings on me.", &o).unwrap();
        assert_eq!(p.total_samples % BLOCK, 0);
        let (mut n, mut blocks) = (0usize, 0usize);
        synthesize(&v, &p, &o, &mut |b| {
            assert!(b.len() == BLOCK);
            n += b.len();
            blocks += 1;
            ControlFlow::Continue(())
        });
        assert_eq!(n, p.total_samples);
        let mut seen = 0usize;
        synthesize(&v, &p, &o, &mut |_| {
            seen += 1;
            if seen == 3 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
        assert_eq!(seen, 3);
        assert!(blocks > 3);
    }

    #[test]
    fn the_effect_gives_a_sample_a_sample_whatever_the_blocks() {
        let dry: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.01).sin() * 0.05).collect();
        let (mut whole, mut part, mut cut) = (Vec::new(), Vec::new(), Vec::new());
        Effect::new(SAMPLE_RATE).process(&dry, &mut whole);
        let mut e = Effect::new(SAMPLE_RATE);
        for c in dry.chunks(110) {
            e.process(c, &mut part);
            cut.extend_from_slice(&part);
        }
        assert_eq!(whole.len(), dry.len());
        assert_eq!(whole, cut);
        assert!(whole.iter().zip(&dry).any(|(w, d)| (w - d).abs() > 0.01));
    }
}
