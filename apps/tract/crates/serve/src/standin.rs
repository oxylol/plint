//! A stand-in for `voice::Voice`, the same shape, until the real voice is merged: it plans the
//! line with prosody (real phones, timings, pitch and song errors) and hums the pitch quietly
//! during the phones. Nothing here is a voice; it only lets the server and the page be built and
//! tested. `TRACT_STANDIN_MS` makes each render take that much longer (for the queue tests), and
//! the text `<standin-panic>` makes it panic (for the server's panic handling).

use std::path::{Path, PathBuf};
use std::time::Instant;

use prosody::reply::{self, Part};
use prosody::song::{self, Item};
use prosody::{speech, Performance};

pub struct Voice {
    delay_ms: u64,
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

#[allow(dead_code)]
pub struct Rendered {
    pub samples: Vec<f64>,
    pub sample_rate: u32,
    pub phones: Vec<PlanPhone>,
    pub f0_hz: Vec<f32>,
    pub render_ms: u64,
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

const RATE: u32 = 44_100;

impl Voice {
    pub fn load(speaker_file: &Path) -> Result<Voice, String> {
        std::fs::metadata(speaker_file).map_err(|e| format!("cannot read the speaker file {}: {e}", speaker_file.display()))?;
        let delay_ms = std::env::var("TRACT_STANDIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        Ok(Voice { delay_ms })
    }

    pub fn default_speaker() -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/speaker/tract.speaker"))
    }

    pub fn render(&self, text: &str, opts: &RenderOptions) -> Result<Rendered, RenderError> {
        let t0 = Instant::now();
        if text.contains("<standin-panic>") {
            panic!("the stand-in was asked to panic");
        }
        let parts = reply::parse(text).map_err(song_error)?;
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
        if self.delay_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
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

        // a quiet hum on the pitch, only while a phone sounds, with 5 ms edges
        let n = (dur_ms / 1000.0 * RATE as f64) as usize;
        let mut samples = Vec::with_capacity(n);
        let (mut phase, mut amp, mut k) = (0.0f64, 0.0f64, 0usize);
        let edge = 1.0 / (0.005 * RATE as f64);
        for i in 0..n {
            let t_ms = i as f64 * 1000.0 / RATE as f64;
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
            phase += 2.0 * std::f64::consts::PI * f.clamp(30.0, 1500.0) / RATE as f64;
            samples.push(0.08 * amp * (phase.sin() + 0.3 * (2.0 * phase).sin()));
        }
        Ok(Rendered { samples, sample_rate: RATE, phones, f0_hz, render_ms: t0.elapsed().as_millis() as u64 })
    }
}

fn song_error(e: prosody::song::SongError) -> RenderError {
    RenderError { message: e.to_string(), line: Some(e.pos.line), column: Some(e.pos.column) }
}
