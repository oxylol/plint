//! The English voice for Tract: vocal tract shapes for General American English, added to
//! VocalTractLab's speaker JD3 (a German man), fitted to measured formants of American men, and
//! the render from text (speech, and song in `<sing>` blocks) to audio.
//! `SHAPES.md` lists the shapes, their sources, and how each English phone is made with them;
//! `LISTEN.md` how the speech was checked and tuned.
//!
//! ```no_run
//! let voice = voice::Voice::load(&voice::Voice::default_speaker()).unwrap();
//! let r = voice.render("There are no strings on me.", &voice::RenderOptions::default()).unwrap();
//! assert_eq!(r.sample_rate, 44100);
//! ```
//!
//! - `score`: timed English phones to a VocalTractLab gestural score;
//! - `render`: text to prosody's performance, to scores, to audio;
//! - `targets`: the published formants (sources/), read and brought to the targets of the fits;
//! - `fit`: a shape's acoustics (the tube's formants), its cost, and the CMA-ES that fits it;
//! - `shapes`: the shapes to make and how each is fitted;
//! - `speaker_file`: the speaker file JD3 + the new shapes (`speaker/tract.speaker`);
//! - `sustain`, `lpc`: a shape as a sustained sound and its formants measured from the audio.
//!
//! `say` (src/bin) speaks a text into a WAV file; `fit_shapes` makes the speaker file again.

pub mod effect;
pub mod fit;
pub mod lpc;
pub mod render;
pub mod score;
pub mod shapes;
pub mod speaker_file;
pub mod sustain;
pub mod targets;

use std::fmt;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use vtl::glottis::Glottis;
use vtl::speaker::Speaker;
use vtl::vocal_tract::VocalTract;

/// The speaker file this crate's shapes are made for: JD3, from the VocalTractLab source the
/// reference build keeps (`TRACT_REF`, by default /mnt/storage/plint/tract).
pub fn jd3_speaker_path() -> String {
    let base = std::env::var("TRACT_REF").unwrap_or_else(|_| "/mnt/storage/plint/tract".into());
    format!("{base}/vtl-src/resources/JD3.speaker")
}

/// The speaker file of this crate: JD3 plus the English shapes.
pub fn tract_speaker_path() -> String {
    format!("{}/speaker/tract.speaker", env!("CARGO_MANIFEST_DIR"))
}

/// A loaded speaker, ready to speak. `render` works on copies of the models, so one voice can
/// serve several threads at once.
pub struct Voice {
    vocal_tract: VocalTract,
    /// The speaker's selected glottis model (a Mutex only because the trait object is not Sync;
    /// it is locked just to copy it).
    glottis: Mutex<Box<dyn Glottis>>,
    /// The score settings (VTL's and the English ones).
    pub score_options: score::ScoreOptions,
}

/// How to render.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    /// Speaking rate: 1 is the voice's own (Ultron's calm pace); 1.25 is 25% faster. Songs keep
    /// their written tempo.
    pub rate: f64,
    /// Everything (speech and song) this many semitones higher (negative: lower).
    pub pitch_st: f64,
    /// Threads for the synthesis, the calling one included; 0 is the cores but one.
    pub threads: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { rate: 1.0, pitch_st: 0.0, threads: 0 }
    }
}

/// A rendered text.
#[derive(Clone, Debug)]
pub struct Rendered {
    /// Mono, in -1..1 (empty from `render_stream` and `plan`, where the samples go elsewhere).
    pub samples: Vec<f64>,
    pub sample_rate: u32,
    /// The phones on the audio's timeline.
    pub phones: Vec<PlanPhone>,
    /// F0 per 2.5 ms of audio (400 Hz), silences included (the voice's pitch where it is quiet).
    pub f0_hz: Vec<f32>,
    /// Wall time of the render.
    pub render_ms: u64,
}

/// A phone as it is said.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanPhone {
    /// ARPAbet or the allophone (`AA`, `DX`, `P_h`).
    pub symbol: String,
    pub ipa: String,
    /// Its word, lower case ("strings").
    pub word: String,
    /// Start and duration on the audio's timeline.
    pub start_ms: f64,
    pub dur_ms: f64,
    pub sung: bool,
}

/// What went wrong; a song's error keeps its line and column in the text.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderError {
    pub message: String,
    pub line: Option<usize>,
    pub column: Option<usize>,
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RenderError {}

impl Voice {
    /// Loads a speaker file with the English shapes (`speaker/tract.speaker`).
    pub fn load(speaker_file: &Path) -> Result<Voice, String> {
        let path = speaker_file.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", speaker_file.display()))?;
        if !speaker_file.is_file() {
            return Err(format!("{path}: no such speaker file"));
        }
        let s = Speaker::from_file(path).map_err(|e| format!("{path}: {e}"))?;
        for name in ["en-AX", "en-IY", "en-ER", "tt-postalveolar-approximant(a)", "tt-alveolar-lateral-dark(u)"] {
            if s.vocal_tract.get_shape_index(name) < 0 {
                return Err(format!("{path}: no shape {name}: not a speaker file with the English shapes"));
            }
        }
        let glottis = s
            .glottis_models
            .get(s.selected_glottis)
            .ok_or_else(|| format!("{path}: no glottis model"))?
            .clone_box();
        Ok(Voice { vocal_tract: *s.vocal_tract, glottis: Mutex::new(glottis), score_options: score::ScoreOptions::default() })
    }

    /// The speaker file to use: `TRACT_SPEAKER`, else this crate's `speaker/tract.speaker`.
    pub fn default_speaker() -> PathBuf {
        match std::env::var_os("TRACT_SPEAKER") {
            Some(p) if !p.is_empty() => PathBuf::from(p),
            _ => PathBuf::from(tract_speaker_path()),
        }
    }

    /// A copy of the glottis model.
    fn glottis(&self) -> Box<dyn Glottis> {
        self.glottis.lock().unwrap_or_else(|e| e.into_inner()).clone_box()
    }

    /// Copies of the speaker's vocal tract and glottis, to work with directly.
    pub fn models(&self) -> (VocalTract, Box<dyn Glottis>) {
        (self.vocal_tract.clone(), self.glottis())
    }

    /// Speaks (and sings) a text: a reply that may hold `<sing>…</sing>` blocks (SONG.md).
    pub fn render(&self, text: &str, opts: &RenderOptions) -> Result<Rendered, RenderError> {
        let mut samples = Vec::new();
        let mut r = self.render_stream(text, opts, |part| {
            samples.extend_from_slice(part);
            ControlFlow::Continue(())
        })?;
        r.samples = samples;
        Ok(r)
    }

    /// As `render`, with the samples given to the sink as they are made (blocks of 110, about
    /// 2.5 ms); the sink can stop it. `Rendered::samples` is empty. A text with nothing to say
    /// gives no samples.
    pub fn render_stream(
        &self,
        text: &str,
        opts: &RenderOptions,
        mut sink: impl FnMut(&[f64]) -> ControlFlow<()>,
    ) -> Result<Rendered, RenderError> {
        let t = Instant::now();
        let plan = render::plan(text, opts)?;
        render::synthesize(self, &plan, opts, &mut sink);
        Ok(Rendered {
            samples: Vec::new(),
            sample_rate: render::SAMPLE_RATE,
            phones: plan.phones,
            f0_hz: plan.f0_hz,
            render_ms: t.elapsed().as_millis() as u64,
        })
    }

    /// The phones and the pitch track of a text without the audio (fast: no synthesis).
    /// `samples` is empty; the audio `render` would make has the length of the plan.
    pub fn plan(&self, text: &str, opts: &RenderOptions) -> Result<Rendered, RenderError> {
        let t = Instant::now();
        let plan = render::plan(text, opts)?;
        Ok(Rendered {
            samples: Vec::new(),
            sample_rate: render::SAMPLE_RATE,
            phones: plan.phones,
            f0_hz: plan.f0_hz,
            render_ms: t.elapsed().as_millis() as u64,
        })
    }
}

#[allow(dead_code)]
fn assert_send_sync() {
    fn is<T: Send + Sync>() {}
    is::<Voice>();
}
