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

/// Who speaks: what is done to the fitted speaker (JD3 with the English shapes) before it
/// talks. `ULTRON.md` has how Ultron's was set against the actor's clips.
#[derive(Clone, Debug, PartialEq)]
pub struct Character {
    /// The throat's length against the speaker's (`Voice::set_tube_length_scale`).
    pub tube_length_scale: f64,
    /// The voice quality: control parameters of the glottis model's shapes, as
    /// (shape, parameter, value).
    pub glottis: Vec<(&'static str, &'static str, f64)>,
    /// Loudness on top of `render::GAIN` (a softer voice quality is quieter at the same lung
    /// pressure).
    pub gain: f64,
    /// What is laid over the score's frames (jitter, shimmer, softer folds when quiet).
    pub quality: render::Quality,
}

impl Character {
    /// The speaker as fitted: VocalTractLab's JD3, modal voice.
    pub fn plain() -> Character {
        Character { tube_length_scale: 1.0, glottis: Vec::new(), gain: 1.0, quality: render::Quality::none() }
    }

    /// Ultron: a throat 6% longer (every resonance that much lower: a larger body), and the
    /// actor's voice quality on every voiced sound: the folds a little apart and a chink left
    /// open (soft, husky: less buzz above 1 kHz, breath noise), a shorter phase lag between
    /// their lower and upper edges (H1 up), a little more flutter, more breath noise, and no
    /// two periods alike: the pitch wanders 2.5% at random (`render::Quality`). The glottis
    /// model's own double pulsing stays at JD3's 0.05: at 0.2 it brought the same numbers but
    /// as a line halfway between the harmonics that the clone does not have (ULTRON.md).
    pub fn ultron() -> Character {
        Character {
            tube_length_scale: 1.06,
            glottis: vec![
                ("modal", "XB", 0.01965),
                ("modal", "XT", 0.0305),
                ("modal", "CA", 0.1),
                ("modal", "PL", 0.9),
                ("modal", "FL", 40.0),
                ("modal", "AS", -4.0),
            ],
            gain: 1.45,
            quality: render::Quality { jitter: 0.025, shimmer: 0.0, soft_cm_per_db: 0.0 },
        }
    }

    /// By name (`ultron`, `plain`), for a command line or an environment variable.
    pub fn named(name: &str) -> Option<Character> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ultron" => Some(Character::ultron()),
            "plain" | "jd3" => Some(Character::plain()),
            _ => None,
        }
    }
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
    /// Loudness on top of `render::GAIN` (the character's).
    pub gain: f64,
    /// What is laid over the score's frames: jitter, shimmer, softer folds when quiet.
    pub quality: render::Quality,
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
    /// Loads a speaker file with the English shapes (`speaker/tract.speaker`) as Ultron
    /// (`TRACT_CHARACTER=plain` gives the speaker as fitted).
    pub fn load(speaker_file: &Path) -> Result<Voice, String> {
        let character = match std::env::var("TRACT_CHARACTER") {
            Ok(name) if !name.trim().is_empty() => {
                Character::named(&name).ok_or_else(|| format!("TRACT_CHARACTER={name}: ultron or plain"))?
            }
            _ => Character::ultron(),
        };
        Voice::load_as(speaker_file, &character)
    }

    /// Loads a speaker file with the English shapes and makes it the character.
    pub fn load_as(speaker_file: &Path, character: &Character) -> Result<Voice, String> {
        let mut voice = Voice::load_plain(speaker_file)?;
        voice.set_tube_length_scale(character.tube_length_scale);
        for &(shape, param, value) in &character.glottis {
            voice.set_glottis_shape_param(shape, param, value)?;
        }
        voice.gain = character.gain;
        voice.quality = character.quality.clone();
        Ok(voice)
    }

    /// Loads a speaker file with the English shapes, with nothing done to it.
    pub fn load_plain(speaker_file: &Path) -> Result<Voice, String> {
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
        Ok(Voice {
            vocal_tract: *s.vocal_tract,
            glottis: Mutex::new(glottis),
            score_options: score::ScoreOptions::default(),
            gain: 1.0,
            quality: render::Quality::none(),
        })
    }

    /// The speaker file to use: `TRACT_SPEAKER`, else this crate's `speaker/ultron.speaker` (the
    /// vowels half of the way to the actor's own, SHAPES.md; `speaker/tract.speaker` has the
    /// average man's).
    pub fn default_speaker() -> PathBuf {
        match std::env::var_os("TRACT_SPEAKER") {
            Some(p) if !p.is_empty() => PathBuf::from(p),
            _ => PathBuf::from(targets::Fit::Ultron.speaker_path()),
        }
    }

    /// A longer (or shorter) throat: every length of the tube times `k`, so every resonance
    /// divided by it; the shapes stay. 1 is the speaker as fitted.
    pub fn set_tube_length_scale(&mut self, k: f64) {
        self.vocal_tract.tube_length_scale = k.clamp(0.7, 1.4);
    }

    /// A mouth that opens less (or more): the jaw angle of every English vowel shape times `f`
    /// (the angle is negative when the jaw is open, so 0.7 closes it by 30%).
    pub fn scale_vowel_jaw(&mut self, f: f64) {
        for s in self.vocal_tract.shapes.iter_mut().filter(|s| s.name.starts_with("en-")) {
            s.param[VocalTract::JA] *= f;
        }
    }

    /// A soft palate that does not quite close: the velum opening (VO) of every English vowel
    /// shape (-0.1 is shut tight, 0 just shut, above it the nose is coupled in).
    pub fn set_vowel_velum(&mut self, vo: f64) {
        for s in self.vocal_tract.shapes.iter_mut().filter(|s| s.name.starts_with("en-")) {
            s.param[VocalTract::VO] = vo;
        }
    }

    pub fn tube_length_scale(&self) -> f64 {
        self.vocal_tract.tube_length_scale
    }

    /// Sets a control parameter (by its short name: `CA`, `DP`, `AS` …) of one of the glottis
    /// model's shapes (`modal`, `voiced-fricative` …): the voice quality.
    pub fn set_glottis_shape_param(&mut self, shape: &str, param: &str, value: f64) -> Result<(), String> {
        let mut g = self.glottis.lock().unwrap_or_else(|e| e.into_inner());
        let base = g.base_mut();
        let k = base
            .control_param
            .iter()
            .position(|p| p.name == param)
            .ok_or_else(|| format!("the glottis has no parameter {param}"))?;
        let (lo, hi) = (base.control_param[k].min, base.control_param[k].max);
        if !(lo..=hi).contains(&value) {
            return Err(format!("{param} must be between {lo} and {hi}"));
        }
        let s = base.get_shape_mut(shape).ok_or_else(|| format!("the glottis has no shape {shape}"))?;
        s.control_param[k] = value;
        Ok(())
    }

    /// A control parameter of a glottal shape.
    pub fn glottis_shape_param(&self, shape: &str, param: &str) -> Option<f64> {
        let g = self.glottis.lock().unwrap_or_else(|e| e.into_inner());
        let base = g.base();
        let k = base.control_param.iter().position(|p| p.name == param)?;
        base.get_shape(shape).map(|s| s.control_param[k])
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
