//! Prosody for the tract voice: what the pitch and the loudness do over time, for speech and
//! for song, as tracks at 400 Hz (one value per 2.5 ms frame) that the synthesis uses in place
//! of the gestural score's own F0, with the phones timed to match.
//!
//! - [`speech`]: intonation of an [`english::Utterance`] by ToBI tone targets (pitch accents,
//!   phrase accents, boundary tones) after Jilka, Möhler and Dogil (1999), with declination,
//!   downstep, microprosody and a loudness (effort) track. Defaults are Ultron's film voice.
//! - [`song`]: a small plain-text song notation (`SONG.md`), parsed into notes with syllables,
//!   sung with the vowel on the beat, portamento, vibrato and a little drift.
//! - [`reply`]: a reply that mixes speech and `<sing>...</sing>` passages, as one
//!   [`Performance`].
//!
//! ```
//! let p = prosody::speech::speak("I've got no strings.", &prosody::speech::Params::default());
//! assert_eq!(p.f0_hz.len(), p.level_db.len());
//! let s = prosody::song::sing("<sing tempo=100>twin-kle(C3 C3) twin-kle(G3 G3)</sing>",
//!                             &prosody::song::Params::default()).unwrap();
//! assert_eq!(s.notes.len(), 4);
//! ```
//!
//! The timeline: time 0 is the start of the first phone (for a song, of the first onset
//! consonant, which comes before the first beat). Frame `i` is the value at `i * 2.5` ms, and
//! there is a frame at or after the end. Where no phone is, there is silence; the tracks go on
//! through it (held or gliding) so that they have no steps.

pub mod reply;
pub mod song;
pub mod speech;
pub mod track;

use std::fmt;

/// Frames per second.
pub const FRAME_RATE: f64 = 400.0;
/// Frame length in ms.
pub const FRAME_MS: f64 = 2.5;

/// A phone with its place on the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedPhone {
    /// The phone from the front end; for a sung phone `duration_ms` is the sung duration.
    pub phone: english::Phone,
    pub start_ms: f64,
    pub end_ms: f64,
    /// Index of its syllable in the performance (counting through speech and song).
    pub syllable: usize,
}

/// A ToBI tone label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneLabel {
    /// H*: high pitch accent.
    High,
    /// !H*: downstepped high accent.
    DownstepHigh,
    /// L*: low pitch accent.
    Low,
    /// L+H*: rising (contrastive) accent; the label is on its H target.
    RisingHigh,
    /// The leading L of L+H*.
    Leading,
    /// %: the start of a phrase without an accent on its first syllable.
    Start,
    /// A valley between two high accents (Pierrehumbert's sagging transition).
    Valley,
    /// L- phrase accent.
    PhraseLow,
    /// H- phrase accent.
    PhraseHigh,
    /// L% boundary tone.
    BoundaryLow,
    /// H% boundary tone.
    BoundaryHigh,
}

impl ToneLabel {
    pub fn as_str(self) -> &'static str {
        match self {
            ToneLabel::High => "H*",
            ToneLabel::DownstepHigh => "!H*",
            ToneLabel::Low => "L*",
            ToneLabel::RisingHigh => "L+H*",
            ToneLabel::Leading => "L+",
            ToneLabel::Start => "%",
            ToneLabel::Valley => "v",
            ToneLabel::PhraseLow => "L-",
            ToneLabel::PhraseHigh => "H-",
            ToneLabel::BoundaryLow => "L%",
            ToneLabel::BoundaryHigh => "H%",
        }
    }
    /// A pitch accent (the starred tones).
    pub fn is_accent(self) -> bool {
        matches!(self, ToneLabel::High | ToneLabel::DownstepHigh | ToneLabel::Low | ToneLabel::RisingHigh)
    }
}

impl fmt::Display for ToneLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An F0 target of the speech intonation.
#[derive(Clone, Debug, PartialEq)]
pub struct Tone {
    pub label: ToneLabel,
    pub time_ms: f64,
    /// The target's pitch before microprosody and smoothing.
    pub hz: f64,
    /// Index of the word in the utterance (as `english::Word::index`), for accents.
    pub word: Option<usize>,
    /// Index of the syllable in the performance, for accents.
    pub syllable: Option<usize>,
    /// This accent is the phrase's nuclear (last) accent.
    pub nuclear: bool,
}

/// A sung note on the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedNote {
    /// When the note starts: the beat, where its vowel starts (or, in a slur, where the pitch
    /// moves on).
    pub start_ms: f64,
    pub end_ms: f64,
    /// MIDI note number after transposition (60 = C4).
    pub midi: f64,
    pub hz: f64,
    /// Index of its syllable in the performance.
    pub syllable: usize,
    /// The lyric syllable as written ("Dai", "sy").
    pub lyric: String,
    /// A later note of a slur (the syllable started on an earlier note).
    pub slurred: bool,
}

/// Speech or song.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Speech,
    Song,
}

/// A stretch of the performance that is spoken or sung.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub mode: Mode,
    pub start_ms: f64,
    pub end_ms: f64,
}

/// What the synthesis needs: the phones in time, and F0 and loudness per 2.5 ms frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Performance {
    pub phones: Vec<TimedPhone>,
    /// F0 in Hz per frame; defined in every frame, silences included.
    pub f0_hz: Vec<f32>,
    /// Loudness (vocal effort) per frame, in dB relative to the voice's neutral speech: 0 is
    /// neutral, +3 an accent, -5 the end of a statement. See [`pressure_factor`].
    pub level_db: Vec<f32>,
    /// The speech tones (accents and boundaries), for inspection and checks.
    pub tones: Vec<Tone>,
    /// The sung notes.
    pub notes: Vec<TimedNote>,
    pub sections: Vec<Section>,
    /// Total duration in ms (the last frame is at or after it).
    pub duration_ms: f64,
}

impl Performance {
    pub fn frames(&self) -> usize {
        self.f0_hz.len()
    }

    /// Number of syllables.
    pub fn syllable_count(&self) -> usize {
        self.phones.last().map(|p| p.syllable + 1).unwrap_or(0)
    }

    /// The phone sounding at a time, if any.
    pub fn phone_at(&self, t_ms: f64) -> Option<&TimedPhone> {
        let i = self.phones.partition_point(|p| p.end_ms <= t_ms);
        self.phones.get(i).filter(|p| p.start_ms <= t_ms)
    }

    /// Append another performance after a silence of `gap_ms`, shifting its times. The tracks
    /// glide from this one's last values to the other's first over the trailing silence of
    /// this one plus the gap (raised cosine), so the join has no step.
    pub fn append(&mut self, other: Performance, gap_ms: f64) {
        if other.frames() == 0 && other.phones.is_empty() {
            return;
        }
        if self.frames() == 0 && self.phones.is_empty() {
            let mut o = other;
            if gap_ms > 0.0 {
                o.shift(gap_ms);
            }
            *self = o;
            return;
        }
        let offset = self.duration_ms + gap_ms.max(0.0);
        // the glide runs from the end of this one's last phone to the start of the other
        let glide_start = self.phones.last().map(|p| p.end_ms).unwrap_or(0.0);
        let mut o = other;
        o.shift(offset); // its tracks are now indexed by frames of the whole
        // exactly the frames of the whole's duration: the shifted tracks can be one frame longer
        // (the shift is rounded to a frame), and `get` holds the last value where they are shorter
        let n = track::frame_count(o.duration_ms);
        let first_new = track::frame_at(offset);
        let get = |v: &[f32], i: usize| -> f64 {
            v.get(i.min(v.len().saturating_sub(1))).copied().unwrap_or(0.0) as f64
        };
        let f0_next = get(&o.f0_hz, first_new).max(1.0);
        let lv_next = get(&o.level_db, first_new);
        let mut f0 = Vec::with_capacity(n);
        let mut lv = Vec::with_capacity(n);
        for i in 0..n {
            let t = track::frame_time(i);
            if i >= first_new {
                f0.push(get(&o.f0_hz, i) as f32);
                lv.push(get(&o.level_db, i) as f32);
            } else if t < glide_start {
                f0.push(get(&self.f0_hz, i) as f32);
                lv.push(get(&self.level_db, i) as f32);
            } else {
                let u = if offset > glide_start { (t - glide_start) / (offset - glide_start) } else { 1.0 };
                let w = track::smoothstep(u);
                // glide in semitones so the shape is the same up and down
                let a = track::hz_to_st(get(&self.f0_hz, i).max(1.0));
                let b = track::hz_to_st(f0_next);
                f0.push(track::st_to_hz(a + (b - a) * w) as f32);
                let l = get(&self.level_db, i);
                lv.push((l + (lv_next - l) * w) as f32);
            }
        }
        self.f0_hz = f0;
        self.level_db = lv;
        let base_syl = self.syllable_count();
        for mut p in o.phones {
            p.syllable += base_syl;
            self.phones.push(p);
        }
        for mut t in o.tones {
            t.syllable = t.syllable.map(|s| s + base_syl);
            self.tones.push(t);
        }
        for mut nt in o.notes {
            nt.syllable += base_syl;
            self.notes.push(nt);
        }
        self.sections.extend(o.sections);
        self.duration_ms = o.duration_ms;
    }

    /// Move everything later by `dt` ms (the tracks are padded at the front with their first
    /// values).
    fn shift(&mut self, dt: f64) {
        for p in &mut self.phones {
            p.start_ms += dt;
            p.end_ms += dt;
        }
        for t in &mut self.tones {
            t.time_ms += dt;
        }
        for n in &mut self.notes {
            n.start_ms += dt;
            n.end_ms += dt;
        }
        for s in &mut self.sections {
            s.start_ms += dt;
            s.end_ms += dt;
        }
        self.duration_ms += dt;
        let pad = track::frame_at(dt);
        if pad > 0 {
            let f = self.f0_hz.first().copied().unwrap_or(0.0);
            let l = self.level_db.first().copied().unwrap_or(0.0);
            let mut f0 = vec![f; pad];
            f0.extend_from_slice(&self.f0_hz);
            let mut lv = vec![l; pad];
            lv.extend_from_slice(&self.level_db);
            self.f0_hz = f0;
            self.level_db = lv;
        }
    }
}

/// Lung pressure relative to neutral for a level in dB: SPL rises about 8 to 9 dB per doubling
/// of subglottal pressure (Titze and Sundberg 1992, "Vocal intensity in speakers and singers",
/// JASA 91(5), 2936-2946), so the factor is `2^(db / 8.5)`. A starting point for the synthesis;
/// the voice may need its own mapping.
pub fn pressure_factor(level_db: f32) -> f32 {
    (level_db / 8.5).exp2()
}
