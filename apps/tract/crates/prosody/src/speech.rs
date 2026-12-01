//! Speech intonation: an F0 track and a loudness track for an [`english::Utterance`].
//!
//! # The model
//!
//! Tones are placed by the rules of the ToBI-based model of Jilka, Möhler and Dogil:
//!
//!   M. Jilka, G. Möhler and G. Dogil (1999), "Rules for the generation of ToBI-based American
//!   English intonation", Speech Communication 28(2), 83-108.
//!
//! with the values of its implementation in Festival (`lib/tobi_rules.scm`, R. Clark and
//! A. Black, "modified and checked by Gregor Möhler and Matthew Stone", citing the paper):
//!
//! - Two reference lines per phrase, a baseline B and a topline T. A tone's value is a
//!   percentage of the interval between them at its time: H* 100, L* 0, L+H*'s leading L 20
//!   (0.2 s before its H), L-L% -20, H-H% 120, L-H% 25 then 40, a phrase-initial syllable
//!   without an accent 30 before an H accent and 70 before an L accent.
//! - A tone's time is a percentage of the accented syllable's voiced stretch: H* and L* at 60,
//!   85 on the phrase's first syllable, 25 on its last, 50 when the phrase is one syllable;
//!   L+H*'s H at 75, 90, 25 and 50. Boundary tones are at the end of the last syllable.
//! - Downstep: a !H* lowers the topline to `B + 0.70 (T - B)` (the factor is a parameter).
//!   Here the lowering goes towards a level above the baseline rather than to it, as
//!   M. Liberman and J. Pierrehumbert (1984, "Intonational invariance under changes in pitch
//!   range and length", in Aronoff and Oehrle (eds.), Language Sound Structure, MIT Press)
//!   found, `T' - r = 0.70 (T - r)` with `r` at `downstep_floor` of the range: so a long
//!   staircase levels off and its nucleus can still fall.
//! - Between two high accents far apart the contour sags (Pierrehumbert 1981, "Synthesizing
//!   intonation", JASA 70(4), 985-995); Festival's Valley_Dip is 75: here one valley midway at
//!   75% of the lower peak's height above the baseline.
//!
//! Changed from JMD, so that the tunes are heard in a narrow, low voice: the boundary highs
//! (H-, H%) are scaled to the phrase's full range rather than the downstepped one. A movement
//! between two targets faster than `max_speed_st_per_s` is cut short (the later target is not
//! reached), as a speaker runs out of time on a short final syllable.
//!
//! Changed to the speaker's own manner (`MANNER.md`: each against recordings, on lines kept
//! apart from the ones it was set on):
//!
//! - The range of a phrase grows with the number of its accents (`range_per_accent`): a
//!   phrase with one accent peaks 3 semitones lower than one with four.
//! - Between two accents the pitch comes down to a floor and stays there until shortly before
//!   the next (`valley_dip`, `valley_fall_ms`, `valley_rise_ms`), where JMD has one shallow
//!   dip midway: his accents are peaks on a low line, not steps of a plateau.
//! - A phrase before a comma does not rise: its last accent is as high as the phrase's first
//!   (`continuation_nuclear`) and falls to a middle level (`continuation_low` =
//!   `continuation_rise`), well above a statement's end.
//! - A statement ends just under the baseline (`final_low` 0.05; JMD 0.20).
//!
//! Where the tones go (the text-to-tones part, which the paper takes from labels):
//!
//! - Pitch accents on the primary-stressed syllable of content words; function words are
//!   deaccented, except those English keeps stressed (wh-words, negatives, demonstratives).
//!   A content word said already in the reply is deaccented ("given"). Both after
//!   J. Hirschberg (1993), "Pitch accent in context: predicting intonational prominence from
//!   text", Artificial Intelligence 63, 305-340.
//! - The nuclear accent is the last accent of the phrase; an emphasised word (`*word*`) takes
//!   it, with L+H*, and the words after it are deaccented. A function word that ends the
//!   phrase in its strong form (a particle or stranded preposition, an auxiliary: "think it
//!   through", "while you can") counts as accentable, so the nucleus is on it
//!   (`accent_final_strong`); a final pronoun does not.
//! - Of two accents on adjacent syllables the earlier is dropped unless it is the phrase's
//!   first (clash avoidance, E. Selkirk 1984, Phonology and Syntax, MIT Press, ch. 4).
//! - Accents after the first H of a phrase are downstepped (!H*): the calm, final
//!   "staircase" of American English declaratives (Pierrehumbert 1980, The Phonology and
//!   Phonetics of English Intonation, MIT thesis; Liberman and Pierrehumbert 1984,
//!   "Intonational invariance under changes in pitch range and length").
//! - Tunes (Pierrehumbert and Hirschberg 1990, "The meaning of intonational contours in the
//!   interpretation of discourse"; Beckman and Ayers Elam 1997, Guidelines for ToBI
//!   labelling): statement and wh-question H* L-L%, yes/no question L* H-H%, continuation
//!   H* L-H% (here without the rise, see above), exclamation H* L-L% in a wider range.
//! - Declination: the baseline and the topline fall through each phrase, by
//!   `declination_st_per_s` up to `declination_max_st` ('t Hart, Collier and Cohen 1990, A
//!   Perceptual Study of Intonation, Cambridge University Press), and reset at the next
//!   phrase.
//!
//! The targets are joined by a monotone cubic (no overshoot), in semitones, through the pauses
//! too.
//!
//! # Microprosody
//!
//! - Intrinsic F0: high vowels higher than low ones (D. H. Whalen and A. G. Levitt 1995, "The
//!   universality of intrinsic F0 of vowels", J. Phonetics 23, 349-366: 5 to over 20 Hz;
//!   smaller in running speech, D. R. Ladd and K. Silverman 1984, Phonetica 41, 31-40). Set at
//!   each vowel's middle and interpolated between vowels.
//! - After a voiceless obstruent F0 starts raised and falls back within some tens of ms
//!   (H. M. Hanson 2009, "Effects of obstruent consonants on fundamental frequency at vowel
//!   onset in English", JASA 125(1), 425-441; J. Kirby and D. R. Ladd 2016, "Effects of
//!   obstruent voicing on vowel F0", JASA 140(4)).
//! - F0 dips during voiced obstruents and is back by the vowel (K. Silverman 1986, "F0
//!   segmental cues depend on intonation", Phonetica 43, 76-91; K. Kohler 1990, "Macro and
//!   micro F0 in the synthesis of intonation", Papers in Laboratory Phonology I).
//!
//! Then a Gaussian smoothing and a soft limit to `[floor_hz, ceiling_hz]`. The steepest
//! movement left is well under the fastest pitch changes people make (Y. Xu and X. Sun 2002,
//! "Maximum speed of pitch change and how it may relate to speech", JASA 111(3), 1399-1413).
//!
//! # Loudness
//!
//! Effort in dB: up on stressed and more on accented syllables (D. B. Fry 1955, JASA 27,
//! 765-768; A. Sluijter and V. van Heuven 1996, "Spectral balance as an acoustic correlate of
//! linguistic stress", JASA 100(4), 2471-2485), a slow fall through the phrase and a drop at
//! its end, smaller before a rise (P. Lieberman 1967, Intonation, Perception, and Language: the
//! breath group).

use crate::track::{self, bump, hz_to_st, monotone_cubic, plateau, smoothstep, soft_limit, st_to_hz};
use crate::{Mode, Performance, Section, TimedPhone, Tone, ToneLabel};
use english::{PhraseKind, Stress, Sym, Utterance};

/// Microprosody sizes.
#[derive(Clone, Debug, PartialEq)]
pub struct Microprosody {
    /// Intrinsic F0: semitones between high (IY IH UW UH) and low (AA AE AO) vowels.
    pub intrinsic_st: f64,
    /// Raise at the voicing onset after a voiceless obstruent, in semitones.
    pub voiceless_raise_st: f64,
    /// Its decay time constant in ms.
    pub voiceless_decay_ms: f64,
    /// Dip during a voiced obstruent, in semitones.
    pub voiced_dip_st: f64,
}

impl Default for Microprosody {
    fn default() -> Self {
        Microprosody { intrinsic_st: 0.8, voiceless_raise_st: 1.2, voiceless_decay_ms: 35.0, voiced_dip_st: 0.8 }
    }
}

impl Microprosody {
    pub fn none() -> Self {
        Microprosody { intrinsic_st: 0.0, voiceless_raise_st: 0.0, voiceless_decay_ms: 35.0, voiced_dip_st: 0.0 }
    }
}

/// The loudness (effort) track, in dB.
#[derive(Clone, Debug, PartialEq)]
pub struct Loudness {
    /// A stressed syllable without an accent.
    pub stress_db: f64,
    /// A prenuclear accent.
    pub accent_db: f64,
    /// The nuclear accent.
    pub nuclear_db: f64,
    /// An emphasised word's accent.
    pub emphasis_db: f64,
    /// Fall through a phrase, dB per second, and its most.
    pub declination_db_per_s: f64,
    pub declination_max_db: f64,
    /// Drop over the last `final_drop_ms` of a falling phrase (statement, wh-question,
    /// exclamation), and of a rising one (yes/no question, continuation).
    pub final_drop_db: f64,
    pub rising_drop_db: f64,
    pub final_drop_ms: f64,
    pub smoothing_ms: f64,
}

impl Default for Loudness {
    fn default() -> Self {
        Loudness {
            stress_db: 1.5,
            accent_db: 2.0,
            nuclear_db: 2.0,
            emphasis_db: 6.0,
            declination_db_per_s: 1.0,
            declination_max_db: 3.0,
            final_drop_db: 5.0,
            rising_drop_db: 2.0,
            final_drop_ms: 450.0,
            smoothing_ms: 20.0,
        }
    }
}

/// Speech intonation settings. The defaults are Ultron's: first set to the film's calm numbers
/// (F0 median about 90-98 Hz, 5th-95th percentile about 70-120 Hz, about 3-3.5 syllables a
/// second with the pauses), then, rule by rule, to 94 lines spoken by a clone of the actor's
/// voice (median 88 Hz, 66-120 Hz): what was measured, changed and left alone is in
/// `MANNER.md`, and `tools/manner.py` measures it again.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Baseline at the start of a phrase, Hz.
    pub base_hz: f64,
    /// Topline above the baseline at the start of a phrase, semitones.
    pub range_st: f64,
    /// The range grows with what the phrase has to carry: it is `range_st` times
    /// `range_one_accent + range_per_accent * (accents - 1)`, at most `range_scale_max`. A
    /// speaker starts a long phrase higher than a short one (W. Cooper and J. Sorensen 1981,
    /// Fundamental Frequency in Sentence Production, Springer; Liberman and Pierrehumbert
    /// 1984). 1 and 0 give every phrase the same range.
    pub range_one_accent: f64,
    pub range_per_accent: f64,
    pub range_scale_max: f64,
    /// Baseline and topline fall through a phrase (semitones a second, positive = falling),
    /// at most `declination_max_st`.
    pub declination_st_per_s: f64,
    pub declination_max_st: f64,
    /// Downstep factor: a !H* lowers the topline to `r + downstep (T - r)` (JMD: 0.70, with
    /// `r` the baseline). 1 turns downstep off (every H* at the topline: the "hat").
    pub downstep: f64,
    /// The level downsteps approach, as a fraction of the range above the baseline
    /// (Liberman and Pierrehumbert 1984); 0 is JMD's.
    pub downstep_floor: f64,
    /// Heights as fractions of the baseline-topline interval: prenuclear H*, nuclear H*,
    /// an emphasised L+H* (of the undownstepped interval).
    pub accent_height: f64,
    pub nuclear_height: f64,
    pub emphasis_height: f64,
    /// The final fall: L% this fraction of the interval below the baseline (JMD: 0.20).
    pub final_low: f64,
    /// H% (JMD: 1.20), of the phrase's full range.
    pub high_boundary: f64,
    /// L-H%: the low and where the continuation rise ends, of the phrase's full range (JMD:
    /// 0.25 and 0.40 of the downstepped one).
    pub continuation_low: f64,
    pub continuation_rise: f64,
    /// The nuclear accent of a phrase that continues is at least this fraction of the phrase's
    /// full range, whatever the downsteps before it (0: downstepped like any other).
    pub continuation_nuclear: f64,
    /// The fastest movement between two targets, semitones a second; a faster one stops short.
    pub max_speed_st_per_s: f64,
    /// A valley between high accents, as a fraction of the lower one's height (JMD: 0.75).
    pub valley_dip: f64,
    /// Only between accents further apart than this, ms.
    pub valley_min_gap_ms: f64,
    /// The valley's floor starts this long after the earlier accent's peak and ends this long
    /// before the later one's, when there is room for both; else, and with 0, one low point
    /// midway (JMD).
    pub valley_fall_ms: f64,
    pub valley_rise_ms: f64,
    /// A phrase start without an accent, before an H and before an L accent (JMD: 0.30, 0.70).
    pub start_before_high: f64,
    pub start_before_low: f64,
    /// An exclamation's interval is this much wider.
    pub exclamation_range: f64,
    /// Scales every excursion from the baseline (range, accents, falls, rises, the loudness
    /// accents): 0 is a monotone on the baseline, 1 the defaults, 2 twice as lively.
    pub expressiveness: f64,
    /// Speaking rate for [`analyse`] and [`speak`] (`english::Options::rate`).
    pub rate: f32,
    /// The F0 never leaves `[floor_hz, ceiling_hz]` (a soft limit).
    pub floor_hz: f64,
    pub ceiling_hz: f64,
    /// Deaccent content words said earlier in the same utterance.
    pub deaccent_given: bool,
    /// Drop the earlier of two accents on adjacent syllables.
    pub avoid_clash: bool,
    /// A function word that ends its phrase in its strong form (a stranded preposition or
    /// particle, an auxiliary: "think it through", "while you can"; not a pronoun) can carry
    /// the accent, so the nucleus falls on it.
    pub accent_final_strong: bool,
    /// Gaussian smoothing of the F0 track, ms (standard deviation).
    pub smoothing_ms: f64,
    pub micro: Microprosody,
    pub loudness: Loudness,
    /// The pauses and the duration rules' numbers that are his (`english::Timing`).
    pub timing: english::Timing,
}

impl Default for Params {
    /// Ultron's settings. For an experiment without a build, `TRACT_SPEECH="key=value
    /// key=value"` in the environment changes them by name ([`Params::set`]): that reaches
    /// `say`, the listening sets and the server, which all speak with the defaults.
    fn default() -> Self {
        let mut p = Params::ultron();
        if let Ok(list) = std::env::var("TRACT_SPEECH") {
            for kv in list.split_whitespace() {
                let done = kv.split_once('=').ok_or_else(|| "key=value".to_string()).and_then(|(k, v)| p.set(k, v));
                if let Err(e) = done {
                    eprintln!("TRACT_SPEECH {kv}: {e}");
                }
            }
        }
        p
    }
}

impl Params {
    /// Ultron's settings as they are in the source, whatever the environment says.
    pub fn ultron() -> Self {
        Params {
            base_hz: 74.0,
            range_st: 8.0,
            range_one_accent: 0.72,
            range_per_accent: 0.11,
            range_scale_max: 1.25,
            declination_st_per_s: 1.0,
            declination_max_st: 1.5,
            downstep: 0.70,
            downstep_floor: 0.45,
            accent_height: 1.1,
            nuclear_height: 1.0,
            emphasis_height: 1.25,
            final_low: 0.05,
            high_boundary: 1.20,
            continuation_low: 0.35,
            continuation_rise: 0.35,
            continuation_nuclear: 1.0,
            max_speed_st_per_s: 50.0,
            valley_dip: 0.55,
            valley_min_gap_ms: 150.0,
            valley_fall_ms: 150.0,
            valley_rise_ms: 100.0,
            start_before_high: 0.30,
            start_before_low: 0.70,
            exclamation_range: 1.3,
            expressiveness: 1.0,
            rate: 0.92,
            floor_hz: 62.0,
            ceiling_hz: 160.0,
            deaccent_given: true,
            avoid_clash: true,
            accent_final_strong: true,
            smoothing_ms: 10.0,
            micro: Microprosody::default(),
            loudness: Loudness::default(),
            timing: english::Timing {
                comma_ms: 350.0,
                period_ms: 460.0,
                question_ms: 460.0,
                exclamation_ms: 460.0,
                clause_final: 1.6,
                sentence_final: 1.9,
                short_phrase_syllables: 5,
                short_comma_ms: 0.0,
                ..Default::default()
            },
        }
    }
}

impl Params {
    /// Set one value by name, for experiments (`prosody-cli --set key=value`, and
    /// `tools/manner.py --set`): a field of `Params`, `micro.<field>` or `loudness.<field>`.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let num = || value.parse::<f64>().map_err(|_| format!("{key}: {value} is not a number"));
        let flag = || match value {
            "1" | "true" | "on" => Ok(true),
            "0" | "false" | "off" => Ok(false),
            _ => Err(format!("{key}: {value} is not true or false")),
        };
        match key {
            "base_hz" => self.base_hz = num()?,
            "range_st" => self.range_st = num()?,
            "range_one_accent" => self.range_one_accent = num()?,
            "range_per_accent" => self.range_per_accent = num()?,
            "range_scale_max" => self.range_scale_max = num()?,
            "continuation_nuclear" => self.continuation_nuclear = num()?,
            "valley_fall_ms" => self.valley_fall_ms = num()?,
            "valley_rise_ms" => self.valley_rise_ms = num()?,
            "declination_st_per_s" => self.declination_st_per_s = num()?,
            "declination_max_st" => self.declination_max_st = num()?,
            "downstep" => self.downstep = num()?,
            "downstep_floor" => self.downstep_floor = num()?,
            "accent_height" => self.accent_height = num()?,
            "nuclear_height" => self.nuclear_height = num()?,
            "emphasis_height" => self.emphasis_height = num()?,
            "final_low" => self.final_low = num()?,
            "high_boundary" => self.high_boundary = num()?,
            "continuation_low" => self.continuation_low = num()?,
            "continuation_rise" => self.continuation_rise = num()?,
            "max_speed_st_per_s" => self.max_speed_st_per_s = num()?,
            "valley_dip" => self.valley_dip = num()?,
            "valley_min_gap_ms" => self.valley_min_gap_ms = num()?,
            "start_before_high" => self.start_before_high = num()?,
            "start_before_low" => self.start_before_low = num()?,
            "exclamation_range" => self.exclamation_range = num()?,
            "expressiveness" => self.expressiveness = num()?,
            "rate" => self.rate = num()? as f32,
            "floor_hz" => self.floor_hz = num()?,
            "ceiling_hz" => self.ceiling_hz = num()?,
            "deaccent_given" => self.deaccent_given = flag()?,
            "avoid_clash" => self.avoid_clash = flag()?,
            "accent_final_strong" => self.accent_final_strong = flag()?,
            "smoothing_ms" => self.smoothing_ms = num()?,
            "micro.intrinsic_st" => self.micro.intrinsic_st = num()?,
            "micro.voiceless_raise_st" => self.micro.voiceless_raise_st = num()?,
            "micro.voiceless_decay_ms" => self.micro.voiceless_decay_ms = num()?,
            "micro.voiced_dip_st" => self.micro.voiced_dip_st = num()?,
            "loudness.stress_db" => self.loudness.stress_db = num()?,
            "loudness.accent_db" => self.loudness.accent_db = num()?,
            "loudness.nuclear_db" => self.loudness.nuclear_db = num()?,
            "loudness.emphasis_db" => self.loudness.emphasis_db = num()?,
            "loudness.declination_db_per_s" => self.loudness.declination_db_per_s = num()?,
            "loudness.declination_max_db" => self.loudness.declination_max_db = num()?,
            "loudness.final_drop_db" => self.loudness.final_drop_db = num()?,
            "loudness.rising_drop_db" => self.loudness.rising_drop_db = num()?,
            "loudness.final_drop_ms" => self.loudness.final_drop_ms = num()?,
            "loudness.smoothing_ms" => self.loudness.smoothing_ms = num()?,
            _ => match key.strip_prefix("timing.") {
                Some(k) => return self.timing.set(k, value),
                None => return Err(format!("no speech setting called {key}")),
            },
        }
        Ok(())
    }
}

/// Analyse a text with the front end at `p.rate`.
pub fn analyse(text: &str, p: &Params) -> Utterance {
    english::analyse_with(text, &english::Options { rate: p.rate, timing: p.timing.clone(), ..Default::default() })
}

/// Analyse and render a text.
pub fn speak(text: &str, p: &Params) -> Performance {
    render(&analyse(text, p), p)
}

/// One syllable on the timeline.
#[derive(Clone, Debug)]
struct Syl {
    phrase: usize,
    /// The voiced (sonorant) stretch around the nucleus.
    v_start: f64,
    v_end: f64,
    nucleus_start: f64,
    nucleus_end: f64,
    stress: Stress,
}

#[derive(Clone, Debug)]
struct Accent {
    syl: usize,
    word: usize,
    label: ToneLabel,
    nuclear: bool,
    emphasis: bool,
}

/// A target: time, value as a fraction of the B-T interval, label.
#[derive(Clone, Debug)]
struct Target {
    t: f64,
    st: f64,
    label: ToneLabel,
    word: Option<usize>,
    syl: Option<usize>,
    nuclear: bool,
}

fn is_sonorant(s: Sym) -> bool {
    s.is_syllabic() || s.is_sonorant_consonant()
}

/// Render an utterance: the phones in time (each phrase's pause after it) and the tracks.
pub fn render(u: &Utterance, p: &Params) -> Performance {
    // 1. the timeline
    let mut phones = Vec::new();
    let mut syls: Vec<Syl> = Vec::new();
    let mut phrase_spans: Vec<(f64, f64)> = Vec::new();
    // first syllable index of each word (by utterance word index)
    let mut word_first_syl: Vec<usize> = Vec::new();
    let mut t = 0.0f64;
    for (pi, ph) in u.phrases.iter().enumerate() {
        let t0 = t;
        for w in &ph.words {
            if word_first_syl.len() <= w.index {
                word_first_syl.resize(w.index + 1, usize::MAX);
            }
            word_first_syl[w.index] = syls.len();
            for s in &w.syllables {
                let start = t;
                let syl_idx = syls.len();
                let mut spans: Vec<(Sym, f64, f64, u8)> = Vec::new(); // sym, start, end, part
                for (part, list) in [(0u8, &s.onset), (1, &s.nucleus), (2, &s.coda)] {
                    for ph in list.iter() {
                        let d = ph.duration_ms as f64;
                        phones.push(TimedPhone { phone: ph.clone(), start_ms: t, end_ms: t + d, syllable: syl_idx });
                        spans.push((ph.symbol, t, t + d, part));
                        t += d;
                    }
                }
                let nuc: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].3 == 1).collect();
                let (nucleus_start, nucleus_end, v_start, v_end) = if nuc.is_empty() {
                    (start, t, start, t)
                } else {
                    let (first, last) = (nuc[0], *nuc.last().unwrap());
                    let mut a = first;
                    while a > 0 && is_sonorant(spans[a - 1].0) {
                        a -= 1;
                    }
                    let mut b = last;
                    while b + 1 < spans.len() && is_sonorant(spans[b + 1].0) {
                        b += 1;
                    }
                    (spans[first].1, spans[last].2, spans[a].1, spans[b].2)
                };
                syls.push(Syl {
                    phrase: pi,
                    v_start,
                    v_end,
                    nucleus_start,
                    nucleus_end,
                    stress: s.stress,
                });
            }
        }
        phrase_spans.push((t0, t));
        t += ph.pause_ms as f64;
    }
    let duration = t;
    let n = track::frame_count(duration);
    if syls.is_empty() {
        return Performance {
            phones,
            f0_hz: vec![p.base_hz as f32; n],
            level_db: vec![0.0; n],
            duration_ms: duration,
            sections: vec![Section { mode: Mode::Speech, start_ms: 0.0, end_ms: duration }],
            ..Default::default()
        };
    }

    // 2. accents, phrase by phrase
    let mut given: Vec<String> = Vec::new();
    let mut accents_by_phrase: Vec<Vec<Accent>> = Vec::new();
    for ph in &u.phrases {
        let mut cands: Vec<(usize, bool)> = Vec::new(); // (word index in phrase, emphasis)
        for (k, w) in ph.words.iter().enumerate() {
            let stressed = w.syllables.iter().any(|s| s.stress.is_stressed());
            let ok = if w.emphasis {
                true
            } else if !stressed {
                false
            } else if w.function_word {
                english::function_words::keeps_stress(&w.text)
                    || (p.accent_final_strong
                        && k + 1 == ph.words.len()
                        && ph.words.len() > 1
                        && w.function_class.is_some_and(english::function_words::strong_at_phrase_end))
            } else {
                !(p.deaccent_given && given.contains(&w.text))
            };
            if ok {
                cands.push((k, w.emphasis));
            }
        }
        // an emphasised word takes the nucleus; words after it are deaccented
        if let Some(last_emph) = cands.iter().rposition(|c| c.1) {
            cands.truncate(last_emph + 1);
        }
        if cands.is_empty() {
            // no accentable word: the nucleus on the last word with a stressed syllable, or the
            // last word
            let k = ph
                .words
                .iter()
                .rposition(|w| w.syllables.iter().any(|s| s.stress.is_stressed()))
                .unwrap_or(ph.words.len().saturating_sub(1));
            if !ph.words.is_empty() {
                cands.push((k, false));
            }
        }
        let mut acc: Vec<Accent> = cands
            .iter()
            .filter(|(k, _)| !ph.words[*k].syllables.is_empty())
            .map(|&(k, emphasis)| {
                let w = &ph.words[k];
                let pick = w
                    .syllables
                    .iter()
                    .position(|s| s.stress == Stress::Primary)
                    .or_else(|| w.syllables.iter().position(|s| s.stress == Stress::Secondary))
                    .or_else(|| w.syllables.iter().position(|s| s.lexical_stress == Stress::Primary))
                    .unwrap_or(0);
                Accent { syl: word_first_syl[w.index] + pick, word: w.index, label: ToneLabel::High, nuclear: false, emphasis }
            })
            .collect();
        if p.avoid_clash {
            let mut i = 1;
            while i + 1 < acc.len() {
                if acc[i + 1].syl == acc[i].syl + 1 && !acc[i].emphasis {
                    acc.remove(i);
                } else {
                    i += 1;
                }
            }
        }
        for a in &acc {
            let w = &u.phrases[syls[a.syl].phrase].words.iter().find(|w| w.index == a.word).unwrap();
            if !w.function_word {
                given.push(w.text.clone());
            }
        }
        let last = acc.len().saturating_sub(1);
        let mut highs = 0usize;
        for (i, a) in acc.iter_mut().enumerate() {
            a.nuclear = i == last;
            a.label = if a.nuclear && ph.kind == PhraseKind::YesNoQuestion {
                ToneLabel::Low
            } else if a.emphasis {
                ToneLabel::RisingHigh
            } else if highs > 0 && p.downstep < 1.0 {
                ToneLabel::DownstepHigh
            } else {
                ToneLabel::High
            };
            if matches!(a.label, ToneLabel::High | ToneLabel::DownstepHigh | ToneLabel::RisingHigh) {
                highs += 1;
            }
        }
        accents_by_phrase.push(acc);
    }

    // 3. targets
    let e = p.expressiveness.max(0.0);
    let base_st = hz_to_st(p.base_hz);
    let mut targets: Vec<Target> = Vec::new();
    for (pi, ph) in u.phrases.iter().enumerate() {
        let (t0, _t1) = phrase_spans[pi];
        let acc = &accents_by_phrase[pi];
        let phrase_syls: Vec<usize> = (0..syls.len()).filter(|&i| syls[i].phrase == pi).collect();
        if phrase_syls.is_empty() || acc.is_empty() {
            continue;
        }
        let first_syl = phrase_syls[0];
        let last_syl = *phrase_syls.last().unwrap();
        let baseline = |t: f64| base_st - (p.declination_st_per_s * (t - t0) / 1000.0).clamp(0.0, p.declination_max_st);
        let by_accents =
            (p.range_one_accent + p.range_per_accent * acc.len().saturating_sub(1) as f64).min(p.range_scale_max).max(0.0);
        let span0 =
            p.range_st * e * by_accents * if ph.kind == PhraseKind::Exclamation { p.exclamation_range } else { 1.0 };
        let mut span = span0;
        let mut tg: Vec<Target> = Vec::new();
        let at = |s: &Syl, frac: f64| s.v_start + frac * (s.v_end - s.v_start);
        // phrase start
        if acc[0].syl != first_syl {
            let v = if acc[0].label == ToneLabel::Low { p.start_before_low } else { p.start_before_high };
            let tt = syls[first_syl].v_start;
            tg.push(Target { t: tt, st: baseline(tt) + v * span, label: ToneLabel::Start, word: None, syl: None, nuclear: false });
        }
        for a in acc {
            let s = &syls[a.syl];
            let only = first_syl == last_syl;
            let (pos_h, pos_lh) = if only {
                (0.50, 0.50)
            } else if a.syl == last_syl {
                (0.25, 0.25)
            } else if a.syl == first_syl {
                (0.85, 0.90)
            } else {
                (0.60, 0.75)
            };
            let height = if a.nuclear { p.nuclear_height } else { p.accent_height };
            match a.label {
                ToneLabel::Low => {
                    let tt = at(s, pos_h);
                    tg.push(Target { t: tt, st: baseline(tt), label: a.label, word: Some(a.word), syl: Some(a.syl), nuclear: a.nuclear });
                }
                ToneLabel::High | ToneLabel::DownstepHigh => {
                    if a.label == ToneLabel::DownstepHigh {
                        let r = p.downstep_floor * span0;
                        span = r + p.downstep * (span - r);
                    }
                    let tt = at(s, pos_h);
                    let mut h = height * span;
                    if a.nuclear && ph.kind == PhraseKind::Continuation {
                        h = h.max(p.continuation_nuclear * span0);
                    }
                    tg.push(Target { t: tt, st: baseline(tt) + h, label: a.label, word: Some(a.word), syl: Some(a.syl), nuclear: a.nuclear });
                }
                ToneLabel::RisingHigh => {
                    span = span0;
                    let th = at(s, pos_lh);
                    let tl = th - 200.0;
                    let prev = tg.last().map(|x| x.t).unwrap_or(f64::NEG_INFINITY);
                    if tl > prev + 30.0 && tl >= t0 - 50.0 {
                        tg.push(Target { t: tl, st: baseline(tl) + 0.20 * span, label: ToneLabel::Leading, word: Some(a.word), syl: Some(a.syl), nuclear: false });
                    }
                    tg.push(Target { t: th, st: baseline(th) + p.emphasis_height * span, label: a.label, word: Some(a.word), syl: Some(a.syl), nuclear: a.nuclear });
                }
                _ => {}
            }
        }
        // valleys between high accents far apart
        let mut with_valleys: Vec<Target> = Vec::new();
        for i in 0..tg.len() {
            if i > 0 {
                let (a, b) = (&tg[i - 1], &tg[i]);
                let high = |x: &Target| matches!(x.label, ToneLabel::High | ToneLabel::DownstepHigh | ToneLabel::RisingHigh);
                if high(a) && high(b) && b.t - a.t > p.valley_min_gap_ms {
                    let ha = a.st - baseline(a.t);
                    let hb = b.st - baseline(b.t);
                    let mut low = |t: f64| {
                        with_valleys.push(Target {
                            t,
                            st: baseline(t) + p.valley_dip * ha.min(hb),
                            label: ToneLabel::Valley,
                            word: None,
                            syl: None,
                            nuclear: false,
                        })
                    };
                    if p.valley_fall_ms > 0.0 && b.t - a.t >= p.valley_fall_ms + p.valley_rise_ms + 40.0 {
                        low(a.t + p.valley_fall_ms);
                        low(b.t - p.valley_rise_ms);
                    } else {
                        low(0.5 * (a.t + b.t));
                    }
                }
            }
            with_valleys.push(tg[i].clone());
        }
        let mut tg = with_valleys;
        // phrase accent and boundary tone
        let nuc = tg.iter().rev().find(|x| x.nuclear).cloned();
        let last = &syls[last_syl];
        let t_end = last.v_end;
        if let Some(nuc) = nuc {
            let tn = nuc.t;
            match ph.kind {
                PhraseKind::YesNoQuestion => {
                    if t_end - tn > 300.0 {
                        let tt = tn + 200.0;
                        tg.push(Target { t: tt, st: baseline(tt) + p.high_boundary / 1.2 * span0, label: ToneLabel::PhraseHigh, word: None, syl: None, nuclear: false });
                    }
                    let tt = t_end.max(tn + 60.0);
                    tg.push(Target { t: tt, st: baseline(tt) + p.high_boundary * span0, label: ToneLabel::BoundaryHigh, word: None, syl: None, nuclear: false });
                }
                PhraseKind::Continuation => {
                    let low = if nuc.label == ToneLabel::Low { 0.0 } else { p.continuation_low };
                    let tl = if last.v_start > tn + 60.0 { last.v_start } else { 0.5 * (tn + t_end).max(tn + 60.0) };
                    let tl = tl.max(tn + 30.0);
                    tg.push(Target { t: tl, st: baseline(tl) + low * span0, label: ToneLabel::PhraseLow, word: None, syl: None, nuclear: false });
                    let th = t_end.max(tl + 50.0);
                    tg.push(Target { t: th, st: baseline(th) + p.continuation_rise * span0, label: ToneLabel::BoundaryHigh, word: None, syl: None, nuclear: false });
                }
                _ => {
                    if t_end - tn > 300.0 {
                        let tt = tn + 200.0;
                        tg.push(Target { t: tt, st: baseline(tt), label: ToneLabel::PhraseLow, word: None, syl: None, nuclear: false });
                    }
                    let tt = t_end.max(tn + 60.0);
                    tg.push(Target { t: tt, st: baseline(tt) - p.final_low * span, label: ToneLabel::BoundaryLow, word: None, syl: None, nuclear: false });
                }
            }
        }
        // keep them in order and apart
        tg.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
        for i in 1..tg.len() {
            if tg[i].t < tg[i - 1].t + 20.0 {
                tg[i].t = tg[i - 1].t + 20.0;
            }
        }
        // a movement too fast for the time it has stops short
        for i in 1..tg.len() {
            let most = p.max_speed_st_per_s * (tg[i].t - tg[i - 1].t) / 1000.0;
            let d = tg[i].st - tg[i - 1].st;
            if d.abs() > most {
                tg[i].st = tg[i - 1].st + most.copysign(d);
            }
        }
        // A phrase that follows the one before without a pause (a comma beside a short
        // phrase) starts from where that one ended: its first targets are held to the same
        // rule, so the pitch does not jump in the middle of the voice.
        if let (Some(prev), Some(first)) = (targets.last(), tg.first()) {
            if first.t - prev.t < 100.0 {
                let mut last = (prev.t, prev.st);
                for x in tg.iter_mut() {
                    if x.t < last.0 + 20.0 {
                        x.t = last.0 + 20.0;
                    }
                    let most = p.max_speed_st_per_s * (x.t - last.0) / 1000.0;
                    let d = x.st - last.1;
                    if d.abs() <= most {
                        break;
                    }
                    x.st = last.1 + most.copysign(d);
                    last = (x.t, x.st);
                }
            }
        }
        targets.extend(tg);
    }

    // 4. the contour through the targets
    let pts: Vec<(f64, f64)> = targets.iter().map(|x| (x.t, x.st)).collect();
    let mut st = monotone_cubic(&pts, n);

    // 5. microprosody
    let m = &p.micro;
    let mut micro = vec![0.0f64; n];
    let add = |micro: &mut Vec<f64>, a: f64, b: f64, f: &dyn Fn(f64) -> f64| {
        let i0 = track::frame_at(a.max(0.0));
        let i1 = (track::frame_at(b.max(0.0)) + 1).min(n);
        for (i, v) in micro.iter_mut().enumerate().take(i1).skip(i0) {
            *v += f(track::frame_time(i));
        }
    };
    // intrinsic F0: a value at each vowel's middle, interpolated between vowels
    if m.intrinsic_st != 0.0 {
        let pts: Vec<(f64, f64)> = phones
            .iter()
            .filter(|tp| tp.phone.symbol.is_vowel())
            .map(|tp| {
                let h = match tp.phone.symbol {
                    Sym::IY | Sym::IH | Sym::UW | Sym::UH => 0.5,
                    Sym::AA | Sym::AE | Sym::AO => -0.5,
                    _ => 0.0,
                };
                (0.5 * (tp.start_ms + tp.end_ms), h * m.intrinsic_st)
            })
            .collect();
        for (v, x) in micro.iter_mut().zip(monotone_cubic(&pts, n)) {
            *v += x;
        }
    }
    for (k, tp) in phones.iter().enumerate() {
        let sym = tp.phone.symbol;
        let (a, b) = (tp.start_ms, tp.end_ms);
        let d = b - a;
        // the next phone in the same phrase (no pause between)
        let next = phones.get(k + 1).filter(|q| (q.start_ms - b).abs() < 1e-6);
        // raised after a voiceless obstruent, at the voicing onset
        if sym.is_obstruent() && !sym.is_voiced() && m.voiceless_raise_st != 0.0 {
            if let Some(q) = next.filter(|q| is_sonorant(q.phone.symbol)) {
                let onset = q.start_ms;
                let tau = m.voiceless_decay_ms.max(1.0);
                let r = m.voiceless_raise_st;
                let rise = d.min(60.0);
                add(&mut micro, onset - rise, onset + 5.0 * tau, &|t| {
                    if t < onset {
                        r * smoothstep((t - (onset - rise)) / rise)
                    } else {
                        r * (-(t - onset) / tau).exp()
                    }
                });
            }
        }
        // a dip during a voiced obstruent
        if sym.is_obstruent() && sym.is_voiced() && m.voiced_dip_st != 0.0 {
            let dip = m.voiced_dip_st;
            add(&mut micro, a - 10.0, b + 10.0, &|t| -dip * bump(t, a - 10.0, b + 10.0));
        }
    }
    for (v, mv) in st.iter_mut().zip(&micro) {
        *v += mv;
    }
    let st = track::gaussian_smooth(&st, p.smoothing_ms);
    let (lo, hi) = (hz_to_st(p.floor_hz), hz_to_st(p.ceiling_hz));
    let f0_hz: Vec<f32> = st.iter().map(|&v| st_to_hz(soft_limit(v, lo, hi, 1.5)) as f32).collect();

    // 6. loudness
    let lp = &p.loudness;
    let mut slow: Vec<(f64, f64)> = Vec::new();
    for (pi, ph) in u.phrases.iter().enumerate() {
        let (t0, t1) = phrase_spans[pi];
        if t1 <= t0 {
            continue;
        }
        let decl = |t: f64| -(lp.declination_db_per_s * (t - t0) / 1000.0).clamp(0.0, lp.declination_max_db);
        let drop = match ph.kind {
            PhraseKind::YesNoQuestion | PhraseKind::Continuation => lp.rising_drop_db,
            _ => lp.final_drop_db,
        };
        let td = (t1 - lp.final_drop_ms).max(t0 + 0.5 * (t1 - t0));
        // after a pause the phrase starts at full effort; without one it comes back up from
        // the end of the phrase before over its first 150 ms
        let run_on = slow.last().is_some_and(|&(t, _)| t0 - t < 100.0);
        slow.push((if run_on { (t0 + 150.0).min(td - 1.0) } else { t0 }, 0.0));
        slow.push((td, decl(td)));
        slow.push((t1, decl(t1) - drop));
    }
    let mut level = monotone_cubic(&slow, n);
    let mut accent_db = vec![0.0f64; syls.len()];
    for (i, s) in syls.iter().enumerate() {
        if s.stress.is_stressed() {
            accent_db[i] = lp.stress_db * e;
        }
    }
    for acc in &accents_by_phrase {
        for a in acc {
            let db = if a.emphasis {
                lp.emphasis_db
            } else if a.nuclear {
                lp.nuclear_db
            } else {
                lp.accent_db
            };
            accent_db[a.syl] = db * e;
        }
    }
    for (i, s) in syls.iter().enumerate() {
        let db = accent_db[i];
        if db == 0.0 {
            continue;
        }
        let (a, b) = (s.nucleus_start - 40.0, s.nucleus_end + 40.0);
        let i0 = track::frame_at(a.max(0.0));
        let i1 = (track::frame_at(b.max(0.0)) + 1).min(n);
        for (j, v) in level.iter_mut().enumerate().take(i1).skip(i0) {
            *v += db * plateau(track::frame_time(j), a, b, 60.0, 60.0);
        }
    }
    let level = track::gaussian_smooth(&level, lp.smoothing_ms);

    let tones = targets
        .iter()
        .map(|x| Tone {
            label: x.label,
            time_ms: x.t,
            hz: st_to_hz(x.st),
            word: x.word,
            syllable: x.syl,
            nuclear: x.nuclear,
        })
        .collect();
    Performance {
        phones,
        f0_hz,
        level_db: level.iter().map(|&v| v as f32).collect(),
        tones,
        notes: Vec::new(),
        sections: vec![Section { mode: Mode::Speech, start_ms: 0.0, end_ms: duration }],
        duration_ms: duration,
    }
}
