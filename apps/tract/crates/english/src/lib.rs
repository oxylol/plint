//! English text front end for the tract voice: American English (General American) from text
//! to an [`Utterance`] of phrases, words, syllables and phones, each phone with its allophone
//! symbol, IPA, stress, word, function-word mark and a Klatt duration.
//!
//! ```
//! let u = english::analyse("Got it? I'll be there at 3:45.");
//! for p in u.phones() {
//!     print!("{}:{:.0} ", p.ipa(), p.duration_ms);
//! }
//! ```
//!
//! Stages: [`normalize`] (numbers, abbreviations, symbols, acronyms, punctuation) →
//! [`phrase`] (phrases at punctuation, with a kind and a pause) → [`lexicon`] (CMUdict,
//! possessives and plurals by rule, the NRL letter-to-sound rules in [`nrl`] with a
//! [`stress`] guess) → [`function_words`] (marked, weak forms) → [`syllable`] (maximal onset;
//! hyphenated lyrics) → [`allophones`] → [`klatt`] durations.

pub mod allophones;
pub mod function_words;
pub mod klatt;
pub mod lexicon;
pub mod normalize;
pub mod nrl;
pub mod numbers;
pub mod phone;
pub mod phrase;
pub mod stress;
pub mod syllable;
pub mod timing;

use std::fmt;

pub use allophones::AllophoneRules;
pub use klatt::DurationRules;
pub use lexicon::Source;
pub use normalize::{Break, Hyphens};
pub use phone::{Manner, Phoneme, Place, Stress, Sym};
pub use phrase::PhraseKind;
pub use timing::Timing;

/// Where a phone sits in its syllable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Onset,
    Nucleus,
    Coda,
}

/// One phone of the utterance.
#[derive(Clone, Debug, PartialEq)]
pub struct Phone {
    /// The phone as spoken: an ARPAbet phoneme or an allophone (DX, Q, LX, EL, EN, AX, AXR,
    /// P_h, T_h, K_h).
    pub symbol: Sym,
    /// The phoneme it realises (CMUdict ARPAbet, no stress digit).
    pub phoneme: Sym,
    /// The stress of its syllable in this utterance.
    pub stress: Stress,
    /// Index of its word in the utterance (counting through all phrases).
    pub word: usize,
    /// Its word is a function word.
    pub function_word: bool,
    pub position: Position,
    /// Duration from the Klatt rules, in ms, after the speaking rate.
    pub duration_ms: f32,
}

impl Phone {
    pub fn ipa(&self) -> &'static str {
        self.symbol.ipa()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Syllable {
    pub onset: Vec<Phone>,
    pub nucleus: Vec<Phone>,
    pub coda: Vec<Phone>,
    /// Stress in this utterance (function words lose theirs).
    pub stress: Stress,
    /// Stress in the pronunciation used (the dictionary's, or 0 in a weak form).
    pub lexical_stress: Stress,
    /// The user's text for this syllable when the word was hyphenated ("mor" in "to-mor-row").
    pub lyric: Option<String>,
}

impl Syllable {
    pub fn phones(&self) -> impl Iterator<Item = &Phone> {
        self.onset.iter().chain(&self.nucleus).chain(&self.coda)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// The spelling pronounced (lower case: "five", "fbi", "don't", "tomorrow").
    pub text: String,
    /// The text it came from ("$5", "FBI", "Don't", "to-mor-row").
    pub source: String,
    /// Index in the utterance.
    pub index: usize,
    pub function_word: bool,
    pub function_class: Option<function_words::Class>,
    /// The weak form was used.
    pub weak: bool,
    pub emphasis: bool,
    pub pronunciation: Source,
    pub syllables: Vec<Syllable>,
}

impl Word {
    pub fn phones(&self) -> impl Iterator<Item = &Phone> {
        self.syllables.iter().flat_map(|s| s.phones())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Phrase {
    pub kind: PhraseKind,
    /// The punctuation that ended it (`None` at the end of a text without any).
    pub end: Option<Break>,
    /// Pause after the phrase, in ms, after the speaking rate.
    pub pause_ms: f32,
    pub words: Vec<Word>,
}

impl Phrase {
    pub fn phones(&self) -> impl Iterator<Item = &Phone> {
        self.words.iter().flat_map(|w| w.phones())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Utterance {
    pub text: String,
    pub phrases: Vec<Phrase>,
}

impl Utterance {
    pub fn words(&self) -> impl Iterator<Item = &Word> {
        self.phrases.iter().flat_map(|p| p.words.iter())
    }
    pub fn phones(&self) -> impl Iterator<Item = &Phone> {
        self.phrases.iter().flat_map(|p| p.phones())
    }
    pub fn syllables(&self) -> impl Iterator<Item = &Syllable> {
        self.words().flat_map(|w| w.syllables.iter())
    }
    /// Total duration in ms, pauses included.
    pub fn duration_ms(&self) -> f32 {
        self.phrases.iter().map(|p| p.phones().map(|x| x.duration_ms).sum::<f32>() + p.pause_ms).sum()
    }
}

/// Settings. `Options::default()` is the full analysis at the normal rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// Speaking rate: 1 is Klatt's normal rate, 1.25 is 25% faster (durations and pauses / rate).
    pub rate: f32,
    pub hyphens: Hyphens,
    /// Function words take their weak forms.
    pub weak_forms: bool,
    pub allophones: AllophoneRules,
    pub durations: DurationRules,
    /// The speaker's numbers for the pauses and the duration rules (Klatt's by default).
    pub timing: Timing,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            rate: 1.0,
            hyphens: Hyphens::Auto,
            weak_forms: true,
            allophones: AllophoneRules::default(),
            durations: DurationRules::default(),
            timing: Timing::default(),
        }
    }
}

/// Analyse a text with the default options.
pub fn analyse(text: &str) -> Utterance {
    analyse_with(text, &Options::default())
}

/// Analyse a text.
pub fn analyse_with(text: &str, opts: &Options) -> Utterance {
    let items = normalize::normalize(text, opts.hyphens);
    let raw = phrase::group_with(&items, &opts.timing);
    let rate = if opts.rate > 0.0 { opts.rate } else { 1.0 };
    let mut index = 0;
    let mut phrases = Vec::with_capacity(raw.len());
    for rp in &raw {
        let mut words = pronounce_phrase(&rp.words, opts, &mut index);
        allophones::apply(&mut words, &opts.allophones);
        klatt::apply_with(&mut words, &opts.durations, rate, &opts.timing, rp.kind != PhraseKind::Continuation);
        phrases.push(Phrase { kind: rp.kind, end: rp.end, pause_ms: rp.pause_ms / rate, words });
    }
    // a comma beside a short phrase
    let t = &opts.timing;
    if t.short_phrase_syllables > 0 {
        let syllables: Vec<usize> = phrases.iter().map(|p| p.words.iter().map(|w| w.syllables.len()).sum()).collect();
        for i in 0..phrases.len().saturating_sub(1) {
            let comma = matches!(phrases[i].end, Some(Break::Comma));
            if comma && syllables[i].min(syllables[i + 1]) < t.short_phrase_syllables {
                phrases[i].pause_ms = t.short_comma_ms / rate;
            }
        }
    }
    Utterance { text: text.to_string(), phrases }
}

/// The words' pronunciations before any allophone rule.
struct Base {
    syls: Vec<syllable::SylPhonemes>,
    source: Source,
    lyric: Option<Vec<String>>,
}

fn base_pronunciation(w: &normalize::NWord) -> Base {
    if w.spell {
        let mut p = lexicon::spell(&w.text);
        if w.plural_s {
            p.extend(Phoneme::parse_list("Z").unwrap());
        }
        return Base { syls: syllable::syllabify(&p), source: Source::Spelled, lyric: None };
    }
    if let Some(parts) = &w.syllables {
        let cands = lexicon::candidates(&w.text);
        let source = cands.first().map(|c| c.source).unwrap_or(Source::LetterToSound);
        let variants: Vec<Vec<Phoneme>> = cands.into_iter().map(|c| c.phonemes).collect();
        let syls = syllable::fit_lyric(&variants, parts);
        return Base { syls, source, lyric: Some(parts.clone()) };
    }
    let p = lexicon::pronounce(&w.text);
    Base { syls: syllable::syllabify(&p.phonemes), source: p.source, lyric: None }
}

fn pronounce_phrase(nwords: &[normalize::NWord], opts: &Options, index: &mut usize) -> Vec<Word> {
    let bases: Vec<Base> = nwords.iter().map(base_pronunciation).collect();
    let n = nwords.len();
    let mut out = Vec::with_capacity(n);
    for (i, (w, base)) in nwords.iter().zip(bases).enumerate() {
        let next = nwords.get(i + 1);
        let class = if w.spell {
            None
        } else {
            function_words::class_in_context(&w.text, next.map(|n| n.text.as_str()))
        };
        let function_word = class.is_some();
        let phrase_final = next.is_none();
        let keep_strong = w.emphasis
            || w.syllables.is_some()
            || (phrase_final && class.is_some_and(function_words::strong_at_phrase_end));
        let mut syls = base.syls;
        let mut source = base.source;
        let mut weak = false;
        if function_word && opts.weak_forms && !keep_strong {
            let ctx = match next {
                Some(n) => function_words::Next { word: &n.text, starts_with_vowel: out_first_is_vowel(n) },
                None => function_words::Next { word: "", starts_with_vowel: false },
            };
            if let Some(p) = function_words::weak_form(&w.text, &ctx) {
                syls = syllable::syllabify(&p);
                source = Source::WeakForm;
                weak = true;
            }
        }
        // Monosyllabic function words are unstressed in running speech, unless they keep a
        // strong form here (emphasis, a preposition or auxiliary ending the phrase) or are
        // words that keep their stress (wh-words, negatives, demonstratives).
        // have/has/had/do/does/did are often main verbs ("I have a car", "I did it"): only
        // destressed when their weak form applies.
        let main_verb_like = matches!(w.text.as_str(), "have" | "has" | "had" | "do" | "does" | "did");
        let demote = function_word
            && syls.len() == 1
            && !keep_strong
            && !function_words::keeps_stress(&w.text)
            && (weak || !main_verb_like);
        let syllables = syls
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let lexical = Stress::from_digit(s.stress());
                let stress = if demote { Stress::Unstressed } else { lexical };
                let mk = |p: &Phoneme, position: Position| make_phone(p, stress, *index, function_word, position);
                Syllable {
                    onset: s.onset.iter().map(|p| mk(p, Position::Onset)).collect(),
                    nucleus: s.nucleus.iter().map(|p| mk(p, Position::Nucleus)).collect(),
                    coda: s.coda.iter().map(|p| mk(p, Position::Coda)).collect(),
                    stress,
                    lexical_stress: lexical,
                    lyric: base.lyric.as_ref().and_then(|l| l.get(k).cloned()),
                }
            })
            .collect();
        out.push(Word {
            text: w.text.clone(),
            source: w.source.clone(),
            index: *index,
            function_word,
            function_class: class,
            weak,
            emphasis: w.emphasis,
            pronunciation: source,
            syllables,
        });
        *index += 1;
    }
    out
}

/// Does a word's pronunciation start with a vowel? (For "the apple", "to eat".)
fn out_first_is_vowel(w: &normalize::NWord) -> bool {
    let p = if w.spell {
        lexicon::spell(&w.text)
    } else {
        lexicon::pronounce(&w.text).phonemes
    };
    p.first().is_some_and(|x| x.sym.is_vowel())
}

/// A phone from a phoneme: unstressed AH and ER are written AX and AXR.
fn make_phone(p: &Phoneme, stress: Stress, word: usize, function_word: bool, position: Position) -> Phone {
    let symbol = match (p.sym, p.stress) {
        (Sym::AH, Some(0)) => Sym::AX,
        (Sym::ER, Some(0)) => Sym::AXR,
        (s, _) => s,
    };
    Phone { symbol, phoneme: p.sym, stress, word, function_word, position, duration_ms: 0.0 }
}

impl fmt::Display for Utterance {
    /// One line per phrase: its kind and pause, then each word as syllables of
    /// `symbol(duration)` with stress marks.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for p in &self.phrases {
            writeln!(f, "[{:?}, pause {:.0} ms]", p.kind, p.pause_ms)?;
            for w in &p.words {
                let mark = if w.weak {
                    " weak"
                } else if w.function_word {
                    " function"
                } else {
                    ""
                };
                let emph = if w.emphasis { " emphasis" } else { "" };
                write!(f, "  {:<14} {:?}{}{}:", w.text, w.pronunciation, mark, emph)?;
                for s in &w.syllables {
                    let st = match s.stress {
                        Stress::Primary => "ˈ",
                        Stress::Secondary => "ˌ",
                        Stress::Unstressed => "",
                    };
                    write!(f, " {st}")?;
                    if let Some(l) = &s.lyric {
                        write!(f, "<{l}>")?;
                    }
                    let parts: Vec<String> =
                        s.phones().map(|x| format!("{}({:.0})", x.symbol, x.duration_ms)).collect();
                    write!(f, "{}", parts.join(" "))?;
                    write!(f, " .")?;
                }
                let ipa: String = w
                    .syllables
                    .iter()
                    .map(|s| {
                        let st = match s.stress {
                            Stress::Primary => "ˈ",
                            Stress::Secondary => "ˌ",
                            Stress::Unstressed => "",
                        };
                        format!("{st}{}", s.phones().map(|x| x.ipa()).collect::<String>())
                    })
                    .collect::<Vec<_>>()
                    .join(".");
                writeln!(f, "  /{ipa}/")?;
            }
        }
        Ok(())
    }
}
