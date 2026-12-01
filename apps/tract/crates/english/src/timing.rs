//! The numbers of the timing rules that belong to a speaker rather than to English: how long
//! he pauses, where he pauses without a comma, and how much he draws out the end of a phrase.
//!
//! [`Timing::default()`] is Klatt's rules as published and this crate's first pause table: it
//! is what songs and the tests of the rules use. A speaker's own numbers come with the caller
//! (`prosody::speech::Params::timing` holds Ultron's, measured from recordings:
//! `crates/prosody/MANNER.md`).

use crate::normalize::Break;

#[derive(Clone, Debug, PartialEq)]
pub struct Timing {
    /// Pause after a comma or a parenthesis, ms at rate 1 (Klatt's rule 1: 200).
    pub comma_ms: f32,
    pub dash_ms: f32,
    /// After a colon or a semicolon.
    pub colon_ms: f32,
    /// After a hesitating "..." inside a sentence, and one that ends it.
    pub ellipsis_ms: f32,
    pub final_ellipsis_ms: f32,
    /// After a sentence: full stop (or no mark at all), question mark, exclamation mark.
    pub period_ms: f32,
    pub question_ms: f32,
    pub exclamation_ms: f32,
    /// Klatt's rule 2, clause-final lengthening: the vowel and the rhyme's consonants of the
    /// syllable before a pause (1.4), at a break inside a sentence and at its end.
    pub clause_final: f32,
    pub sentence_final: f32,
    /// Klatt's rule 3: vowels not in a phrase-final syllable are shortened (0.6).
    pub non_phrase_final: f32,
    /// A comma with a phrase of fewer syllables than this on either side gets
    /// `short_comma_ms` instead of `comma_ms`: a short phrase is run on to its neighbour
    /// ("I had strings, but now I am free"). 0 turns it off.
    pub short_phrase_syllables: usize,
    pub short_comma_ms: f32,
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            comma_ms: 200.0,
            dash_ms: 300.0,
            colon_ms: 350.0,
            ellipsis_ms: 500.0,
            final_ellipsis_ms: 700.0,
            period_ms: 600.0,
            question_ms: 600.0,
            exclamation_ms: 600.0,
            clause_final: 1.4,
            sentence_final: 1.4,
            non_phrase_final: 0.6,
            short_phrase_syllables: 0,
            short_comma_ms: 0.0,
        }
    }
}

impl Timing {
    /// Pause after a break, in ms at rate 1.
    pub fn pause_ms(&self, b: Option<Break>, sentence_final: bool) -> f32 {
        match b {
            Some(Break::Comma) | Some(Break::Paren) => self.comma_ms,
            Some(Break::Dash) => self.dash_ms,
            Some(Break::Colon) | Some(Break::Semicolon) => self.colon_ms,
            Some(Break::Ellipsis) if sentence_final => self.final_ellipsis_ms,
            Some(Break::Ellipsis) => self.ellipsis_ms,
            Some(Break::Question) => self.question_ms,
            Some(Break::Exclamation) => self.exclamation_ms,
            Some(Break::Period) | None => self.period_ms,
        }
    }

    /// Set one value by name (for experiments).
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let v: f32 = value.parse().map_err(|_| format!("{key}: {value} is not a number"))?;
        match key {
            "comma_ms" => self.comma_ms = v,
            "dash_ms" => self.dash_ms = v,
            "colon_ms" => self.colon_ms = v,
            "ellipsis_ms" => self.ellipsis_ms = v,
            "final_ellipsis_ms" => self.final_ellipsis_ms = v,
            "period_ms" => self.period_ms = v,
            "question_ms" => self.question_ms = v,
            "exclamation_ms" => self.exclamation_ms = v,
            "clause_final" => self.clause_final = v,
            "sentence_final" => self.sentence_final = v,
            "non_phrase_final" => self.non_phrase_final = v,
            "short_phrase_syllables" => self.short_phrase_syllables = v.max(0.0) as usize,
            "short_comma_ms" => self.short_comma_ms = v,
            _ => return Err(format!("no timing setting called {key}")),
        }
        Ok(())
    }
}
