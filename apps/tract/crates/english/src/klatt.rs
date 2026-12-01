//! Segment durations by Klatt's rules for American English:
//!
//!   D. H. Klatt (1979), "Synthesis by rule of segmental durations in English sentences", in
//!   B. Lindblom and S. Öhman (eds.), Frontiers of Speech Communication Research, Academic
//!   Press, 287-299; as used in MITalk: J. Allen, M. S. Hunnicutt and D. H. Klatt (1987), From
//!   Text to Speech: The MITalk System, Cambridge University Press, chapter 9.
//!
//! Each segment has an inherent duration INHDUR and a minimum MINDUR; the rules multiply a
//! percentage PRCNT, and
//!
//!   DUR = MINDUR + (INHDUR - MINDUR) * PRCNT / 100            (Klatt 1987, eq. 2)
//!
//! Sources, since neither the 1979 chapter nor the 1987 book could be read here:
//! - Rule wording: Klatt (1987), "Review of text-to-speech conversion for English", JASA
//!   82(3), 737-793, Table II (rules 1-11 as proposed in Klatt 1979a, without numbers).
//! - Rule percentages: M. Huckvale, UCL course notes "Measuring timing and rhythm" (SPSCI
//!   Experimental Phonetics, week 2), which summarise Klatt's rules with their values; the
//!   same values are in Festival's implementation of Allen et al. (1987) ch. 9
//!   (festvox/festival, src/modules/Duration/Klatt.cc), and rules 3-5 (60, 85, 80) are quoted
//!   from Allen et al. (1987) p. 93 in US patent 5,592,585.
//! - Table of INHDUR/MINDUR: see [`inherent`].
//!
//! Rule 11's +25 ms is not in any of those sources: it is the value remembered from Allen et
//! al. (1987) and is unverified (switch `aspiration` off to drop it).
//!
//! Readings where the summaries leave room:
//! - Phrases here come from punctuation and all end in a pause, so rule 2 (before a pause) and
//!   rule 3 (phrase-final) both act at every phrase end.
//! - Rule 7: MINDUR is halved for unstressed segments only; the shortening percentages apply to
//!   unstressed and secondary-stressed segments (Huckvale writes "both stressed and
//!   secondary-stressed", read as a slip for "unstressed"; Festival shortens every segment
//!   without primary stress). "Word-medial" is a syllable neither first nor last in its word.
//! - Rule 9 looks at the coda of the vowel's own syllable (an open syllable inside a word is
//!   "other", 1.0), by phoneme, so a flapped or glottalled /t/ still counts as voiceless.
//! - Rule 10 counts syllabic consonants (EL, EN) as syllabic, not as consonants.
//! - Rule 11 needs the plosive first in the onset of a stressed syllable (not after /s/).

use crate::allophones::{get, get_mut, locs, Loc};
use crate::phone::{Manner, Stress, Sym};
use crate::timing::Timing;
use crate::{Position, Word};

/// Which rules run (all by default). Rule 1, pause insertion, is the phrasing's pauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DurationRules {
    /// 2. clause-final lengthening
    pub clause_final: bool,
    /// 3. non-phrase-final shortening (and phrase-final postvocalic liquids and nasals)
    pub phrase_final: bool,
    /// 4. non-word-final shortening
    pub non_word_final: bool,
    /// 5. polysyllabic shortening
    pub polysyllabic: bool,
    /// 6. non-initial-consonant shortening
    pub non_initial_consonant: bool,
    /// 7. unstressed shortening
    pub unstressed: bool,
    /// 8. lengthening for emphasis
    pub emphasis: bool,
    /// 9. postvocalic context of vowels
    pub postvocalic: bool,
    /// 10. shortening in clusters
    pub clusters: bool,
    /// 11. lengthening due to plosive aspiration
    pub aspiration: bool,
}

impl Default for DurationRules {
    fn default() -> Self {
        DurationRules {
            clause_final: true,
            phrase_final: true,
            non_word_final: true,
            polysyllabic: true,
            non_initial_consonant: true,
            unstressed: true,
            emphasis: true,
            postvocalic: true,
            clusters: true,
            aspiration: true,
        }
    }
}

impl DurationRules {
    /// No rule: every segment gets its inherent duration.
    pub fn none() -> Self {
        DurationRules {
            clause_final: false,
            phrase_final: false,
            non_word_final: false,
            polysyllabic: false,
            non_initial_consonant: false,
            unstressed: false,
            emphasis: false,
            postvocalic: false,
            clusters: false,
            aspiration: false,
        }
    }
}

/// Rule 11's lengthening (unverified, see the module comment).
pub const ASPIRATION_LENGTHENING_MS: f32 = 25.0;

/// Inherent and minimum duration (ms) of a phone.
///
/// The phoneme values are Klatt's (1979) as given, with ARPAbet labels, in the klatter
/// synthesizer (github.com/dgomez42/klatter, src/phoneme.rs, `Ph::durations`, "Klatt (1979)
/// inherent and minimum durations in ms"). They agree with Festival's table for the same
/// rules (festvox/festival lib/klatt_durs.scm, MRPA phone names) in every consonant and in
/// AA AE AX AY EH ER IH IY OW OY; Festival has EY ("ei") 180/100 where klatter has 190/70,
/// and its MRPA names leave AH AO AW UH UW unclear. Neither source is the primary table.
///
/// Allophones without an entry of their own take their phoneme's values (aspirated stops,
/// DX and Q from /t d/, LX, AXR from ER); EL and EN take AX plus L or N, the two segments
/// they replace. A flap with /t/'s values is longer than a real flap (about 25 ms); Klatt's
/// own DX entry was not available.
pub fn inherent(sym: Sym, phoneme: Sym) -> (f32, f32) {
    use Sym::*;
    match sym {
        AA => (240.0, 100.0),
        AE => (230.0, 80.0),
        AH => (140.0, 60.0),
        AO => (240.0, 100.0),
        AW => (260.0, 100.0),
        AX => (120.0, 60.0),
        AY => (250.0, 150.0),
        EH => (150.0, 70.0),
        ER | AXR => (180.0, 80.0),
        EY => (190.0, 70.0),
        IH => (135.0, 40.0),
        IY => (155.0, 55.0),
        OW => (220.0, 80.0),
        OY => (280.0, 150.0),
        UH => (160.0, 60.0),
        UW => (210.0, 70.0),
        B => (85.0, 60.0),
        CH => (70.0, 50.0),
        D => (75.0, 50.0),
        DH => (50.0, 30.0),
        F => (100.0, 80.0),
        G => (80.0, 60.0),
        HH => (80.0, 20.0),
        JH => (70.0, 50.0),
        K | Kasp => (80.0, 60.0),
        L | LX => (80.0, 40.0),
        M => (70.0, 60.0),
        N => (60.0, 50.0),
        NG => (95.0, 60.0),
        P | Pasp => (90.0, 50.0),
        R => (80.0, 30.0),
        S => (105.0, 60.0),
        SH => (105.0, 80.0),
        T | Tasp | Q => (75.0, 50.0),
        TH => (90.0, 60.0),
        V => (60.0, 40.0),
        W => (80.0, 60.0),
        Y => (80.0, 40.0),
        Z => (75.0, 40.0),
        ZH => (70.0, 40.0),
        DX => inherent(if phoneme == D { D } else { T }, phoneme),
        EL => (120.0 + 80.0, 60.0 + 40.0),
        EN => (120.0 + 60.0, 60.0 + 50.0),
    }
}

/// The class of a postvocalic consonant for rule 9 (by phoneme, so a flapped /t/ still counts
/// as a voiceless plosive).
fn postvocalic_factor(phoneme: Sym) -> f32 {
    let voiced = phoneme.is_voiced();
    match phoneme.manner() {
        Manner::Fricative if voiced => 1.6,
        Manner::Stop if voiced => 1.2,
        Manner::Nasal => 0.85,
        Manner::Stop => 0.7,
        _ => 1.0,
    }
}

struct Ctx {
    loc: Loc,
    sym: Sym,
    phoneme: Sym,
    stress: Stress,
    syllabic: bool,
    word_initial: bool,
    /// in the last syllable of the last word of the phrase
    phrase_final_syl: bool,
    word_final_syl: bool,
    word_medial_syl: bool,
    polysyllabic: bool,
    emphasis_vowel: bool,
    /// a liquid or glide followed by a vowel in its word
    prevocalic_liquid_glide: bool,
    /// rule 9's factor from the coda of its syllable (before the phrase-medial reduction)
    postvocalic: Option<f32>,
    /// first in the onset of a stressed syllable and a voiceless plosive
    aspirating_stop: bool,
}

fn contexts(words: &[Word]) -> Vec<Ctx> {
    let ls = locs(words);
    let nw = words.len();
    let mut out = Vec::with_capacity(ls.len());
    for (k, &l) in ls.iter().enumerate() {
        let word = &words[l.w];
        let syl = &word.syllables[l.s];
        let p = get(words, l);
        let n_syl = word.syllables.len();
        let primary = word.syllables.iter().position(|s| s.stress == Stress::Primary);
        let next_in_word = ls.get(k + 1).filter(|n| n.w == l.w).map(|&n| get(words, n));
        let postvocalic = if p.symbol.is_vowel() && l.pos == Position::Nucleus {
            // the coda: a sonorant-obstruent cluster takes the obstruent's effect
            Some(match syl.coda.first() {
                None => {
                    if l.s + 1 == n_syl {
                        1.2
                    } else {
                        1.0
                    }
                }
                Some(c) => {
                    let obstruent = syl.coda.get(1).filter(|o| o.phoneme.is_obstruent());
                    match obstruent {
                        Some(o) if c.phoneme.is_sonorant_consonant() => postvocalic_factor(o.phoneme),
                        _ => postvocalic_factor(c.phoneme),
                    }
                }
            })
        } else if l.pos == Position::Coda && l.i == 0 && p.phoneme.is_sonorant_consonant() {
            syl.coda.get(1).filter(|o| o.phoneme.is_obstruent()).map(|o| postvocalic_factor(o.phoneme))
        } else {
            None
        };
        out.push(Ctx {
            loc: l,
            sym: p.symbol,
            phoneme: p.phoneme,
            stress: syl.stress,
            syllabic: p.symbol.is_syllabic(),
            word_initial: l.s == 0 && l.i == 0 && (l.pos == Position::Onset || syl.onset.is_empty()),
            phrase_final_syl: l.w + 1 == nw && l.s + 1 == n_syl,
            word_final_syl: l.s + 1 == n_syl,
            word_medial_syl: l.s > 0 && l.s + 1 < n_syl,
            polysyllabic: n_syl > 1,
            emphasis_vowel: word.emphasis && p.symbol.is_vowel() && Some(l.s) == primary.or(Some(0)),
            prevocalic_liquid_glide: matches!(p.symbol.manner(), Manner::Liquid | Manner::Glide)
                && next_in_word.is_some_and(|n| n.symbol.is_syllabic()),
            postvocalic,
            aspirating_stop: matches!(p.phoneme, Sym::P | Sym::T | Sym::K)
                && l.pos == Position::Onset
                && l.i == 0
                && syl.stress.is_stressed(),
        });
    }
    out
}

/// The duration of each phone of a phrase, in ms at rate 1, by Klatt's numbers.
pub fn durations(words: &[Word], rules: &DurationRules) -> Vec<f32> {
    durations_with(words, rules, &Timing::default(), true)
}

/// The same with a speaker's numbers; `sentence_final` says whether the phrase ends its
/// sentence (the lengthening before the pause can differ).
pub fn durations_with(words: &[Word], rules: &DurationRules, timing: &Timing, sentence_final: bool) -> Vec<f32> {
    let cx = contexts(words);
    let n = cx.len();
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let c = &cx[k];
        let (inh, mut min) = inherent(c.sym, c.phoneme);
        let mut prcnt = 1.0f32;
        let consonant = !c.syllabic;
        // 2. clause-final lengthening: the syllabic segment of the syllable before a pause
        //    and the consonants of its rhyme
        if rules.clause_final && c.phrase_final_syl && (c.syllabic || c.loc.pos == Position::Coda) {
            prcnt *= if sentence_final { timing.sentence_final } else { timing.clause_final };
        }
        // 3. non-phrase-final shortening; a phrase-final postvocalic liquid or nasal lengthens
        if rules.phrase_final {
            if c.syllabic && !c.phrase_final_syl {
                prcnt *= timing.non_phrase_final;
            }
            if c.phrase_final_syl
                && c.loc.pos == Position::Coda
                && matches!(c.sym.manner(), Manner::Liquid | Manner::Nasal)
            {
                prcnt *= 1.4;
            }
        }
        // 4. non-word-final shortening
        if rules.non_word_final && c.syllabic && !c.word_final_syl {
            prcnt *= 0.85;
        }
        // 5. polysyllabic shortening
        if rules.polysyllabic && c.syllabic && c.polysyllabic {
            prcnt *= 0.8;
        }
        // 6. non-initial-consonant shortening
        if rules.non_initial_consonant && consonant && !c.word_initial {
            prcnt *= 0.85;
        }
        // 7. unstressed shortening: unstressed segments are half again more compressible
        //    (MINDUR/2); unstressed and secondary-stressed segments are shortened
        if rules.unstressed && c.stress != Stress::Primary {
            if c.stress == Stress::Unstressed {
                min /= 2.0;
            }
            prcnt *= if c.syllabic {
                if c.word_medial_syl {
                    0.5
                } else {
                    0.7
                }
            } else if c.prevocalic_liquid_glide {
                0.1
            } else {
                0.7
            };
        }
        // 8. lengthening for emphasis
        if rules.emphasis && c.emphasis_vowel {
            prcnt *= 1.4;
        }
        // 9. postvocalic context of vowels (and of a sonorant before an obstruent); the effect
        //    is reduced away from phrase ends: PRCNT = 70 + 0.3 * PRCNT
        if rules.postvocalic {
            if let Some(f) = c.postvocalic {
                prcnt *= if c.phrase_final_syl { f } else { 0.7 + 0.3 * f };
            }
        }
        // 10. shortening in clusters (across words, not across phrases)
        if rules.clusters {
            let prev = if k > 0 { Some(&cx[k - 1]) } else { None };
            let next = cx.get(k + 1);
            if c.syllabic {
                if next.is_some_and(|x| x.syllabic) {
                    prcnt *= 1.2;
                } else if prev.is_some_and(|x| x.syllabic) {
                    prcnt *= 0.7;
                }
            } else {
                let pc = prev.is_some_and(|x| !x.syllabic);
                let nc = next.is_some_and(|x| !x.syllabic);
                if pc && nc {
                    prcnt *= 0.5;
                } else if pc || nc {
                    prcnt *= 0.7;
                }
            }
        }
        let mut dur = min + (inh - min) * prcnt;
        // 11. lengthening due to plosive aspiration: a stressed vowel or sonorant right after
        //     an aspirated voiceless plosive
        if rules.aspiration && k > 0 && cx[k - 1].aspirating_stop && cx[k - 1].loc.w == c.loc.w {
            let sonorant = c.syllabic || c.phoneme.is_sonorant_consonant();
            if sonorant && c.stress.is_stressed() {
                dur += ASPIRATION_LENGTHENING_MS;
            }
        }
        out.push(dur);
    }
    out
}

/// Set every phone's duration in a phrase.
pub fn apply(words: &mut [Word], rules: &DurationRules, rate: f32) {
    apply_with(words, rules, rate, &Timing::default(), true)
}

pub fn apply_with(words: &mut [Word], rules: &DurationRules, rate: f32, timing: &Timing, sentence_final: bool) {
    let d = durations_with(words, rules, timing, sentence_final);
    let ls = locs(words);
    for (l, dur) in ls.into_iter().zip(d) {
        get_mut(words, l).duration_ms = dur / rate;
    }
}
