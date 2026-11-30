//! American English allophones by rule, each switchable. Applied to one phrase at a time, in
//! this order:
//!
//! 1. syllabic n and l: CMUdict's AH0 N / AH0 L after an alveolar, in one syllable, become EN /
//!    EL ("button", "little", "hidden"; not "lemon", not "national"'s first n).
//! 2. glottal stop: /t/ before a syllabic n becomes Q ("button", "mountain").
//! 3. flapping: /t/ and /d/ between a stressed and an unstressed vowel become DX, also across
//!    words in the phrase ("city", "body", "got it"), and after a stressed vowel + r ("party").
//!    Not before a stressed vowel ("attack"), not before a syllabic n ("button").
//! 4. aspiration: /p t k/ first in the onset of a stressed syllable become P_h T_h K_h ("pin",
//!    "attack"); not after /s/ ("spin", "stop", "mistake"), not in unstressed syllables.
//! 5. dark l: /l/ in a coda becomes LX ("feel", "milk"); onset /l/ stays clear ("leaf").

use crate::phone::{Manner, Place, Stress, Sym};
use crate::{Phone, Position, Word};

/// Which allophone rules run (all by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllophoneRules {
    pub syllabic: bool,
    pub glottal: bool,
    pub flapping: bool,
    pub aspiration: bool,
    pub dark_l: bool,
}

impl Default for AllophoneRules {
    fn default() -> Self {
        AllophoneRules { syllabic: true, glottal: true, flapping: true, aspiration: true, dark_l: true }
    }
}

impl AllophoneRules {
    pub fn none() -> Self {
        AllophoneRules { syllabic: false, glottal: false, flapping: false, aspiration: false, dark_l: false }
    }
}

/// A phone's place in the phrase: word, syllable, part, index.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loc {
    pub w: usize,
    pub s: usize,
    pub pos: Position,
    pub i: usize,
}

pub(crate) fn locs(words: &[Word]) -> Vec<Loc> {
    let mut v = Vec::new();
    for (w, word) in words.iter().enumerate() {
        for (s, syl) in word.syllables.iter().enumerate() {
            for (pos, part) in
                [(Position::Onset, &syl.onset), (Position::Nucleus, &syl.nucleus), (Position::Coda, &syl.coda)]
            {
                for i in 0..part.len() {
                    v.push(Loc { w, s, pos, i });
                }
            }
        }
    }
    v
}

pub(crate) fn get(words: &[Word], l: Loc) -> &Phone {
    let syl = &words[l.w].syllables[l.s];
    match l.pos {
        Position::Onset => &syl.onset[l.i],
        Position::Nucleus => &syl.nucleus[l.i],
        Position::Coda => &syl.coda[l.i],
    }
}

pub(crate) fn get_mut(words: &mut [Word], l: Loc) -> &mut Phone {
    let syl = &mut words[l.w].syllables[l.s];
    match l.pos {
        Position::Onset => &mut syl.onset[l.i],
        Position::Nucleus => &mut syl.nucleus[l.i],
        Position::Coda => &mut syl.coda[l.i],
    }
}

pub fn apply(words: &mut [Word], rules: &AllophoneRules) {
    if rules.syllabic {
        syllabic(words);
    }
    let ls = locs(words);
    if rules.glottal {
        for k in 0..ls.len() {
            let p = get(words, ls[k]);
            let next_en = ls.get(k + 1).is_some_and(|&n| n.w == ls[k].w && get(words, n).symbol == Sym::EN);
            if p.symbol == Sym::T && next_en {
                get_mut(words, ls[k]).symbol = Sym::Q;
            }
        }
    }
    if rules.flapping {
        let mut flap = Vec::new();
        for k in 1..ls.len() {
            let p = get(words, ls[k]);
            if !matches!(p.symbol, Sym::T | Sym::D) {
                continue;
            }
            let Some(&n) = ls.get(k + 1) else { continue };
            let next = get(words, n);
            let next_ok = (next.symbol.is_vowel() || next.symbol == Sym::EL) && next.stress == Stress::Unstressed;
            let prev = get(words, ls[k - 1]);
            let stressed = |x: &Phone| x.symbol.is_vowel() && x.stress.is_stressed();
            let prev_ok = stressed(prev)
                || (prev.phoneme == Sym::R && k >= 2 && stressed(get(words, ls[k - 2])));
            if next_ok && prev_ok {
                flap.push(ls[k]);
            }
        }
        for l in flap {
            get_mut(words, l).symbol = Sym::DX;
        }
    }
    if rules.aspiration {
        for &l in &ls {
            let stressed = words[l.w].syllables[l.s].stress.is_stressed();
            let p = get_mut(words, l);
            if l.pos == Position::Onset && l.i == 0 && stressed {
                p.symbol = match p.symbol {
                    Sym::P => Sym::Pasp,
                    Sym::T => Sym::Tasp,
                    Sym::K => Sym::Kasp,
                    s => s,
                };
            }
        }
    }
    if rules.dark_l {
        for &l in &ls {
            let p = get_mut(words, l);
            if l.pos == Position::Coda && p.symbol == Sym::L {
                p.symbol = Sym::LX;
            }
        }
    }
}

/// AH0 N / AH0 L in one syllable after an alveolar consonant of the same word → EN / EL.
fn syllabic(words: &mut [Word]) {
    for word in words.iter_mut() {
        for s in 0..word.syllables.len() {
            let (before, rest) = word.syllables.split_at_mut(s);
            let syl = &mut rest[0];
            if syl.nucleus.len() != 1 || syl.nucleus[0].symbol != Sym::AX {
                continue;
            }
            let Some(first_coda) = syl.coda.first() else { continue };
            let target = match first_coda.symbol {
                Sym::N => Sym::EN,
                Sym::L => Sym::EL,
                _ => continue,
            };
            let prev = match syl.onset.last() {
                Some(p) => Some(p),
                None => before.last().and_then(|b| b.coda.last()),
            };
            let Some(prev) = prev else { continue };
            let alveolar = prev.symbol.place() == Some(Place::Alveolar)
                && prev.symbol.manner() != Manner::Liquid
                || prev.phoneme == Sym::L && target == Sym::EN;
            // not after the same sound ("cannon" keeps its schwa), not after r
            let same = (target == Sym::EN && prev.phoneme == Sym::N) || (target == Sym::EL && prev.phoneme == Sym::L);
            if !alveolar || same || prev.phoneme == Sym::R {
                continue;
            }
            let consonant = syl.coda.remove(0);
            let nucleus = &mut syl.nucleus[0];
            nucleus.symbol = target;
            nucleus.phoneme = consonant.phoneme;
        }
    }
}
