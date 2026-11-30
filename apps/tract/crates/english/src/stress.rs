//! A stress guess for words that went through the letter-to-sound rules, which give no stress.
//!
//! Primary stress goes, in this order of preference: before a stress-attracting suffix
//! (-tion, -ic, -ity, ...), on a stress-taking suffix (-ee, -ese, -ique, ...), else on the
//! first vowel that is not a schwa (most words the rules see are names, and English names
//! mostly have initial stress). Other full vowels two or more syllables from the primary get
//! secondary stress; the rest are unstressed. Schwas (the rules' AX) stay unstressed.

use crate::phone::{Phoneme, Sym};

/// Suffixes that put the primary stress on the syllable just before them, with the number of
/// syllables in the suffix.
const BEFORE: &[(&str, usize)] = &[
    ("ically", 3),
    ("ities", 2),
    ("ity", 2),
    ("ical", 2),
    ("ify", 2),
    ("ious", 2),
    ("ial", 2),
    ("ian", 2),
    ("ior", 2),
    ("ium", 2),
    ("tion", 1),
    ("sion", 1),
    ("cion", 1),
    ("cian", 1),
    ("tian", 1),
    ("sian", 1),
    ("cial", 1),
    ("tial", 1),
    ("cious", 1),
    ("tious", 1),
    ("xious", 1),
    ("geous", 1),
    ("gious", 1),
    ("ics", 1),
    ("ic", 1),
];

/// Suffixes that take the primary stress themselves (their last syllable).
const ON: &[&str] = &["ee", "eer", "ese", "ette", "esque", "ique", "oon", "aire", "eur"];

pub fn guess(word: &str, phs: &mut [Phoneme]) {
    let w = word.to_ascii_lowercase();
    let vowels: Vec<usize> = (0..phs.len()).filter(|&i| phs[i].sym.is_vowel()).collect();
    let n = vowels.len();
    if n == 0 {
        return;
    }
    let reduced = |p: &Phoneme| p.stress == Some(0);
    let first_full = vowels.iter().position(|&i| !reduced(&phs[i])).unwrap_or(0);
    let mut primary = first_full;
    if n > 1 {
        if let Some(&(_, s)) = BEFORE.iter().find(|(suf, _)| w.ends_with(suf)) {
            if n > s {
                primary = n - 1 - s;
            }
        } else if ON.iter().any(|suf| w.ends_with(suf)) {
            primary = n - 1;
        }
    }
    for (j, &i) in vowels.iter().enumerate() {
        let p = &mut phs[i];
        if j == primary {
            p.stress = Some(1);
        } else if p.stress == Some(0) {
            // a schwa stays a schwa
        } else if j.abs_diff(primary) >= 2 && !matches!(p.sym, Sym::IH | Sym::AH) {
            p.stress = Some(2);
        } else {
            p.stress = Some(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phone::format_phonemes;

    fn g(word: &str, phones: &str) -> String {
        let mut p = Phoneme::parse_list(phones).unwrap();
        guess(word, &mut p);
        format_phonemes(&p)
    }

    #[test]
    fn initial_stress_by_default() {
        assert_eq!(g("ultron", "AH L T R AA N"), "AH1 L T R AA0 N");
    }

    #[test]
    fn schwa_is_skipped() {
        assert_eq!(g("abet", "AH0 B EH T"), "AH0 B EH1 T");
    }

    #[test]
    fn suffix_moves_stress() {
        assert_eq!(g("plinification", "P L IH N IH F IH K EY SH AH0 N"), "P L IH0 N IH0 F IH0 K EY1 SH AH0 N");
    }
}
