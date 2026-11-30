//! Pronunciation: CMUdict first, then possessives, plurals and clitics of dictionary words by
//! rule, then the NRL letter-to-sound rules with a stress guess.

use crate::nrl;
use crate::phone::{Phoneme, Sym};
use crate::stress;
use std::collections::HashMap;
use std::sync::OnceLock;

/// CMUdict (github.com/cmusphinx/cmudict, cmudict.dict at commit 74790861, 2025-10-24),
/// licence in lexicon/LICENSE.
static CMUDICT: &str = include_str!("../lexicon/cmudict.dict");

/// Homographs where CMUdict's first entry is not the most common reading: the reading listed
/// here is moved to the front. Only the common reading, nothing smarter.
const PREFERRED: &[(&str, &str)] = &[
    ("live", "L IH1 V"),
    ("read", "R IY1 D"),
    ("lead", "L IY1 D"),
    ("wind", "W IH1 N D"),
    ("use", "Y UW1 Z"),
    ("wound", "W UW1 N D"),
    ("bass", "B EY1 S"),
    ("record", "R EH1 K ER0 D"),
];

/// Where a word's pronunciation came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// CMUdict as it stands.
    Dictionary,
    /// A dictionary word plus a possessive, plural or clitic ending by rule.
    Morphology,
    /// NRL letter-to-sound rules and a stress guess.
    LetterToSound,
    /// Spelled out letter by letter (an acronym).
    Spelled,
    /// A weak form of a function word, from this crate's table.
    WeakForm,
}

pub struct Lexicon {
    map: HashMap<&'static str, Vec<&'static str>>,
}

impl Lexicon {
    fn load() -> Lexicon {
        let mut map: HashMap<&'static str, Vec<&'static str>> = HashMap::with_capacity(130_000);
        for line in CMUDICT.lines() {
            let line = line.split(" #").next().unwrap_or("").trim_end();
            let Some((head, phones)) = line.split_once(' ') else { continue };
            let word = match head.find('(') {
                Some(i) => &head[..i],
                None => head,
            };
            map.entry(word).or_default().push(phones.trim());
        }
        for (word, preferred) in PREFERRED {
            if let Some(v) = map.get_mut(word) {
                if let Some(i) = v.iter().position(|p| p == preferred) {
                    let p = v.remove(i);
                    v.insert(0, p);
                }
            }
        }
        Lexicon { map }
    }

    /// The pronunciations of a (lower-case) word, most common first.
    pub fn variants(&self, word: &str) -> Option<Vec<Vec<Phoneme>>> {
        let v = self.map.get(word)?;
        Some(v.iter().filter_map(|p| Phoneme::parse_list(p)).collect())
    }

    pub fn first(&self, word: &str) -> Option<Vec<Phoneme>> {
        self.variants(word)?.into_iter().next()
    }

    pub fn contains(&self, word: &str) -> bool {
        self.map.contains_key(word)
    }

    /// Every headword with its raw pronunciations (for measuring the letter-to-sound rules).
    pub fn entries(&self) -> impl Iterator<Item = (&'static str, &Vec<&'static str>)> {
        self.map.iter().map(|(k, v)| (*k, v))
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// The dictionary, parsed on first use.
pub fn lexicon() -> &'static Lexicon {
    static L: OnceLock<Lexicon> = OnceLock::new();
    L.get_or_init(Lexicon::load)
}

/// A pronunciation and where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Pron {
    pub phonemes: Vec<Phoneme>,
    pub source: Source,
}

fn ph(s: &str) -> Vec<Phoneme> {
    Phoneme::parse_list(s).expect("bad built-in pronunciation")
}

/// The ending -s / 's after a stem: /ɪz/ after sibilants, /s/ after other voiceless sounds,
/// /z/ elsewhere.
fn s_ending(stem: &[Phoneme]) -> Vec<Phoneme> {
    use Sym::*;
    match stem.last().map(|p| p.sym) {
        Some(S | Z | SH | ZH | CH | JH) => ph("IH0 Z"),
        Some(P | T | K | F | TH) => ph("S"),
        _ => ph("Z"),
    }
}

fn ends_in_vowel(stem: &[Phoneme]) -> bool {
    stem.last().is_some_and(|p| p.sym.is_vowel())
}

/// Possessives, plurals and clitics ('ll 'd 've 're 'm) of dictionary words.
pub fn morphology(word: &str) -> Option<Vec<Phoneme>> {
    let lex = lexicon();
    let dict = |w: &str| lex.first(w);
    let join = |mut a: Vec<Phoneme>, b: Vec<Phoneme>| {
        a.extend(b);
        a
    };
    if let Some(stem) = word.strip_suffix("'s") {
        let base = dict(stem).or_else(|| plural(stem))?;
        let end = s_ending(&base);
        return Some(join(base, end));
    }
    if let Some(stem) = word.strip_suffix('\'') {
        // plural possessive ("dogs'"): nothing is added to the plural
        if stem.ends_with('s') {
            return dict(stem).or_else(|| plural(stem));
        }
    }
    for (clitic, after_vowel, after_consonant) in [
        ("'ll", "L", "AH0 L"),
        ("'d", "D", "AH0 D"),
        ("'ve", "V", "AH0 V"),
        ("'re", "ER0", "ER0"),
        ("'m", "M", "AH0 M"),
    ] {
        if let Some(stem) = word.strip_suffix(clitic) {
            let base = dict(stem)?;
            let end = if ends_in_vowel(&base) { after_vowel } else { after_consonant };
            return Some(join(base, ph(end)));
        }
    }
    plural(word)
}

/// The plural (or third person) -s, -es, -ies of a dictionary word.
fn plural(word: &str) -> Option<Vec<Phoneme>> {
    let lex = lexicon();
    if word.len() < 3 || !word.ends_with('s') || word.ends_with("ss") {
        return None;
    }
    if let Some(stem) = word.strip_suffix("ies") {
        if let Some(base) = lex.first(&format!("{stem}y")) {
            return Some([base, ph("Z")].concat());
        }
    }
    if let Some(stem) = word.strip_suffix("es") {
        if ["s", "x", "z", "ch", "sh"].iter().any(|e| stem.ends_with(e)) {
            if let Some(base) = lex.first(stem) {
                return Some([base, ph("IH0 Z")].concat());
            }
        }
        if stem.ends_with('o') {
            if let Some(base) = lex.first(stem) {
                return Some([base, ph("Z")].concat());
            }
        }
    }
    let stem = &word[..word.len() - 1];
    let base = lex.first(stem)?;
    let end = s_ending(&base);
    Some([base, end].concat())
}

/// Letter names, as CMUdict gives them for the single letters.
pub fn letter_name(c: char) -> Option<Vec<Phoneme>> {
    let s = match c.to_ascii_lowercase() {
        'a' => "EY1",
        'b' => "B IY1",
        'c' => "S IY1",
        'd' => "D IY1",
        'e' => "IY1",
        'f' => "EH1 F",
        'g' => "JH IY1",
        'h' => "EY1 CH",
        'i' => "AY1",
        'j' => "JH EY1",
        'k' => "K EY1",
        'l' => "EH1 L",
        'm' => "EH1 M",
        'n' => "EH1 N",
        'o' => "OW1",
        'p' => "P IY1",
        'q' => "K Y UW1",
        'r' => "AA1 R",
        's' => "EH1 S",
        't' => "T IY1",
        'u' => "Y UW1",
        'v' => "V IY1",
        'w' => "D AH1 B AH0 L Y UW0",
        'x' => "EH1 K S",
        'y' => "W AY1",
        'z' => "Z IY1",
        _ => return None,
    };
    Some(ph(s))
}

/// A word spelled letter by letter, as one word: the last letter carries the primary stress
/// and the others secondary, as CMUdict writes acronyms ("usa" Y UW2 EH2 S EY1).
pub fn spell(letters: &str) -> Vec<Phoneme> {
    let names: Vec<Vec<Phoneme>> = letters.chars().filter_map(letter_name).collect();
    let n = names.len();
    let mut out = Vec::new();
    for (i, mut name) in names.into_iter().enumerate() {
        if i + 1 < n {
            for p in name.iter_mut() {
                if p.stress == Some(1) {
                    p.stress = Some(2);
                }
            }
        }
        out.extend(name);
    }
    out
}

/// Letter-to-sound with a stress guess (the fallback for words not in the dictionary).
///
/// After the NRL rules, a consonant repeated by a doubled letter ("zachmann" N N, "butter"
/// T T) is said once: the report's rules collapse only LL, SS and GG themselves. This step is
/// this crate's, outside the port in [`nrl`]; [`letter_to_sound_rules_only`] skips it.
pub fn letter_to_sound(word: &str) -> Vec<Phoneme> {
    let mut phs = nrl::letter_to_sound(word);
    phs.dedup_by(|b, a| a.sym == b.sym && a.sym.is_consonant());
    stress::guess(word, &mut phs);
    phs
}

/// The NRL rules and the stress guess alone, without merging doubled consonants.
pub fn letter_to_sound_rules_only(word: &str) -> Vec<Phoneme> {
    let mut phs = nrl::letter_to_sound(word);
    stress::guess(word, &mut phs);
    phs
}

/// A word's pronunciation: dictionary, then morphology, then letter-to-sound. A word the rules
/// give no vowel at all ("pfft") is spelled out.
pub fn pronounce(word: &str) -> Pron {
    let lex = lexicon();
    if let Some(p) = lex.first(word) {
        return Pron { phonemes: p, source: Source::Dictionary };
    }
    if let Some(p) = morphology(word) {
        return Pron { phonemes: p, source: Source::Morphology };
    }
    let p = letter_to_sound(word);
    if p.iter().any(|x| x.sym.is_vowel()) {
        return Pron { phonemes: p, source: Source::LetterToSound };
    }
    Pron { phonemes: spell(word), source: Source::Spelled }
}

/// All candidate pronunciations of a word (dictionary variants, else the single rule-based
/// one), most common first. Used to find a variant with a given number of syllables.
pub fn candidates(word: &str) -> Vec<Pron> {
    match lexicon().variants(word) {
        Some(v) if !v.is_empty() => {
            v.into_iter().map(|p| Pron { phonemes: p, source: Source::Dictionary }).collect()
        }
        _ => vec![pronounce(word)],
    }
}

/// Number of vowels (syllables) in a pronunciation.
pub fn vowel_count(p: &[Phoneme]) -> usize {
    p.iter().filter(|x| x.sym.is_vowel()).count()
}
