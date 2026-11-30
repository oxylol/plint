// Port of Sampa.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! The German SAMPA phoneme set the gestural score is created from (the C++ static class
//! `Sampa` as free functions).

pub const NUM_VOWELS: usize = 23;
pub const NUM_DIPHTHONGS: usize = 24;
pub const NUM_CONSONANTS: usize = 29;
pub const NUM_PHONEMES: usize = NUM_VOWELS + NUM_DIPHTHONGS + NUM_CONSONANTS;

pub const PHONEME: [&str; NUM_PHONEMES] = [
    // Vowels
    "a:", "e:", "i:", "o:", "u:", "E:", "2:", "y:",
    "a", "e", "i", "o", "u", "E", "2", "y",
    "I", "O", "U", "9", "Y", "@", "6",
    // Diphthongs
    "aI", "aU", "OY",
    "i:6", "i6", "I6", "y:6", "y6", "Y6", "e:6", "e6", "E6", "E:6",
    "2:6", "26", "96", "a:6", "a6", "u:6", "u6", "U6", "o:6", "o6", "O6",
    // Plosives
    "?", "p", "b", "t", "d", "k", "g",
    // Fricatives
    "f", "v", "T", "D", "s", "z", "S", "Z", "C", "j", "x", "r", "R", "h",
    // Affricates
    "pf", "ts", "tS", "dZ",
    // Nasals and lateral
    "m", "n", "N", "l",
];

/// The index of the given SAMPA symbol, or -1.
pub fn get_index(symbol: &str) -> i32 {
    match PHONEME.iter().position(|&p| p == symbol) {
        Some(i) => i as i32,
        None => -1,
    }
}

/// Is symbol a valid SAMPA phoneme?
pub fn is_phoneme(symbol: &str) -> bool {
    get_index(symbol) != -1
}

pub fn is_vowel(symbol: &str) -> bool {
    let index = get_index(symbol);
    (index >= 0) && (index < NUM_VOWELS as i32)
}

pub fn is_diphthong(symbol: &str) -> bool {
    let index = get_index(symbol);
    (index >= NUM_VOWELS as i32) && (index < (NUM_VOWELS + NUM_DIPHTHONGS) as i32)
}

pub fn is_consonant(symbol: &str) -> bool {
    let index = get_index(symbol);
    (index >= (NUM_VOWELS + NUM_DIPHTHONGS) as i32) && (index < NUM_PHONEMES as i32)
}

pub fn is_fricative(symbol: &str) -> bool {
    matches!(symbol, "f" | "v" | "T" | "D" | "s" | "z" | "S" | "Z" | "C" | "j" | "x" | "R" | "r" | "h")
}

pub fn is_plosive(symbol: &str) -> bool {
    matches!(symbol, "b" | "p" | "d" | "t" | "g" | "k" | "?")
}

pub fn is_nasal(symbol: &str) -> bool {
    matches!(symbol, "m" | "n" | "N")
}

pub fn is_lateral(symbol: &str) -> bool {
    symbol == "l"
}

pub fn is_alveolar(symbol: &str) -> bool {
    matches!(symbol, "d" | "t" | "n" | "l" | "s" | "z")
}

/// Vowels, diphthongs and the voiced consonants.
pub fn is_voiced(symbol: &str) -> bool {
    let index = get_index(symbol);
    if (index >= 0) && (index < (NUM_VOWELS + NUM_DIPHTHONGS) as i32) {
        return true;
    }

    matches!(symbol, "b" | "d" | "g" | "v" | "D" | "z" | "Z" | "j" | "R" | "r" | "m" | "n" | "N" | "l")
}
