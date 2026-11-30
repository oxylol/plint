//! Exact-word accuracy of the letter-to-sound fallback (NRL rules + stress guess) on 2000
//! random CMUdict words (fixed seed). Run with `--nocapture` to see the numbers.

use english::lexicon::{letter_to_sound, letter_to_sound_rules_only, lexicon};
use english::phone::{format_phonemes, Phoneme, Sym};

/// xorshift64* (Vigna), fixed seed: the sample is the same on every run and machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

const SEED: u64 = 0x5EED_2026_1130;
const N: usize = 2000;

struct Score {
    phones: usize,
    stress: usize,
}

fn score(sample: &[(&str, Vec<Vec<Phoneme>>)], lts: fn(&str) -> Vec<Phoneme>, show: bool) -> Score {
    let syms = |p: &[Phoneme]| -> Vec<Sym> { p.iter().map(|x| x.sym).collect() };
    let mut s = Score { phones: 0, stress: 0 };
    let mut shown = 0;
    for (w, variants) in sample {
        let got = lts(w);
        let same_phones = variants.iter().any(|v| syms(v) == syms(&got));
        s.phones += usize::from(same_phones);
        s.stress += usize::from(variants.iter().any(|v| *v == got));
        if show && !same_phones && shown < 10 {
            shown += 1;
            println!("  e.g. {w}: got {} / cmudict {}", format_phonemes(&got), format_phonemes(&variants[0]));
        }
    }
    s
}

#[test]
fn lts_exact_word_accuracy() {
    let lex = lexicon();
    let mut words: Vec<(&str, Vec<Vec<Phoneme>>)> = lex
        .entries()
        .filter(|(w, _)| w.chars().all(|c| c.is_ascii_lowercase()))
        .map(|(w, v)| (w, v.iter().filter_map(|p| Phoneme::parse_list(p)).collect()))
        .collect();
    words.sort_by(|a, b| a.0.cmp(b.0));
    let mut rng = Rng(SEED);
    let sample: Vec<(&str, Vec<Vec<Phoneme>>)> =
        (0..N).map(|_| words[(rng.next() % words.len() as u64) as usize].clone()).collect();
    let pct = |n: usize| 100.0 * n as f64 / N as f64;
    println!("letter-to-sound on {N} random CMUdict words (seed {SEED:#x}), exact word match");
    println!("against any of the word's CMUdict pronunciations:");
    let raw = score(&sample, letter_to_sound_rules_only, false);
    println!(
        "  NRL rules alone:                    phones {:.1}%, phones and stress {:.1}%",
        pct(raw.phones),
        pct(raw.stress)
    );
    let used = score(&sample, letter_to_sound, true);
    println!(
        "  as used (doubled consonants merged): phones {:.1}%, phones and stress {:.1}%",
        pct(used.phones),
        pct(used.stress)
    );
    // floors just under the measured values, to catch regressions in the rules
    assert!(pct(raw.phones) > 30.0, "NRL rules fell to {:.1}%", pct(raw.phones));
    assert!(pct(used.phones) >= pct(raw.phones));
}
