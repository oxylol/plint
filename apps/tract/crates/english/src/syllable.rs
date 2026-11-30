//! Syllables: a word's phonemes split into onset, nucleus and coda by maximal onset with the
//! legal onsets of English, and hyphenated lyrics fitted to exactly the syllables written.

use crate::lexicon::vowel_count;
use crate::phone::{Phoneme, Sym};

/// One syllable's phonemes (with CMUdict stress digits on the vowels).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SylPhonemes {
    pub onset: Vec<Phoneme>,
    pub nucleus: Vec<Phoneme>,
    pub coda: Vec<Phoneme>,
}

impl SylPhonemes {
    pub fn stress(&self) -> u8 {
        self.nucleus.iter().filter_map(|p| p.stress).max_by_key(|&s| match s {
            1 => 3,
            2 => 2,
            _ => 1,
        }).unwrap_or(0)
    }
    pub fn phonemes(&self) -> impl Iterator<Item = &Phoneme> {
        self.onset.iter().chain(&self.nucleus).chain(&self.coda)
    }
}

/// Is this consonant sequence a legal English onset? Single consonants (but NG), the
/// stop/fricative + liquid/glide clusters, s + stop/nasal/l/w, and s + stop + liquid/glide.
/// Yod clusters are only those General American keeps (pure, beauty, cute, few, view, music,
/// huge, argue), not /tj dj nj sj lj/.
pub fn is_legal_onset(c: &[Sym]) -> bool {
    use Sym::*;
    match c {
        [] => true,
        [NG] => false,
        [x] => x.is_consonant(),
        [P | B | K | G | F, L] => true,
        [P | B | T | D | K | G | F | TH | SH, R] => true,
        [T | D | K | G | TH | S, W] => true,
        [P | B | K | G | F | V | M | HH, Y] => true,
        [S, P | T | K | M | N | L | F] => true,
        [S, P, R | L | Y] => true,
        [S, T, R] => true,
        [S, K, R | W | L | Y] => true,
        _ => false,
    }
}

/// Split a word's phonemes into syllables by maximal onset. A word without a vowel ("hmm",
/// "shh") is one syllable whose nucleus is its last sonorant, or its last phone.
pub fn syllabify(phs: &[Phoneme]) -> Vec<SylPhonemes> {
    let mut nuclei: Vec<usize> = (0..phs.len()).filter(|&i| phs[i].sym.is_vowel()).collect();
    if phs.is_empty() {
        return Vec::new();
    }
    if nuclei.is_empty() {
        let n = (0..phs.len())
            .rev()
            .find(|&i| phs[i].sym.is_sonorant_consonant())
            .unwrap_or(phs.len() - 1);
        nuclei.push(n);
    }
    let mut out: Vec<SylPhonemes> = nuclei
        .iter()
        .map(|&n| SylPhonemes { nucleus: vec![phs[n]], ..Default::default() })
        .collect();
    out[0].onset = phs[..nuclei[0]].to_vec();
    for k in 1..nuclei.len() {
        let cluster = &phs[nuclei[k - 1] + 1..nuclei[k]];
        let syms: Vec<Sym> = cluster.iter().map(|p| p.sym).collect();
        let split = (0..=syms.len()).find(|&s| is_legal_onset(&syms[s..])).unwrap_or(syms.len());
        out[k - 1].coda = cluster[..split].to_vec();
        out[k].onset = cluster[split..].to_vec();
    }
    let last = *nuclei.last().unwrap();
    out.last_mut().unwrap().coda = phs[last + 1..].to_vec();
    out
}

/// Fit a word's pronunciation to the syllables a user wrote ("to-mor-row"): exactly
/// `parts.len()` syllables. A dictionary variant with that many vowels is used as it is.
/// Otherwise, with more vowels than parts, the syllables that fall in one part (by letter
/// position) are merged and their unstressed vowels dropped ("fam-ly"); with fewer vowels
/// than parts, a vowel is held over several parts as in a melisma ("lo-ove").
pub fn fit_lyric(variants: &[Vec<Phoneme>], parts: &[String]) -> Vec<SylPhonemes> {
    let p = parts.len();
    if let Some(v) = variants.iter().find(|v| vowel_count(v) == p) {
        return syllabify(v);
    }
    let Some(v) = variants.first() else { return Vec::new() };
    let syls = syllabify(v);
    let s = syls.len();
    if s == 0 || p == 0 {
        return syls;
    }
    // letter spans of the parts, as cumulative fractions
    let total: usize = parts.iter().map(|x| x.len()).sum::<usize>().max(1);
    let mut acc = 0usize;
    let bounds: Vec<f64> = parts
        .iter()
        .map(|x| {
            acc += x.len();
            acc as f64 / total as f64
        })
        .collect();
    // relative positions of the syllables' vowels in the phone string
    let n_ph = v.len().max(1) as f64;
    let mut idx = 0usize;
    let mut centres = Vec::new();
    for syl in &syls {
        idx += syl.onset.len();
        centres.push((idx as f64 + 0.5) / n_ph);
        idx += syl.nucleus.len() + syl.coda.len();
    }
    if s > p {
        let owner = assign_cover(&centres, &bounds, p);
        let mut out: Vec<SylPhonemes> = Vec::new();
        for part in 0..p {
            let group: Vec<&SylPhonemes> =
                (0..s).filter(|&k| owner[k] == part).map(|k| &syls[k]).collect();
            out.push(merge(&group));
        }
        out
    } else {
        // fewer vowels than parts: hold vowels over several parts
        let part_centres: Vec<f64> = {
            let mut prev = 0.0;
            bounds
                .iter()
                .map(|&b| {
                    let c = (prev + b) / 2.0;
                    prev = b;
                    c
                })
                .collect()
        };
        let syl_bounds: Vec<f64> = (0..s)
            .map(|k| if k + 1 < s { (centres[k] + centres[k + 1]) / 2.0 } else { 1.0 })
            .collect();
        let owner = assign_cover(&part_centres, &syl_bounds, s);
        let mut out = Vec::new();
        for (k, syl) in syls.iter().enumerate() {
            let m = owner.iter().filter(|&&o| o == k).count().max(1);
            for j in 0..m {
                out.push(SylPhonemes {
                    onset: if j == 0 { syl.onset.clone() } else { Vec::new() },
                    nucleus: syl.nucleus.clone(),
                    coda: if j + 1 == m { syl.coda.clone() } else { Vec::new() },
                });
            }
        }
        out
    }
}

/// Assign items at relative positions `centres` to `k` groups (spans ending at `bounds`), in
/// order, every group getting at least one item (there are at least `k` items).
fn assign_cover(centres: &[f64], bounds: &[f64], k: usize) -> Vec<usize> {
    let n = centres.len();
    let mut owner = vec![0usize; n];
    for i in 0..n {
        let want = bounds.iter().position(|&b| centres[i] < b).unwrap_or(k - 1);
        // enough items must be left for the groups after this one
        let lo_rest = (k + i).saturating_sub(n);
        let (lo, hi) = if i == 0 {
            (0, 0)
        } else {
            (owner[i - 1].max(lo_rest), (owner[i - 1] + 1).min(k - 1))
        };
        owner[i] = want.clamp(lo, hi.max(lo));
    }
    owner
}

/// Merge syllables into one: the first onset, the most stressed vowel as the nucleus, the
/// other vowels dropped, and their consonants kept in order around it.
fn merge(group: &[&SylPhonemes]) -> SylPhonemes {
    if group.len() == 1 {
        return group[0].clone();
    }
    let phs: Vec<Phoneme> = group.iter().flat_map(|s| s.phonemes().copied()).collect();
    let rank = |p: &Phoneme| match p.stress {
        Some(1) => 3,
        Some(2) => 2,
        _ => 1,
    };
    let keep = (0..phs.len())
        .filter(|&i| phs[i].sym.is_vowel())
        .max_by_key(|&i| (rank(&phs[i]), std::cmp::Reverse(i)))
        .unwrap_or(0);
    let onset: Vec<Phoneme> =
        phs[..keep].iter().filter(|p| !p.sym.is_vowel()).copied().collect();
    let coda: Vec<Phoneme> =
        phs[keep + 1..].iter().filter(|p| !p.sym.is_vowel()).copied().collect();
    SylPhonemes { onset, nucleus: vec![phs[keep]], coda }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phone::format_phonemes;

    fn syl(s: &str) -> String {
        let p = Phoneme::parse_list(s).unwrap();
        syllabify(&p)
            .iter()
            .map(|x| {
                format!(
                    "{}|{}|{}",
                    format_phonemes(&x.onset),
                    format_phonemes(&x.nucleus),
                    format_phonemes(&x.coda)
                )
            })
            .collect::<Vec<_>>()
            .join(" . ")
    }

    #[test]
    fn maximal_onset() {
        assert_eq!(syl("EH1 K S T R AH0"), "|EH1|K . S T R|AH0|");
        assert_eq!(syl("HH AE1 P IY0"), "HH|AE1| . P|IY0|");
        assert_eq!(syl("AH0 T L AE1 N T IH0 K"), "|AH0|T . L|AE1|N . T|IH0|K");
        assert_eq!(syl("M EH1 N Y UW0"), "M|EH1|N . Y|UW0|");
        assert_eq!(syl("HH M"), "HH|M|");
    }
}
