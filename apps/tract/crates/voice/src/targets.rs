//! The measured formants the shapes are fitted to, read from the published data in `sources/`
//! (the sources are named in each file's head and in SHAPES.md).
//!
//! - Monophthongs, /eɪ/ and /oʊ/: Hillenbrand, Getty, Clark & Wheeler (1995), the men's tokens
//!   of vowdata.dat (45 men, "h_d" words). Means over the tokens with a measured value (an entry
//!   of zero means not measurable). Steady state for the monophthongs; 20% and 80% of the vowel's
//!   duration for /eɪ/ and /oʊ/.
//! - /aɪ aʊ ɔɪ/: Lee, Potamianos & Narayanan (2014), Table IV, the adult men, onset and offset.
//! - /w j ɹ l/: Espy-Wilson (1992), Table VI. Its means are over two men and two women; they are
//!   brought to a man's vocal tract with the ratio of the men's formants to the mean of the men's
//!   and the women's in Hillenbrand's data (per formant, averaged over the twelve vowels).
//! - Schwa: Hillenbrand did not record one. Its target is the centre of the men's vowel space:
//!   the mean (in Bark) of the eleven non-rhotic vowels at steady state.
//!
//! Those are the targets of `Fit::Men` (speaker/tract.speaker). `Fit::Ultron`
//! (speaker/ultron.speaker) has the actor's vowels instead, as his voice clone says them:
//! `sources/ultron-vowel-targets.tsv`, made from the measurements in
//! `sources/ultron-clone-vowels.tsv` and `ultron-clone-pairs.tsv` (tools/vowels.py; SHAPES.md
//! says how). Its /w j ɹ l/ are the men's.

use crate::fit::{bark, NUM_FORMANTS};

const HILLENBRAND: &str = include_str!("../sources/hillenbrand1995-vowdata.dat");
const LEE: &str = include_str!("../sources/lee2014-diphthongs-men.txt");
const ESPY_WILSON: &str = include_str!("../sources/espy-wilson1992-semivowels.txt");
const ULTRON: &str = include_str!("../sources/ultron-vowel-targets.tsv");

/// Whose vowels the shapes are fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The average American man of the published data: speaker/tract.speaker.
    Men,
    /// Ultron: the actor's vowels as his voice clone says them, for the throat as the
    /// character speaks with it (its length scale on). The fit goes all the way to his vowels
    /// (speaker/ultron-all.speaker); the file to speak with, speaker/ultron.speaker, has the
    /// vowels `ULTRON_SHARE` of the way there from the men's.
    Ultron,
}

/// The character's throat length (`Character::ultron().tube_length_scale`; a test holds the two
/// together): the Ultron shapes are fitted with the tube this much longer, because that is the
/// tube they are spoken with.
pub const ULTRON_TUBE_LENGTH_SCALE: f64 = 1.06;

/// How far the vowels of speaker/ultron.speaker go from the men's shapes toward the shapes
/// fitted to his vowels (parameter by parameter). All the way, the recogniser loses the words:
/// his vowels lie closer together than Tract can afford (SHAPES.md).
pub const ULTRON_SHARE: f64 = 0.5;

impl Fit {
    pub fn named(name: &str) -> Option<Fit> {
        match name {
            "men" | "tract" => Some(Fit::Men),
            "ultron" => Some(Fit::Ultron),
            _ => None,
        }
    }

    /// The name of the fit's files in speaker/ (`tract.speaker`, `ultron.speaker`).
    pub fn file_stem(self) -> &'static str {
        match self {
            Fit::Men => "tract",
            Fit::Ultron => "ultron",
        }
    }

    /// The speaker file to speak with.
    pub fn speaker_path(self) -> String {
        format!("{}/speaker/{}.speaker", env!("CARGO_MANIFEST_DIR"), self.file_stem())
    }

    /// The speaker file with the shapes as fitted to the targets: the same file for the men,
    /// speaker/ultron-all.speaker for Ultron.
    pub fn fitted_path(self) -> String {
        match self {
            Fit::Men => self.speaker_path(),
            Fit::Ultron => format!("{}/speaker/ultron-all.speaker", env!("CARGO_MANIFEST_DIR")),
        }
    }

    /// The length scale of the tube the shapes are fitted (and meant to be spoken) with.
    pub fn tube_length_scale(self) -> f64 {
        match self {
            Fit::Men => 1.0,
            Fit::Ultron => ULTRON_TUBE_LENGTH_SCALE,
        }
    }

    /// The target of an English vowel shape by its name without "en-" (IY ... OY2).
    pub fn vowel(self, name: &str) -> Target {
        match self {
            Fit::Men => vowel_target(name),
            Fit::Ultron => ultron_vowel_target(name),
        }
    }
}

/// A line of ultron-vowel-targets.tsv by its first column: four numbers and the rest (basis,
/// note).
fn ultron_row(name: &str) -> ([f64; 4], String, String) {
    for line in ULTRON.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let w: Vec<&str> = line.split('\t').collect();
        if w.len() >= 6 && w[0] == name {
            let f: Vec<f64> = w[1..5].iter().map(|x| x.trim().parse().unwrap_or_else(|_| panic!("{name}: {x} is not a number"))).collect();
            return ([f[0], f[1], f[2], f[3]], w[5].to_string(), w.get(6).unwrap_or(&"").to_string());
        }
    }
    panic!("no {name} in ultron-vowel-targets.tsv");
}

/// The Ultron target of an English vowel shape (name without "en-"): F1-F3 in full, F4 lightly
/// where the file has one (0: none).
pub fn ultron_vowel_target(name: &str) -> Target {
    let (f, basis, note) = ultron_row(&format!("en-{name}"));
    Target {
        formants: f,
        weights: if f[3] > 0.0 { VOWEL_WEIGHTS } else { NO_F4 },
        source: format!("the actor's voice clone (sources/ultron-clone-pairs.tsv), {basis}{}{note}", if note.is_empty() { "" } else { ": " }),
    }
}

/// Hillenbrand's vowel codes in the order of his files.
pub const HILLENBRAND_VOWELS: [&str; 12] = ["iy", "ih", "ei", "eh", "ae", "ah", "aw", "oa", "oo", "uw", "uh", "er"];

/// The word of each of Hillenbrand's vowel codes (his readme).
pub fn hillenbrand_word(code: &str) -> &'static str {
    match code {
        "iy" => "heed",
        "ih" => "hid",
        "ei" => "hayed",
        "eh" => "head",
        "ae" => "had",
        "ah" => "hod",
        "aw" => "hawed",
        "oa" => "hoed",
        "oo" => "hood",
        "uw" => "who'd",
        "uh" => "hud",
        "er" => "heard",
        _ => "?",
    }
}

/// Formant targets: frequencies (Hz) and the weight of each in the fit (0: not a target).
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub formants: [f64; NUM_FORMANTS],
    pub weights: [f64; NUM_FORMANTS],
    /// Where the numbers come from, for the report.
    pub source: String,
}

/// One talker group's means for one vowel in vowdata.dat.
#[derive(Clone, Debug, PartialEq)]
pub struct HillenbrandVowel {
    /// F1-F4 at steady state.
    pub steady: [f64; 4],
    /// F1-F3 at 20% and at 80% of the vowel's duration.
    pub at20: [f64; 3],
    pub at80: [f64; 3],
    /// The number of tokens.
    pub tokens: usize,
}

/// The means of vowdata.dat for one group ('m' men, 'w' women, 'b' boys, 'g' girls) and vowel.
pub fn hillenbrand(group: char, vowel: &str) -> HillenbrandVowel {
    // Columns after the file name: duration, f0, F1-F4 at steady state, F1-F3 at 20%, 50%, 80%.
    let mut sums = [0.0f64; 15];
    let mut counts = [0usize; 15];
    let mut tokens = 0;
    for line in HILLENBRAND.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() != 16 || w[0].len() != 5 || !w[0].is_ascii() {
            continue;
        }
        let name = w[0];
        if !name.starts_with(group) || &name[3..5] != vowel {
            continue;
        }
        let Ok(values) = w[1..].iter().map(|x| x.parse::<f64>()).collect::<Result<Vec<_>, _>>() else {
            continue;
        };
        tokens += 1;
        for (k, v) in values.iter().enumerate() {
            if *v > 0.0 {
                sums[k] += v;
                counts[k] += 1;
            }
        }
    }
    assert!(tokens > 0, "no tokens for {group}{vowel} in vowdata.dat");
    let mean = |k: usize| sums[k] / counts[k] as f64;
    HillenbrandVowel {
        steady: [mean(2), mean(3), mean(4), mean(5)],
        at20: [mean(6), mean(7), mean(8)],
        at80: [mean(12), mean(13), mean(14)],
        tokens,
    }
}

/// Lee et al. (2014), adult men: F1-F3 of a diphthong ("EY", "AY", "AW", "OW", "OY") at its
/// "onset" or "offset".
pub fn lee2014(diphthong: &str, point: &str) -> [f64; 3] {
    for line in LEE.lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() == 5 && w[0] == diphthong && w[1] == point {
            return [w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap()];
        }
    }
    panic!("no {diphthong} {point} in the Lee et al. data");
}

/// Espy-Wilson (1992), Table VI: F1-F4 of a semivowel ("w", "j", "r", "l") in a position
/// ("prevocalic", "intervocalic", "postvocalic"), as published (two men and two women).
pub fn espy_wilson(position: &str, semivowel: &str) -> [f64; 4] {
    for line in ESPY_WILSON.lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() == 6 && w[0] == position && w[1] == semivowel {
            let f: Vec<f64> = w[2..].iter().map(|x| x.parse().unwrap()).collect();
            return [f[0], f[1], f[2], f[3]];
        }
    }
    panic!("no {position} {semivowel} in the Espy-Wilson data");
}

/// Per formant, the men's mean over the mean of men and women in Hillenbrand's data, averaged
/// over the twelve vowels: what turns a mixed-sex mean into a man's.
pub fn male_factors() -> [f64; 4] {
    let mut f = [0.0; 4];
    for v in HILLENBRAND_VOWELS {
        let m = hillenbrand('m', v).steady;
        let w = hillenbrand('w', v).steady;
        for k in 0..4 {
            f[k] += m[k] / (0.5 * (m[k] + w[k]));
        }
    }
    f.map(|x| x / HILLENBRAND_VOWELS.len() as f64)
}

/// Espy-Wilson's means scaled to a man's vocal tract (male_factors()).
pub fn espy_wilson_men(position: &str, semivowel: &str) -> [f64; 4] {
    let f = espy_wilson(position, semivowel);
    let k = male_factors();
    [f[0] * k[0], f[1] * k[1], f[2] * k[2], f[3] * k[3]]
}

/// Bark to Hz (the inverse of fit::bark).
pub fn hz(z: f64) -> f64 {
    1960.0 * (z + 0.53) / (26.81 - (z + 0.53))
}

/// The centre of the men's vowel space: the Bark mean of the eleven non-rhotic vowels' steady
/// state formants (F1-F4), in Hz.
pub fn vowel_space_centre() -> [f64; 4] {
    let mut z = [0.0; 4];
    let vowels: Vec<&str> = HILLENBRAND_VOWELS.iter().copied().filter(|v| *v != "er").collect();
    for v in &vowels {
        let s = hillenbrand('m', v).steady;
        for k in 0..4 {
            z[k] += bark(s[k]);
        }
    }
    z.map(|x| hz(x / vowels.len() as f64))
}

const VOWEL_WEIGHTS: [f64; 4] = [1.0, 1.0, 1.0, 0.25];
const NO_F4: [f64; 4] = [1.0, 1.0, 1.0, 0.0];

/// The target of an English vowel shape by its name without "en-" (IY ... OY2).
pub fn vowel_target(name: &str) -> Target {
    let hb = |code: &str| hillenbrand('m', code);
    let steady = |code: &str, arpa: &str| {
        let v = hb(code);
        Target {
            formants: v.steady,
            weights: VOWEL_WEIGHTS,
            source: format!("Hillenbrand et al. 1995, men, /{arpa}/ \"{}\" steady state ({} tokens)", hillenbrand_word(code), v.tokens),
        }
    };
    // 20% or 80%: F1-F3 from that point, F4 from the steady state (lightly weighted).
    let point = |code: &str, at80: bool| {
        let v = hb(code);
        let f = if at80 { v.at80 } else { v.at20 };
        Target {
            formants: [f[0], f[1], f[2], v.steady[3]],
            weights: VOWEL_WEIGHTS,
            source: format!(
                "Hillenbrand et al. 1995, men, \"{}\" at {}% of the duration ({} tokens; F4 at steady state)",
                hillenbrand_word(code),
                if at80 { 80 } else { 20 },
                v.tokens
            ),
        }
    };
    let lee = |d: &str, p: &str| {
        let f = lee2014(d, p);
        Target {
            formants: [f[0], f[1], f[2], 0.0],
            weights: NO_F4,
            source: format!("Lee, Potamianos & Narayanan 2014, Table IV, adult men, /{d}/ {p}"),
        }
    };
    match name {
        "IY" => steady("iy", "IY"),
        "IH" => steady("ih", "IH"),
        "EH" => steady("eh", "EH"),
        "AE" => steady("ae", "AE"),
        "AA" => steady("ah", "AA"),
        "AO" => steady("aw", "AO"),
        "UH" => steady("oo", "UH"),
        "UW" => steady("uw", "UW"),
        "AH" => steady("uh", "AH"),
        "ER" => steady("er", "ER"),
        "EY1" => point("ei", false),
        "EY2" => point("ei", true),
        "OW1" => point("oa", false),
        "OW2" => point("oa", true),
        "AY1" => lee("AY", "onset"),
        "AY2" => lee("AY", "offset"),
        "AW1" => lee("AW", "onset"),
        "AW2" => lee("AW", "offset"),
        "OY1" => lee("OY", "onset"),
        "OY2" => lee("OY", "offset"),
        "AX" => Target {
            formants: vowel_space_centre(),
            weights: VOWEL_WEIGHTS,
            source: "centre of Hillenbrand et al. 1995 men's vowel space (Bark mean of the 11 non-rhotic vowels)"
                .to_string(),
        },
        _ => panic!("no target for the vowel {name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The means computed from vowdata.dat are those of Hillenbrand's own vowdata.ds.
    #[test]
    fn hillenbrand_means_match_the_published_statistics() {
        let ds = include_str!("../sources/hillenbrand1995-vowdata.ds");
        let mut checked = 0;
        for line in ds.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            if w.len() != 9 || w[1] != "m" || !w[8].starts_with('F') || w[8] == "F0" {
                continue;
            }
            let k: usize = w[8][1..].parse().unwrap();
            let want: f64 = w[2].parse().unwrap();
            let got = hillenbrand('m', w[0]).steady[k - 1];
            assert!((got - want).abs() < 0.01, "{} F{k}: {got} vs {want}", w[0]);
            checked += 1;
        }
        assert_eq!(checked, 48);
    }

    #[test]
    fn bark_and_back() {
        for f in [100.0, 500.0, 1500.0, 4000.0] {
            assert!((hz(bark(f)) - f).abs() < 1e-9);
        }
    }
}
