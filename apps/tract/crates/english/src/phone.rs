//! The phone inventory: CMUdict's ARPAbet plus the allophones this crate adds, with the
//! features the rules need and the IPA the later stage maps to vocal tract targets.

use std::fmt;

/// A phone symbol. The first 39 are CMUdict's ARPAbet phonemes; the rest are added here.
/// Two-letter names follow Klattalk where Klatt had one (Klatt 1987, Table III: DX, Q, LX,
/// EL, EN); `AX`/`AXR` are the unstressed AH/ER; the aspirated stops are written `P_h` etc.
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Sym {
    // CMUdict vowels
    AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW,
    // CMUdict consonants
    B, CH, D, DH, F, G, HH, JH, K, L, M, N, NG, P, R, S, SH, T, TH, V, W, Y, Z, ZH,
    /// schwa: AH with stress 0
    AX,
    /// unstressed r-coloured schwa: ER with stress 0
    AXR,
    /// alveolar flap (t or d between a stressed and an unstressed vowel)
    DX,
    /// glottal stop (t before a syllabic n)
    Q,
    /// dark (velarised) l in a coda
    LX,
    /// syllabic l (CMUdict AH0 L after an alveolar)
    EL,
    /// syllabic n (CMUdict AH0 N after an alveolar)
    EN,
    /// aspirated p, t, k at the start of a stressed syllable
    Pasp, Tasp, Kasp,
}

/// Manner class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manner {
    Vowel,
    /// a syllabic consonant (EL, EN): a syllable nucleus that is not a vowel
    Syllabic,
    Stop,
    Affricate,
    Fricative,
    Nasal,
    Liquid,
    Glide,
    Flap,
}

/// Place of articulation (consonants only; vowels give `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Bilabial,
    Labiodental,
    Dental,
    Alveolar,
    Postalveolar,
    Palatal,
    Velar,
    Labiovelar,
    Glottal,
}

/// Lexical or utterance stress of a syllable, as CMUdict's digits 0, 1, 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stress {
    Unstressed = 0,
    Primary = 1,
    Secondary = 2,
}

impl Stress {
    pub fn from_digit(d: u8) -> Stress {
        match d {
            1 => Stress::Primary,
            2 => Stress::Secondary,
            _ => Stress::Unstressed,
        }
    }
    pub fn digit(self) -> u8 {
        self as u8
    }
    /// Primary or secondary.
    pub fn is_stressed(self) -> bool {
        self != Stress::Unstressed
    }
}

const ALL: [Sym; 49] = [
    Sym::AA, Sym::AE, Sym::AH, Sym::AO, Sym::AW, Sym::AY, Sym::EH, Sym::ER, Sym::EY, Sym::IH,
    Sym::IY, Sym::OW, Sym::OY, Sym::UH, Sym::UW, Sym::B, Sym::CH, Sym::D, Sym::DH, Sym::F,
    Sym::G, Sym::HH, Sym::JH, Sym::K, Sym::L, Sym::M, Sym::N, Sym::NG, Sym::P, Sym::R, Sym::S,
    Sym::SH, Sym::T, Sym::TH, Sym::V, Sym::W, Sym::Y, Sym::Z, Sym::ZH, Sym::AX, Sym::AXR,
    Sym::DX, Sym::Q, Sym::LX, Sym::EL, Sym::EN, Sym::Pasp, Sym::Tasp, Sym::Kasp,
];

impl Sym {
    /// Every symbol once.
    pub fn all() -> &'static [Sym] {
        &ALL
    }

    /// The symbol as text: ARPAbet, Klattalk's names for the allophones, `P_h` for aspiration.
    pub fn as_str(self) -> &'static str {
        use Sym::*;
        match self {
            AA => "AA", AE => "AE", AH => "AH", AO => "AO", AW => "AW", AY => "AY", EH => "EH",
            ER => "ER", EY => "EY", IH => "IH", IY => "IY", OW => "OW", OY => "OY", UH => "UH",
            UW => "UW", B => "B", CH => "CH", D => "D", DH => "DH", F => "F", G => "G",
            HH => "HH", JH => "JH", K => "K", L => "L", M => "M", N => "N", NG => "NG", P => "P",
            R => "R", S => "S", SH => "SH", T => "T", TH => "TH", V => "V", W => "W", Y => "Y",
            Z => "Z", ZH => "ZH", AX => "AX", AXR => "AXR", DX => "DX", Q => "Q", LX => "LX",
            EL => "EL", EN => "EN", Pasp => "P_h", Tasp => "T_h", Kasp => "K_h",
        }
    }

    /// Parse a symbol written as `as_str` gives it (a CMUdict phone without its stress digit).
    pub fn parse(s: &str) -> Option<Sym> {
        Sym::all().iter().copied().find(|p| p.as_str() == s)
    }

    /// General American IPA.
    pub fn ipa(self) -> &'static str {
        use Sym::*;
        match self {
            AA => "ɑ", AE => "æ", AH => "ʌ", AO => "ɔ", AW => "aʊ", AY => "aɪ", EH => "ɛ",
            ER => "ɝ", EY => "eɪ", IH => "ɪ", IY => "i", OW => "oʊ", OY => "ɔɪ", UH => "ʊ",
            UW => "u", B => "b", CH => "tʃ", D => "d", DH => "ð", F => "f", G => "ɡ", HH => "h",
            JH => "dʒ", K => "k", L => "l", M => "m", N => "n", NG => "ŋ", P => "p", R => "ɹ",
            S => "s", SH => "ʃ", T => "t", TH => "θ", V => "v", W => "w", Y => "j", Z => "z",
            ZH => "ʒ", AX => "ə", AXR => "ɚ", DX => "ɾ", Q => "ʔ", LX => "ɫ", EL => "ɫ̩",
            EN => "n̩", Pasp => "pʰ", Tasp => "tʰ", Kasp => "kʰ",
        }
    }

    pub fn manner(self) -> Manner {
        use Sym::*;
        match self {
            AA | AE | AH | AO | AW | AY | EH | ER | EY | IH | IY | OW | OY | UH | UW | AX
            | AXR => Manner::Vowel,
            EL | EN => Manner::Syllabic,
            B | D | G | P | T | K | Q | Pasp | Tasp | Kasp => Manner::Stop,
            CH | JH => Manner::Affricate,
            F | V | TH | DH | S | Z | SH | ZH | HH => Manner::Fricative,
            M | N | NG => Manner::Nasal,
            L | R | LX => Manner::Liquid,
            W | Y => Manner::Glide,
            DX => Manner::Flap,
        }
    }

    pub fn place(self) -> Option<Place> {
        use Sym::*;
        Some(match self {
            P | B | M | Pasp => Place::Bilabial,
            F | V => Place::Labiodental,
            TH | DH => Place::Dental,
            T | D | S | Z | N | L | LX | DX | EL | EN | Tasp => Place::Alveolar,
            R => Place::Alveolar,
            SH | ZH | CH | JH => Place::Postalveolar,
            Y => Place::Palatal,
            K | G | NG | Kasp => Place::Velar,
            W => Place::Labiovelar,
            HH | Q => Place::Glottal,
            _ => return None,
        })
    }

    pub fn is_vowel(self) -> bool {
        self.manner() == Manner::Vowel
    }
    /// Vowels and syllabic consonants: what Klatt's rules call "syllabic segments".
    pub fn is_syllabic(self) -> bool {
        matches!(self.manner(), Manner::Vowel | Manner::Syllabic)
    }
    pub fn is_consonant(self) -> bool {
        !self.is_syllabic()
    }
    pub fn is_voiced(self) -> bool {
        use Sym::*;
        !matches!(self, P | T | K | F | TH | S | SH | HH | CH | Q | Pasp | Tasp | Kasp)
    }
    /// Stops, affricates and fricatives.
    pub fn is_obstruent(self) -> bool {
        matches!(self.manner(), Manner::Stop | Manner::Affricate | Manner::Fricative)
    }
    /// Nasals, liquids, glides (and the syllabic ones).
    pub fn is_sonorant_consonant(self) -> bool {
        matches!(self.manner(), Manner::Nasal | Manner::Liquid | Manner::Glide | Manner::Syllabic)
    }
    pub fn is_voiceless_stop(self) -> bool {
        self.manner() == Manner::Stop && !self.is_voiced()
    }
}

impl fmt::Display for Sym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A phoneme with its stress digit, as CMUdict writes it ("AH0" → AH, Some(0)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phoneme {
    pub sym: Sym,
    /// The stress digit for vowels, `None` for consonants.
    pub stress: Option<u8>,
}

impl Phoneme {
    pub fn new(sym: Sym, stress: Option<u8>) -> Phoneme {
        Phoneme { sym, stress }
    }

    /// Parse one CMUdict phone ("AH0", "N").
    pub fn parse(s: &str) -> Option<Phoneme> {
        let (base, digit) = match s.as_bytes().last() {
            Some(c) if c.is_ascii_digit() => (&s[..s.len() - 1], Some(c - b'0')),
            _ => (s, None),
        };
        let sym = Sym::parse(base)?;
        Some(Phoneme { sym, stress: digit })
    }

    /// Parse a space-separated CMUdict pronunciation.
    pub fn parse_list(s: &str) -> Option<Vec<Phoneme>> {
        s.split_whitespace().map(Phoneme::parse).collect()
    }
}

impl fmt::Display for Phoneme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.stress {
            Some(d) => write!(f, "{}{}", self.sym, d),
            None => write!(f, "{}", self.sym),
        }
    }
}

/// Write phonemes as CMUdict does ("HH AH0 L OW1").
pub fn format_phonemes(ps: &[Phoneme]) -> String {
    ps.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" ")
}
