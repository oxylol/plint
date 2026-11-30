//! Letter-to-sound rules of the Naval Research Laboratory:
//!
//!   H. S. Elovitz, R. Johnson, A. McHugh, J. E. Shore, "Automatic translation of English text
//!   to phonetics by means of letter-to-sound rules", NRL Report 7948, 21 January 1976
//!   (also IEEE Trans. ASSP 24(6), 446-459, 1976). Public domain (US government work).
//!
//! The 329 rules below are copied verbatim, in the report's own notation and order, from Greg
//! Kennedy's transcription of the report's tables (github.com/greg-kennedy/p5-NRL-TextToPhoneme,
//! rules/eng_to_ipa.json, public domain). They were checked rule by rule against John A.
//! Wasser's 1985 C transcription (Usenet comp.sources.unix, "New version of English-to-Phoneme
//! program", April 1985, plus his "Phoneme Phixes" of 10 April 1985): the two agree except that
//! Wasser drops the word-boundary space in ` ^[AS]#`, `#:R[IED] ` and ` ^:[O]N`, writes `#:^`
//! for `#^:` (his matcher could not backtrack), and spells out `@` and `&`.
//!
//! A rule is `left[match]right=/phonemes/`. Context symbols (from the report):
//!   `#` one or more vowels, `.` a voiced consonant (B D V G J L M N R W Z),
//!   `%` a suffix (ER E ES ED ING ELY), `&` a sibilant (S C G Z X J CH SH),
//!   `@` a consonant after which long U is /u/ (T S R D L Z N J TH CH SH),
//!   `^` one consonant, `+` a front vowel (E I Y), `:` zero or more consonants,
//!   a space is a word boundary. Vowels are A E I O U Y; consonants are the other letters but Y.
//! The text is upper-cased and every run of non-letters gets a space on each side, as the
//! report's program does. For each position the first rule whose match and both contexts fit
//! is applied (contexts may backtrack, as SNOBOL patterns do), and its phonemes are output.

use crate::phone::{Phoneme, Sym};
use std::sync::OnceLock;

/// The rules, exactly as in the report (groups: punctuation, A..Z, digits).
pub const RULES: &[&str] = &[
    // PUNCT
    "[ ]'=/ /",
    "[ - ]=/ /",
    "[ ]=/< >/",
    "[-]=/<->/",
    ". [' S]=/Z/",
    "#:.E [' S]=/Z/",
    "# [' S]=/Z/",
    "[' ]=/ /",
    "[,]=/<,>/",
    "[.]=/<.>/",
    "[?]=/<?>/",
    // A
    "[A] =/AX/",
    " [ARE] =/AA R/",
    " [AR]O=/AX R/",
    "[AR]#=/EH R/",
    " ^[AS]#=/EY S/",
    "[A]WA=/AX/",
    "[AW]=/AO/",
    " :[ANY]=/EH N IY/",
    "[A]^+#=/EY/",
    "#:[ALLY]=/AX L IY/",
    " [AL]#=/AX L/",
    "[AGAIN]=/AX G EH N/",
    "#:[AG]E=/IH JH/",
    "[A]^+:#=/AE/",
    " :[A]^+ =/EY/",
    "[A]^%=/EY/",
    " [ARR]=/AX R/",
    "[ARR]=/AE R/",
    " :[AR] =/AA R/",
    "[AR] =/ER/",
    "[AR]=/AA R/",
    "[AIR]=/EH R/",
    "[AI]=/EY/",
    "[AY]=/EY/",
    "[AU]=/AO/",
    "#:[AL] =/AX L/",
    "#:[ALS] =/AX L Z/",
    "[ALK]=/AO K/",
    "[AL]^=/AO L/",
    " :[ABLE]=/EY B AX L/",
    "[ABLE]=/AX B AX L/",
    "[ANG]+=/EY N JH/",
    "[A]=/AE/",
    // B
    " [BE]^#=/B IH/",
    "[BEING]=/B IY IH NX/",
    " [BOTH] =/B OW TH/",
    " [BUS]#=/B IH Z/",
    "[BUIL]=/B IH L/",
    "[B]=/B/",
    // C
    " [CH]^=/K/",
    "^E[CH]=/K/",
    "[CH]=/CH/",
    " S[CI]#=/S AY/",
    "[CI]A=/SH/",
    "[CI]O=/SH/",
    "[CI]EN=/SH/",
    "[C]+=/S/",
    "[CK]=/K/",
    "[COM]%=/K AH M/",
    "[C]=/K/",
    // D
    "#:[DED] =/D IH D/",
    ".E[D] =/D/",
    "#^:E[D] =/T/",
    " [DE]^#=/D IH/",
    " [DO] =/D UW/",
    " [DOES]=/D AH Z/",
    " [DOING]=/D UW IH NX/",
    " [DOW]=/D AW/",
    "[DU]A=/JH UW/",
    "[D]=/D/",
    // E
    "#:[E] =/ /",
    "' ^:[E] =/ /",
    " :[E] =/IY/",
    "#[ED] =/D/",
    "#:[E]D =/ /",
    "[EV]ER=/EH V/",
    "[E]^%=/IY/",
    "[ERI]#=/IY R IY/",
    "[ERI]=/EH R IH/",
    "#:[ER]#=/ER/",
    "[ER]#=/EH R/",
    "[ER]=/ER/",
    " [EVEN]=/IY V EH N/",
    "#:[E]W=/ /",
    "@[EW]=/UW/",
    "[EW]=/Y UW/",
    "[E]O=/IY/",
    "#:&[ES] =/IH Z/",
    "#:[E]S =/ /",
    "#:[ELY] =/L IY/",
    "#:[EMENT]=/M EH N T/",
    "[EFUL]=/F UH L/",
    "[EE]=/IY/",
    "[EARN]=/ER N/",
    " [EAR]^=/ER/",
    "[EAD]=/EH D/",
    "#:[EA] =/IY AX/",
    "[EA]SU=/EH/",
    "[EA]=/IY/",
    "[EIGH]=/EY/",
    "[EI]=/IY/",
    " [EYE]=/AY/",
    "[EY]=/IY/",
    "[EU]=/Y UW/",
    "[E]=/EH/",
    // F
    "[FUL]=/F UH L/",
    "[F]=/F/",
    // G
    "[GIV]=/G IH V/",
    " [G]I^=/G/",
    "[GE]T=/G EH/",
    "SU[GGES]=/G JH EH S/",
    "[GG]=/G/",
    " B#[G]=/G/",
    "[G]+=/JH/",
    "[GREAT]=/G R EY T/",
    "#[GH]=/ /",
    "[G]=/G/",
    // H
    " [HAV]=/HH AE V/",
    " [HERE]=/HH IY R/",
    " [HOUR]=/AW ER/",
    "[HOW]=/HH AW/",
    "[H]#=/HH/",
    "[H]=/ /",
    // I
    " [IN]=/IH N/",
    " [I] =/AY/",
    "[IN]D=/AY N/",
    "[IER]=/IY ER/",
    "#:R[IED] =/IY D/",
    "[IED] =/AY D/",
    "[IEN]=/IY EH N/",
    "[IE]T=/AY EH/",
    " :[I]%=/AY/",
    "[I]%=/IY/",
    "[IE]=/IY/",
    "[I]^+:#=/IH/",
    "[IR]#=/AY R/",
    "[IZ]%=/AY Z/",
    "[IS]%=/AY Z/",
    "[I]D%=/AY/",
    "+^[I]^+=/IH/",
    "[I]T%=/AY/",
    "#^:[I]^+=/IH/",
    "[I]^+=/AY/",
    "[IR]=/ER/",
    "[IGH]=/AY/",
    "[ILD]=/AY L D/",
    "[IGN] =/AY N/",
    "[IGN]^=/AY N/",
    "[IGN]%=/AY N/",
    "[IQUE]=/IY K/",
    "[I]=/IH/",
    // J
    "[J]=/JH/",
    // K
    " [K]N=/ /",
    "[K]=/K/",
    // L
    "[LO]C#=/L OW/",
    "L[L]=/ /",
    "#^:[L]%=/AX L/",
    "[LEAD]=/L IY D/",
    "[L]=/L/",
    // M
    "[MOV]=/M UW V/",
    "[M]=/M/",
    // N
    "E[NG]+=/N JH/",
    "[NG]R=/NX G/",
    "[NG]#=/NX G/",
    "[NGL]%=/NX G AX L/",
    "[NG]=/NX/",
    "[NK]=/NX K/",
    " [NOW] =/N AW/",
    "[N]=/N/",
    // O
    "[OF] =/AX V/",
    "[OROUGH]=/ER OW/",
    "#:[OR] =/ER/",
    "#:[ORS] =/ER Z/",
    "[OR]=/AO R/",
    " [ONE]=/W AH N/",
    "[OW]=/OW/",
    " [OVER]=/OW V ER/",
    "[OV]=/AH V/",
    "[O]^%=/OW/",
    "[O]^EN=/OW/",
    "[O]^I#=/OW/",
    "[OL]D=/OW L/",
    "[OUGHT]=/AO T/",
    "[OUGH]=/AH F/",
    " [OU]=/AW/",
    "H[OU]S#=/AW/",
    "[OUS]=/AX S/",
    "[OUR]=/AO R/",
    "[OULD]=/UH D/",
    "^[OU]^L=/AH/",
    "[OUP]=/UW P/",
    "[OU]=/AW/",
    "[OY]=/OY/",
    "[OING]=/OW IH NX/",
    "[OI]=/OY/",
    "[OOR]=/AO R/",
    "[OOK]=/UH K/",
    "[OOD]=/UH D/",
    "[OO]=/UW/",
    "[O]E=/OW/",
    "[O] =/OW/",
    "[OA]=/OW/",
    " [ONLY]=/OW N L IY/",
    " [ONCE]=/W AH N S/",
    "[ON ' T]=/OW N T/",
    "C[O]N=/AA/",
    "[O]NG=/AO/",
    " ^:[O]N=/AH/",
    "I[ON]=/AX N/",
    "#:[ON] =/AX N/",
    "#^[ON]=/AX N/",
    "[O]ST =/OW/",
    "[OF]^=/AO F/",
    "[OTHER]=/AH DH ER/",
    "[OSS] =/AO S/",
    "#^:[OM]=/AH M/",
    "[O]=/AA/",
    // P
    "[PH]=/F/",
    "[PEOP]=/P IY P/",
    "[POW]=/P AW/",
    "[PUT] =/P UH T/",
    "[P]=/P/",
    // Q
    "[QUAR]=/K W AO R/",
    "[QU]=/K W/",
    "[Q]=/K/",
    // R
    " [RE]^#=/R IY/",
    "[R]=/R/",
    // S
    "[SH]=/SH/",
    "#[SION]=/ZH AX N/",
    "[SOME]=/S AH M/",
    "#[SUR]#=/ZH ER/",
    "[SUR]#=/SH ER/",
    "#[SU]#=/ZH UW/",
    "#[SSU]#=/SH UW/",
    "#[SED] =/Z D/",
    "#[S]#=/Z/",
    "[SAID]=/S EH D/",
    "^[SION]=/SH AX N/",
    "[S]S=/ /",
    ".[S] =/Z/",
    "#:.E[S] =/Z/",
    "#^:##[S] =/Z/",
    "#^:#[S] =/S/",
    "U[S] =/S/",
    " :#[S] =/Z/",
    " [SCH]=/S K/",
    "[S]C+=/ /",
    "#[SM]=/Z M/",
    "#[SN] '=/Z AX N/",
    "[S]=/S/",
    // T
    " [THE] =/DH AX/",
    "[TO] =/T UW/",
    "[THAT] =/DH AE T/",
    " [THIS] =/DH IH S/",
    " [THEY]=/DH EY/",
    " [THERE]=/DH EH R/",
    "[THER]=/DH ER/",
    "[THEIR]=/DH EH R/",
    " [THAN] =/DH AE N/",
    " [THEM] =/DH EH M/",
    "[THESE] =/DH IY Z/",
    " [THEN]=/DH EH N/",
    "[THROUGH]=/TH R UW/",
    "[THOSE]=/DH OW Z/",
    "[THOUGH] =/DH OW/",
    " [THUS]=/DH AH S/",
    "[TH]=/TH/",
    "#:[TED] =/T IH D/",
    "S[TI]#N=/CH/",
    "[TI]O=/SH/",
    "[TI]A=/SH/",
    "[TIEN]=/SH AX N/",
    "[TUR]#=/CH ER/",
    "[TU]A=/CH UW/",
    " [TWO]=/T UW/",
    "[T]=/T/",
    // U
    " [UN]I=/Y UW N/",
    " [UN]=/AH N/",
    " [UPON]=/AX P AO N/",
    "@[UR]#=/UH R/",
    "[UR]#=/Y UH R/",
    "[UR]=/ER/",
    "[U]^ =/AH/",
    "[U]^^=/AH/",
    "[UY]=/AY/",
    " G[U]#=/ /",
    "G[U]%=/ /",
    "G[U]#=/W/",
    "#N[U]=/Y UW/",
    "@[U]=/UW/",
    "[U]=/Y UW/",
    // V
    "[VIEW]=/V Y UW/",
    "[V]=/V/",
    // W
    " [WERE]=/W ER/",
    "[WA]S=/W AA/",
    "[WA]T=/W AA/",
    "[WHERE]=/WH EH R/",
    "[WHAT]=/WH AA T/",
    "[WHOL]=/HH OW L/",
    "[WHO]=/HH UW/",
    "[WH]=/WH/",
    "[WAR]=/W AO R/",
    "[WOR]^=/W ER/",
    "[WR]=/R/",
    "[W]=/W/",
    // X
    "[X]=/K S/",
    // Y
    "[YOUNG]=/Y AH NX/",
    " [YOU]=/Y UW/",
    " [YES]=/Y EH S/",
    " [Y]=/Y/",
    "#^:[Y] =/IY/",
    "#^:[Y]I=/IY/",
    " :[Y] =/AY/",
    " :[Y]#=/AY/",
    " :[Y]^+:#=/IH/",
    " :[Y]^#=/AY/",
    "[Y]=/IH/",
    // Z
    "[Z]=/Z/",
    // NUMBER
    "[0]=/Z IH R OW/",
    "[1]=/W AH N/",
    "[2]=/T UW/",
    "[3]=/TH R IY/",
    "[4]=/F OW R/",
    "[5]=/F AY V/",
    "[6]=/S IH K S/",
    "[7]=/S EH V AX N/",
    "[8]=/EY T/",
    "[9]=/N AY N/",
];

#[derive(Debug, Clone)]
enum Elem {
    Lit(u8),
    Class(u8),
}

#[derive(Debug)]
struct Rule {
    left: Vec<Elem>,
    matched: Vec<u8>,
    right: Vec<Elem>,
    output: Vec<String>,
}

fn parse_context(s: &str) -> Vec<Elem> {
    s.bytes()
        .map(|c| match c {
            b'#' | b'.' | b'%' | b'&' | b'@' | b'^' | b'+' | b':' => Elem::Class(c),
            _ => Elem::Lit(c),
        })
        .collect()
}

fn parse_rule(line: &str) -> Rule {
    let open = line.find('[').expect("rule without [");
    let close = open + line[open..].find(']').expect("rule without ]");
    let eq = close + line[close..].find("=/").expect("rule without =/");
    let out = line[eq + 2..].trim_end_matches('/');
    Rule {
        left: parse_context(&line[..open]),
        matched: line[open + 1..close].as_bytes().to_vec(),
        right: parse_context(&line[close + 1..eq]),
        // "/ /" is silence; "<,>" and the like are pauses, which a single word does not need.
        output: if out.starts_with('<') {
            Vec::new()
        } else {
            out.split([' ', '/']).filter(|t| !t.is_empty()).map(str::to_string).collect()
        },
    }
}

fn rules() -> &'static [Rule] {
    static R: OnceLock<Vec<Rule>> = OnceLock::new();
    R.get_or_init(|| RULES.iter().map(|l| parse_rule(l)).collect())
}

fn is_vowel(c: u8) -> bool {
    matches!(c, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y')
}

fn is_consonant(c: u8) -> bool {
    c.is_ascii_uppercase() && !is_vowel(c)
}

/// All end positions at which `pat` can match `text` starting at `pos`.
fn match_at(pat: &[Elem], text: &[u8], pos: usize, ends: &mut Vec<usize>) {
    let Some((first, rest)) = pat.split_first() else {
        ends.push(pos);
        return;
    };
    let at = |i: usize| text.get(i).copied();
    match first {
        Elem::Lit(c) => {
            if at(pos) == Some(*c) {
                match_at(rest, text, pos + 1, ends);
            }
        }
        Elem::Class(b'#') => {
            let mut i = pos;
            while at(i).is_some_and(is_vowel) {
                i += 1;
                match_at(rest, text, i, ends);
            }
        }
        Elem::Class(b':') => {
            let mut i = pos;
            loop {
                match_at(rest, text, i, ends);
                if at(i).is_some_and(is_consonant) {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        Elem::Class(b'^') => {
            if at(pos).is_some_and(is_consonant) {
                match_at(rest, text, pos + 1, ends);
            }
        }
        Elem::Class(b'.') => {
            if at(pos).is_some_and(|c| b"BDVGJLMNRWZ".contains(&c)) {
                match_at(rest, text, pos + 1, ends);
            }
        }
        Elem::Class(b'+') => {
            if at(pos).is_some_and(|c| b"EIY".contains(&c)) {
                match_at(rest, text, pos + 1, ends);
            }
        }
        Elem::Class(c) => {
            let alts: &[&[u8]] = match c {
                b'%' => &[b"ER", b"E", b"ES", b"ED", b"ING", b"ELY"],
                b'&' => &[b"S", b"C", b"G", b"Z", b"X", b"J", b"CH", b"SH"],
                b'@' => &[b"T", b"S", b"R", b"D", b"L", b"Z", b"N", b"J", b"TH", b"CH", b"SH"],
                _ => unreachable!("unknown context class"),
            };
            for alt in alts {
                if text[pos.min(text.len())..].starts_with(alt) {
                    match_at(rest, text, pos + alt.len(), ends);
                }
            }
        }
    }
}

fn left_matches(pat: &[Elem], text: &[u8], idx: usize) -> bool {
    if pat.is_empty() {
        return true;
    }
    let before = &text[..idx];
    let mut ends = Vec::new();
    (0..=idx).any(|start| {
        ends.clear();
        match_at(pat, before, start, &mut ends);
        ends.contains(&idx)
    })
}

fn right_matches(pat: &[Elem], text: &[u8], pos: usize) -> bool {
    let mut ends = Vec::new();
    match_at(pat, text, pos, &mut ends);
    !ends.is_empty()
}

/// Normalise text the way the report's program does: upper case, a space before and after
/// every run of non-letters, single spaces, and a space at each end.
fn prepare(word: &str) -> Vec<u8> {
    let mut s = String::from(" ");
    let mut prev_letter = false;
    for c in word.chars() {
        let c = c.to_ascii_uppercase();
        let letter = c.is_ascii_uppercase();
        if c.is_whitespace() {
            s.push(' ');
            prev_letter = false;
            continue;
        }
        if !s.ends_with(' ') && letter != prev_letter {
            s.push(' ');
        }
        s.push(c);
        prev_letter = letter;
    }
    s.push(' ');
    let mut out = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if b == b' ' && out.last() == Some(&b' ') {
            continue;
        }
        out.push(b);
    }
    out
}

/// Run the rules on a word and return the phoneme codes of the report (IY, AX, NX, WH, ...).
pub fn translate_codes(word: &str) -> Vec<String> {
    let text = prepare(word);
    let rules = rules();
    let mut out = Vec::new();
    let mut idx = 1;
    while idx < text.len() {
        let rest = &text[idx..];
        let found = rules.iter().find(|r| {
            rest.starts_with(&r.matched)
                && left_matches(&r.left, &text, idx)
                && right_matches(&r.right, &text, idx + r.matched.len())
        });
        match found {
            Some(r) => {
                out.extend(r.output.iter().cloned());
                idx += r.matched.len();
            }
            // A character no rule covers: skipped, as the report's program prints a space.
            None => idx += 1,
        }
    }
    out
}

/// The report's phoneme codes as CMUdict phonemes, without stress (vowels get `Some(0)` for
/// AX, which is always reduced, and `None` otherwise: the stress guess fills them in).
pub fn code_to_phoneme(code: &str) -> Option<Phoneme> {
    let (sym, stress) = match code {
        "AX" => (Sym::AH, Some(0)),
        "NX" => (Sym::NG, None),
        // The report's /hw/; General American has /w/ (CMUdict writes W for "where").
        "WH" => (Sym::W, None),
        other => (Sym::parse(other)?, None),
    };
    Some(Phoneme::new(sym, stress))
}

/// Letter-to-sound for one word: the NRL rules, mapped to CMUdict phonemes (no stress yet).
pub fn letter_to_sound(word: &str) -> Vec<Phoneme> {
    translate_codes(word).iter().filter_map(|c| code_to_phoneme(c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_count_is_the_reports() {
        assert_eq!(RULES.len(), 329);
    }

    #[test]
    fn examples() {
        assert_eq!(translate_codes("hello").join(" "), "HH EH L OW");
        assert_eq!(translate_codes("cat").join(" "), "K AE T");
        assert_eq!(translate_codes("played").join(" "), "P L EY D");
        assert_eq!(translate_codes("don't").join(" "), "D OW N T");
    }
}
