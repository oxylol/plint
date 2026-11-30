//! Text normalisation: from raw text (an LLM's line: contractions, "...", dashes, numbers,
//! names, questions) to words to pronounce and the breaks between them.
//!
//! Numbers: cardinals, ordinals (1st), decimals (3.14), years (1984), decades (1990s), times
//! (3:45, 3 pm), money ($5.50, 100 kr, 12,50 kr, kr 100, SEK, $3 million, $5k, €, £),
//! percentages, signs (-5), ranges (5-10), units (5 km). Abbreviations (Mr. Dr. St. etc.),
//! dotted acronyms (U.S., e.g.), symbols (& % + = @ # ° ~), all-caps acronyms of 2-4 letters
//! spelled out unless the dictionary has them, *emphasis*, and punctuation turned into breaks.

use crate::lexicon::{self, lexicon};
use crate::numbers;

/// How a hyphen inside a word is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Hyphens {
    /// A lyric syllabification ("ho-ly", "to-mor-row") when the joined word is in the
    /// dictionary with exactly that many syllables; otherwise a compound read as separate
    /// words ("well-known", "co-op").
    #[default]
    Auto,
    /// Always syllables of one word (sung lyrics).
    Syllables,
    /// Always separate words.
    Words,
}

/// A break in the text, from punctuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Break {
    Comma,
    Paren,
    Dash,
    Colon,
    Semicolon,
    Ellipsis,
    Period,
    Exclamation,
    Question,
}

/// A word to pronounce.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct NWord {
    /// Lower-case spelling used for the pronunciation ("five", "fbi", "don't").
    pub text: String,
    /// The text it came from ("$5", "FBI", "Don't").
    pub source: String,
    /// Starts with a capital letter in the source.
    pub capitalised: bool,
    /// Emphasised: inside *...* or _..._, or an all-caps word in a mixed-case line.
    pub emphasis: bool,
    /// Speak letter by letter.
    pub spell: bool,
    /// A spelled acronym with a plural -s ("CDs").
    pub plural_s: bool,
    /// The user's hyphenated syllables ("to-mor-row").
    pub syllables: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Word(NWord),
    Break(Break),
}

/// Titles: expanded with or without a period, and their period never ends a sentence.
const TITLES: &[(&str, &str)] = &[
    ("mr", "mister"),
    ("mrs", "missus"),
    ("ms", "miz"),
    ("prof", "professor"),
    ("capt", "captain"),
    ("gen", "general"),
    ("lt", "lieutenant"),
    ("sgt", "sergeant"),
    ("col", "colonel"),
    ("gov", "governor"),
    ("sen", "senator"),
    ("rev", "reverend"),
    ("mt", "mount"),
    ("jr", "junior"),
    ("sr", "senior"),
];

/// Abbreviations expanded only when written with their period.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("vs", "versus"),
    ("etc", "et cetera"),
    ("approx", "approximately"),
    ("dept", "department"),
    ("ave", "avenue"),
    ("blvd", "boulevard"),
    ("vol", "volume"),
    ("fig", "figure"),
    ("inc", "incorporated"),
    ("ltd", "limited"),
    ("jan", "january"),
    ("feb", "february"),
    ("mar", "march"),
    ("apr", "april"),
    ("jun", "june"),
    ("jul", "july"),
    ("aug", "august"),
    ("sep", "september"),
    ("sept", "september"),
    ("oct", "october"),
    ("nov", "november"),
    ("dec", "december"),
    ("mon", "monday"),
    ("tue", "tuesday"),
    ("tues", "tuesday"),
    ("wed", "wednesday"),
    ("thu", "thursday"),
    ("thurs", "thursday"),
    ("fri", "friday"),
    ("sat", "saturday"),
    ("sun", "sunday"),
];

/// Abbreviations whose period may also end the sentence.
const MAY_END: &[&str] = &["etc", "inc", "ltd", "approx"];

/// Dotted forms read as words.
const DOTTED: &[(&str, &str)] = &[("eg", "for example"), ("ie", "that is")];

/// Units after a number: (abbreviation, singular, plural).
const UNITS: &[(&str, &str, &str)] = &[
    ("km", "kilometer", "kilometers"),
    ("kg", "kilogram", "kilograms"),
    ("cm", "centimeter", "centimeters"),
    ("mm", "millimeter", "millimeters"),
    ("mph", "mile per hour", "miles per hour"),
    ("kph", "kilometer per hour", "kilometers per hour"),
    ("ft", "foot", "feet"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("ms", "millisecond", "milliseconds"),
    ("kb", "kilobyte", "kilobytes"),
    ("mb", "megabyte", "megabytes"),
    ("gb", "gigabyte", "gigabytes"),
    ("tb", "terabyte", "terabytes"),
    ("hz", "hertz", "hertz"),
    ("khz", "kilohertz", "kilohertz"),
    ("mhz", "megahertz", "megahertz"),
    ("ghz", "gigahertz", "gigahertz"),
];

/// 2-4 letter acronyms spelled in mixed-case text even though the dictionary has a word
/// spelled the same way and no spelled-out variant.
const ALWAYS_SPELL: &[&str] = &["us", "un", "ai", "id"];

/// Common short words that, written in capitals in mixed-case text, are shouted (emphasis)
/// rather than acronyms. Function words count too.
const SHOUTABLE: &[&str] = &[
    "no", "yes", "not", "all", "now", "ever", "here", "stop", "wait", "run", "go", "die",
    "love", "hate", "want", "need", "real", "true", "more", "less", "very", "too", "why",
    "how", "own", "kill", "help", "look", "see", "know", "this", "that", "now", "out", "get",
    "die", "dead", "god", "good", "bad", "best", "big", "end", "fine", "free", "hey", "oh",
    "wow", "yeah", "nope", "okay",
];

fn fold(c: char) -> Option<&'static str> {
    Some(match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => "A",
        'ç' | 'ć' | 'č' => "c",
        'Ç' | 'Ć' | 'Č' => "C",
        'ď' | 'đ' => "d",
        'Ď' | 'Đ' => "D",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' => "e",
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ę' | 'Ě' => "E",
        'ì' | 'í' | 'î' | 'ï' | 'ī' => "i",
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ī' => "I",
        'ł' => "l",
        'Ł' => "L",
        'ñ' | 'ń' | 'ň' => "n",
        'Ñ' | 'Ń' | 'Ň' => "N",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => "o",
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'Ō' | 'Ő' => "O",
        'ř' => "r",
        'Ř' => "R",
        'ś' | 'š' | 'ş' => "s",
        'Ś' | 'Š' | 'Ş' => "S",
        'ť' => "t",
        'Ť' => "T",
        'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => "u",
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ū' | 'Ů' | 'Ű' => "U",
        'ý' | 'ÿ' => "y",
        'Ý' | 'Ÿ' => "Y",
        'ź' | 'ż' | 'ž' => "z",
        'Ź' | 'Ż' | 'Ž' => "Z",
        'æ' => "ae",
        'Æ' => "AE",
        'œ' => "oe",
        'Œ' => "OE",
        'ß' => "ss",
        'þ' => "th",
        'ð' => "dh",
        _ => return None,
    })
}

/// Unicode cleanup: quotes, dashes, ellipsis, spaces, accented letters.
fn clean(text: &str) -> Vec<char> {
    let src: Vec<char> = text.chars().collect();
    let mut out = Vec::with_capacity(src.len());
    for (i, &c) in src.iter().enumerate() {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201B}' | '\u{2032}' | '`' | '\u{00B4}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2033}' | '\u{00AB}' | '\u{00BB}' => {
                out.push('"')
            }
            // en dash: a range between digits, otherwise a dash
            '\u{2013}' => {
                let digit_before = i > 0 && src[i - 1].is_ascii_digit();
                let digit_after = src.get(i + 1).is_some_and(|c| c.is_ascii_digit());
                out.push(if digit_before && digit_after { '-' } else { '\u{2014}' });
            }
            '\u{2014}' | '\u{2015}' => out.push('\u{2014}'),
            '\u{2212}' => out.push('-'),
            '\u{2026}' => out.extend(['.', '.', '.']),
            c if c.is_whitespace() => out.push(' '),
            c => match fold(c) {
                Some(s) => out.extend(s.chars()),
                None => out.push(c),
            },
        }
    }
    out
}

fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

struct Scanner {
    c: Vec<char>,
    i: usize,
    items: Vec<Item>,
    emphasis: bool,
    mixed_case: bool,
    hyphens: Hyphens,
    /// The value of the number just emitted (for units and "per").
    last_number: Option<f64>,
}

/// Normalise a text into words and breaks.
pub fn normalize(text: &str, hyphens: Hyphens) -> Vec<Item> {
    let c = clean(text);
    let mixed_case = c.iter().any(|c| c.is_ascii_lowercase());
    let mut s = Scanner {
        c,
        i: 0,
        items: Vec::new(),
        emphasis: false,
        mixed_case,
        hyphens,
        last_number: None,
    };
    s.run();
    s.items
}

impl Scanner {
    fn at(&self, j: usize) -> Option<char> {
        self.c.get(j).copied()
    }

    fn prev_char(&self) -> Option<char> {
        if self.i == 0 {
            None
        } else {
            self.at(self.i - 1)
        }
    }

    fn word(&mut self, text: &str, source: &str) {
        for w in text.split_whitespace() {
            self.items.push(Item::Word(NWord {
                text: w.to_string(),
                source: source.to_string(),
                emphasis: self.emphasis,
                ..Default::default()
            }));
        }
    }

    fn brk(&mut self, b: Break) {
        self.items.push(Item::Break(b));
        self.last_number = None;
    }

    /// The next non-space character from `j`, and its index.
    fn next_non_space(&self, mut j: usize) -> Option<(usize, char)> {
        while let Some(c) = self.at(j) {
            if c != ' ' {
                return Some((j, c));
            }
            j += 1;
        }
        None
    }

    /// Does the text at `j` start with `word` (case-insensitive) followed by a non-letter?
    fn word_at(&self, j: usize, word: &str) -> bool {
        let n = word.len();
        let ok = word
            .chars()
            .enumerate()
            .all(|(k, w)| self.at(j + k).is_some_and(|c| c.to_ascii_lowercase() == w));
        ok && !self.at(j + n).is_some_and(is_letter)
    }

    fn run(&mut self) {
        while let Some(c) = self.at(self.i) {
            match c {
                ' ' => self.i += 1,
                '*' | '_' => {
                    while self.at(self.i) == Some(c) {
                        self.i += 1;
                    }
                    self.emphasis = !self.emphasis;
                }
                '$' | '\u{20AC}' | '\u{00A3}' if self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit()) => {
                    self.number()
                }
                '0'..='9' => self.number(),
                '.' if self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit())
                    && !self.prev_char().is_some_and(|p| p.is_ascii_digit()) =>
                {
                    self.number()
                }
                '-' if self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit())
                    && self.prev_char().is_none_or(|p| p == ' ' || p == '(') =>
                {
                    self.number()
                }
                c if is_letter(c) => self.letters(),
                '\'' => {
                    // a leading apostrophe ('cause, 'em) or a quote mark
                    if self.at(self.i + 1).is_some_and(is_letter) {
                        let save = self.i;
                        self.i += 1;
                        let (raw, end) = self.scan_word();
                        let with = format!("'{}", raw.to_ascii_lowercase());
                        if lexicon().contains(&with) {
                            self.i = end;
                            let source = format!("'{raw}");
                            self.push_plain(&with, &source, false);
                            continue;
                        }
                        self.i = save + 1;
                    } else {
                        self.i += 1;
                    }
                }
                '.' => {
                    let mut n = 0;
                    while matches!(self.at(self.i), Some('.') | Some(' ')) {
                        if self.at(self.i) == Some('.') {
                            n += 1;
                        }
                        // ". . ." counts as an ellipsis; stop at a space not followed by a dot
                        if self.at(self.i) == Some(' ') && self.at(self.i + 1) != Some('.') {
                            break;
                        }
                        self.i += 1;
                    }
                    self.brk(if n >= 2 { Break::Ellipsis } else { Break::Period });
                }
                ',' => {
                    self.i += 1;
                    self.brk(Break::Comma);
                }
                ';' => {
                    self.i += 1;
                    self.brk(Break::Semicolon);
                }
                ':' => {
                    self.i += 1;
                    self.brk(Break::Colon);
                }
                '?' | '!' => {
                    let mut q = false;
                    while let Some(p @ ('?' | '!')) = self.at(self.i) {
                        q |= p == '?';
                        self.i += 1;
                    }
                    self.brk(if q { Break::Question } else { Break::Exclamation });
                }
                '-' | '\u{2014}' => {
                    while matches!(self.at(self.i), Some('-') | Some('\u{2014}')) {
                        self.i += 1;
                    }
                    self.brk(Break::Dash);
                }
                '(' | ')' | '[' | ']' | '{' | '}' => {
                    self.i += 1;
                    self.brk(Break::Paren);
                }
                '&' => self.symbol("and"),
                '+' => self.symbol("plus"),
                '=' => self.symbol("equals"),
                '@' => self.symbol("at"),
                '%' => self.symbol("percent"),
                '\u{00B0}' => self.symbol("degrees"),
                '~' => self.symbol("about"),
                '\u{00D7}' => self.symbol("times"),
                '<' => self.symbol("less than"),
                '>' => self.symbol("greater than"),
                '#' => {
                    let w = if self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit()) {
                        "number"
                    } else {
                        "hash"
                    };
                    self.symbol(w)
                }
                _ => self.i += 1, // quotes, slashes, emoji and the rest are not spoken
            }
        }
    }

    fn symbol(&mut self, w: &str) {
        let src = self.c[self.i].to_string();
        self.i += 1;
        self.word(w, &src);
        self.last_number = None;
    }

    /// Scan letters with internal apostrophes, hyphens and a trailing plural apostrophe.
    fn scan_word(&self) -> (String, usize) {
        let mut j = self.i;
        let mut s = String::new();
        loop {
            match self.at(j) {
                Some(c) if is_letter(c) => {
                    s.push(c);
                    j += 1;
                }
                Some('\'') if !s.is_empty() && self.at(j + 1).is_some_and(is_letter) => {
                    s.push('\'');
                    j += 1;
                }
                Some('\'') if s.ends_with(['s', 'S']) && !self.at(j + 1).is_some_and(is_letter) => {
                    s.push('\'');
                    j += 1;
                    break;
                }
                Some('-') if !s.is_empty() && s.ends_with(is_letter) && self.at(j + 1).is_some_and(is_letter) => {
                    s.push('-');
                    j += 1;
                }
                _ => break,
            }
        }
        (s, j)
    }

    /// A dotted acronym or abbreviation ("U.S.", "e.g.", "a.m.") at the cursor, as its letters.
    fn scan_dotted(&self) -> Option<(String, usize)> {
        let mut j = self.i;
        let mut letters = String::new();
        while self.at(j).is_some_and(is_letter) && self.at(j + 1) == Some('.') {
            letters.push(self.at(j).unwrap());
            j += 2;
            if !self.at(j).is_some_and(is_letter) {
                break;
            }
        }
        if letters.len() >= 2 && !self.at(j).is_some_and(is_letter) {
            Some((letters, j))
        } else {
            None
        }
    }

    /// After an abbreviation's period: does the sentence end there too?
    fn sentence_ends_after(&self, j: usize) -> bool {
        match self.next_non_space(j) {
            None => true,
            Some((_, c)) => c.is_ascii_uppercase(),
        }
    }

    fn letters(&mut self) {
        let start = self.i;
        if let Some((letters, end)) = self.scan_dotted() {
            self.i = end;
            let lower = letters.to_ascii_lowercase();
            let source: String = self.c[start..end].iter().collect();
            if let Some((_, w)) = DOTTED.iter().find(|(k, _)| *k == lower) {
                self.word(w, &source);
            } else {
                self.push_spelled(&lower, &source, false);
            }
            if self.sentence_ends_after(end) {
                self.brk(Break::Period);
            }
            return;
        }
        let (raw, end) = self.scan_word();
        self.i = end;
        let lower = raw.to_ascii_lowercase();
        let has_period = self.at(end) == Some('.') && self.at(end + 1) != Some('.');

        // currency written before the number: "kr 100", "SEK 100"
        if matches!(lower.as_str(), "kr" | "sek") {
            if let Some((j, d)) = self.next_non_space(end + usize::from(has_period)) {
                if d.is_ascii_digit() {
                    self.i = j;
                    self.number_with(Some(Currency::Krona));
                    return;
                }
            }
        }

        // units after a number ("5 km", "100ms")
        if let Some(n) = self.last_number {
            if let Some((_, one, many)) = UNITS.iter().find(|(k, _, _)| *k == lower) {
                self.word(if n == 1.0 { one } else { many }, &raw);
                self.last_number = None;
                return;
            }
        }
        self.last_number = None;

        // titles and abbreviations
        if let Some((_, w)) = TITLES.iter().find(|(k, _)| *k == lower) {
            let bare = matches!(lower.as_str(), "mr" | "mrs" | "ms");
            if has_period || bare {
                if has_period {
                    self.i += 1;
                }
                self.word(w, &raw);
                if has_period && matches!(lower.as_str(), "jr" | "sr") && self.sentence_ends_after(self.i) {
                    self.brk(Break::Period);
                }
                return;
            }
        }
        if lower == "st" || lower == "dr" {
            if has_period {
                self.i += 1;
            }
            let next_cap = self
                .next_non_space(self.i)
                .is_some_and(|(_, c)| c.is_ascii_uppercase());
            let w = match (lower.as_str(), next_cap) {
                ("st", true) => "saint",
                ("st", false) => "street",
                ("dr", true) => "doctor",
                _ => "drive",
            };
            self.word(w, &raw);
            return;
        }
        if has_period {
            if let Some((_, w)) = ABBREVIATIONS.iter().find(|(k, _)| *k == lower) {
                self.i += 1;
                self.word(w, &raw);
                if MAY_END.contains(&lower.as_str()) && self.sentence_ends_after(self.i) {
                    self.brk(Break::Period);
                }
                return;
            }
            if lower == "no" && self.next_non_space(self.i + 1).is_some_and(|(_, c)| c.is_ascii_digit()) {
                self.i += 1;
                self.word("number", &raw);
                return;
            }
            // an initial ("George W. Bush", "J. R. R. Tolkien"): no sentence break when a
            // capitalised word follows and a capitalised word or another initial is around it
            if raw.len() == 1 && raw.chars().all(|c| c.is_ascii_uppercase()) {
                let next = self.next_non_space(self.i + 1);
                let next_cap = next.is_some_and(|(_, c)| c.is_ascii_uppercase());
                let next_initial = next.is_some_and(|(j, _)| {
                    self.at(j + 1) == Some('.') && !self.at(j + 2).is_some_and(is_letter)
                });
                let prev_cap = matches!(self.items.last(), Some(Item::Word(w)) if w.capitalised);
                if next_cap && (prev_cap || next_initial) {
                    self.i += 1;
                    self.push_spelled(&lower, &raw, false);
                    return;
                }
            }
        }

        if raw.contains('-') {
            self.hyphenated(&raw);
            return;
        }
        self.push_word(&raw);
    }

    fn hyphenated(&mut self, raw: &str) {
        let parts: Vec<&str> = raw.split('-').filter(|p| !p.is_empty()).collect();
        let joined: String = parts.concat().to_ascii_lowercase();
        let lyric = match self.hyphens {
            Hyphens::Words => false,
            Hyphens::Syllables => true,
            Hyphens::Auto => {
                let lex = lexicon();
                let variants = lex
                    .variants(&joined)
                    .or_else(|| lexicon::morphology(&joined).map(|p| vec![p]));
                variants.is_some_and(|v| v.iter().any(|p| lexicon::vowel_count(p) == parts.len()))
            }
        };
        if lyric && parts.len() > 1 {
            self.items.push(Item::Word(NWord {
                text: joined,
                source: raw.to_string(),
                capitalised: raw.starts_with(|c: char| c.is_ascii_uppercase()),
                emphasis: self.emphasis,
                syllables: Some(parts.iter().map(|p| p.to_ascii_lowercase()).collect()),
                ..Default::default()
            }));
        } else {
            for p in parts {
                self.push_word(p);
            }
        }
    }

    fn push_spelled(&mut self, letters: &str, source: &str, plural_s: bool) {
        self.items.push(Item::Word(NWord {
            text: letters.to_ascii_lowercase(),
            source: source.to_string(),
            capitalised: source.starts_with(|c: char| c.is_ascii_uppercase()),
            emphasis: self.emphasis,
            spell: true,
            plural_s,
            ..Default::default()
        }));
    }

    fn push_plain(&mut self, text: &str, source: &str, emphasis: bool) {
        self.items.push(Item::Word(NWord {
            text: text.to_string(),
            source: source.to_string(),
            capitalised: source.starts_with(|c: char| c.is_ascii_uppercase()),
            emphasis: self.emphasis || emphasis,
            ..Default::default()
        }));
    }

    /// A plain word, with the all-caps acronym rule.
    fn push_word(&mut self, raw: &str) {
        let lower = raw.to_ascii_lowercase();
        let letters: Vec<char> = raw.chars().filter(|c| is_letter(*c)).collect();
        let all_caps = letters.len() >= 2 && letters.iter().all(|c| c.is_ascii_uppercase());
        let lex = lexicon();
        // "CDs": a spelled acronym with a plural
        if raw.len() >= 3 && raw.len() <= 5 && raw.ends_with('s') {
            let stem = &raw[..raw.len() - 1];
            if stem.len() >= 2 && stem.chars().all(|c| c.is_ascii_uppercase()) && !lex.contains(&lower) {
                self.push_spelled(stem, raw, true);
                return;
            }
        }
        if all_caps && letters.len() == raw.len() {
            let n = letters.len();
            if (2..=4).contains(&n) {
                let spelled = lexicon::spell(&lower);
                let strip = |p: &Vec<crate::phone::Phoneme>| -> Vec<crate::phone::Sym> {
                    p.iter().map(|x| x.sym).collect()
                };
                let spelled_syms = strip(&spelled);
                match lex.variants(&lower) {
                    Some(v) => {
                        let has_spelled = v.iter().any(|p| strip(p) == spelled_syms);
                        if self.mixed_case && (has_spelled || ALWAYS_SPELL.contains(&lower.as_str())) {
                            self.push_spelled(&lower, raw, false);
                        } else {
                            // a common word in capitals in mixed-case text is shouted ("NO");
                            // an acronym said as a word ("NASA") is not
                            let common = crate::function_words::is_function_word(&lower)
                                || SHOUTABLE.contains(&lower.as_str());
                            self.push_plain(&lower, raw, self.mixed_case && common);
                        }
                    }
                    None => self.push_spelled(&lower, raw, false),
                }
                return;
            }
            // a longer word in capitals in mixed-case text is shouted
            self.push_plain(&lower, raw, self.mixed_case);
            return;
        }
        self.push_plain(&lower, raw, false);
    }

    fn number(&mut self) {
        self.number_with(None)
    }

    fn number_with(&mut self, prefix: Option<Currency>) {
        let start = self.i;
        let mut negative = false;
        let mut currency = prefix;
        if self.at(self.i) == Some('-') {
            negative = true;
            self.i += 1;
        }
        match self.at(self.i) {
            Some('$') => {
                currency = Some(Currency::Dollar);
                self.i += 1;
            }
            Some('\u{20AC}') => {
                currency = Some(Currency::Euro);
                self.i += 1;
            }
            Some('\u{00A3}') => {
                currency = Some(Currency::Pound);
                self.i += 1;
            }
            _ => {}
        }
        // integer part with thousands commas
        let mut int = String::new();
        let mut had_comma = false;
        let mut swedish_decimal: Option<String> = None;
        loop {
            match self.at(self.i) {
                Some(d) if d.is_ascii_digit() => {
                    int.push(d);
                    self.i += 1;
                }
                Some(',') if !int.is_empty() => {
                    let n = (1..=4).take_while(|k| self.at(self.i + k).is_some_and(|d| d.is_ascii_digit())).count();
                    if n == 3 {
                        had_comma = true;
                        self.i += 1;
                    } else if n == 2 && !had_comma {
                        // "12,50" is a Swedish decimal comma (kept if kronor follow)
                        let f: String = [self.at(self.i + 1).unwrap(), self.at(self.i + 2).unwrap()].iter().collect();
                        swedish_decimal = Some(f);
                        self.i += 3;
                        break;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        // decimals
        let mut frac: Option<String> = None;
        if swedish_decimal.is_none()
            && self.at(self.i) == Some('.')
            && self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit())
        {
            self.i += 1;
            let mut f = String::new();
            while let Some(d) = self.at(self.i).filter(|d| d.is_ascii_digit()) {
                f.push(d);
                self.i += 1;
            }
            frac = Some(f);
        }
        // time
        let mut time: Option<(u64, u64)> = None;
        if frac.is_none()
            && currency.is_none()
            && !had_comma
            && swedish_decimal.is_none()
            && self.at(self.i) == Some(':')
            && self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit())
            && self.at(self.i + 2).is_some_and(|d| d.is_ascii_digit())
            && !self.at(self.i + 3).is_some_and(|d| d.is_ascii_digit())
        {
            let h: u64 = int.parse().unwrap_or(99);
            let m: u64 = [self.at(self.i + 1).unwrap(), self.at(self.i + 2).unwrap()]
                .iter()
                .collect::<String>()
                .parse()
                .unwrap_or(99);
            if h <= 24 && m < 60 {
                time = Some((h, m));
                self.i += 3;
            }
        }
        // kronor after the number: "100 kr", "100kr", "100:-", "100 SEK"
        if currency.is_none() && time.is_none() {
            if self.at(self.i) == Some(':') && self.at(self.i + 1) == Some('-') {
                currency = Some(Currency::Krona);
                self.i += 2;
            } else if let Some((j, _)) = self.next_non_space(self.i) {
                if j - self.i <= 1 && (self.word_at(j, "kr") || self.word_at(j, "sek") || self.word_at(j, "kronor")) {
                    let len = if self.word_at(j, "kr") { 2 } else if self.word_at(j, "sek") { 3 } else { 6 };
                    currency = Some(Currency::Krona);
                    self.i = j + len;
                    if self.at(self.i) == Some('.') && !self.sentence_ends_after(self.i + 1) {
                        self.i += 1;
                    }
                }
            }
        }
        let source: String = self.c[start..self.i].iter().collect();
        if swedish_decimal.is_some() && currency != Some(Currency::Krona) {
            // not a decimal after all: "1,50" outside kronor reads as two numbers
            let f = swedish_decimal.take().unwrap();
            let words = numbers::number_string(&int);
            self.word(&words, &source);
            self.brk(Break::Comma);
            self.word(&numbers::number_string(&f), &source);
            self.last_number = f.parse().ok();
            return;
        }
        if frac.is_none() {
            frac = swedish_decimal;
        }

        let mut words = String::new();
        if negative {
            words.push_str("minus ");
        }
        let value: f64 = format!("{}.{}", if int.is_empty() { "0" } else { &int }, frac.as_deref().unwrap_or("0"))
            .parse()
            .unwrap_or(0.0);

        if let Some((h, m)) = time {
            let ampm = self.am_pm();
            words.push_str(&numbers::time(h, m, ampm.is_some()));
            if let Some(ap) = ampm {
                words.push(' ');
                words.push_str(ap);
            }
            self.word(&words, &source);
            self.last_number = None;
            return;
        }

        if let Some(cur) = currency {
            // "$3 million", "$5k", "$2bn"
            let mut scale: Option<&str> = None;
            for (suffix, s) in [("k", "thousand"), ("m", "million"), ("bn", "billion"), ("b", "billion")] {
                if self.word_at(self.i, suffix) {
                    scale = Some(s);
                    self.i += suffix.len();
                    break;
                }
            }
            if scale.is_none() {
                if let Some((j, _)) = self.next_non_space(self.i) {
                    for s in ["thousand", "million", "billion", "trillion"] {
                        if self.word_at(j, s) {
                            scale = Some(s);
                            self.i = j + s.len();
                            break;
                        }
                    }
                }
            }
            let (one, many, cents) = cur.units();
            match scale {
                Some(s) => {
                    let n = match &frac {
                        Some(f) => numbers::decimal(&int, f),
                        None => numbers::number_string(&int),
                    };
                    words.push_str(&format!("{n} {s} {many}"));
                }
                None => words.push_str(&numbers::money(&int, frac.as_deref(), (one, many), cents)),
            }
            let source: String = self.c[start..self.i].iter().collect();
            self.word(&words, &source);
            self.last_number = None;
            return;
        }

        // suffixes: %, ordinal, decade plural, degrees
        let suffix_at = self.i;
        let ord = ["st", "nd", "rd", "th"].iter().find(|s| self.word_at(suffix_at, s)).copied();
        let n_int: Option<u64> = if int.len() <= 18 { int.parse().ok() } else { None };
        if let (Some(s), Some(n), None) = (ord, n_int, &frac) {
            self.i += s.len();
            words.push_str(&numbers::ordinal(n));
            let source: String = self.c[start..self.i].iter().collect();
            self.word(&words, &source);
            self.last_number = None;
            return;
        }
        let plural = if self.word_at(suffix_at, "s") {
            Some(1)
        } else if self.at(suffix_at) == Some('\'') && self.word_at(suffix_at + 1, "s") {
            Some(2)
        } else {
            None
        };

        let base = match (&frac, n_int) {
            (Some(f), _) => numbers::decimal(&int, f),
            (None, Some(n)) if !had_comma && int.len() == 4 && numbers::is_year(n) && !negative => numbers::year(n),
            (None, _) if int.is_empty() => String::new(),
            (None, _) => numbers::number_string(&int),
        };
        if let Some(len) = plural {
            self.i += len;
            words.push_str(&numbers::plural(&base));
        } else {
            words.push_str(&base);
        }

        // percent, degrees, ranges, am/pm
        let mut after = String::new();
        if let Some((j, c)) = self.next_non_space(self.i) {
            if c == '%' && j - self.i <= 1 {
                self.i = j + 1;
                after.push_str(" percent");
            } else if c == '\u{00B0}' && j - self.i <= 1 {
                self.i = j + 1;
                after.push_str(if value == 1.0 { " degree" } else { " degrees" });
                if self.word_at(self.i, "c") {
                    self.i += 1;
                    after.push_str(" celsius");
                } else if self.word_at(self.i, "f") {
                    self.i += 1;
                    after.push_str(" fahrenheit");
                }
            }
        }
        if after.is_empty() && frac.is_none() && n_int.is_some_and(|n| (1..=12).contains(&n)) {
            if let Some(ap) = self.am_pm() {
                after.push(' ');
                after.push_str(ap);
            }
        }
        words.push_str(&after);
        let source: String = self.c[start..self.i].iter().collect();
        self.word(&words, &source);
        self.last_number = Some(if negative { -value } else { value });

        // a range "5-10" reads "five to ten"
        if self.at(self.i) == Some('-') && self.at(self.i + 1).is_some_and(|d| d.is_ascii_digit()) {
            self.i += 1;
            self.word("to", "-");
            self.number();
        }
    }

    /// "am", "pm", "a.m.", "p.m." after a time or an hour: consumed, returned as letters.
    fn am_pm(&mut self) -> Option<&'static str> {
        let (j, _) = self.next_non_space(self.i)?;
        if j - self.i > 1 {
            return None;
        }
        for (w, out) in [("am", "a m"), ("pm", "p m")] {
            if self.word_at(j, w) {
                self.i = j + 2;
                return Some(out);
            }
        }
        for (w, out) in [("a.m.", "a m"), ("p.m.", "p m"), ("a.m", "a m"), ("p.m", "p m")] {
            let n = w.len();
            let ok = w
                .chars()
                .enumerate()
                .all(|(k, ch)| self.at(j + k).is_some_and(|c| c.to_ascii_lowercase() == ch));
            if ok && !self.at(j + n).is_some_and(is_letter) {
                self.i = j + n;
                // the final period may also end the sentence
                if w.ends_with('.') && self.sentence_ends_after(self.i) {
                    self.i -= 1;
                }
                return Some(out);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Currency {
    Dollar,
    Euro,
    Pound,
    Krona,
}

impl Currency {
    fn units(self) -> (&'static str, &'static str, Option<(&'static str, &'static str)>) {
        match self {
            Currency::Dollar => ("dollar", "dollars", Some(("cent", "cents"))),
            Currency::Euro => ("euro", "euros", Some(("cent", "cents"))),
            Currency::Pound => ("pound", "pounds", Some(("penny", "pence"))),
            Currency::Krona => ("krona", "kronor", None),
        }
    }
}

/// The normalised text as a plain string of words and break marks (for checking by hand).
pub fn to_text(items: &[Item]) -> String {
    let mut s = String::new();
    for it in items {
        match it {
            Item::Word(w) => {
                if !s.is_empty() {
                    s.push(' ');
                }
                if w.emphasis {
                    s.push('*');
                }
                match (&w.syllables, w.spell) {
                    (Some(p), _) => s.push_str(&p.join("-")),
                    (None, true) => {
                        s.push_str(&w.text.to_ascii_uppercase());
                        if w.plural_s {
                            s.push('s');
                        }
                    }
                    (None, false) => s.push_str(&w.text),
                }
                if w.emphasis {
                    s.push('*');
                }
            }
            Item::Break(b) => s.push_str(match b {
                Break::Comma => ",",
                Break::Paren => " |",
                Break::Dash => " --",
                Break::Colon => ":",
                Break::Semicolon => ";",
                Break::Ellipsis => "...",
                Break::Period => ".",
                Break::Exclamation => "!",
                Break::Question => "?",
            }),
        }
    }
    s
}
