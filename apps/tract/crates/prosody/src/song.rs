//! Songs: the notation in `SONG.md`, parsed into notes with syllables and sung.
//!
//! ```text
//! <sing tempo=100 time=3/4>
//! (mf) Dai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6) (r:3)
//! </sing>
//! ```
//!
//! A word is followed by its notes in parentheses, one per syllable (a hyphenated word has
//! exactly as many syllables as parts); notes joined by `-` are a slur, one syllable over them.
//! A note is a pitch (`G3`, `Eb2`, `F#3`; without an octave, the one nearest the note before)
//! and a length in beats after `:` (1 when left out; `1.5`, `1/2`). `(r:2)` is a rest,
//! `(p)` ... `(ff)`, `(cresc)`, `(dim)` are dynamics, `|` a bar line (checked against `time`).
//!
//! # Singing
//!
//! - The vowel starts on the beat; the onset consonants come before it, taking their time from
//!   the note before (or the rest); the coda ends the note. That is where singers put them:
//!   J. Sundberg and J. Bauer-Huppmann (2007), "When does a sung tone start?", J. Voice 21(3),
//!   285-293. Consonants keep their speech durations (Klatt's, from `english`) unless the
//!   notes are too short, then they shrink so the vowel keeps `min_vowel_share` of its note.
//! - F0: the notes, joined by a short raised-cosine portamento; vibrato on long notes, after a
//!   delay and a fade-in (rate about 5.5 Hz, extent ±30-50 cents: J. Sundberg 1987, The
//!   Science of the Singing Voice, ch. 8; E. Prame 1994, "Measurements of the vibrato rate of
//!   ten singers", JASA 96(4), 1979-1984); and a slow random drift of a few cents with a fixed
//!   seed (the "fine fluctuation" of T. Saitou, M. Unoki and M. Akagi 2005, "Development of an
//!   F0 control model based on F0 dynamic characteristics for singing-voice synthesis",
//!   Speech Communication 46, 405-417).
//! - Loudness: the dynamics as dB, crescendo and diminuendo as ramps to the next mark, a
//!   small accent on the first beat of a bar when `time` is given.

use crate::track::{self, midi_to_hz, plateau, smoothstep};
use crate::{Mode, Performance, Section, TimedNote, TimedPhone};
use english::{Hyphens, Options, Syllable, Utterance};
use std::fmt;

/// Where something is in the text: line and column, from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Pos {
    pub line: usize,
    pub column: usize,
}

impl Pos {
    /// The position of a byte offset in a text.
    pub fn of(src: &str, offset: usize) -> Pos {
        let before = &src[..offset.min(src.len())];
        let line = before.matches('\n').count() + 1;
        let col_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
        Pos { line, column: before[col_start..].chars().count() + 1 }
    }
}

/// A song that cannot be sung, and where.
#[derive(Clone, Debug, PartialEq)]
pub struct SongError {
    pub pos: Pos,
    /// The text at the place ("fire(C3 D3)").
    pub near: String,
    pub message: String,
}

impl fmt::Display for SongError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}, column {}", self.pos.line, self.pos.column)?;
        if !self.near.is_empty() {
            write!(f, ", at \"{}\"", self.near)?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for SongError {}

fn err(src: &str, offset: usize, near: &str, message: impl Into<String>) -> SongError {
    let near: String = near.chars().take(40).collect();
    SongError { pos: Pos::of(src, offset), near, message: message.into() }
}

/// Dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dynamic {
    Pianissimo,
    Piano,
    MezzoPiano,
    MezzoForte,
    Forte,
    Fortissimo,
    /// louder until the next mark
    Crescendo,
    /// softer until the next mark
    Diminuendo,
}

impl Dynamic {
    fn parse(s: &str) -> Option<Dynamic> {
        Some(match s.to_ascii_lowercase().trim_end_matches('.') {
            "pp" => Dynamic::Pianissimo,
            "p" => Dynamic::Piano,
            "mp" => Dynamic::MezzoPiano,
            "mf" => Dynamic::MezzoForte,
            "f" => Dynamic::Forte,
            "ff" => Dynamic::Fortissimo,
            "cresc" | "crescendo" | "<" => Dynamic::Crescendo,
            "dim" | "decresc" | "diminuendo" | ">" => Dynamic::Diminuendo,
            _ => return None,
        })
    }
    /// Index into `Params::dynamics_db`, for the levels.
    fn level_index(self) -> Option<usize> {
        match self {
            Dynamic::Pianissimo => Some(0),
            Dynamic::Piano => Some(1),
            Dynamic::MezzoPiano => Some(2),
            Dynamic::MezzoForte => Some(3),
            Dynamic::Forte => Some(4),
            Dynamic::Fortissimo => Some(5),
            _ => None,
        }
    }
}

/// A written note.
#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    /// MIDI number as written (60 = C4), before transposition.
    pub midi: f64,
    pub beats: f64,
    pub pos: Pos,
}

/// One thing in a song body.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    /// A lyric word with one group of notes per syllable (a group of several is a slur).
    Word { text: String, groups: Vec<Vec<Note>>, pos: Pos, near: String },
    Rest { beats: f64, pos: Pos },
    Dynamic { mark: Dynamic, pos: Pos },
}

/// A parsed song.
#[derive(Clone, Debug, PartialEq)]
pub struct Song {
    /// Beats a minute (a beat is the time signature's lower number, a quarter by default).
    pub tempo_bpm: f64,
    /// Time signature (beats a bar, beat unit).
    pub time: Option<(u32, u32)>,
    /// Semitones; without it the song is moved by whole octaves to suit the voice.
    pub transpose: Option<f64>,
    pub items: Vec<Item>,
    /// Where the bar lines are, in beats from the start.
    pub bars: Vec<f64>,
    /// Where the song starts in its text.
    pub pos: Pos,
}

impl Song {
    /// The written lyrics, as words ("Dai-sy Dai-sy give me...").
    pub fn lyrics(&self) -> String {
        self.items
            .iter()
            .filter_map(|it| match it {
                Item::Word { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Total length in beats.
    pub fn beats(&self) -> f64 {
        self.items
            .iter()
            .map(|it| match it {
                Item::Word { groups, .. } => groups.iter().flatten().map(|n| n.beats).sum(),
                Item::Rest { beats, .. } => *beats,
                _ => 0.0,
            })
            .sum()
    }
}

pub const DEFAULT_TEMPO: f64 = 90.0;

/// Parse a song: a `<sing ...> ... </sing>` block, or a bare body (default tempo, no time
/// signature).
pub fn parse(text: &str) -> Result<Song, SongError> {
    let t = text.trim_start();
    let lead = text.len() - t.len();
    if t.len() >= 5 && t[..5].eq_ignore_ascii_case("<sing") {
        let (song, end) = parse_block(text, lead)?;
        let rest = &text[end..];
        if !rest.trim().is_empty() {
            let off = end + (rest.len() - rest.trim_start().len());
            return Err(err(text, off, rest.trim(), "text after </sing>: a song is one <sing>...</sing> block (use prosody::reply for speech and song together)"));
        }
        Ok(song)
    } else {
        let (items, bars) = parse_body(text, 0, text.len(), None)?;
        Ok(Song { tempo_bpm: DEFAULT_TEMPO, time: None, transpose: None, items, bars, pos: Pos::of(text, lead) })
    }
}

/// Parse the `<sing ...>...</sing>` block that starts at byte `start` of `src`; returns the
/// song and the byte offset just after `</sing>`.
pub fn parse_block(src: &str, start: usize) -> Result<(Song, usize), SongError> {
    let open_end = match src[start..].find('>') {
        Some(i) => start + i,
        None => return Err(err(src, start, "<sing", "the <sing tag is not closed with >")),
    };
    let attrs = &src[start + 5..open_end];
    if attrs.contains('<') {
        return Err(err(src, start, "<sing", "the <sing tag is not closed with >"));
    }
    let mut song =
        Song { tempo_bpm: DEFAULT_TEMPO, time: None, transpose: None, items: Vec::new(), bars: Vec::new(), pos: Pos::of(src, start) };
    // attributes
    let mut i = start + 5;
    let at_end = |i: usize| i >= open_end;
    let bytes = src.as_bytes();
    loop {
        while !at_end(i) && (bytes[i] as char).is_whitespace() {
            i += 1;
        }
        if at_end(i) {
            break;
        }
        if bytes[i] == b'/' {
            return Err(err(src, i, "/>", "a song needs its notes between <sing> and </sing>"));
        }
        let name_start = i;
        while !at_end(i) && bytes[i] != b'=' && !(bytes[i] as char).is_whitespace() {
            i += 1;
        }
        let name = &src[name_start..i];
        while !at_end(i) && (bytes[i] as char).is_whitespace() {
            i += 1;
        }
        if at_end(i) || bytes[i] != b'=' {
            return Err(err(src, name_start, name, format!("write the setting as name=value (tempo=90, time=3/4, transpose=-12), not \"{name}\"")));
        }
        i += 1;
        while !at_end(i) && (bytes[i] as char).is_whitespace() {
            i += 1;
        }
        let quoted = !at_end(i) && (bytes[i] == b'"' || bytes[i] == b'\'');
        let value_start = if quoted { i + 1 } else { i };
        if quoted {
            let q = bytes[i];
            i += 1;
            while !at_end(i) && bytes[i] != q {
                i += 1;
            }
        } else {
            while !at_end(i) && !(bytes[i] as char).is_whitespace() {
                i += 1;
            }
        }
        let value = &src[value_start..i.min(open_end)];
        if quoted && !at_end(i) {
            i += 1;
        }
        let near = &src[name_start..i.min(open_end)];
        match name.to_ascii_lowercase().as_str() {
            "tempo" | "bpm" => {
                let v: f64 = value.trim().parse().map_err(|_| err(src, name_start, near, "tempo is beats a minute, a number such as tempo=90"))?;
                if !(20.0..=400.0).contains(&v) {
                    return Err(err(src, name_start, near, "tempo should be between 20 and 400 beats a minute"));
                }
                song.tempo_bpm = v;
            }
            "time" | "meter" => {
                let parts: Vec<&str> = value.trim().split('/').collect();
                let parsed = if parts.len() == 2 {
                    match (parts[0].trim().parse::<u32>(), parts[1].trim().parse::<u32>()) {
                        (Ok(a), Ok(b)) if a > 0 && a <= 32 && matches!(b, 1 | 2 | 4 | 8 | 16) => Some((a, b)),
                        _ => None,
                    }
                } else {
                    None
                };
                song.time = Some(parsed.ok_or_else(|| err(src, name_start, near, "time is a time signature such as time=4/4, 3/4 or 6/8"))?);
            }
            "transpose" => {
                let v: f64 = value.trim().trim_start_matches('+').parse().map_err(|_| err(src, name_start, near, "transpose is a number of semitones, such as transpose=-12 or transpose=3"))?;
                if v.abs() > 48.0 {
                    return Err(err(src, name_start, near, "transpose is at most 48 semitones either way"));
                }
                song.transpose = Some(v);
            }
            _ => {
                return Err(err(src, name_start, near, format!("unknown setting \"{name}\": the settings are tempo, time and transpose")));
            }
        }
    }
    let body_start = open_end + 1;
    let close = find_ci(&src[body_start..], "</sing>").map(|i| body_start + i);
    let Some(close) = close else {
        return Err(err(src, start, "<sing", "the song is not closed: end it with </sing>"));
    };
    if let Some(j) = find_ci(&src[body_start..close], "<sing") {
        return Err(err(src, body_start + j, "<sing", "a song inside a song: close the first with </sing> before starting another"));
    }
    (song.items, song.bars) = parse_body(src, body_start, close, song.time)?;
    Ok((song, close + "</sing>".len()))
}

/// Case-insensitive find of an ASCII needle.
pub(crate) fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    let h = hay.as_bytes();
    let n = needle.as_bytes();
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| h[i..i + n.len()].eq_ignore_ascii_case(n) && hay.is_char_boundary(i))
}

fn note_letter(c: char) -> Option<i32> {
    Some(match c.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    })
}

/// Parse a length in beats: `2`, `1.5`, `1/2`, `3/2`.
fn parse_beats(s: &str) -> Option<f64> {
    let s = s.trim();
    let v = if let Some((a, b)) = s.split_once('/') {
        let a: f64 = a.trim().parse().ok()?;
        let b: f64 = b.trim().parse().ok()?;
        if b == 0.0 {
            return None;
        }
        a / b
    } else {
        s.parse().ok()?
    };
    (v > 0.0 && v <= 64.0 && v.is_finite()).then_some(v)
}

/// Parse one note (`G3`, `Eb2:1.5`, `f#:1/2`) given the previous pitch (for a missing octave).
fn parse_note(src: &str, off: usize, tok: &str, prev_midi: f64) -> Result<Note, SongError> {
    let bad = |m: &str| err(src, off, tok, m.to_string());
    let (pitch, len) = match tok.split_once(':') {
        Some((p, l)) => (p, Some(l)),
        None => (tok, None),
    };
    let mut chars = pitch.chars().peekable();
    let Some(letter) = chars.next().and_then(note_letter) else {
        return Err(bad("a note is a letter A to G with an optional # or b and octave, then :beats, such as G3:2 or Eb3"));
    };
    let mut acc = 0i32;
    while let Some(&c) = chars.peek() {
        match c {
            '#' | '♯' => acc += 1,
            'b' | '♭' => acc -= 1,
            _ => break,
        }
        chars.next();
    }
    let rest: String = chars.collect();
    let pc = (letter + acc) as f64;
    let midi = if rest.is_empty() {
        // nearest to the note before
        let base = pc + 12.0 * ((prev_midi - pc) / 12.0).round();
        base
    } else {
        let oct: i32 = rest.parse().map_err(|_| bad("the octave is a number after the letter, such as G3 (G below middle C) or C4 (middle C)"))?;
        if !(0..=8).contains(&oct) {
            return Err(bad("the octave is 0 to 8 (C4 is middle C)"));
        }
        12.0 * (oct as f64 + 1.0) + pc
    };
    let beats = match len {
        None => 1.0,
        Some(l) => parse_beats(l).ok_or_else(|| bad("the length after : is a number of beats, such as :2, :1.5 or :1/2"))?,
    };
    Ok(Note { midi, beats, pos: Pos::of(src, off) })
}

/// Bar lines: where they are, and the check that each lands on a bar boundary. The first bar
/// may be shorter (a pickup); a long note may run over bar lines (a tie).
struct Bars {
    time: Option<(u32, u32)>,
    /// Beats since the last bar line.
    in_bar: f64,
    total: f64,
    /// Beats at the first bar line, where the counting starts.
    origin: Option<f64>,
    at: Vec<f64>,
}

impl Bars {
    fn add(&mut self, beats: f64) {
        self.in_bar += beats;
        self.total += beats;
    }
    fn bar(&mut self, src: &str, off: usize) -> Result<(), SongError> {
        if let Some((num, den)) = self.time {
            let want = num as f64;
            let eps = 1e-6;
            let whole_bars = |b: f64| {
                let r = b % want;
                r < eps || want - r < eps
            };
            match self.origin {
                None if self.total > want + eps && !whole_bars(self.total) => {
                    return Err(err(
                        src,
                        off,
                        "|",
                        format!(
                            "the first bar has {} beats, but time={num}/{den} has {num} a bar (a bar line can go inside a word's notes, as in Dai-sy(G3:3 | E3:3))",
                            fmt_beats(self.in_bar)
                        ),
                    ));
                }
                Some(o) => {
                    let r = (self.total - o) % want;
                    if r > eps && want - r > eps {
                        return Err(err(
                            src,
                            off,
                            "|",
                            format!(
                                "this bar has {} beats, but time={num}/{den} has {num} a bar (a bar line can go inside a word's notes, as in Dai-sy(G3:3 | E3:3))",
                                fmt_beats(self.in_bar)
                            ),
                        ));
                    }
                }
                None => {}
            }
        }
        if self.origin.is_none() {
            self.origin = Some(self.total);
        }
        if self.total > 0.0 && self.at.last() != Some(&self.total) {
            self.at.push(self.total);
        }
        self.in_bar = 0.0;
        Ok(())
    }
}

/// Parse a word's notes (the inside of its parentheses, starting at byte `off`).
fn parse_notes(src: &str, off: usize, inner: &str, prev_midi: &mut f64, bars: &mut Bars) -> Result<Vec<Vec<Note>>, SongError> {
    // tokens: notes, '-' joins and '|' bar lines; spaces and commas separate
    let mut toks: Vec<(usize, String)> = Vec::new();
    let mut cur = String::new();
    let mut cur_start = 0usize;
    for (i, c) in inner.char_indices() {
        if c.is_whitespace() || c == ',' || c == '-' || c == '|' {
            if !cur.is_empty() {
                toks.push((cur_start, std::mem::take(&mut cur)));
            }
            if c == '-' || c == '|' {
                toks.push((i, c.to_string()));
            }
        } else {
            if cur.is_empty() {
                cur_start = i;
            }
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        toks.push((cur_start, cur));
    }
    let mut groups: Vec<Vec<Note>> = Vec::new();
    let mut join = false;
    let last_note = toks.iter().rposition(|(_, t)| t != "|" && t != "-");
    for (i, (o, t)) in toks.iter().enumerate() {
        if t == "|" {
            bars.bar(src, off + o)?;
            continue;
        }
        if t == "-" {
            if groups.is_empty() || join || last_note.map_or(true, |l| i > l) {
                return Err(err(src, off + o, inner, "a - joins two notes into a slur, as in C3-D3; it needs a note on each side"));
            }
            join = true;
            continue;
        }
        let n = parse_note(src, off + o, t, *prev_midi)?;
        *prev_midi = n.midi;
        bars.add(n.beats);
        if join {
            groups.last_mut().unwrap().push(n);
            join = false;
        } else {
            groups.push(vec![n]);
        }
    }
    if groups.is_empty() {
        return Err(err(src, off, inner, "empty notes: write one note per syllable, such as (G3 E3)"));
    }
    Ok(groups)
}

/// A standalone group: a rest or a dynamic.
fn parse_mark(src: &str, off: usize, inner: &str) -> Result<Option<Item>, SongError> {
    let s = inner.trim();
    let lower = s.to_ascii_lowercase();
    let (head, len) = match lower.split_once(':') {
        Some((h, l)) => (h.trim().to_string(), Some(l.to_string())),
        None => (lower.clone(), None),
    };
    if head == "r" || head == "rest" {
        let beats = match len {
            None => 1.0,
            Some(l) => parse_beats(&l).ok_or_else(|| err(src, off, s, "a rest is (r) or (r:beats), such as (r:2) or (r:1/2)"))?,
        };
        return Ok(Some(Item::Rest { beats, pos: Pos::of(src, off) }));
    }
    if len.is_none() {
        if let Some(d) = Dynamic::parse(&lower) {
            return Ok(Some(Item::Dynamic { mark: d, pos: Pos::of(src, off) }));
        }
    }
    Ok(None)
}

/// Parse the body between byte offsets `start` and `end` of `src`: the items and the beat
/// positions of the bar lines.
fn parse_body(src: &str, start: usize, end: usize, time: Option<(u32, u32)>) -> Result<(Vec<Item>, Vec<f64>), SongError> {
    let mut items = Vec::new();
    let mut i = start;
    let mut prev_midi = 48.0; // C3: where a first note without an octave goes
    let mut bars = Bars { time, in_bar: 0.0, total: 0.0, origin: None, at: Vec::new() };
    let next_char = |i: usize| src[i..end].chars().next();
    while i < end {
        let c = next_char(i).unwrap();
        if c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        if c == '|' {
            bars.bar(src, i)?;
            i += 1;
            continue;
        }
        if c == ')' {
            return Err(err(src, i, ")", "a ) without its ("));
        }
        if c == '(' {
            let close = src[i + 1..end].find(')').map(|j| i + 1 + j);
            let Some(close) = close else {
                return Err(err(src, i, &src[i..end.min(i + 20)], "a ( without its )"));
            };
            let inner = &src[i + 1..close];
            if inner.contains('(') {
                return Err(err(src, i, inner, "a ( without its )"));
            }
            match parse_mark(src, i + 1, inner)? {
                Some(item) => {
                    if let Item::Rest { beats, .. } = item {
                        bars.add(beats);
                    }
                    items.push(item);
                }
                None => {
                    return Err(err(src, i, &src[i..=close], "notes without a lyric: write the word just before its notes, as in day(G3:2); a rest is (r) or (r:2)"));
                }
            }
            i = close + 1;
            continue;
        }
        // a word
        let wstart = i;
        while i < end {
            let c = next_char(i).unwrap();
            if c.is_whitespace() || c == '(' || c == ')' || c == '|' {
                break;
            }
            i += c.len_utf8();
        }
        let word = &src[wstart..i];
        // its notes: the next group, which must be notes
        let mut j = i;
        while j < end {
            let c = next_char(j).unwrap();
            if !c.is_whitespace() {
                break;
            }
            j += c.len_utf8();
        }
        let open = j < end && src.as_bytes()[j] == b'(';
        let close = if open { src[j + 1..end].find(')').map(|k| j + 1 + k) } else { None };
        let is_mark = match close {
            Some(cl) => parse_mark(src, j + 1, &src[j + 1..cl]).ok().flatten().is_some(),
            None => false,
        };
        if !open || is_mark {
            return Err(err(src, wstart, word, format!("the word \"{word}\" has no notes: write them in parentheses right after it, one per syllable, as in {word}(G3)")));
        }
        let Some(close) = close else {
            return Err(err(src, j, &src[j..end.min(j + 20)], "a ( without its )"));
        };
        let inner = &src[j + 1..close];
        if inner.contains('(') {
            return Err(err(src, j, inner, "a ( without its )"));
        }
        let groups = parse_notes(src, j + 1, inner, &mut prev_midi, &mut bars)?;
        items.push(Item::Word { text: word.to_string(), groups, pos: Pos::of(src, wstart), near: src[wstart..=close].to_string() });
        i = close + 1;
    }
    Ok((items, bars.at))
}

fn fmt_beats(b: f64) -> String {
    if (b - b.round()).abs() < 1e-9 {
        format!("{}", b.round() as i64)
    } else {
        format!("{b:.2}")
    }
}

/// Singing settings. The defaults are for Ultron: a low voice centred on C3.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Without `transpose`, the song is moved by whole octaves so that its median note is
    /// nearest this MIDI note (48 = C3, 131 Hz).
    pub center_midi: f64,
    /// Portamento between notes, ms, and the share of it before the next note's start.
    pub portamento_ms: f64,
    pub portamento_lead: f64,
    /// Vibrato rate (Hz) and extent (± cents).
    pub vibrato_rate_hz: f64,
    pub vibrato_depth_cents: f64,
    /// Vibrato starts this long after the note, fades in over `vibrato_fade_ms`, and only on
    /// notes at least `vibrato_min_note_ms` long.
    pub vibrato_delay_ms: f64,
    pub vibrato_fade_ms: f64,
    pub vibrato_min_note_ms: f64,
    /// Note-to-note variation of the vibrato rate and extent (fractions, standard deviation).
    pub vibrato_rate_jitter: f64,
    pub vibrato_depth_jitter: f64,
    /// Slow drift: rms cents, its limit, and its corner frequency.
    pub drift_cents: f64,
    pub drift_limit_cents: f64,
    pub drift_hz: f64,
    /// Seed of the drift and the vibrato variation.
    pub seed: u64,
    /// The vowel keeps at least this share of its note; the consonants shrink if they must.
    pub min_vowel_share: f64,
    /// Consonants' speech durations are multiplied by this.
    pub consonant_scale: f64,
    /// A function word on a note at least this long takes its strong form ("to" as /tu/).
    pub weak_form_max_ms: f64,
    /// Silence after the last note, ms.
    pub release_ms: f64,
    /// pp, p, mp, mf, f, ff in dB relative to neutral speech.
    pub dynamics_db: [f64; 6],
    /// A crescendo or diminuendo with no mark after it moves this many dB by the end.
    pub hairpin_db: f64,
    /// Accent on a bar's first beat (with `time`), dB.
    pub downbeat_db: f64,
    pub level_smoothing_ms: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            center_midi: 48.0,
            portamento_ms: 80.0,
            portamento_lead: 0.3,
            vibrato_rate_hz: 5.5,
            vibrato_depth_cents: 40.0,
            vibrato_delay_ms: 200.0,
            vibrato_fade_ms: 250.0,
            vibrato_min_note_ms: 450.0,
            vibrato_rate_jitter: 0.02,
            vibrato_depth_jitter: 0.06,
            drift_cents: 3.0,
            drift_limit_cents: 7.5,
            drift_hz: 1.0,
            seed: 0x5EED_0F_0171,
            min_vowel_share: 0.5,
            consonant_scale: 1.0,
            weak_form_max_ms: 300.0,
            release_ms: 200.0,
            dynamics_db: [-9.0, -6.0, -3.0, 0.0, 3.0, 6.0],
            hairpin_db: 6.0,
            downbeat_db: 1.0,
            level_smoothing_ms: 20.0,
        }
    }
}

/// Parse and sing.
pub fn sing(text: &str, p: &Params) -> Result<Performance, SongError> {
    render(&parse(text)?, p)
}

/// A syllable to sing: its phones and its notes (in ms from the first beat, MIDI after
/// transposition).
struct SungSyl {
    syl: Syllable,
    lyric: String,
    notes: Vec<(f64, f64, f64)>,
}

fn lyric_options(weak: bool) -> Options {
    Options { hyphens: Hyphens::Syllables, weak_forms: weak, ..Default::default() }
}

fn syllables_of(u: &Utterance) -> usize {
    u.syllables().count()
}

/// Sing a parsed song.
pub fn render(song: &Song, p: &Params) -> Result<Performance, SongError> {
    let beat_ms = 60_000.0 / song.tempo_bpm;
    // 1. transposition
    let all: Vec<f64> = song
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Word { groups, .. } => Some(groups.iter().flatten().map(|n| n.midi).collect::<Vec<_>>()),
            _ => None,
        })
        .flatten()
        .collect();
    let shift = match song.transpose {
        Some(t) => t,
        None if !all.is_empty() => {
            let mut s = all.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = s[s.len() / 2];
            12.0 * ((p.center_midi - median) / 12.0).round()
        }
        None => 0.0,
    };
    for it in &song.items {
        if let Item::Word { groups, near, .. } = it {
            for n in groups.iter().flatten() {
                let hz = midi_to_hz(n.midi + shift);
                if !(30.0..=1500.0).contains(&hz) {
                    return Err(SongError {
                        pos: n.pos,
                        near: near.clone(),
                        message: format!("this note is {hz:.0} Hz after transposition, out of any voice's reach (30-1500 Hz)"),
                    });
                }
            }
        }
    }

    // 2. lyrics: syllables for every word, one per note group
    let words: Vec<(&String, &Vec<Vec<Note>>, Pos, &String)> = song
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Word { text, groups, pos, near } => Some((text, groups, *pos, near)),
            _ => None,
        })
        .collect();
    let mut per_token: Vec<Utterance> = Vec::with_capacity(words.len());
    for (text, groups, pos, near) in &words {
        let u = english::analyse_with(text, &lyric_options(true));
        let n = syllables_of(&u);
        if n == 0 {
            return Err(SongError { pos: *pos, near: (*near).clone(), message: format!("\"{text}\" has nothing to sing: a lyric needs letters") });
        }
        if n != groups.len() {
            let s = if n == 1 { "" } else { "s" };
            let g = groups.len();
            let notes = if g == 1 { "note" } else { "notes" };
            let hint = if n < g {
                format!("hyphenate it into {g} syllables, or join notes with - to slur them over one syllable, as in C3-D3")
            } else {
                format!("give it {n} notes, one per syllable")
            };
            let shown = if text.contains('-') {
                let parts: Vec<String> = u.syllables().map(|x| x.lyric.clone().unwrap_or_default()).collect();
                format!(" ({})", parts.join("-"))
            } else {
                String::new()
            };
            return Err(SongError {
                pos: *pos,
                near: (*near).clone(),
                message: format!("\"{text}\" has {n} syllable{s}{shown} but {g} {notes}: {hint}"),
            });
        }
        per_token.push(u);
    }
    let strong: Vec<Utterance> = words.iter().map(|(t, ..)| english::analyse_with(t, &lyric_options(false))).collect();
    let line: String = words.iter().map(|(t, ..)| t.as_str()).collect::<Vec<_>>().join(" ");
    // the whole line, for weak forms and durations in context; used when its words line up
    // with the tokens' one by one
    let context = english::analyse_with(&line, &lyric_options(true));
    let context_strong = english::analyse_with(&line, &lyric_options(false));
    let tok_words: Vec<Vec<&english::Word>> = per_token.iter().map(|u| u.words().collect()).collect();
    let lines_up = |u: &Utterance| {
        let cw: Vec<&english::Word> = u.words().collect();
        cw.len() == tok_words.iter().map(|w| w.len()).sum::<usize>()
            && cw.iter().zip(tok_words.iter().flatten()).all(|(a, b)| a.syllables.len() == b.syllables.len())
    };
    let ctx_words: Option<Vec<&english::Word>> = lines_up(&context).then(|| context.words().collect());
    let ctx_strong: Option<Vec<&english::Word>> = lines_up(&context_strong).then(|| context_strong.words().collect());

    // 3. the timeline of notes, in ms from the first beat
    let mut sung: Vec<SungSyl> = Vec::new();
    let mut beat = 0.0f64;
    let mut word_k = 0usize;
    let mut ctx_k = 0usize;
    let mut dyn_marks: Vec<(f64, Dynamic)> = Vec::new();
    for it in &song.items {
        match it {
            Item::Word { text, groups, .. } => {
                let token_words = &tok_words[word_k];
                let strong_words: Vec<&english::Word> = strong[word_k].words().collect();
                let strong_ok = strong_words.len() == token_words.len()
                    && strong_words.iter().zip(token_words).all(|(a, b)| a.syllables.len() == b.syllables.len());
                // the syllables as written, for the notes' lyrics
                let written = written_syllables(text, groups.len());
                let mut syl_in_token = 0usize;
                let mut g = 0usize;
                for (wi, tw) in token_words.iter().enumerate() {
                    let w: &english::Word = match &ctx_words {
                        Some(c) => c[ctx_k + wi],
                        None => tw,
                    };
                    // the notes of this word's syllables
                    let n_syl = w.syllables.len();
                    let mut syl_notes: Vec<Vec<(f64, f64, f64)>> = Vec::new();
                    for grp in &groups[g..g + n_syl] {
                        let mut v = Vec::new();
                        for n in grp {
                            v.push((beat * beat_ms, (beat + n.beats) * beat_ms, n.midi + shift));
                            beat += n.beats;
                        }
                        syl_notes.push(v);
                    }
                    g += n_syl;
                    let longest = syl_notes.iter().map(|v| v.last().unwrap().1 - v[0].0).fold(0.0, f64::max);
                    let w = if w.weak && longest >= p.weak_form_max_ms {
                        match (&ctx_strong, strong_ok) {
                            (Some(c), _) => c[ctx_k + wi],
                            (None, true) => strong_words[wi],
                            _ => w,
                        }
                    } else {
                        w
                    };
                    for (k, s) in w.syllables.iter().enumerate() {
                        let lyric = match &written {
                            Some(v) => v[syl_in_token].clone(),
                            None => s.lyric.clone().unwrap_or_else(|| w.text.clone()),
                        };
                        syl_in_token += 1;
                        sung.push(SungSyl { syl: s.clone(), lyric, notes: syl_notes[k].clone() });
                    }
                }
                ctx_k += token_words.len();
                word_k += 1;
            }
            Item::Rest { beats, .. } => beat += beats,
            Item::Dynamic { mark, .. } => dyn_marks.push((beat * beat_ms, *mark)),
        }
    }
    let total_ms = beat * beat_ms;
    if sung.is_empty() {
        return Err(SongError { pos: song.pos, near: "<sing".into(), message: "the song has no words to sing".into() });
    }
    // downbeats: every bar counted from the first bar line (a shorter first bar is a pickup),
    // or from the first beat when there are none
    let downbeats: Vec<f64> = match song.time {
        Some((num, _)) => {
            let bar = num as f64;
            let origin = song.bars.first().copied().unwrap_or(0.0);
            let mut x = origin - bar * (origin / bar).floor();
            let mut v = Vec::new();
            while x < beat - 1e-9 {
                v.push(x);
                x += bar;
            }
            v
        }
        None => Vec::new(),
    };

    // 4. phones: vowels on the beat, onsets before, codas at the end
    let cs = p.consonant_scale.max(0.0);
    let dur = |ph: &english::Phone| ph.duration_ms as f64 * cs;
    let m = sung.len();
    let on: Vec<f64> = sung.iter().map(|s| s.syl.onset.iter().map(dur).sum()).collect();
    let cd: Vec<f64> = sung.iter().map(|s| s.syl.coda.iter().map(dur).sum()).collect();
    let s_of = |i: usize| sung[i].notes[0].0;
    let e_of = |i: usize| sung[i].notes.last().unwrap().1;
    // scale factors for each syllable's onset and coda
    let mut f_on = vec![1.0f64; m];
    let mut f_cd = vec![1.0f64; m];
    for i in 0..m {
        let len = e_of(i) - s_of(i);
        let room = len * (1.0 - p.min_vowel_share.clamp(0.0, 1.0));
        if i + 1 < m {
            let gap = (s_of(i + 1) - e_of(i)).max(0.0);
            let (c, o) = (cd[i], on[i + 1]);
            if o <= gap {
                if c > room {
                    f_cd[i] = room / c;
                }
            } else if c + o > room + gap {
                let f = (room + gap) / (c + o);
                f_cd[i] = f;
                f_on[i + 1] = f;
            }
        } else if cd[i] > room {
            f_cd[i] = room / cd[i];
        }
    }
    let lead_in = on[0] * f_on[0];
    let mut phones: Vec<TimedPhone> = Vec::new();
    let mut notes_out: Vec<TimedNote> = Vec::new();
    for i in 0..m {
        let s = s_of(i);
        let e = e_of(i);
        let on_i = on[i] * f_on[i];
        // onset, ending on the beat
        let mut t = s - on_i;
        for ph in &sung[i].syl.onset {
            let d = dur(ph) * f_on[i];
            phones.push(timed(ph, t, t + d, i, lead_in));
            t += d;
        }
        // coda: at the end of the note, or before the next onset if that reaches into it
        let next_onset_start = if i + 1 < m { s_of(i + 1) - on[i + 1] * f_on[i + 1] } else { f64::INFINITY };
        let coda_end = e.min(next_onset_start);
        let cd_i = cd[i] * f_cd[i];
        let coda_start = (coda_end - cd_i).max(s);
        // nucleus: from the beat to the coda
        let nuc = &sung[i].syl.nucleus;
        let nuc_total: f64 = nuc.iter().map(|ph| ph.duration_ms as f64).sum::<f64>().max(1e-9);
        let mut t = s;
        for ph in nuc {
            let d = (coda_start - s) * ph.duration_ms as f64 / nuc_total;
            phones.push(timed(ph, t, t + d, i, lead_in));
            t += d;
        }
        let mut t = coda_start;
        for ph in &sung[i].syl.coda {
            let d = dur(ph) * f_cd[i];
            phones.push(timed(ph, t, t + d, i, lead_in));
            t += d;
        }
        for (k, &(a, b, midi)) in sung[i].notes.iter().enumerate() {
            notes_out.push(TimedNote {
                start_ms: a + lead_in,
                end_ms: b + lead_in,
                midi,
                hz: midi_to_hz(midi),
                syllable: i,
                lyric: sung[i].lyric.clone(),
                slurred: k > 0,
            });
        }
    }
    let duration = total_ms.max(e_of(m - 1)) + lead_in + p.release_ms.max(0.0);
    let n = track::frame_count(duration);

    // 5. F0 in cents: notes, portamento between them, vibrato, drift
    let k_notes = notes_out.len();
    // the steady part of each note and the transitions between notes
    let mut steady: Vec<(f64, f64)> = notes_out.iter().map(|x| (x.start_ms, x.end_ms)).collect();
    let pm = p.portamento_ms.max(0.0);
    let lead = p.portamento_lead.clamp(0.0, 1.0);
    for k in 0..k_notes.saturating_sub(1) {
        let (a, b) = (&notes_out[k], &notes_out[k + 1]);
        let gap = b.start_ms - a.end_ms;
        let (w0, w1) = if gap >= pm {
            // through the rest: arrive before the next onset consonant if there is room
            let onset = if b.slurred { 0.0 } else { on[b.syllable] * f_on[b.syllable] };
            let arrive = (b.start_ms - onset).max(a.end_ms + pm).min(b.start_ms);
            (a.end_ms, arrive)
        } else {
            let mid = a.end_ms + gap / 2.0;
            let la = (a.end_ms - a.start_ms).max(0.0);
            let lb = (b.end_ms - b.start_ms).max(0.0);
            (mid - (lead * pm).min(0.45 * la), mid + ((1.0 - lead) * pm).min(0.45 * lb))
        };
        steady[k].1 = w0;
        steady[k + 1].0 = w1;
    }
    let mut cents = vec![0.0f64; n];
    let mut k = 0usize;
    for (i, c) in cents.iter_mut().enumerate() {
        let t = track::frame_time(i);
        while k + 1 < k_notes && t >= steady[k + 1].0 {
            k += 1;
        }
        let here = notes_out[k].midi * 100.0;
        *c = if t <= steady[k].1 || k + 1 >= k_notes {
            here
        } else {
            // between this note's steady end and the next one's steady start
            let (w0, w1) = (steady[k].1, steady[k + 1].0);
            let u = if w1 > w0 { (t - w0) / (w1 - w0) } else { 1.0 };
            here + (notes_out[k + 1].midi * 100.0 - here) * smoothstep(u)
        };
    }
    let mut rng = track::Rng::new(p.seed ^ 0xA5A5_5A5A);
    for (k, nt) in notes_out.iter().enumerate() {
        let len = nt.end_ms - nt.start_ms;
        let jr = (rng.normal().clamp(-2.0, 2.0)) * p.vibrato_rate_jitter;
        let jd = (rng.normal().clamp(-2.0, 2.0)) * p.vibrato_depth_jitter;
        if len < p.vibrato_min_note_ms || p.vibrato_depth_cents <= 0.0 || p.vibrato_rate_hz <= 0.0 {
            continue;
        }
        let rate = p.vibrato_rate_hz * (1.0 + jr);
        let depth = p.vibrato_depth_cents * (1.0 + jd);
        let vs = nt.start_ms + p.vibrato_delay_ms;
        let ve = steady[k].1;
        // at least two cycles, or none
        if ve - vs < 2000.0 / rate {
            continue;
        }
        let fade_in = p.vibrato_fade_ms.max(1.0);
        let fade_out = ((ve - vs) / 4.0).min(100.0);
        let i0 = track::frame_at(vs);
        let i1 = (track::frame_at(ve) + 1).min(n);
        for (i, c) in cents.iter_mut().enumerate().take(i1).skip(i0) {
            let t = track::frame_time(i);
            let env = plateau(t, vs, ve, fade_in, fade_out);
            *c += depth * env * (2.0 * std::f64::consts::PI * rate * (t - vs) / 1000.0).sin();
        }
    }
    let drift = track::drift(n, p.drift_hz, p.drift_cents, p.drift_limit_cents, p.seed);
    let f0_hz: Vec<f32> = cents.iter().zip(&drift).map(|(c, d)| midi_to_hz((c + d) / 100.0) as f32).collect();

    // 6. loudness: dynamics, hairpins, downbeats
    let levels = p.dynamics_db;
    let mut bp: Vec<(f64, f64)> = Vec::new(); // piecewise linear breakpoints
    let mut cur = levels[3];
    bp.push((0.0, cur));
    let mut hairpin: Option<(f64, f64, f64)> = None; // (start time, start level, direction)
    for (idx, &(t, mark)) in dyn_marks.iter().enumerate() {
        let t = t + lead_in;
        match mark.level_index() {
            Some(li) => {
                let new = levels[li];
                if hairpin.take().is_some() {
                    // the ramp arrives here
                    bp.push((t, new));
                } else {
                    bp.push((t, cur));
                    bp.push((t + 1.0, new));
                }
                cur = new;
            }
            None => {
                let dir = if mark == Dynamic::Crescendo { 1.0 } else { -1.0 };
                bp.push((t, cur));
                hairpin = Some((t, cur, dir));
                // with no level mark after it, the hairpin moves `hairpin_db` by the end
                let later_level = dyn_marks[idx + 1..].iter().any(|(_, d)| d.level_index().is_some());
                if !later_level {
                    cur += dir * p.hairpin_db;
                    bp.push((duration, cur));
                    hairpin = None;
                }
            }
        }
    }
    bp.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut level = vec![0.0f64; n];
    let mut j = 0usize;
    for (i, v) in level.iter_mut().enumerate() {
        let t = track::frame_time(i);
        while j + 1 < bp.len() && t >= bp[j + 1].0 {
            j += 1;
        }
        *v = if j + 1 < bp.len() {
            let (t0, v0) = bp[j];
            let (t1, v1) = bp[j + 1];
            if t1 > t0 { v0 + (v1 - v0) * ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { v1 }
        } else {
            bp[j].1
        };
    }
    for nt in &notes_out {
        if nt.slurred {
            continue;
        }
        let b = (nt.start_ms - lead_in) / beat_ms;
        if downbeats.iter().any(|&d| (d - b).abs() < 1e-6) {
            let a = nt.start_ms;
            let e = nt.start_ms + (nt.end_ms - nt.start_ms).min(250.0);
            let i0 = track::frame_at(a);
            let i1 = (track::frame_at(e) + 1).min(n);
            for (i, v) in level.iter_mut().enumerate().take(i1).skip(i0) {
                *v += p.downbeat_db * plateau(track::frame_time(i), a, e, 30.0, 120.0);
            }
        }
    }
    let level = track::gaussian_smooth(&level, p.level_smoothing_ms);

    Ok(Performance {
        phones,
        f0_hz,
        level_db: level.iter().map(|&v| v as f32).collect(),
        tones: Vec::new(),
        notes: notes_out,
        sections: vec![Section { mode: Mode::Song, start_ms: 0.0, end_ms: duration }],
        duration_ms: duration,
    })
}

/// A lyric token's syllables as written ("Dai-sy," gives "Dai", "sy"), when they are exactly
/// `n`.
fn written_syllables(token: &str, n: usize) -> Option<Vec<String>> {
    let clean = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
    let parts: Vec<String> = clean
        .split('-')
        .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    (parts.len() == n).then_some(parts)
}

fn timed(ph: &english::Phone, a: f64, b: f64, syllable: usize, offset: f64) -> TimedPhone {
    let mut phone = ph.clone();
    phone.duration_ms = (b - a) as f32;
    TimedPhone { phone, start_ms: a + offset, end_ms: b + offset, syllable }
}
