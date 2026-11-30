//! A reply that mixes speech and song: text outside `<sing ...>...</sing>` is spoken, the
//! blocks are sung, in order, as one [`Performance`].
//!
//! ```
//! let p = prosody::reply::render(
//!     "Listen. <sing tempo=96>no(G2:2) strings(Bb2:2)</sing> You see?",
//!     &prosody::speech::Params::default(),
//!     &prosody::song::Params::default(),
//! ).unwrap();
//! assert_eq!(p.sections.len(), 3);
//! ```

use crate::song::{self, find_ci, Item, Pos, Song, SongError};
use crate::{speech, Performance};

/// A spoken or sung part of a reply.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Speech(String),
    Song(Song),
}

/// Split a reply into spoken text and songs.
pub fn parse(text: &str) -> Result<Vec<Part>, SongError> {
    let mut parts = Vec::new();
    let mut i = 0usize;
    loop {
        let open = find_ci(&text[i..], "<sing").map(|k| i + k);
        let stray = find_ci(&text[i..], "</sing>").map(|k| i + k);
        match (open, stray) {
            (Some(o), Some(c)) if c < o => return Err(stray_close(text, c)),
            (None, Some(c)) => return Err(stray_close(text, c)),
            _ => {}
        }
        let Some(o) = open else {
            push_speech(&mut parts, &text[i..]);
            break;
        };
        push_speech(&mut parts, &text[i..o]);
        let (s, end) = song::parse_block(text, o)?;
        parts.push(Part::Song(s));
        i = end;
    }
    Ok(parts)
}

fn stray_close(text: &str, at: usize) -> SongError {
    SongError { pos: Pos::of(text, at), near: "</sing>".into(), message: "a </sing> without its <sing>".into() }
}

fn push_speech(parts: &mut Vec<Part>, s: &str) {
    if s.chars().any(|c| c.is_alphanumeric()) {
        parts.push(Part::Speech(s.trim().to_string()));
    }
}

/// Silence after a song before speech goes on, ms (on top of the song's release).
pub const AFTER_SONG_MS: f64 = 250.0;

/// Render a reply: speech parts with the speech settings, songs with the song settings.
pub fn render(text: &str, sp: &speech::Params, so: &song::Params) -> Result<Performance, SongError> {
    let parts = parse(text)?;
    let mut out = Performance::default();
    let mut after_song = false;
    for part in &parts {
        let perf = match part {
            Part::Speech(t) => speech::speak(t, sp),
            Part::Song(s) => song::render(s, so)?,
        };
        if perf.phones.is_empty() {
            continue;
        }
        let gap = if after_song { AFTER_SONG_MS } else { 0.0 };
        out.append(perf, gap);
        after_song = matches!(part, Part::Song(_));
    }
    Ok(out)
}

/// The reply as plain words, the songs' lyrics unhyphenated: what to say if a song cannot be
/// sung.
pub fn plain_text(text: &str) -> String {
    match parse(text) {
        Ok(parts) => parts
            .iter()
            .map(|p| match p {
                Part::Speech(t) => t.clone(),
                Part::Song(s) => {
                    let words: Vec<String> = s
                        .items
                        .iter()
                        .filter_map(|it| match it {
                            Item::Word { text, .. } => Some(text.replace('-', "")),
                            _ => None,
                        })
                        .collect();
                    words.join(" ")
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
        Err(_) => strip_tags(text),
    }
}

/// Remove anything that looks like song markup: tags, parenthesised notes, bar lines, hyphens
/// inside words.
fn strip_tags(text: &str) -> String {
    let mut out = String::new();
    let mut depth_tag = false;
    let mut depth_paren = 0usize;
    for c in text.chars() {
        match c {
            '<' => depth_tag = true,
            '>' if depth_tag => depth_tag = false,
            '(' if !depth_tag => depth_paren += 1,
            ')' if !depth_tag && depth_paren > 0 => depth_paren -= 1,
            '|' => {}
            _ if depth_tag || depth_paren > 0 => {}
            _ => out.push(c),
        }
    }
    let words: Vec<String> = out
        .split_whitespace()
        .map(|w| if w.chars().filter(|c| c.is_alphabetic()).count() > 0 { w.replace('-', "") } else { w.to_string() })
        .collect();
    words.join(" ")
}
