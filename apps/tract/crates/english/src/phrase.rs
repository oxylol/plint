//! Phrasing: the normalised words split into phrases at punctuation, each with a kind and a
//! pause after it.

use crate::function_words;
use crate::normalize::{Break, Item, NWord};

/// What a phrase is, for intonation later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhraseKind {
    Statement,
    YesNoQuestion,
    WhQuestion,
    /// A phrase that continues: before a comma, dash, colon, semicolon, parenthesis or a
    /// hesitating "..." inside a sentence.
    Continuation,
    Exclamation,
}

/// Pause after each break, in ms at rate 1. The comma pause is Klatt's rule 1 (Klatt 1979,
/// "a brief pause"; 200 ms in M. Huckvale's summary of the rules, UCL course "Measuring timing
/// and rhythm"); the others are this crate's choice, longer for stronger breaks.
pub fn pause_ms(b: Option<Break>, sentence_final: bool) -> f32 {
    match b {
        Some(Break::Comma) | Some(Break::Paren) => 200.0,
        Some(Break::Dash) => 300.0,
        Some(Break::Colon) | Some(Break::Semicolon) => 350.0,
        Some(Break::Ellipsis) if sentence_final => 700.0,
        Some(Break::Ellipsis) => 500.0,
        Some(Break::Period) | Some(Break::Exclamation) | Some(Break::Question) | None => 600.0,
    }
}

#[derive(Clone, Debug)]
pub struct RawPhrase {
    pub words: Vec<NWord>,
    pub end: Option<Break>,
    pub kind: PhraseKind,
    pub pause_ms: f32,
}

const FILLERS: &[&str] =
    &["so", "and", "but", "well", "oh", "ok", "okay", "now", "then", "hey", "um", "uh", "ah", "or"];

fn is_question_auxiliary(w: &str) -> bool {
    function_words::AUXILIARIES.contains(&w) || function_words::is_negative_auxiliary(w)
}

fn is_wh(w: &str) -> bool {
    function_words::is_wh_word(w)
        || w.strip_suffix("'s").is_some_and(function_words::is_wh_word)
        || w.strip_suffix("'re").is_some_and(function_words::is_wh_word)
}

/// Group items into phrases.
pub fn group(items: &[Item]) -> Vec<RawPhrase> {
    // 1. words and the (strongest) break after them
    let mut chunks: Vec<(Vec<NWord>, Option<Break>)> = Vec::new();
    let mut cur: Vec<NWord> = Vec::new();
    let mut pending: Option<Break> = None;
    for it in items {
        match it {
            Item::Word(w) => {
                if let Some(b) = pending.take() {
                    if cur.is_empty() {
                        // a break before any word ("(...", leading "..."): merged backwards
                        if let Some(last) = chunks.last_mut() {
                            last.1 = last.1.max(Some(b));
                        }
                    } else {
                        chunks.push((std::mem::take(&mut cur), Some(b)));
                    }
                }
                cur.push(w.clone());
            }
            Item::Break(b) => {
                pending = pending.max(Some(*b));
            }
        }
    }
    if !cur.is_empty() {
        chunks.push((cur, pending));
    } else if let (Some(b), Some(last)) = (pending, chunks.last_mut()) {
        last.1 = last.1.max(Some(b));
    }

    // 2. sentence ends: . ! ? and a "..." followed by a capital letter or the end
    let n = chunks.len();
    let sentence_final: Vec<bool> = (0..n)
        .map(|i| match chunks[i].1 {
            Some(Break::Period | Break::Exclamation | Break::Question) | None => true,
            // the end of the text ends the sentence whatever the punctuation ("(Ultron)")
            _ if i + 1 == n => true,
            // "Wait... Never mind." ends a sentence; "Well... I see" and "I... um" do not
            Some(Break::Ellipsis) => {
                i + 1 == n
                    || chunks[i + 1].0.first().is_some_and(|w| {
                        w.capitalised && !(w.text == "i" || w.text.starts_with("i'"))
                    })
            }
            _ => false,
        })
        .collect();

    // 3. kinds
    let mut out = Vec::with_capacity(n);
    let mut sentence_start = 0;
    for i in 0..n {
        let (words, end) = &chunks[i];
        let fin = sentence_final[i];
        let kind = if !fin {
            PhraseKind::Continuation
        } else {
            match end {
                Some(Break::Question) => {
                    question_kind(&chunks[sentence_start..=i].iter().map(|c| &c.0[..]).collect::<Vec<_>>())
                }
                Some(Break::Exclamation) => PhraseKind::Exclamation,
                _ => PhraseKind::Statement,
            }
        };
        out.push(RawPhrase { words: words.clone(), end: *end, kind, pause_ms: pause_ms(*end, fin) });
        if fin {
            sentence_start = i + 1;
        }
    }
    out
}

/// A question is a wh-question when its sentence starts with a wh-word (after fillers such as
/// "so", "well") or its last phrase does, unless the last phrase is a tag ("..., aren't you?")
/// or the sentence starts with an auxiliary ("Are you...?", "Do you...?").
fn question_kind(phrases: &[&[NWord]]) -> PhraseKind {
    let last = phrases.last().copied().unwrap_or(&[]);
    let first_of = |ws: &[NWord]| -> Option<String> {
        ws.iter().map(|w| w.text.as_str()).find(|t| !FILLERS.contains(t)).map(str::to_string)
    };
    let sentence_first = phrases.iter().find_map(|p| first_of(p)).unwrap_or_default();
    let last_first = last.first().map(|w| w.text.clone()).unwrap_or_default();
    if phrases.len() > 1 && last.len() <= 4 && is_question_auxiliary(&last_first) {
        return PhraseKind::YesNoQuestion;
    }
    if is_question_auxiliary(&sentence_first) {
        return PhraseKind::YesNoQuestion;
    }
    if is_wh(&sentence_first) || is_wh(&last_first) {
        return PhraseKind::WhQuestion;
    }
    PhraseKind::YesNoQuestion
}
