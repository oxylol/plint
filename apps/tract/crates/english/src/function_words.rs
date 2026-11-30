//! Function words (articles, pronouns, auxiliaries and modals, prepositions, conjunctions)
//! and their weak forms.
//!
//! A function word takes its weak form when it is neither phrase-final nor emphasised
//! ("I want *to* go" and "what is it for?" keep the strong form). Weak forms are the usual
//! General American ones (Wells, Longman Pronunciation Dictionary; Ladefoged, A Course in
//! Phonetics): the, to and do have a second form before a vowel.

use crate::phone::Phoneme;

pub const ARTICLES: &[&str] = &["a", "an", "the"];

pub const PRONOUNS: &[&str] = &[
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "we", "us",
    "our", "ours", "ourselves", "they", "them", "their", "theirs", "themselves", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what", "i'm", "i've", "i'll",
    "i'd", "you're", "you've", "you'll", "you'd", "he's", "he'll", "he'd", "she's", "she'll",
    "she'd", "it's", "it'll", "it'd", "we're", "we've", "we'll", "we'd", "they're", "they've",
    "they'll", "they'd", "that's", "that'll", "who's", "what's", "there's", "here's", "let's",
];

pub const AUXILIARIES: &[&str] = &[
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "ought",
];

pub const PREPOSITIONS: &[&str] = &[
    "about", "above", "across", "after", "against", "along", "among", "around", "at", "before",
    "behind", "below", "beneath", "beside", "between", "beyond", "by", "despite", "down",
    "during", "except", "for", "from", "in", "inside", "into", "like", "near", "of", "off",
    "on", "onto", "out", "outside", "over", "past", "through", "throughout", "till", "to",
    "toward", "towards", "under", "underneath", "until", "up", "upon", "via", "with", "within",
    "without",
];

pub const CONJUNCTIONS: &[&str] = &[
    "and", "but", "or", "nor", "so", "yet", "if", "because", "although", "though", "while",
    "whether", "than", "unless", "since", "as", "once", "when", "where",
];

/// The wh-words: function words, but they keep their stress (they are usually accented).
pub const WH_WORDS: &[&str] =
    &["who", "whom", "whose", "what", "which", "when", "where", "why", "how"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Article,
    Pronoun,
    Auxiliary,
    Preposition,
    Conjunction,
}

pub fn class(word: &str) -> Option<Class> {
    let w = word;
    if ARTICLES.contains(&w) {
        Some(Class::Article)
    } else if AUXILIARIES.contains(&w) || is_negative_auxiliary(w) {
        Some(Class::Auxiliary)
    } else if PRONOUNS.contains(&w) {
        Some(Class::Pronoun)
    } else if PREPOSITIONS.contains(&w) {
        Some(Class::Preposition)
    } else if CONJUNCTIONS.contains(&w) {
        Some(Class::Conjunction)
    } else {
        None
    }
}

/// The class of a word given the word after it: existential "there" ("there is") is a
/// function word, locative "there" ("be there") is not.
pub fn class_in_context(word: &str, next: Option<&str>) -> Option<Class> {
    if word == "there" {
        return next.filter(|n| EXISTENTIAL_NEXT.contains(n)).map(|_| Class::Pronoun);
    }
    class(word)
}

const EXISTENTIAL_NEXT: &[&str] = &[
    "is", "are", "was", "were", "will", "must", "might", "may", "could", "would", "should",
    "has", "have", "had", "isn't", "aren't", "wasn't", "weren't", "'s",
];

pub fn is_function_word(word: &str) -> bool {
    class(word).is_some()
}

/// Function words that keep their stress in running speech: wh-words, negatives ("don't"),
/// demonstratives and the independent possessives.
pub fn keeps_stress(word: &str) -> bool {
    is_wh_word(word)
        || is_negative_auxiliary(word)
        || matches!(word, "this" | "that" | "these" | "those" | "mine" | "yours" | "hers" | "ours" | "theirs")
}

/// Prepositions, auxiliaries, conjunctions and articles take their strong form at the end of a
/// phrase ("what are you looking at?", "yes, I am"); pronouns keep the weak one ("got it").
pub fn strong_at_phrase_end(class: Class) -> bool {
    !matches!(class, Class::Pronoun)
}

/// don't, can't, isn't...: auxiliaries, but they carry the negation and keep their stress.
pub fn is_negative_auxiliary(word: &str) -> bool {
    word.ends_with("n't")
}

pub fn is_wh_word(word: &str) -> bool {
    WH_WORDS.contains(&word)
}

/// Past participles common after an auxiliary have/has/had (which then weakens).
const PARTICIPLES: &[&str] = &[
    "been", "got", "gotten", "done", "gone", "seen", "made", "had", "said", "come", "become",
    "known", "taken", "given", "told", "found", "thought", "brought", "left", "lost", "kept",
    "felt", "heard", "met", "won", "never", "always", "just", "already", "ever", "not",
];

/// What follows a function word in the same phrase, as far as its weak form cares.
pub struct Next<'a> {
    pub word: &'a str,
    pub starts_with_vowel: bool,
}

/// The weak form of a function word in this context, if it has one. `None` means the word
/// keeps its dictionary pronunciation.
pub fn weak_form(word: &str, next: &Next) -> Option<Vec<Phoneme>> {
    let v = next.starts_with_vowel;
    let s = match word {
        "a" => "AH0",
        "an" => "AH0 N",
        "the" => {
            if v {
                "DH IY0"
            } else {
                "DH AH0"
            }
        }
        "to" => {
            if v {
                "T UW0"
            } else {
                "T AH0"
            }
        }
        "do" => {
            if v {
                "D UW0"
            } else {
                "D AH0"
            }
        }
        "of" => "AH0 V",
        "and" => {
            if v {
                "AH0 N D"
            } else {
                "AH0 N"
            }
        }
        "for" => "F ER0",
        "from" => "F R AH0 M",
        "at" => "AH0 T",
        "as" => "AH0 Z",
        "than" => "DH AH0 N",
        "but" => "B AH0 T",
        "or" => "ER0",
        "nor" => "N ER0",
        "can" => "K AH0 N",
        "could" => "K AH0 D",
        "would" => "W AH0 D",
        "should" => "SH AH0 D",
        "shall" => "SH AH0 L",
        "will" => "W AH0 L",
        "must" => "M AH0 S T",
        "am" => "AH0 M",
        "are" => "ER0",
        "was" => "W AH0 Z",
        "were" => "W ER0",
        "does" => "D AH0 Z",
        "been" => "B IH0 N",
        "them" => "DH AH0 M",
        "us" => "AH0 S",
        "her" => "HH ER0",
        "your" => "Y ER0",
        "some" => "S AH0 M",
        "have" | "has" | "had" => {
            if !PARTICIPLES.contains(&next.word) && !next.word.ends_with("ed") {
                return None;
            }
            match word {
                "have" => "HH AH0 V",
                "has" => "HH AH0 Z",
                _ => "HH AH0 D",
            }
        }
        "there" => {
            // existential "there is / there are": the locative "there" stays strong
            if !EXISTENTIAL_NEXT.contains(&next.word) {
                return None;
            }
            "DH ER0"
        }
        _ => return None,
    };
    Phoneme::parse_list(s)
}
