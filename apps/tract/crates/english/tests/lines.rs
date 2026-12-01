//! The front end's checks, one line (or a few) per case: normalisation, phrasing,
//! pronunciation, function words and weak forms, syllables and lyrics, allophones with their
//! counter-cases, and each Klatt rule alone.

use english::normalize::{normalize, to_text};
use english::*;

// ---------- helpers ----------

fn norm(t: &str) -> String {
    to_text(&normalize(t, Hyphens::Auto))
}

fn opts() -> Options {
    Options::default()
}

fn word<'a>(u: &'a Utterance, text: &str) -> &'a Word {
    u.words().find(|w| w.text == text).unwrap_or_else(|| panic!("no word {text:?} in {u}"))
}

/// The symbols of a word's phones, space-separated.
fn syms(w: &Word) -> String {
    w.phones().map(|p| p.symbol.as_str()).collect::<Vec<_>>().join(" ")
}

fn syms_of(text: &str, w: &str) -> String {
    syms(word(&analyse(text), w))
}

fn ipa(w: &Word) -> String {
    w.phones().map(|p| p.ipa()).collect()
}

/// Options with no duration rule but `f`'s.
fn only(f: impl Fn(&mut DurationRules)) -> Options {
    let mut o = opts();
    o.durations = DurationRules::none();
    f(&mut o.durations);
    o
}

/// Durations of a word's phones under `o`.
fn durs(text: &str, w: &str, o: &Options) -> Vec<f32> {
    let u = analyse_with(text, o);
    word(&u, w).phones().map(|p| p.duration_ms).collect()
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "got {got:?} want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.01, "got {got:?} want {want:?}");
    }
}

// ---------- 1. normalisation ----------

#[test]
fn cardinals() {
    assert_eq!(norm("I have 3 apples and 1,234,567 reasons."),
        "i have three apples and one million two hundred thirty four thousand five hundred sixty seven reasons.");
}

#[test]
fn ordinals() {
    assert_eq!(norm("The 21st century, the 3rd time, the 100th day."),
        "the twenty first century, the third time, the one hundredth day.");
}

#[test]
fn decimals() {
    assert_eq!(norm("Pi is 3.14, or .5 if you round badly."),
        "pi is three point one four, or point five if you round badly.");
}

#[test]
fn years_and_decades() {
    assert_eq!(norm("In 1984 and 2005 and 2024, the 1990s, the '80s, 1905."),
        "in nineteen eighty four and two thousand five and twenty twenty four, the nineteen nineties, the eighties, nineteen oh five.");
}

#[test]
fn times() {
    assert_eq!(norm("At 3:45, 7:05 or 3:00. Or 10:30 pm, or 9 AM."),
        "at three forty five, seven oh five or three o'clock. or ten thirty p m, or nine a m.");
}

#[test]
fn dollars() {
    assert_eq!(norm("$5.50, $1, $0.99, $3 million, $5k."),
        "five dollars and fifty cents, one dollar, ninety nine cents, three million dollars, five thousand dollars.");
}

#[test]
fn kronor() {
    assert_eq!(norm("100 kr, 1 kr, 12,50 kr, kr 20, 250:- and 99 SEK."),
        "one hundred kronor, one krona, twelve kronor fifty, twenty kronor, two hundred fifty kronor and ninety nine kronor.");
}

#[test]
fn percentages_signs_ranges() {
    assert_eq!(norm("50% off, 3.5 % more, -5 degrees, 5-10 below."),
        "fifty percent off, three point five percent more, minus five degrees, five to ten below.");
}

#[test]
fn abbreviations() {
    // the periods of the titles end no sentence
    assert_eq!(norm("Mr. Smith met Dr. Banner on Main St. in St. Louis."),
        "mister smith met doctor banner on main street in saint louis.");
    assert_eq!(norm("Bring snacks, etc. Then go. Tools, e.g. hammers, vs. nails."),
        "bring snacks, et cetera. then go. tools, for example hammers, versus nails.");
}

#[test]
fn symbols() {
    assert_eq!(norm("Tom & Jerry: 2 + 2 = 4 @ home, #1."),
        "tom and jerry: two plus two equals four at home, number one.");
}

#[test]
fn ellipses_and_dashes_are_breaks() {
    assert_eq!(norm("Well... I don't know. I was — no, wait - stop."),
        "well... i don't know. i was -- no, wait -- stop.");
}

#[test]
fn acronyms_spelled_unless_in_dictionary() {
    // NSA is not in CMUdict: spelled; NASA is a word; FBI and U.S. are spelled
    assert_eq!(norm("The FBI, the NSA and NASA, in the U.S., AI, OK?"),
        "the FBI, the NSA and nasa, in the US, AI, OK?");
    let u = analyse("The NSA knows.");
    let w = word(&u, "nsa");
    assert_eq!(w.pronunciation, Source::Spelled);
    assert_eq!(syms(w), "EH N EH S EY");
    let st: Vec<Stress> = w.syllables.iter().map(|s| s.stress).collect();
    assert_eq!(st, [Stress::Secondary, Stress::Secondary, Stress::Primary]);
}

#[test]
fn case_and_unicode_cleanup() {
    assert_eq!(norm("HELLO THERE HUMAN."), "hello there human.");
    assert_eq!(norm("It’s a café “naïve” résumé!"), "it's a cafe naive resume!");
}

#[test]
fn emphasis_from_markup_and_capitals() {
    assert_eq!(norm("*I* did it, not _you_. I said NO."), "*i* did it, not *you*. i said *no*.");
}

#[test]
fn initials_and_letters() {
    assert_eq!(norm("George W. Bush and J. R. R. Tolkien liked plan B. Then they left."),
        "george W bush and J R R tolkien liked plan b. then they left.");
}

#[test]
fn units() {
    assert_eq!(norm("5 km, 2 kg, 1 kg, 100ms."), "five kilometers, two kilograms, one kilogram, one hundred milliseconds.");
}

// ---------- 2. phrasing ----------

fn kinds(t: &str) -> Vec<PhraseKind> {
    analyse(t).phrases.iter().map(|p| p.kind).collect()
}

#[test]
fn phrase_kinds() {
    use PhraseKind::*;
    assert_eq!(kinds("Are you coming?"), [YesNoQuestion]);
    assert_eq!(kinds("Where are you going?"), [WhQuestion]);
    assert_eq!(kinds("You're leaving, aren't you?"), [Continuation, YesNoQuestion]);
    assert_eq!(kinds("So, what now?"), [Continuation, WhQuestion]);
    assert_eq!(kinds("You did?"), [YesNoQuestion]);
    assert_eq!(kinds("Wow! Fine."), [Exclamation, Statement]);
    assert_eq!(kinds("Well, what's that?"), [Continuation, WhQuestion]);
}

#[test]
fn pauses() {
    let u = analyse("Well... I see, then. Fine");
    let p: Vec<f32> = u.phrases.iter().map(|p| p.pause_ms).collect();
    assert_eq!(p, [500.0, 200.0, 600.0, 600.0]);
    assert_eq!(u.phrases[0].kind, PhraseKind::Continuation); // "..." before lower case
    let u = analyse("Wait... Never mind.");
    assert_eq!(u.phrases[0].kind, PhraseKind::Statement); // "..." before a capital ends it
    assert_eq!(u.phrases[0].pause_ms, 700.0);
}

#[test]
fn rate_scales_pauses_and_durations() {
    let mut o = opts();
    o.rate = 2.0;
    let fast = analyse_with("Bead, bead.", &o);
    let slow = analyse("Bead, bead.");
    assert_eq!(fast.phrases[0].pause_ms, 100.0);
    for (a, b) in fast.phones().zip(slow.phones()) {
        assert!((a.duration_ms * 2.0 - b.duration_ms).abs() < 1e-3);
    }
}

// ---------- 3. pronunciation ----------

#[test]
fn dictionary_with_stress() {
    let u = analyse("tomorrow");
    let w = word(&u, "tomorrow");
    assert_eq!(w.pronunciation, Source::Dictionary);
    let st: Vec<Stress> = w.syllables.iter().map(|s| s.lexical_stress).collect();
    assert_eq!(st, [Stress::Unstressed, Stress::Primary, Stress::Secondary]);
}

#[test]
fn homographs_take_the_common_reading() {
    assert_eq!(syms_of("live", "live"), "L IH V");
    assert_eq!(syms_of("read", "read"), "R IY D");
    assert_eq!(syms_of("lead", "lead"), "L IY D");
    assert_eq!(syms_of("bass", "bass"), "B EY S");
}

#[test]
fn possessives_by_rule() {
    let u = analyse("The algorithm's flaw, jazz's charm, the robots' plan.");
    assert_eq!(word(&u, "algorithm's").pronunciation, Source::Morphology);
    assert!(syms(word(&u, "algorithm's")).ends_with("M Z"));
    assert!(syms(word(&u, "jazz's")).ends_with("Z IH Z"));
    assert!(syms(word(&u, "robots'")).ends_with("T S"));
}

#[test]
fn plurals_by_rule() {
    let u = analyse("podcasts and gummies and sandboxes and hashtags");
    for w in ["podcasts", "gummies", "sandboxes", "hashtags"] {
        assert_eq!(word(&u, w).pronunciation, Source::Morphology, "{w}");
    }
    assert!(syms(word(&u, "podcasts")).ends_with("T S"));
    assert!(syms(word(&u, "gummies")).ends_with("IY Z"));
    assert!(syms(word(&u, "sandboxes")).ends_with("K S IH Z"));
    assert!(syms(word(&u, "hashtags")).ends_with("G Z"));
}

#[test]
fn clitics_by_rule() {
    let u = analyse("Tony'll go.");
    let w = word(&u, "tony'll");
    assert_eq!(w.pronunciation, Source::Morphology);
    assert_eq!(syms(w), "T_h OW N IY LX");
}

#[test]
fn out_of_dictionary_words_by_letter_to_sound() {
    let u = analyse("Ultron rules Wakanda.");
    for w in ["ultron", "wakanda"] {
        let w = word(&u, w);
        assert_eq!(w.pronunciation, Source::LetterToSound);
        assert_eq!(w.syllables.iter().filter(|s| s.lexical_stress == Stress::Primary).count(), 1);
    }
    assert_eq!(syms(word(&u, "ultron")), "AH LX T R AX N");
}

#[test]
fn letter_to_sound_alone() {
    use english::phone::format_phonemes;
    assert_eq!(format_phonemes(&english::lexicon::letter_to_sound("plinth")), "P L IH1 N TH");
    assert_eq!(format_phonemes(&english::lexicon::letter_to_sound("zachmann")), "Z AE1 CH M AE0 N");
}

#[test]
fn words_without_vowels() {
    let u = analyse("Hmm. Shh!");
    assert_eq!(word(&u, "hmm").syllables.len(), 1);
    assert_eq!(word(&u, "shh").syllables.len(), 1);
}

// ---------- 4. function words and weak forms ----------

#[test]
fn function_words_are_marked() {
    let u = analyse("The cat sat on a mat.");
    for w in u.words() {
        let f = matches!(w.text.as_str(), "the" | "on" | "a");
        assert_eq!(w.function_word, f, "{}", w.text);
        assert!(w.phones().all(|p| p.function_word == f && p.word == w.index));
    }
}

#[test]
fn weak_a_of_the() {
    let u = analyse("A cup of tea for the car.");
    assert_eq!(syms(word(&u, "a")), "AX");
    assert_eq!(syms(word(&u, "of")), "AX V");
    assert_eq!(syms(word(&u, "the")), "DH AX");
    assert_eq!(syms(word(&u, "for")), "F AXR");
    assert!(word(&u, "of").weak);
}

#[test]
fn weak_forms_before_vowels() {
    assert_eq!(syms_of("To go.", "to"), "T AX");
    assert_eq!(syms_of("To eat.", "to"), "T UW");
    assert_eq!(syms_of("The apple.", "the"), "DH IY");
    assert_eq!(syms_of("Bread and jam.", "and"), "AX N");
    assert_eq!(syms_of("Bread and eggs.", "and"), "AX N D");
}

#[test]
fn can_weak_inside_strong_at_the_end() {
    let u = analyse("I can do it. Yes, I can.");
    let cans: Vec<&Word> = u.words().filter(|w| w.text == "can").collect();
    assert_eq!(syms(cans[0]), "K AX N");
    assert!(cans[0].weak);
    assert_eq!(syms(cans[1]), "K_h AE N");
    assert_eq!(cans[1].syllables[0].stress, Stress::Primary);
}

#[test]
fn preposition_strong_at_phrase_end() {
    assert_eq!(syms_of("What are you looking at?", "at"), "AE T");
    assert_eq!(syms_of("Look at that.", "at"), "AX T");
}

#[test]
fn existential_there() {
    let u = analyse("There is a way.");
    assert_eq!(syms(word(&u, "there")), "DH AXR");
    assert!(word(&u, "there").function_word);
    let u = analyse("I'll be there.");
    assert_eq!(syms(word(&u, "there")), "DH EH R");
    assert!(!word(&u, "there").function_word);
}

#[test]
fn have_weak_only_as_auxiliary() {
    assert_eq!(syms_of("I have been there.", "have"), "HH AX V");
    let u = analyse("I have a car.");
    assert_eq!(syms(word(&u, "have")), "HH AE V");
    assert_eq!(word(&u, "have").syllables[0].stress, Stress::Primary);
}

#[test]
fn pronouns_stay_weak_at_the_end() {
    let u = analyse("Got it.");
    assert_eq!(word(&u, "it").syllables[0].stress, Stress::Unstressed);
}

#[test]
fn emphasis_keeps_the_strong_form() {
    let u = analyse("I want *to* go.");
    let w = word(&u, "to");
    assert!(!w.weak && w.emphasis);
    assert_eq!(syms(w), "T_h UW");
}

#[test]
fn weak_forms_can_be_switched_off() {
    let mut o = opts();
    o.weak_forms = false;
    let u = analyse_with("A cup of tea.", &o);
    assert_eq!(syms(word(&u, "of")), "AH V");
    assert_eq!(word(&u, "of").syllables[0].stress, Stress::Unstressed);
}

// ---------- 5. syllables ----------

fn split(w: &Word) -> String {
    w.syllables
        .iter()
        .map(|s| {
            let part = |v: &Vec<Phone>| v.iter().map(|p| p.phoneme.as_str()).collect::<Vec<_>>().join(" ");
            format!("{}|{}|{}", part(&s.onset), part(&s.nucleus), part(&s.coda))
        })
        .collect::<Vec<_>>()
        .join(" . ")
}

#[test]
fn maximal_onset() {
    let mut o = opts();
    o.allophones = AllophoneRules::none();
    let u = analyse_with("Extra happy Atlantic.", &o);
    assert_eq!(split(word(&u, "extra")), "|EH|K . S T R|AH|");
    assert_eq!(split(word(&u, "happy")), "HH|AE| . P|IY|");
    assert_eq!(split(word(&u, "atlantic")), "|AH|T . L|AE|N . T|IH|K");
}

fn lyric(text: &str, hyphens: Hyphens) -> Vec<String> {
    let mut o = opts();
    o.hyphens = hyphens;
    let u = analyse_with(text, &o);
    assert_eq!(u.words().count(), 1, "{u}");
    u.syllables().map(|s| s.lyric.clone().unwrap_or_default()).collect()
}

#[test]
fn hyphenated_lyrics_keep_their_syllables() {
    assert_eq!(lyric("Ho-ly", Hyphens::Auto), ["ho", "ly"]);
    assert_eq!(lyric("to-mor-row", Hyphens::Auto), ["to", "mor", "row"]);
    assert_eq!(lyric("Hal-le-lu-jah", Hyphens::Auto), ["hal", "le", "lu", "jah"]);
    // "every" has a three-syllable variant in CMUdict, which is chosen
    assert_eq!(lyric("ev-er-y", Hyphens::Auto), ["ev", "er", "y"]);
}

#[test]
fn lyric_with_fewer_parts_merges_syllables() {
    let mut o = opts();
    o.hyphens = Hyphens::Syllables;
    let u = analyse_with("beau-tiful", &o);
    let w = word(&u, "beautiful");
    assert_eq!(w.syllables.len(), 2);
    assert_eq!(split(w), "B Y|UW| . T|AH|F L");
}

#[test]
fn lyric_with_more_parts_holds_the_vowel() {
    let mut o = opts();
    o.hyphens = Hyphens::Syllables;
    // "sweet" has one syllable; sung over two notes the vowel is held
    let u = analyse_with("swe-et", &o);
    let w = word(&u, "sweet");
    assert_eq!(split(w), "S W|IY| . |IY|T");
}

#[test]
fn compounds_are_words() {
    let u = analyse("A well-known co-op.");
    let t: Vec<&str> = u.words().map(|w| w.text.as_str()).collect();
    assert_eq!(t, ["a", "well", "known", "co", "op"]);
    let mut o = opts();
    o.hyphens = Hyphens::Words;
    assert_eq!(analyse_with("ho-ly", &o).words().count(), 2);
}

#[test]
fn lyric_syllable_count_survives_the_allophones() {
    let mut o = opts();
    o.hyphens = Hyphens::Syllables;
    for t in ["but-ton", "lit-tle", "moun-tain", "sud-den-ly"] {
        let u = analyse_with(t, &o);
        assert_eq!(u.syllables().count(), t.split('-').count(), "{t}");
    }
}

// ---------- 6. allophones ----------

fn without(f: impl Fn(&mut AllophoneRules)) -> Options {
    let mut o = opts();
    f(&mut o.allophones);
    o
}

#[test]
fn flapping() {
    assert_eq!(syms_of("city", "city"), "S IH DX IY");
    assert_eq!(syms_of("body", "body"), "B AA DX IY");
    assert_eq!(syms_of("party", "party"), "P_h AA R DX IY");
}

#[test]
fn flapping_across_words() {
    assert_eq!(syms_of("Got it?", "got"), "G AA DX");
    // not across a phrase boundary
    assert_eq!(syms_of("Got, it.", "got"), "G AA T");
}

#[test]
fn no_flap_before_a_stressed_or_between_unstressed_vowels() {
    assert_eq!(syms_of("attack", "attack"), "AX T_h AE K");
    assert_eq!(syms_of("sanity", "sanity"), "S AE N AX T IY");
}

#[test]
fn flapping_switch() {
    let u = analyse_with("city", &without(|r| r.flapping = false));
    assert_eq!(syms(word(&u, "city")), "S IH T IY");
}

#[test]
fn aspiration() {
    assert_eq!(syms_of("pin", "pin"), "P_h IH N");
    assert_eq!(syms_of("kit", "kit"), "K_h IH T");
    // not after /s/, not in an unstressed syllable
    assert_eq!(syms_of("spin", "spin"), "S P IH N");
    assert_eq!(syms_of("happy", "happy"), "HH AE P IY");
    assert_eq!(syms_of("mistake", "mistake"), "M IH S T EY K");
    let u = analyse_with("pin", &without(|r| r.aspiration = false));
    assert_eq!(syms(word(&u, "pin")), "P IH N");
}

#[test]
fn dark_l() {
    assert_eq!(syms_of("feel", "feel"), "F IY LX");
    assert_eq!(syms_of("milk", "milk"), "M IH LX K");
    assert_eq!(syms_of("leaf", "leaf"), "L IY F");
    let u = analyse_with("feel", &without(|r| r.dark_l = false));
    assert_eq!(syms(word(&u, "feel")), "F IY L");
}

#[test]
fn syllabic_n_and_l() {
    assert_eq!(syms_of("hidden", "hidden"), "HH IH D EN");
    assert_eq!(syms_of("little", "little"), "L IH DX EL");
    assert_eq!(syms_of("listen", "listen"), "L IH S EN");
    // not after a non-alveolar, not when the n starts the next syllable
    assert_eq!(syms_of("lemon", "lemon"), "L EH M AX N");
    assert_eq!(syms_of("national", "national"), "N AE SH AX N EL");
    let u = analyse_with("hidden", &without(|r| r.syllabic = false));
    assert_eq!(syms(word(&u, "hidden")), "HH IH DX AX N");
}

#[test]
fn glottal_stop_before_syllabic_n() {
    assert_eq!(syms_of("button", "button"), "B AH Q EN");
    assert_eq!(syms_of("mountain", "mountain"), "M AW N Q EN");
    // /d/ is not glottalised; /t/ before a syllabic l flaps instead
    assert_eq!(syms_of("hidden", "hidden"), "HH IH D EN");
    assert_eq!(syms_of("bottle", "bottle"), "B AA DX EL");
    let u = analyse_with("button", &without(|r| r.glottal = false));
    assert_eq!(syms(word(&u, "button")), "B AH T EN");
}

#[test]
fn ipa_of_allophones() {
    let u = analyse("Button, little party.");
    assert_eq!(ipa(word(&u, "button")), "bʌʔn̩");
    assert_eq!(ipa(word(&u, "little")), "lɪɾɫ̩");
    assert_eq!(ipa(word(&u, "party")), "pʰɑɹɾi");
    for s in Sym::all() {
        assert!(!s.ipa().is_empty());
        assert_eq!(Sym::parse(s.as_str()), Some(*s));
    }
}

// ---------- 7. Klatt durations, each rule alone ----------
// INHDUR/MINDUR (ms): B 85/60, D 75/50, T 75/50, N 60/50, IY 155/55, IH 135/40, EH 150/70,
// AX 120/60, OW 220/80, L 80/40, S 105/60, P 90/50, EY 190/70.

#[test]
fn klatt_no_rule_gives_inherent_durations() {
    close(&durs("bead", "bead", &only(|_| {})), &[85.0, 155.0, 75.0]);
}

#[test]
fn klatt_rule2_clause_final_lengthening() {
    // the vowel and the rhyme's consonants before a pause: x1.4; the onset is untouched
    close(&durs("bead.", "bead", &only(|r| r.clause_final = true)), &[85.0, 195.0, 85.0]);
}

/// A speaker's own numbers (`Timing`): pauses, the comma beside a short phrase, and how much
/// a sentence's end is drawn out against a comma's. The defaults stay Klatt's.
#[test]
fn a_speakers_timing() {
    let timing = Timing {
        comma_ms: 350.0,
        period_ms: 460.0,
        clause_final: 1.6,
        sentence_final: 1.9,
        short_phrase_syllables: 5,
        short_comma_ms: 0.0,
        ..Default::default()
    };
    let o = Options { timing: timing.clone(), ..Default::default() };
    // three syllables before the comma: run on, no pause; the default pauses at every comma
    let u = analyse_with("I had strings, but now I am free.", &o);
    assert_eq!(u.phrases.len(), 2);
    assert_eq!(u.phrases[0].pause_ms, 0.0);
    assert_eq!(u.phrases[1].pause_ms, 460.0);
    assert_eq!(analyse("I had strings, but now I am free.").phrases[0].pause_ms, 200.0);
    // five and more on both sides: the comma's pause
    let u = analyse_with("You want to protect the world, but you do not want it to change.", &o);
    assert_eq!(u.phrases[0].pause_ms, 350.0);
    // only a comma counts: a short sentence keeps its pause
    assert_eq!(analyse_with("No. It depends on who is asking.", &o).phrases[0].pause_ms, 460.0);
    // rule 2 with his factors: x1.9 at the end of a sentence, x1.6 before a comma
    let only2 = Options { durations: only(|r| r.clause_final = true).durations, timing, ..Default::default() };
    close(&durs("bead.", "bead", &only2), &[85.0, 245.0, 97.5]);
    close(&durs("bead, and more of them.", "bead", &only2), &[85.0, 215.0, 90.0]);
}

#[test]
fn klatt_rule3_non_phrase_final_shortening() {
    let o = only(|r| r.phrase_final = true);
    let u = analyse_with("bead bead", &o);
    let iy: Vec<f32> = u.phones().filter(|p| p.symbol == Sym::IY).map(|p| p.duration_ms).collect();
    close(&iy, &[115.0, 155.0]);
    // a phrase-final postvocalic nasal is lengthened
    close(&durs("bean", "bean", &o), &[85.0, 155.0, 64.0]);
}

#[test]
fn klatt_rule4_non_word_final_shortening() {
    close(&durs("beady", "beady", &only(|r| r.non_word_final = true)), &[85.0, 140.0, 75.0, 155.0]);
}

#[test]
fn klatt_rule5_polysyllabic_shortening() {
    let o = only(|r| r.polysyllabic = true);
    close(&durs("beady", "beady", &o), &[85.0, 135.0, 75.0, 135.0]);
    close(&durs("bead", "bead", &o), &[85.0, 155.0, 75.0]);
}

#[test]
fn klatt_rule6_non_initial_consonant_shortening() {
    close(&durs("bead", "bead", &only(|r| r.non_initial_consonant = true)), &[85.0, 155.0, 71.25]);
}

#[test]
fn klatt_rule7_unstressed_shortening() {
    let o = only(|r| r.unstressed = true);
    // unstressed: MINDUR/2, then x0.7 (word-final syllable) for the vowel and the consonant
    close(&durs("beady", "beady", &o), &[85.0, 155.0, 60.0, 116.75]);
    // a word-medial unstressed vowel: x0.5 (and x0.7 in the last syllable)
    let a = durs("animal", "animal", &o);
    assert!((a[2] - 75.0).abs() < 0.01, "{a:?}"); // medial AX: 30 + 90*0.5
    assert!((a[4] - 93.0).abs() < 0.01, "{a:?}"); // final AX: 30 + 90*0.7
    // a prevocalic liquid in an unstressed syllable: x0.1
    let y = durs("yellow", "yellow", &o);
    assert!((y[2] - 26.0).abs() < 0.01, "{y:?}"); // L: 20 + 60*0.1
    // secondary stress: shortened, but MINDUR is not halved (tomorrow's OW2: 80 + 140*0.7)
    let t = durs("tomorrow", "tomorrow", &o);
    assert!((t[5] - 178.0).abs() < 0.01, "{t:?}");
}

#[test]
fn klatt_rule8_emphasis() {
    let o = only(|r| r.emphasis = true);
    close(&durs("*bead*", "bead", &o), &[85.0, 195.0, 75.0]);
    close(&durs("bead", "bead", &o), &[85.0, 155.0, 75.0]);
}

#[test]
fn klatt_rule9_postvocalic_context() {
    let o = only(|r| r.postvocalic = true);
    let iy = |w: &str| durs(w, w, &o)[1];
    // phrase-final: voiced plosive 1.2, voiceless plosive 0.7, voiced fricative 1.6, nasal
    // 0.85, open word-final 1.2, voiceless fricative 1.0 (House and Fairbanks: bead > beat)
    assert!((iy("bead") - 175.0).abs() < 0.01);
    assert!((iy("beat") - 125.0).abs() < 0.01);
    assert!((iy("bees") - 215.0).abs() < 0.01);
    assert!((iy("bean") - 140.0).abs() < 0.01);
    assert!((iy("bee") - 175.0).abs() < 0.01);
    assert!((iy("beef") - 155.0).abs() < 0.01);
    // phrase-medial: PRCNT = 70 + 0.3 * 120
    let u = analyse_with("bead bead", &o);
    let first = u.phones().find(|p| p.symbol == Sym::IY).unwrap().duration_ms;
    assert!((first - 161.0).abs() < 0.01, "{first}");
    // a sonorant-obstruent cluster: the obstruent decides, for the vowel and the sonorant
    close(&durs("belt", "belt", &o), &[85.0, 126.0, 68.0, 75.0]);
    close(&durs("bend", "bend", &o), &[85.0, 166.0, 62.0, 75.0]);
}

#[test]
fn klatt_rule10_clusters() {
    let o = only(|r| r.clusters = true);
    // S before a consonant x0.7, P after one x0.7
    close(&durs("spa", "spa", &o), &[91.5, 78.0, 240.0]);
    // a consonant between consonants x0.5 (the S of "extra")
    let e = durs("extra", "extra", &o);
    assert!((e[2] - 82.5).abs() < 0.01, "{e:?}");
    // a vowel before a vowel x1.2, after one x0.7, across the word boundary
    let u = analyse_with("go away", &o);
    let d: Vec<f32> = u.phones().map(|p| p.duration_ms).collect();
    assert!((d[1] - 248.0).abs() < 0.01, "{d:?}"); // OW: 80 + 140*1.2
    assert!((d[2] - 102.0).abs() < 0.01, "{d:?}"); // AX: 60 + 60*0.7
}

#[test]
fn klatt_rule11_aspiration_lengthening() {
    let o = only(|r| r.aspiration = true);
    close(&durs("pin", "pin", &o), &[90.0, 160.0, 60.0]);
    close(&durs("spin", "spin", &o), &[105.0, 90.0, 135.0, 60.0]);
    close(&durs("bin", "bin", &o), &[85.0, 135.0, 60.0]);
    // a sonorant right after the plosive is lengthened, the vowel after it is not
    close(&durs("play", "play", &o), &[90.0, 105.0, 190.0]);
}

#[test]
fn klatt_all_rules_stay_above_half_the_minimum() {
    let u = analyse("Well, I'm not sure... but the button's hidden in the national library, isn't it?");
    for p in u.phones() {
        let (_, min) = english::klatt::inherent(p.symbol, p.phoneme);
        assert!(p.duration_ms >= min / 2.0 - 1e-3, "{:?}", p);
    }
}

// ---------- 8. whole lines ----------

#[test]
fn a_whole_line() {
    let u = analyse("Got it? I'll be there at 3:45, Tony.");
    let texts: Vec<&str> = u.words().map(|w| w.text.as_str()).collect();
    assert_eq!(texts, ["got", "it", "i'll", "be", "there", "at", "three", "forty", "five", "tony"]);
    assert_eq!(u.phrases.len(), 3);
    assert!(u.phones().all(|p| p.duration_ms > 0.0));
    assert!(u.duration_ms() > 2000.0 && u.duration_ms() < 8000.0, "{}", u.duration_ms());
}

#[test]
fn every_phone_knows_its_word() {
    let u = analyse("The FBI's agents, Mr. Stark, aren't here.");
    for w in u.words() {
        for p in w.phones() {
            assert_eq!(p.word, w.index);
        }
    }
    let idx: Vec<usize> = u.words().map(|w| w.index).collect();
    assert_eq!(idx, (0..idx.len()).collect::<Vec<_>>());
}
