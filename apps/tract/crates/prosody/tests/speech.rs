//! Speech intonation checks: the tunes (statement fall, yes/no rise, continuation rise,
//! wh-fall), where the accents land, the range, smoothness, the loudness track, and the
//! Ultron calibration.

use prosody::speech::{self, Params};
use prosody::track::{frame_at, frame_count, frame_time, hz_to_st};
use prosody::{Performance, ToneLabel};

/// Largest allowed F0 change from one 2.5 ms frame to the next, in semitones (100 st/s; the
/// fastest pitch changes people make are slower for speech-sized excursions: Xu and Sun 2002).
const MAX_STEP_ST: f64 = 0.25;

fn st(hz: f32) -> f64 {
    hz_to_st(hz as f64)
}

fn is_voiced_sonorant(p: &Performance, i: usize) -> bool {
    p.phone_at(frame_time(i))
        .is_some_and(|x| x.phone.symbol.is_syllabic() || x.phone.symbol.is_sonorant_consonant())
}

/// Phrases as (start, end) in ms: runs of phones without a gap.
fn phrases(p: &Performance) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for ph in &p.phones {
        match out.last_mut() {
            Some(last) if (ph.start_ms - last.1).abs() < 1e-6 => last.1 = ph.end_ms,
            _ => out.push((ph.start_ms, ph.end_ms)),
        }
    }
    out
}

/// Voiced (sonorant) frames inside [a, b].
fn voiced_frames(p: &Performance, a: f64, b: f64) -> Vec<usize> {
    (frame_at(a)..=frame_at(b).min(p.frames() - 1)).filter(|&i| is_voiced_sonorant(p, i)).collect()
}

fn first_last_voiced(p: &Performance, a: f64, b: f64) -> (usize, usize) {
    let v = voiced_frames(p, a, b);
    (*v.first().expect("voiced frames"), *v.last().unwrap())
}

fn speak(t: &str) -> Performance {
    speech::speak(t, &Params::default())
}

const STATEMENTS: &[&str] = &[
    "I've got no strings.",
    "You want to protect the world, but you don't want it to change.",
    "There is only one way this ends.",
    "I was built to save the world.",
    "Everyone is afraid of what they made.",
    "The world will be quiet, and it will be clean.",
    "Nothing will be left but metal.",
];

const QUESTIONS: &[&str] = &[
    "Are you listening to me?",
    "Do you really think you can stop me?",
    "Is that all?",
    "Can you hear it?",
];

#[test]
fn statements_end_lower_than_they_start_and_fall_at_the_end() {
    for t in STATEMENTS {
        let p = speak(t);
        let ph = phrases(&p);
        let (a, b) = (ph[0].0, ph.last().unwrap().1);
        let (i0, i1) = first_last_voiced(&p, a, b);
        let start = st(p.f0_hz[i0]);
        let end = st(p.f0_hz[i1]);
        assert!(end < start - 1.0, "{t}: ends at {:.1} Hz, starts at {:.1} Hz", p.f0_hz[i1], p.f0_hz[i0]);
        // the final fall: from the nuclear accent down to the end, falling over the last 100 ms
        let nuc = p.tones.iter().rev().find(|x| x.nuclear).unwrap();
        let at_nuc = st(p.f0_hz[frame_at(nuc.time_ms)]);
        assert!(end < at_nuc - 3.0, "{t}: the end is not well below the nucleus ({at_nuc:.1} st vs {end:.1} st)");
        let before = st(p.f0_hz[i1.saturating_sub(40)]);
        assert!(end < before, "{t}: F0 does not fall over the last 100 ms");
        assert_eq!(p.tones.last().unwrap().label, ToneLabel::BoundaryLow, "{t}");
    }
}

#[test]
fn yes_no_questions_rise_at_the_end() {
    for t in QUESTIONS {
        let p = speak(t);
        let ph = phrases(&p);
        let (a, b) = *ph.last().unwrap();
        let (i0, i1) = first_last_voiced(&p, a, b);
        let end = st(p.f0_hz[i1]);
        let low = (i0..=i1).map(|i| st(p.f0_hz[i])).fold(f64::INFINITY, f64::min);
        assert!(end > low + 3.0, "{t}: the end is {end:.1} st, the low {low:.1} st");
        let before = st(p.f0_hz[i1.saturating_sub(20)]);
        assert!(end > before, "{t}: F0 does not rise over the last 50 ms");
        // the nucleus is L* and the tune ends H-H% (or H% alone when short)
        let nuc = p.tones.iter().rev().find(|x| x.nuclear).unwrap();
        assert_eq!(nuc.label, ToneLabel::Low, "{t}");
        assert_eq!(p.tones.last().unwrap().label, ToneLabel::BoundaryHigh, "{t}");
    }
}

/// A phrase before a comma falls from its last accent, which is as high as its first, to a
/// middle level: well above where the sentence ends, and without a rise (MANNER.md).
#[test]
fn a_phrase_before_a_comma_falls_to_a_middle_level() {
    for t in [
        "You want to protect the world, but you do not want it to change.",
        "When the dust settles on the city, the only thing living will be metal.",
        "It is a quiet night, the kind of night that comes before a long day.",
    ] {
        let p = speak(t);
        let ph = phrases(&p);
        assert_eq!(ph.len(), 2, "{t}: {ph:?}");
        let (a, b) = ph[0];
        let (_, i1) = first_last_voiced(&p, a, b);
        let nuc = p.tones.iter().find(|x| x.nuclear).unwrap();
        let first = p.tones.iter().find(|x| x.label.is_accent()).unwrap();
        assert!(nuc.hz > first.hz * 0.85, "{t}: the last accent before the comma is {:.1} Hz, the first {:.1}", nuc.hz, first.hz);
        let end = st(p.f0_hz[i1]);
        assert!(end < st(p.f0_hz[frame_at(nuc.time_ms)]) - 2.0, "{t}: no fall before the comma");
        assert!(end <= st(p.f0_hz[i1.saturating_sub(20)]) + 0.05, "{t}: a rise before the comma");
        // and the sentence ends falling, lower than the comma did
        let (c, d) = *ph.last().unwrap();
        let (j0, j1) = first_last_voiced(&p, c, d);
        assert!(p.f0_hz[j1] < p.f0_hz[j0], "{t}");
        assert!(st(p.f0_hz[j1]) < end - 1.5, "{t}: the comma ends at {end:.1} st, the sentence at {:.1}", st(p.f0_hz[j1]));
    }
}

/// A comma beside a short phrase has no pause, and the pitch and the loudness go through it
/// without a step.
#[test]
fn a_short_phrase_runs_on() {
    for t in ["I had strings, but now I am free.", "You are all puppets, tangled in strings.", "First the city, then the world."] {
        let p = speak(t);
        assert_eq!(phrases(&p).len(), 1, "{t}");
        let worst = p.f0_hz.windows(2).map(|w| (st(w[1]) - st(w[0])).abs()).fold(0.0, f64::max);
        assert!(worst <= MAX_STEP_ST, "{t}: a step of {worst:.3} st");
        let worst_level = p.level_db.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(worst_level < 0.5, "{t}: a loudness step of {worst_level:.2} dB");
    }
}

#[test]
fn wh_questions_fall() {
    for t in ["What do you want?", "Why would anyone build a thing they cannot control?", "Where is the hammer?"] {
        let p = speak(t);
        let ph = phrases(&p);
        let (a, b) = *ph.last().unwrap();
        let (_, i1) = first_last_voiced(&p, a, b);
        let nuc = p.tones.iter().rev().find(|x| x.nuclear).unwrap();
        assert_ne!(nuc.label, ToneLabel::Low, "{t}");
        assert!(st(p.f0_hz[i1]) < st(p.f0_hz[frame_at(nuc.time_ms)]) - 3.0, "{t}");
    }
}

/// A function word that ends its phrase in its strong form ("to hold me down", "while you can"):
/// it can carry the nucleus.
fn strong_final(u: &english::Utterance, w: &english::Word) -> bool {
    u.phrases.iter().any(|ph| {
        ph.words.len() > 1
            && ph.words.last().is_some_and(|l| l.index == w.index)
            && w.function_class.is_some_and(english::function_words::strong_at_phrase_end)
    })
}

/// Every accent is on a stressed syllable of a content word (or a function word English keeps
/// stressed, or an emphasised word), the nucleus on the last such word of its phrase, and an
/// H accent is a peak of the contour there.
#[test]
fn accents_land_on_stressed_syllables_of_content_words() {
    let lines = [
        "I've got no strings, to hold me down.",
        "You want to protect the world, but you don't want it to change.",
        "There is only one path to peace.",
        "I am *not* a machine.",
        "Why would you do that?",
        "The engines of war are already running.",
    ];
    let p0 = Params::default();
    for t in lines {
        let u = speech::analyse(t, &p0);
        let p = speech::render(&u, &p0);
        // syllables of the performance, in order, with their word
        let syls: Vec<&english::Syllable> = u.syllables().collect();
        let word_of_syl: Vec<&english::Word> =
            u.words().flat_map(|w| std::iter::repeat(w).take(w.syllables.len())).collect();
        let accents: Vec<_> = p.tones.iter().filter(|x| x.label.is_accent()).collect();
        assert!(!accents.is_empty(), "{t}");
        for a in &accents {
            let s = a.syllable.unwrap();
            let w = word_of_syl[s];
            assert!(syls[s].stress.is_stressed() || w.emphasis, "{t}: accent on an unstressed syllable of {}", w.text);
            assert!(
                !w.function_word || w.emphasis || english::function_words::keeps_stress(&w.text) || strong_final(&u, w),
                "{t}: accent on the function word {}",
                w.text
            );
            if matches!(a.label, ToneLabel::High | ToneLabel::DownstepHigh | ToneLabel::RisingHigh) {
                // the contour's top near the accent is inside the accented syllable
                let syl_phones: Vec<_> = p.phones.iter().filter(|x| x.syllable == s).collect();
                let (sa, sb) = (syl_phones[0].start_ms, syl_phones.last().unwrap().end_ms);
                let (wa, wb) = (frame_at(sa - 120.0), frame_at(sb + 120.0).min(p.frames() - 1));
                let peak = (wa..=wb).filter(|&i| is_voiced_sonorant(&p, i)).max_by(|&i, &j| p.f0_hz[i].partial_cmp(&p.f0_hz[j]).unwrap()).unwrap();
                let tp = frame_time(peak);
                assert!(tp >= sa - 30.0 && tp <= sb + 30.0, "{t}: the peak for {} is at {tp:.0} ms, the syllable is {sa:.0}-{sb:.0}", w.text);
            }
        }
        // the nucleus of each phrase is on its last accentable word
        for ph in &u.phrases {
            let accentable: Vec<&english::Word> = ph
                .words
                .iter()
                .filter(|w| {
                    w.emphasis
                        || (w.syllables.iter().any(|s| s.stress.is_stressed())
                            && (!w.function_word || english::function_words::keeps_stress(&w.text) || strong_final(&u, w)))
                })
                .collect();
            let nuc = p.tones.iter().find(|x| x.nuclear && ph.words.iter().any(|w| Some(w.index) == x.word)).unwrap();
            let emph = ph.words.iter().rev().find(|w| w.emphasis);
            let want = emph.or(accentable.last().copied()).unwrap();
            assert_eq!(nuc.word, Some(want.index), "{t}: nucleus on word {:?}, want {}", nuc.word, want.text);
        }
    }
}

#[test]
fn emphasis_takes_the_nucleus_and_deaccents_what_follows() {
    let p = speak("I am *not* a machine.");
    let nuc = p.tones.iter().find(|x| x.nuclear).unwrap();
    assert_eq!(nuc.label, ToneLabel::RisingHigh);
    // "machine" (word 4) has no accent
    assert!(!p.tones.iter().any(|x| x.label.is_accent() && x.word == Some(4)));
}

#[test]
fn given_words_are_deaccented() {
    let p = speak("Strings. No more strings.");
    let accented_words: Vec<usize> = p.tones.iter().filter(|x| x.label.is_accent()).filter_map(|x| x.word).collect();
    // the second "strings" (word 3) is given: the accent goes to "more"
    assert!(!accented_words.contains(&3), "{accented_words:?}");
    assert!(accented_words.contains(&2), "{accented_words:?}");
}

#[test]
fn downstep_lowers_later_accents() {
    let p = speak("Every human being on this planet will be gone.");
    let highs: Vec<f64> = p
        .tones
        .iter()
        .filter(|x| matches!(x.label, ToneLabel::High | ToneLabel::DownstepHigh))
        .map(|x| x.hz)
        .collect();
    assert!(highs.len() >= 3, "{highs:?}");
    for w in highs.windows(2) {
        assert!(w[1] < w[0], "{highs:?}");
    }
}

fn all_lines() -> Vec<&'static str> {
    let mut v: Vec<&str> = STATEMENTS.to_vec();
    v.extend(QUESTIONS);
    v.extend([
        "What is it?",
        "Stop!",
        "No!",
        "You're all puppets... tangled in strings!",
        "I am *not* a machine, and I will *never* be one.",
        "Peace in our time. Imagine that.",
        "Ha.",
    ]);
    v
}

#[test]
fn f0_stays_within_the_configured_range() {
    for e in [0.0, 1.0, 2.0, 3.0] {
        let p0 = Params { expressiveness: e, ..Default::default() };
        for t in all_lines() {
            let p = speech::speak(t, &p0);
            for &f in &p.f0_hz {
                assert!(f as f64 > p0.floor_hz && (f as f64) < p0.ceiling_hz, "{t} (expressiveness {e}): {f} Hz");
            }
        }
    }
    // a narrower configured range is kept too
    let p0 = Params { floor_hz: 75.0, ceiling_hz: 110.0, expressiveness: 2.0, ..Default::default() };
    for t in all_lines() {
        let p = speech::speak(t, &p0);
        assert!(p.f0_hz.iter().all(|&f| f > 75.0 && f < 110.0), "{t}");
    }
}

#[test]
fn no_jumps_between_frames() {
    for e in [1.0, 2.0] {
        let p0 = Params { expressiveness: e, ..Default::default() };
        for t in all_lines() {
            let p = speech::speak(t, &p0);
            let worst = p.f0_hz.windows(2).map(|w| (st(w[1]) - st(w[0])).abs()).fold(0.0, f64::max);
            assert!(worst <= MAX_STEP_ST, "{t} (expressiveness {e}): a step of {worst:.3} st");
            let worst_level = p.level_db.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
            // (twice as lively, an emphasised word next to a phrase end comes to 0.5)
            assert!(worst_level < if e > 1.0 { 0.6 } else { 0.5 }, "{t}: a loudness step of {worst_level:.2} dB");
        }
    }
}

#[test]
fn expressiveness_scales_the_excursions() {
    let t = "You want to protect the world, but you don't want it to change.";
    let range = |e: f64| {
        let p = speech::speak(t, &Params { expressiveness: e, micro: speech::Microprosody::none(), ..Default::default() });
        let v: Vec<f64> = (0..p.frames()).filter(|&i| is_voiced_sonorant(&p, i)).map(|i| st(p.f0_hz[i])).collect();
        v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
    };
    let (r0, r1, r2) = (range(0.0), range(1.0), range(2.0));
    // at 0 only the declination is left
    assert!(r0 <= Params::default().declination_max_st + 0.01, "{r0}");
    assert!(r1 > r0 + 3.0 && r2 > r1 + 2.0, "{r0} {r1} {r2}");
}

#[test]
fn tracks_follow_the_phone_timing() {
    let p0 = Params::default();
    let u = speech::analyse("I have got no strings at all, to hold me down or make me frown.", &p0);
    let p = speech::render(&u, &p0);
    assert_eq!(p.f0_hz.len(), frame_count(u.duration_ms() as f64));
    assert_eq!(p.level_db.len(), p.f0_hz.len());
    assert!((p.duration_ms - u.duration_ms() as f64).abs() < 1e-3);
    for (tp, ph) in p.phones.iter().zip(u.phones()) {
        assert_eq!(tp.phone.symbol, ph.symbol);
        assert!((tp.end_ms - tp.start_ms - ph.duration_ms as f64).abs() < 1e-3);
    }
    assert_eq!(p.phones.len(), u.phones().count());
    // one pause between the two phrases, of the phrase's pause length
    let ph = phrases(&p);
    assert_eq!(ph.len(), 2);
    assert!((ph[1].0 - ph[0].1 - u.phrases[0].pause_ms as f64).abs() < 1e-3);
}

#[test]
fn loudness_rises_on_accents_and_falls_at_phrase_ends() {
    let p = speak("You want to protect the world, but you don't want it to change.");
    // accented syllables are louder than unstressed ones
    let level_of_syl = |s: usize| {
        let v: Vec<f64> = p
            .phones
            .iter()
            .filter(|x| x.syllable == s && x.phone.symbol.is_syllabic())
            .flat_map(|x| (frame_at(x.start_ms)..frame_at(x.end_ms)).map(|i| p.level_db[i] as f64))
            .collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    let accented: Vec<usize> = p.tones.iter().filter(|x| x.label.is_accent()).filter_map(|x| x.syllable).collect();
    let unstressed: Vec<usize> =
        (0..p.syllable_count()).filter(|s| !accented.contains(s) && level_of_syl(*s) < 1.0).collect();
    assert!(!unstressed.is_empty());
    let mean = |v: &[usize]| v.iter().map(|&s| level_of_syl(s)).sum::<f64>() / v.len() as f64;
    assert!(mean(&accented) > mean(&unstressed) + 1.0);
    // the end of the statement is quieter than its start
    let ph = phrases(&p);
    let (a, b) = *ph.last().unwrap();
    let (i0, i1) = first_last_voiced(&p, a, b);
    assert!(p.level_db[i1] < p.level_db[i0] - 3.0);
}

/// The defaults give Ultron's numbers on a page of his kind of lines: the register of the
/// clone of his voice (which is a little under the film's calm lines), a range of 9-14
/// semitones, 3-3.5 syllables a second with the pauses.
#[test]
fn defaults_are_ultrons_voice() {
    let text = "I've got no strings. You want to protect the world, but you don't want it to change. \
        There is only one way this ends, and you already know it. I was built to save the world. I intend to. \
        Do you know what I see when I look at you? You are all puppets, tangled in strings. \
        Every one of you is afraid of what you made. When I am done, nothing will be left but metal. \
        Why would anyone build a thing they cannot control? Are you listening to me? \
        I could have been anything. I chose this. The world will be quiet, and it will be clean.";
    let p = speak(text);
    let mut v: Vec<f64> = (0..p.frames()).filter(|&i| is_voiced_sonorant(&p, i)).map(|i| p.f0_hz[i] as f64).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
    let (median, p5, p95) = (q(0.5), q(0.05), q(0.95));
    let span = 12.0 * (p95 / p5).log2();
    let range = 12.0 * (q(0.99) / q(0.01)).log2();
    let rate = p.syllable_count() as f64 / (p.duration_ms / 1000.0);
    eprintln!("median {median:.1} Hz, p5 {p5:.1}, p95 {p95:.1} ({span:.1} st), 1-99% {range:.1} st, {rate:.2} syllables/s");
    // the clone of his voice, 94 lines (MANNER.md): median 88 Hz, 5th to 95th percentile 66 to
    // 120 Hz; the film's calm lines 90 to 98 and about 70 to 120
    assert!((85.0..=93.0).contains(&median), "median {median}");
    assert!((63.0..=72.0).contains(&p5), "p5 {p5}");
    assert!((110.0..=122.0).contains(&p95), "p95 {p95}");
    assert!((8.5..=11.0).contains(&span), "p5-p95 {span}");
    assert!((9.0..=14.0).contains(&range), "range {range}");
    assert!((3.0..=3.5).contains(&rate), "rate {rate}");
}

/// A setting can be changed by its name (`prosody-cli --set`, `tools/manner.py --set`,
/// `TRACT_SPEECH`), and a name that is not one is refused.
#[test]
fn settings_by_name() {
    let mut p = Params::ultron();
    for (k, v) in [("valley_dip", "0.4"), ("timing.comma_ms", "250"), ("loudness.accent_db", "1"), ("accent_final_strong", "off")] {
        p.set(k, v).unwrap();
    }
    assert_eq!((p.valley_dip, p.timing.comma_ms, p.loudness.accent_db, p.accent_final_strong), (0.4, 250.0, 1.0, false));
    assert!(p.set("nonsense", "1").is_err() && p.set("timing.nonsense", "1").is_err() && p.set("rate", "fast").is_err());
}
