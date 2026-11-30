//! Song checks: pitch per note, onsets on the beat, vibrato as set, lyrics one syllable per
//! note, slurs, rests, dynamics, octave fitting, mixed replies, and clear errors.

use prosody::song::{self, Params};
use prosody::track::{frame_at, frame_count, frame_time};
use prosody::{reply, speech, Mode, Performance, TimedNote};

const DAISY: &str = "<sing tempo=100 time=3/4>
(mf) Dai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6) | (r:3)
</sing>";

const TWINKLE: &str = "<sing tempo=110 time=4/4>
twin-kle(C4 C4) twin-kle(G4 G4) | lit-tle(A4 A4) star(G4:2) |
how(F4) I(F4) won-der(E4 E4) | what(D4) you(D4) are(C4:2)
</sing>";

const FAST: &str = "<sing tempo=160>
strings(C3:1/2) and(D3:1/2) things(E3:1/2) that(F3:1/2) clank(G3:1/2) and(A3:1/2) splash(B3:1/2) twelfth(C4:2)
</sing>";

const SLURS: &str = "<sing tempo=80>
oh(C3-E3-G3:2) love(G3:2) (r:2) me(E3-D3) now(C3:3)
</sing>";

fn sing(t: &str) -> Performance {
    song::sing(t, &Params::default()).unwrap_or_else(|e| panic!("{e}"))
}

fn cents(hz: f32) -> f64 {
    6900.0 + 1200.0 * (hz as f64 / 440.0).log2()
}

/// Mean F0 of a note in cents after the portamento has settled, the vibrato averaged out by a
/// moving average over one vibrato period.
fn settled_mean(p: &Performance, n: &TimedNote, params: &Params) -> f64 {
    let pm = params.portamento_ms;
    let a = n.start_ms + (1.0 - params.portamento_lead) * pm + 15.0;
    let b = n.end_ms - params.portamento_lead * pm - 15.0;
    assert!(b > a, "note too short to measure: {n:?}");
    let c: Vec<f64> = (frame_at(a)..=frame_at(b)).map(|i| cents(p.f0_hz[i])).collect();
    let w = (1000.0 / params.vibrato_rate_hz / prosody::FRAME_MS).round() as usize;
    if c.len() <= w {
        return c.iter().sum::<f64>() / c.len() as f64;
    }
    let smoothed: Vec<f64> = c.windows(w).map(|x| x.iter().sum::<f64>() / w as f64).collect();
    smoothed.iter().sum::<f64>() / smoothed.len() as f64
}

#[test]
fn every_note_is_in_tune_after_the_portamento() {
    let params = Params::default();
    for t in [DAISY, TWINKLE, SLURS, FAST] {
        let p = sing(t);
        for n in &p.notes {
            let mean = settled_mean(&p, n, &params);
            let off = mean - n.midi * 100.0;
            assert!(off.abs() < 10.0, "{}: note {} ({:.0} ms) is {off:.1} cents off", t.lines().nth(1).unwrap(), n.lyric, n.start_ms);
        }
    }
}

/// Beat positions written in the songs above, in beats from the first note.
fn beats_of(song: &song::Song) -> Vec<(f64, bool)> {
    let mut out = Vec::new();
    let mut b = 0.0;
    for it in &song.items {
        match it {
            song::Item::Word { groups, .. } => {
                for g in groups {
                    for (k, n) in g.iter().enumerate() {
                        out.push((b, k > 0));
                        b += n.beats;
                    }
                }
            }
            song::Item::Rest { beats, .. } => b += beats,
            _ => {}
        }
    }
    out
}

#[test]
fn notes_start_on_the_beat_with_the_vowel() {
    for t in [DAISY, TWINKLE, FAST, SLURS] {
        let s = song::parse(t).unwrap();
        let p = song::render(&s, &Params::default()).unwrap();
        let beat_ms = 60_000.0 / s.tempo_bpm;
        let beats = beats_of(&s);
        assert_eq!(beats.len(), p.notes.len());
        let t0 = p.notes[0].start_ms;
        for (n, &(b, slurred)) in p.notes.iter().zip(&beats) {
            assert_eq!(n.slurred, slurred);
            // on the beat
            assert!((n.start_ms - t0 - b * beat_ms).abs() <= prosody::FRAME_MS, "{t}: {} at {:.1} ms, beat {b}", n.lyric, n.start_ms);
            if slurred {
                continue;
            }
            // the syllable's vowel starts there, its onset consonants end there
            let phones: Vec<_> = p.phones.iter().filter(|x| x.syllable == n.syllable).collect();
            let nucleus = phones.iter().find(|x| x.phone.position == english::Position::Nucleus).unwrap();
            assert!((nucleus.start_ms - n.start_ms).abs() <= prosody::FRAME_MS, "{t}: {} vowel at {:.1}", n.lyric, nucleus.start_ms);
            for o in phones.iter().filter(|x| x.phone.position == english::Position::Onset) {
                assert!(o.end_ms <= n.start_ms + 1e-6, "{t}: onset after the beat in {}", n.lyric);
            }
            if let Some(last_onset) = phones.iter().filter(|x| x.phone.position == english::Position::Onset).last() {
                assert!((last_onset.end_ms - n.start_ms).abs() < 1e-6);
            }
        }
        // phones are in order and do not overlap
        for w in p.phones.windows(2) {
            assert!(w[1].start_ms >= w[0].end_ms - 1e-6, "{t}: {:?} overlaps {:?}", w[0].phone.symbol, w[1].phone.symbol);
            assert!(w[0].end_ms > w[0].start_ms);
        }
        assert_eq!(p.f0_hz.len(), frame_count(p.duration_ms));
        assert_eq!(p.level_db.len(), p.f0_hz.len());
        assert_eq!(p.phones[0].start_ms, 0.0, "the first onset starts the timeline");
    }
}

#[test]
fn consonants_keep_speech_durations_unless_the_notes_are_short() {
    // slow: every consonant as long as in speech
    let s = song::parse(DAISY).unwrap();
    let p = song::render(&s, &Params::default()).unwrap();
    let u = english::analyse_with("Dai-sy Dai-sy give me your an-swer do", &english::Options { hyphens: english::Hyphens::Syllables, weak_forms: false, ..Default::default() });
    let speech_d: Vec<f32> = u.phones().filter(|x| x.symbol.is_consonant()).map(|x| x.duration_ms).collect();
    let sung_d: Vec<f64> = p.phones.iter().filter(|x| x.phone.symbol.is_consonant()).map(|x| x.end_ms - x.start_ms).collect();
    assert_eq!(speech_d.len(), sung_d.len());
    for (a, b) in speech_d.iter().zip(&sung_d) {
        assert!((*a as f64 - b).abs() < 15.0, "speech {a} ms, sung {b} ms");
    }
    // fast: the vowel keeps at least half of each note
    let params = Params::default();
    let p = sing(FAST);
    for n in &p.notes {
        let v = p.phones.iter().find(|x| x.syllable == n.syllable && x.phone.position == english::Position::Nucleus).unwrap();
        let share = (v.end_ms - v.start_ms) / (n.end_ms - n.start_ms);
        assert!(share >= params.min_vowel_share - 0.01, "{}: vowel {share:.2} of the note", n.lyric);
    }
}

/// Vibrato rate (zero crossings) and extent (rms × √2) over the steady part of a long note.
fn measure_vibrato(p: &Performance, n: &TimedNote, params: &Params) -> (f64, f64) {
    let a = n.start_ms + params.vibrato_delay_ms + params.vibrato_fade_ms + 50.0;
    let b = n.end_ms - params.portamento_lead * params.portamento_ms - 150.0;
    let c: Vec<f64> = (frame_at(a)..=frame_at(b)).map(|i| cents(p.f0_hz[i])).collect();
    // take out the slow part (the note and the drift) with a moving average of one period
    let w = (1000.0 / params.vibrato_rate_hz / prosody::FRAME_MS).round() as usize;
    let h = w / 2;
    let x: Vec<f64> = (h..c.len() - h).map(|i| c[i] - c[i - h..=i + h].iter().sum::<f64>() / (2 * h + 1) as f64).collect();
    let crossings = x.windows(2).filter(|v| (v[0] < 0.0) != (v[1] < 0.0)).count();
    let secs = x.len() as f64 * prosody::FRAME_MS / 1000.0;
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    (crossings as f64 / 2.0 / secs, rms * 2f64.sqrt())
}

#[test]
fn vibrato_rate_and_depth_are_as_set() {
    let long = "<sing tempo=60>ah(C3:6) oh(D3:6)</sing>";
    for (rate, depth, jitter) in [(5.5, 40.0, true), (5.5, 40.0, false), (6.2, 30.0, false), (4.8, 50.0, false)] {
        let mut params = Params { vibrato_rate_hz: rate, vibrato_depth_cents: depth, ..Default::default() };
        if !jitter {
            params.vibrato_rate_jitter = 0.0;
            params.vibrato_depth_jitter = 0.0;
        }
        let p = song::sing(long, &params).unwrap();
        // jitter is clamped to two standard deviations
        let (tr, td) = if jitter { (2.0 * params.vibrato_rate_jitter + 0.01, 2.0 * params.vibrato_depth_jitter + 0.04) } else { (0.02, 0.05) };
        for n in &p.notes {
            let (r, d) = measure_vibrato(&p, n, &params);
            assert!((r / rate - 1.0).abs() < tr, "rate {r:.2} Hz, set {rate}");
            assert!((d / depth - 1.0).abs() < td, "depth {d:.1} cents, set {depth}");
        }
    }
}

#[test]
fn vibrato_waits_and_short_notes_have_none() {
    let params = Params::default();
    let p = song::sing("<sing tempo=60>ah(C3:4) a(D3:1/4) b(E3:1/4) c(F3:1/4) d(G3:1/4) oh(C3:4)</sing>", &params).unwrap();
    for n in &p.notes {
        let len = n.end_ms - n.start_ms;
        let quiet_until = if len >= params.vibrato_min_note_ms { n.start_ms + params.vibrato_delay_ms } else { n.end_ms };
        let a = n.start_ms + (1.0 - params.portamento_lead) * params.portamento_ms + 10.0;
        let b = quiet_until - params.portamento_lead * params.portamento_ms - 10.0;
        for i in frame_at(a)..frame_at(b).max(frame_at(a)) {
            let off = cents(p.f0_hz[i]) - n.midi * 100.0;
            assert!(off.abs() < params.drift_limit_cents + 0.5, "{} at {:.0} ms: {off:.1} cents", n.lyric, frame_time(i));
        }
    }
}

#[test]
fn hyphenated_lyrics_give_one_syllable_per_note() {
    let t = "<sing tempo=120>to-mor-row(C3 D3 E3) hap-pi-ly(E3 D3 C3) ev-ery(C3 D3) fam-ly(E3 F3) beau-ti-ful(G3 A3 B3) Dai-sy(C3 C3)</sing>";
    let p = sing(t);
    let want = ["to", "mor", "row", "hap", "pi", "ly", "ev", "ery", "fam", "ly", "beau", "ti", "ful", "Dai", "sy"];
    assert_eq!(p.notes.len(), want.len());
    assert_eq!(p.syllable_count(), want.len());
    for (k, (n, w)) in p.notes.iter().zip(want).enumerate() {
        assert_eq!(n.syllable, k);
        assert_eq!(n.lyric, w);
        // each syllable has a vowel (or a syllabic consonant) to hold
        assert!(p.phones.iter().any(|x| x.syllable == k && x.phone.symbol.is_syllabic()), "{w}");
    }
}

#[test]
fn slurs_hold_one_vowel_over_several_notes() {
    let params = Params::default();
    let p = sing(SLURS);
    // oh: C3-E3-G3 on one syllable
    let oh: Vec<&TimedNote> = p.notes.iter().filter(|n| n.syllable == 0).collect();
    assert_eq!(oh.len(), 3);
    assert_eq!(oh.iter().map(|n| n.slurred).collect::<Vec<_>>(), [false, true, true]);
    let vowels: Vec<_> = p.phones.iter().filter(|x| x.syllable == 0 && x.phone.symbol.is_syllabic()).collect();
    assert_eq!(vowels.len(), 1, "one vowel");
    let v = vowels[0];
    assert!((v.start_ms - oh[0].start_ms).abs() < 1e-6);
    assert!(v.end_ms > oh[2].start_ms + 0.5 * (oh[2].end_ms - oh[2].start_ms), "the vowel lasts into the last note");
    // the pitch goes through each note of the slur
    for n in &oh {
        assert!((settled_mean(&p, n, &params) - n.midi * 100.0).abs() < 10.0);
    }
    // a rest: nothing sounds in it, and the next note is two beats later
    let love = p.notes.iter().find(|n| n.lyric == "love").unwrap();
    let me = p.notes.iter().find(|n| n.lyric == "me").unwrap();
    let beat = 60_000.0 / 80.0;
    assert!((me.start_ms - love.end_ms - 2.0 * beat).abs() < 1e-6);
    let love_end = p.phones.iter().filter(|x| x.syllable == love.syllable).map(|x| x.end_ms).fold(0.0, f64::max);
    assert!((love_end - love.end_ms).abs() < 1e-6, "the coda ends the note");
    let me_start = p.phones.iter().filter(|x| x.syllable == me.syllable).map(|x| x.start_ms).fold(f64::MAX, f64::min);
    for x in &p.phones {
        assert!(!(x.start_ms < me_start - 1e-6 && x.end_ms > love_end + 1e-6), "{:?} sounds in the rest", x.phone.symbol);
    }
    assert!(p.phone_at(0.5 * (love_end + me_start)).is_none());
}

#[test]
fn dynamics_change_the_loudness() {
    let p = sing("<sing tempo=90>(p) one(C3:2) (f) two(C3:2) (p) three(C3) (cresc) four(C3) five(C3) six(C3) (ff) sev-en(C3 C3)</sing>");
    let level_of = |lyric: &str| {
        let n = p.notes.iter().find(|n| n.lyric == lyric).unwrap();
        let (a, b) = (frame_at(n.start_ms + 100.0), frame_at(n.end_ms - 100.0));
        (a..b).map(|i| p.level_db[i] as f64).sum::<f64>() / (b - a) as f64
    };
    assert!(level_of("two") > level_of("one") + 6.0);
    let (f, s, x) = (level_of("four"), level_of("five"), level_of("six"));
    assert!(level_of("three") < f && f < s && s < x, "a crescendo rises: {f} {s} {x}");
    assert!(level_of("sev") > x);
}

#[test]
fn songs_are_moved_by_octaves_to_the_voice_unless_transposed() {
    let params = Params::default();
    let p = sing(TWINKLE); // written around G4
    for n in &p.notes {
        assert!((n.midi - params.center_midi).abs() <= 12.0, "{} at midi {}", n.lyric, n.midi);
    }
    assert_eq!(p.notes[0].midi, 48.0, "an octave down: C4 is sung as C3");
    let exact = song::sing("<sing transpose=0>a(C4) b(G4)</sing>", &params).unwrap();
    assert_eq!(exact.notes.iter().map(|n| n.midi).collect::<Vec<_>>(), [60.0, 67.0]);
    let up = song::sing("<sing transpose=+3>a(C3) b(G3)</sing>", &params).unwrap();
    assert_eq!(up.notes.iter().map(|n| n.midi).collect::<Vec<_>>(), [51.0, 58.0]);
    // a note without an octave is the one nearest the note before
    let rel = song::sing("<sing transpose=0>a(G3) b(C) c(E) d(G) e(B) f(C)</sing>", &params).unwrap();
    assert_eq!(rel.notes.iter().map(|n| n.midi).collect::<Vec<_>>(), [55.0, 60.0, 64.0, 67.0, 71.0, 72.0]);
}

#[test]
fn bar_lines_allow_pickups_ties_and_whole_bars() {
    for ok in [
        "<sing time=3/4>a(G2) | b(C3:3) | c(E3:3)</sing>",                 // a pickup
        "<sing time=3/4>a(G2:3) | b(C3:6) | c(E3:3)</sing>",               // a note over a bar line
        "<sing time=3/4>Dai-sy(G3:3 E3:3) | Dai-sy(C3:3 G2:3) | do(G2:6)</sing>", // two bars at once
        "<sing time=6/8 tempo=150>row(C3:3) row(C3:3) | row(C3:2) your(D3) boat(E3:3)</sing>",
    ] {
        song::parse(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    // the first beat of a bar is accented, a pickup's is not
    let p = sing("<sing time=3/4 tempo=60>a(C3) | b(C3:3) | c(C3:3)</sing>");
    let peak = |k: usize| {
        let n = &p.notes[k];
        (frame_at(n.start_ms)..frame_at(n.start_ms + 300.0)).map(|i| p.level_db[i]).fold(f32::MIN, f32::max)
    };
    assert!(peak(1) > peak(0) + 0.5 && peak(2) > peak(0) + 0.5, "{} {} {}", peak(0), peak(1), peak(2));
}

#[test]
fn the_tracks_have_no_steps() {
    // the largest change between frames is a portamento's middle: a fifth over 80 ms
    for t in [DAISY, TWINKLE, FAST, SLURS] {
        let p = sing(t);
        let worst = p.f0_hz.windows(2).map(|w| (cents(w[1]) - cents(w[0])).abs()).fold(0.0, f64::max);
        assert!(worst < 50.0, "{t}: a step of {worst:.1} cents");
        let worst_level = p.level_db.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(worst_level < 0.5, "{t}: a loudness step of {worst_level:.2} dB");
    }
}

#[test]
fn replies_mix_speech_and_song() {
    let text = "Listen to me. <sing tempo=96>no(G2:2) strings(Bb2:2) on(A2) me(G2:3)</sing> You see? It is simple.";
    let p = reply::render(text, &speech::Params::default(), &Params::default()).unwrap();
    let modes: Vec<Mode> = p.sections.iter().map(|s| s.mode).collect();
    assert_eq!(modes, [Mode::Speech, Mode::Song, Mode::Speech]);
    for w in p.sections.windows(2) {
        assert!(w[1].start_ms >= w[0].end_ms - 1e-6);
    }
    assert_eq!(p.f0_hz.len(), frame_count(p.duration_ms));
    // the notes and the tones fall in their sections, and the sung syllables are the song's
    let song = &p.sections[1];
    for n in &p.notes {
        assert!(n.start_ms >= song.start_ms && n.end_ms <= song.end_ms);
        assert!(p.phones.iter().any(|x| x.syllable == n.syllable && x.start_ms >= song.start_ms));
    }
    assert_eq!(p.notes.len(), 4);
    for t in &p.tones {
        assert!(!(t.time_ms > song.start_ms && t.time_ms < song.end_ms), "a speech tone inside the song");
    }
    // no step anywhere, joins included
    let worst = p.f0_hz.windows(2).map(|w| (cents(w[1]) - cents(w[0])).abs()).fold(0.0, f64::max);
    assert!(worst < 50.0, "a step of {worst:.1} cents");
    // the spoken words are those outside the song
    let parts = reply::parse(text).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(reply::plain_text(text), "Listen to me. no strings on me You see? It is simple.");
    assert_eq!(reply::plain_text("<sing>Dai-sy(G3 E3) give(A2)</sing>"), "Daisy give");
}

#[test]
fn speech_alone_is_a_reply_too() {
    let a = reply::render("I've got no strings.", &speech::Params::default(), &Params::default()).unwrap();
    let b = speech::speak("I've got no strings.", &speech::Params::default());
    assert_eq!(a.f0_hz, b.f0_hz);
}

/// (song, line, column, words the message must have)
const BAD: &[(&str, usize, usize, &str)] = &[
    ("<sing tempo=90>fire(C3)</sing>", 1, 16, "\"fire\" has 2 syllables but 1 note"),
    ("<sing tempo=90>hold(C3 D3)</sing>", 1, 16, "has 1 syllable but 2 notes"),
    ("<sing>\n  day(G3) night(H3)\n</sing>", 2, 17, "a note is a letter A to G"),
    ("<sing tempo=fast>day(G3)</sing>", 1, 7, "tempo is beats a minute"),
    ("<sing key=G>day(G3)</sing>", 1, 7, "unknown setting \"key\""),
    ("<sing>day(G3)", 1, 1, "not closed: end it with </sing>"),
    ("<sing>day night(G3)</sing>", 1, 7, "\"day\" has no notes"),
    ("<sing>(G3 E3) day(C3)</sing>", 1, 7, "notes without a lyric"),
    ("<sing time=3/4>| day(G3:2) | night(G3:3)</sing>", 1, 28, "this bar has 2 beats, but time=3/4 has 3"),
    ("<sing time=3/4>day(G3:2) night(G3:3) |</sing>", 1, 38, "the first bar has 5 beats"),
    ("<sing>day(G3:0)</sing>", 1, 11, "the length after : is a number of beats"),
    ("<sing>day(G3</sing>", 1, 10, "a ( without its )"),
    ("<sing>day(G3-)</sing>", 1, 13, "a - joins two notes"),
    ("<sing>day(G9)</sing>", 1, 11, "the octave is 0 to 8"),
    ("<sing time=5/3>day(G3)</sing>", 1, 7, "time is a time signature"),
    ("I said </sing> no.", 1, 8, "a </sing> without its <sing>"),
    ("<sing>a(C3) <sing>b(D3)</sing>", 1, 13, "a song inside a song"),
];

#[test]
fn malformed_songs_say_where() {
    for &(text, line, column, words) in BAD {
        let e = match reply::render(text, &speech::Params::default(), &Params::default()) {
            Ok(_) => panic!("{text:?} was accepted"),
            Err(e) => e,
        };
        let shown = e.to_string();
        assert!(shown.contains(&words), "{text:?}: {shown}");
        assert_eq!((e.pos.line, e.pos.column), (line, column), "{text:?}: {shown}");
        assert!(shown.starts_with(&format!("line {line}, column {column}")), "{shown}");
    }
    // the place is in the whole reply, past the speech before the song
    let text = "Listen.\n<sing tempo=80>\nwhy(C3) not(D3 E3)\n</sing>";
    let e = reply::render(text, &speech::Params::default(), &Params::default()).unwrap_err();
    assert_eq!((e.pos.line, e.pos.column), (3, 9), "{e}");
    assert!(e.to_string().contains("join notes with - to slur"), "{e}");
}
