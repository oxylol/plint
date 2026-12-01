//! Print the prosody of a line or a song.
//!
//! `prosody-cli "I've got no strings."` prints the tones, then every 25 ms the time, F0,
//! loudness and the phone sounding. A text with `<sing ...>...</sing>` is a reply that mixes
//! speech and song; the notes are printed too.
//!
//! Options: `--every N` (frames between printed rows, default 10; 1 is every frame),
//! `--tsv` (all frames as `ms f0 level phone`, nothing else), `--stats` (F0 median,
//! percentiles, range in semitones, syllables a second), `--expr X` (expressiveness),
//! `--rate X`, `--base HZ` (baseline), `--range ST`, `--file F` (read the text from a file),
//! `--set key=value` (any speech setting, `speech::Params::set`).
//! Without a text, lines from stdin.
//!
//! `prosody-cli --manner lines.tsv [--set key=value ...]` prints, for every `name<TAB>text`
//! line of the file, one line of JSON with the plan of that text: the phrases (kind, pause),
//! the words (times, stress, accent), the phones, the tones, and F0, voicing and loudness
//! every 10 ms. That is what `tools/manner.py` compares with a recorded voice (`MANNER.md`).

use prosody::{reply, song, speech, track, Performance};
use std::io::{BufRead, Read};

fn main() {
    let mut sp = speech::Params::default();
    let so = song::Params::default();
    let mut every = 10usize;
    let mut tsv = false;
    let mut stats_only = false;
    let mut texts: Vec<String> = Vec::new();
    let mut manner: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--every" => every = args.next().and_then(|v| v.parse().ok()).unwrap_or(10).max(1),
            "--tsv" => tsv = true,
            "--stats" => stats_only = true,
            "--expr" => sp.expressiveness = args.next().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            "--rate" => sp.rate = args.next().and_then(|v| v.parse().ok()).unwrap_or(sp.rate),
            "--base" => sp.base_hz = args.next().and_then(|v| v.parse().ok()).unwrap_or(sp.base_hz),
            "--range" => sp.range_st = args.next().and_then(|v| v.parse().ok()).unwrap_or(sp.range_st),
            "--manner" => manner = args.next(),
            "--set" => {
                let kv = args.next().unwrap_or_default();
                let Some((k, v)) = kv.split_once('=') else {
                    eprintln!("--set {kv}: key=value");
                    std::process::exit(2);
                };
                if let Err(e) = sp.set(k, v) {
                    eprintln!("--set {kv}: {e}");
                    std::process::exit(2);
                }
            }
            "--file" => {
                let f = args.next().unwrap_or_default();
                let mut s = String::new();
                std::fs::File::open(&f)
                    .and_then(|mut h| h.read_to_string(&mut s))
                    .unwrap_or_else(|e| panic!("{f}: {e}"));
                texts.push(s);
            }
            "-h" | "--help" => {
                println!("prosody-cli [--every N] [--tsv] [--stats] [--expr X] [--rate X] [--base HZ] [--range ST] [--file F] \"text\"");
                return;
            }
            _ => texts.push(a),
        }
    }
    if let Some(f) = manner {
        let src = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
        for l in src.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let mut c = l.split('\t');
            if let (Some(name), Some(text)) = (c.next(), c.next()) {
                println!("{}", manner_json(name, text, &sp));
            }
        }
        return;
    }
    let run = |t: &str| match reply::render(t, &sp, &so) {
        Ok(p) => {
            if tsv {
                print_tsv(&p);
            } else if stats_only {
                println!("{}", stats_line(&p));
            } else {
                print_all(t, &p, every);
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    if texts.is_empty() {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if !line.trim().is_empty() {
                run(&line);
            }
        }
    } else {
        run(&texts.join(" "));
    }
}

fn phone_name(p: &Performance, t: f64) -> String {
    p.phone_at(t).map(|x| x.phone.symbol.as_str().to_string()).unwrap_or_else(|| "_".into())
}

fn print_tsv(p: &Performance) {
    for i in 0..p.frames() {
        let t = track::frame_time(i);
        println!("{t:.1}\t{:.2}\t{:.2}\t{}", p.f0_hz[i], p.level_db[i], phone_name(p, t));
    }
}

/// F0 statistics over the frames inside sonorant phones (where the pitch is heard).
pub fn stats_line(p: &Performance) -> String {
    let mut v: Vec<f64> = (0..p.frames())
        .filter(|&i| {
            p.phone_at(track::frame_time(i))
                .is_some_and(|x| x.phone.symbol.is_syllabic() || x.phone.symbol.is_sonorant_consonant())
        })
        .map(|i| p.f0_hz[i] as f64)
        .collect();
    if v.is_empty() {
        return "no voiced frames".into();
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| v[((v.len() - 1) as f64 * f) as usize];
    let syl = p.syllable_count() as f64;
    format!(
        "median {:.1} Hz, p5 {:.1}, p95 {:.1}, range p5-p95 {:.1} st, min-max {:.1} st, {:.2} syllables/s over {:.0} ms",
        q(0.5),
        q(0.05),
        q(0.95),
        12.0 * (q(0.95) / q(0.05)).log2(),
        12.0 * (v[v.len() - 1] / v[0]).log2(),
        syl / (p.duration_ms / 1000.0),
        p.duration_ms
    )
}

fn print_all(text: &str, p: &Performance, every: usize) {
    println!("{text}");
    if !p.tones.is_empty() {
        println!("tones:");
        for t in &p.tones {
            let syl = t.syllable.map(|s| format!(" syl {s}")).unwrap_or_default();
            let nuc = if t.nuclear { " nuclear" } else { "" };
            println!("  {:>7.1} ms  {:<5} {:>6.1} Hz{}{}", t.time_ms, t.label.as_str(), t.hz, syl, nuc);
        }
    }
    if !p.notes.is_empty() {
        println!("notes:");
        for n in &p.notes {
            let slur = if n.slurred { " (slur)" } else { "" };
            println!(
                "  {:>7.1}-{:<7.1} ms  {:<8} midi {:>5.1}  {:>6.1} Hz{}",
                n.start_ms, n.end_ms, n.lyric, n.midi, n.hz, slur
            );
        }
    }
    println!("{}", stats_line(p));
    println!("    ms     F0 Hz   level dB  phone");
    for i in (0..p.frames()).step_by(every) {
        let t = track::frame_time(i);
        println!("{t:>7.1}  {:>7.1}  {:>8.1}  {}", p.f0_hz[i], p.level_db[i], phone_name(p, t));
    }
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The plan of one spoken line as JSON (see the head of this file). Times in ms from the
/// first phone; `f0`, `voiced` (1 a sonorant, 2 a voiced obstruent, 0 else) and `level` every
/// 10 ms; a phone is `[symbol, start, end, word, syllable, stress]`.
fn manner_json(name: &str, text: &str, sp: &speech::Params) -> String {
    let u = speech::analyse(text, sp);
    let p = speech::render(&u, sp);
    let mut words: Vec<String> = Vec::new();
    let mut phrases: Vec<String> = Vec::new();
    for (pi, ph) in u.phrases.iter().enumerate() {
        let (mut first, mut last) = (usize::MAX, 0usize);
        for w in &ph.words {
            first = first.min(w.index);
            last = last.max(w.index);
            let mine: Vec<&prosody::TimedPhone> = p.phones.iter().filter(|x| x.phone.word == w.index).collect();
            let (a, b) = match (mine.first(), mine.last()) {
                (Some(a), Some(b)) => (a.start_ms, b.end_ms),
                _ => (0.0, 0.0),
            };
            let tone = p.tones.iter().find(|t| t.word == Some(w.index) && t.label.is_accent());
            words.push(format!(
                "{{\"i\":{},\"text\":{},\"start\":{:.1},\"end\":{:.1},\"function\":{},\"weak\":{},\"emphasis\":{},\"syl\":{},\"stressed\":{},\"accent\":{},\"nuclear\":{},\"phrase\":{}}}",
                w.index,
                json_str(&w.text),
                a,
                b,
                w.function_word,
                w.weak,
                w.emphasis,
                w.syllables.len(),
                w.syllables.iter().any(|s| s.stress.is_stressed()),
                tone.map(|t| json_str(t.label.as_str())).unwrap_or_else(|| "null".into()),
                tone.is_some_and(|t| t.nuclear),
                pi
            ));
        }
        phrases.push(format!(
            "{{\"kind\":\"{:?}\",\"end\":{},\"pause\":{:.1},\"first\":{},\"last\":{}}}",
            ph.kind,
            ph.end.map(|b| format!("\"{b:?}\"")).unwrap_or_else(|| "null".into()),
            ph.pause_ms,
            first,
            last
        ));
    }
    let phones: Vec<String> = p
        .phones
        .iter()
        .map(|x| {
            format!(
                "[\"{}\",{:.1},{:.1},{},{},{}]",
                x.phone.symbol.as_str(),
                x.start_ms,
                x.end_ms,
                x.phone.word,
                x.syllable,
                match x.phone.stress {
                    english::Stress::Primary => 1,
                    english::Stress::Secondary => 2,
                    english::Stress::Unstressed => 0,
                }
            )
        })
        .collect();
    let tones: Vec<String> =
        p.tones.iter().map(|t| format!("[\"{}\",{:.1},{:.2}]", t.label.as_str(), t.time_ms, t.hz)).collect();
    let (mut f0, mut voiced, mut level) = (Vec::new(), Vec::new(), Vec::new());
    for i in (0..p.frames()).step_by(4) {
        f0.push(format!("{:.2}", p.f0_hz[i]));
        level.push(format!("{:.2}", p.level_db[i]));
        let v = match p.phone_at(track::frame_time(i)) {
            Some(x) if x.phone.symbol.is_syllabic() || x.phone.symbol.is_sonorant_consonant() => 1,
            Some(x) if x.phone.symbol.is_voiced() => 2,
            _ => 0,
        };
        voiced.push(v.to_string());
    }
    format!(
        "{{\"name\":{},\"text\":{},\"dur\":{:.1},\"syllables\":{},\"phrases\":[{}],\"words\":[{}],\"phones\":[{}],\"tones\":[{}],\"f0\":[{}],\"voiced\":[{}],\"level\":[{}]}}",
        json_str(name),
        json_str(text),
        p.duration_ms,
        p.syllable_count(),
        phrases.join(","),
        words.join(","),
        phones.join(","),
        tones.join(","),
        f0.join(","),
        voiced.join(","),
        level.join(",")
    )
}
