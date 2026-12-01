//! Speak a text into a WAV file.
//!
//! `say "text" -o out.wav [--rate X] [--pitch ST] [--threads N] [--speaker FILE] [--plan] [--effect]`
//!
//! `--effect` also writes the voice with the film's layer on it (`voice::effect`), as
//! `out.fx.wav` beside `out.wav`. `--character plain` speaks as the fitted speaker (JD3), not
//! as Ultron (`voice::Character`). `--length K`, `--gain G`, `--jaw F`, `--velum VO` and
//! `--glottis shape.PARAM=value` change the throat for an experiment (`Voice`'s setters).
//!
//! The text may hold `<sing …>…</sing>` blocks (prosody's SONG.md). `--plan` prints the phones
//! (start, duration, symbol, word) instead of synthesising; `--file F` reads the text from a
//! file. Without `-o` the WAV is `say.wav`. Prints the duration, the render time, the real-time
//! factor, the peak and the RMS.
//!
//! Many at once: `say --list sets.tsv --dir DIR [--jobs J]` renders every line `name<TAB>text`
//! (`#` comments, a third column ignored) to `DIR/name.wav`, J at a time (each on `--threads`).
//! `--opt key=value` changes a score setting (`voice::score::ScoreOptions::set`), for experiments.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use voice::{RenderOptions, Voice};

fn die(msg: String) -> ! {
    eprintln!("say: {msg}");
    std::process::exit(2)
}

fn level(samples: &[f64]) -> (f64, f64) {
    let peak = samples.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let rms = (samples.iter().map(|x| x * x).sum::<f64>() / samples.len().max(1) as f64).sqrt();
    (20.0 * peak.max(1e-9).log10(), 20.0 * rms.max(1e-9).log10())
}

fn wet(dry: &[f64], sample_rate: u32) -> Vec<f64> {
    let mut out = Vec::new();
    voice::effect::Effect::new(sample_rate).process(dry, &mut out);
    out
}

fn main() {
    // On its own thread with room on the stack: the vocal tract is a large value, and Windows
    // gives the first thread 1 MB where Linux gives 8.
    let t = std::thread::Builder::new().stack_size(64 << 20).spawn(run).expect("a thread to speak on");
    if t.join().is_err() {
        std::process::exit(101);
    }
}

fn run() {
    let mut opts = RenderOptions::default();
    let mut out = PathBuf::from("say.wav");
    let mut speaker = Voice::default_speaker();
    let mut text: Option<String> = None;
    let mut plan_only = false;
    let mut list: Option<PathBuf> = None;
    let mut dir = PathBuf::from(".");
    let mut jobs = 1usize;
    let mut settings: Vec<(String, String)> = Vec::new();
    let mut length: Option<f64> = None;
    let mut jaw: Option<f64> = None;
    let mut velum: Option<f64> = None;
    let mut gain: Option<f64> = None;
    let (mut jitter, mut shimmer, mut soft): (Option<f64>, Option<f64>, Option<f64>) = (None, None, None);
    let mut effect = false;
    let mut character: Option<String> = None;
    let mut glottis: Vec<(String, String, f64)> = Vec::new();
    let mut args = std::env::args().skip(1);
    let num = |v: Option<String>, what: &str| -> f64 {
        v.and_then(|s| s.parse().ok()).unwrap_or_else(|| die(format!("{what} needs a number")))
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--out" => out = PathBuf::from(args.next().unwrap_or_default()),
            "--rate" => opts.rate = num(args.next(), "--rate"),
            "--pitch" => opts.pitch_st = num(args.next(), "--pitch"),
            "--threads" => opts.threads = num(args.next(), "--threads") as usize,
            "--speaker" => speaker = PathBuf::from(args.next().unwrap_or_default()),
            "--plan" => plan_only = true,
            "--effect" => effect = true,
            "--character" => character = Some(args.next().unwrap_or_default()),
            "--gain" => gain = Some(num(args.next(), "--gain")),
            "--jitter" => jitter = Some(num(args.next(), "--jitter")),
            "--shimmer" => shimmer = Some(num(args.next(), "--shimmer")),
            "--soft" => soft = Some(num(args.next(), "--soft")),
            "--list" => list = Some(PathBuf::from(args.next().unwrap_or_default())),
            "--dir" => dir = PathBuf::from(args.next().unwrap_or_default()),
            "--jobs" => jobs = (num(args.next(), "--jobs") as usize).max(1),
            "--opt" => {
                let kv = args.next().unwrap_or_default();
                let (k, v) = kv.split_once('=').unwrap_or_else(|| die(format!("--opt {kv}: key=value")));
                settings.push((k.to_string(), v.to_string()));
            }
            "--length" => length = Some(num(args.next(), "--length")),
            "--jaw" => jaw = Some(num(args.next(), "--jaw")),
            "--velum" => velum = Some(num(args.next(), "--velum")),
            "--glottis" => {
                // shape.PARAM=value, as "modal.CA=0.08"
                let kv = args.next().unwrap_or_default();
                let parsed = kv.split_once('=').and_then(|(k, v)| Some((k.split_once('.')?, v.parse::<f64>().ok()?)));
                let Some(((shape, param), v)) = parsed else { die(format!("--glottis {kv}: shape.PARAM=value")) };
                glottis.push((shape.to_string(), param.to_string(), v));
            }
            "--file" => {
                let f = args.next().unwrap_or_default();
                text = Some(std::fs::read_to_string(&f).unwrap_or_else(|e| die(format!("{f}: {e}"))));
            }
            "-h" | "--help" => {
                println!("say \"text\" -o out.wav [--rate X] [--pitch ST] [--threads N] [--speaker FILE] [--plan] [--effect] [--character ultron|plain] [--file F] [--opt key=value]");
                println!("    experiments: [--length K] [--jaw F] [--velum VO] [--glottis shape.PARAM=value] [--jitter J] [--shimmer S] [--soft CM_PER_DB]");
                println!("say --list sets.tsv --dir DIR [--jobs J] [...]");
                return;
            }
            _ => text = Some(a),
        }
    }
    let mut voice = match &character {
        Some(name) => {
            let c = voice::Character::named(name).unwrap_or_else(|| die(format!("--character {name}: ultron or plain")));
            Voice::load_as(&speaker, &c)
        }
        None => Voice::load(&speaker),
    }
    .unwrap_or_else(|e| die(e));
    for (k, v) in &settings {
        voice.score_options.set(k, v).unwrap_or_else(|e| die(e));
    }
    if let Some(k) = length {
        voice.set_tube_length_scale(k);
    }
    if let Some(f) = jaw {
        voice.scale_vowel_jaw(f);
    }
    if let Some(v) = velum {
        voice.set_vowel_velum(v);
    }
    if let Some(g) = gain {
        voice.gain = g;
    }
    if let Some(v) = jitter {
        voice.quality.jitter = v;
    }
    if let Some(v) = shimmer {
        voice.quality.shimmer = v;
    }
    if let Some(v) = soft {
        voice.quality.soft_cm_per_db = v;
    }
    for (shape, param, v) in &glottis {
        voice.set_glottis_shape_param(shape, param, *v).unwrap_or_else(|e| die(e));
    }

    if let Some(list) = list {
        let src = std::fs::read_to_string(&list).unwrap_or_else(|e| die(format!("{}: {e}", list.display())));
        let items: Vec<(String, String)> = src
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .filter_map(|l| {
                let mut c = l.split('\t');
                Some((c.next()?.to_string(), c.next()?.to_string()))
            })
            .collect();
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| die(format!("{}: {e}", dir.display())));
        let next = AtomicUsize::new(0);
        let lines = Mutex::new(Vec::new());
        let t0 = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..jobs {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::SeqCst);
                    let Some((name, text)) = items.get(k) else { break };
                    let path = dir.join(format!("{name}.wav"));
                    match voice.render(text, &opts) {
                        Ok(r) => {
                            vtl::api::Vtl::save_wav(&r.samples, path.to_str().unwrap());
                            if effect {
                                vtl::api::Vtl::save_wav(&wet(&r.samples, r.sample_rate), path.with_extension("fx.wav").to_str().unwrap());
                            }
                            let secs = r.samples.len() as f64 / r.sample_rate as f64;
                            let (pk, rms) = level(&r.samples);
                            lines.lock().unwrap().push(format!(
                                "{name}\t{secs:.2} s\t{:.2} s\tpeak {pk:.1} dBFS\trms {rms:.1} dBFS",
                                r.render_ms as f64 / 1000.0
                            ));
                        }
                        Err(e) => lines.lock().unwrap().push(format!("{name}\terror: {e}")),
                    }
                });
            }
        });
        let mut lines = lines.into_inner().unwrap();
        lines.sort();
        for l in &lines {
            println!("{l}");
        }
        println!("{} files in {:.1} s", items.len(), t0.elapsed().as_secs_f64());
        return;
    }

    let Some(text) = text else { die("no text (say \"text\" -o out.wav)".into()) };
    if plan_only {
        match voice.plan(&text, &opts) {
            Ok(r) => {
                for p in &r.phones {
                    println!(
                        "{:8.1} {:6.1}  {:<4} {:<3} {}{}",
                        p.start_ms,
                        p.dur_ms,
                        p.symbol,
                        p.ipa,
                        p.word,
                        if p.sung { " (sung)" } else { "" }
                    );
                }
            }
            Err(e) => die(e.to_string()),
        }
        return;
    }
    let r = voice.render(&text, &opts).unwrap_or_else(|e| die(e.to_string()));
    let secs = r.samples.len() as f64 / r.sample_rate as f64;
    let (pk, rms) = level(&r.samples);
    if !vtl::api::Vtl::save_wav(&r.samples, out.to_str().unwrap_or("say.wav")) {
        die(format!("could not write {}", out.display()));
    }
    if effect {
        let path = out.with_extension("fx.wav");
        let w = wet(&r.samples, r.sample_rate);
        let (pk, rms) = level(&w);
        vtl::api::Vtl::save_wav(&w, path.to_str().unwrap_or("say.fx.wav"));
        println!("{}: with the film's layer, peak {pk:.1} dBFS, rms {rms:.1} dBFS", path.display());
    }
    println!(
        "{}: {:.2} s, rendered in {:.2} s ({:.2} s per s of audio), peak {pk:.1} dBFS, rms {rms:.1} dBFS",
        out.display(),
        secs,
        r.render_ms as f64 / 1000.0,
        r.render_ms as f64 / 1000.0 / secs.max(1e-9),
    );
}
