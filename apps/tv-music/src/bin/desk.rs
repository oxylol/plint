//! The TV app's screens on Plint, with sample data, at 1280 x 720 — for tests (`test/run.sh` runs it in a
//! container with a virtual screen).
//!
//!   desk [--script FILE] [--spotify DATA_DIR]
//!
//! `--spotify` uses the real Spotify (signed in with tools/login, files in DATA_DIR) and plays silently:
//! the decoded sound goes nowhere, the log shows its loudness.
//!
//! A script is one step a line: `down`, `up 3`, `left`, `right`, `ok`, `back`, `pp` (play/pause),
//! `type words`, `wait 500`, `shot out.png`, `expect <text in the focus description>`. A line starting with `#` is a comment.
//! Prints PASS/FAIL/SHOT lines and exits 1 if anything failed.
use main::ui::{Nav, Script, Step};
use std::sync::{Arc, Mutex};

fn parse(src: &str) -> Vec<Step> {
    let mut steps = vec![];
    for line in src.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (cmd, rest) = line.split_once(' ').unwrap_or((line, ""));
        let n: usize = rest.trim().parse().unwrap_or(1);
        let key = |k: Nav| std::iter::repeat_n(Step::Key(k), n).collect::<Vec<_>>();
        match cmd {
            "up" => steps.extend(key(Nav::Up)),
            "down" => steps.extend(key(Nav::Down)),
            "left" => steps.extend(key(Nav::Left)),
            "right" => steps.extend(key(Nav::Right)),
            "ok" => steps.extend(key(Nav::Ok)),
            "back" => steps.extend(key(Nav::Back)),
            "pp" => steps.push(Step::Key(Nav::PlayPause)),
            "type" => steps.push(Step::Type(rest.to_string())),
            "wait" => steps.push(Step::Wait(rest.trim().parse().unwrap_or(500))),
            "shot" => steps.push(Step::Shot(rest.trim().to_string())),
            "expect" => steps.push(Step::Expect(rest.trim().to_string())),
            other => panic!("unknown step: {other}"),
        }
    }
    steps
}

struct Logger;
static LOGGER: Logger = Logger;
impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        // DESK_DEBUG=<target prefix> shows that library's debug lines too
        let debug = std::env::var("DESK_DEBUG").ok().is_some_and(|p| !p.is_empty() && m.target().starts_with(&p));
        (debug && m.level() <= log::Level::Debug) || (m.level() <= log::Level::Info && (m.target().starts_with("main") || m.level() <= log::Level::Warn))
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}: {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let script = args.iter().position(|a| a == "--script").and_then(|i| args.get(i + 1)).map(|f| parse(&std::fs::read_to_string(f).expect("script file")));
    let spotify = args.iter().position(|a| a == "--spotify").and_then(|i| args.get(i + 1)).cloned();
    if spotify.is_some() {
        // the backend's own log lines (sign-in, rate limits, the sound's loudness)
        log::set_max_level(if std::env::var_os("DESK_DEBUG").is_some() { log::LevelFilter::Debug } else { log::LevelFilter::Info });
        let _ = log::set_logger(&LOGGER);
    }
    let results: Arc<Mutex<Vec<String>>> = Arc::default();
    let r2 = results.clone();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 720.0]).with_resizable(false).with_title("tv-music"),
        ..Default::default()
    };
    eframe::run_native(
        "tv-music",
        options,
        Box::new(move |cc| {
            let mode = match spotify {
                Some(d) => main::Mode::Spotify { data: d.into(), silent: true },
                None => main::Mode::Sample,
            };
            let mut app = main::make_app(cc, vec![], mode);
            if let Some(steps) = script {
                app.script = Some(Script::new(steps, r2));
            }
            Ok(Box::new(app))
        }),
    )
    .unwrap();
    let lines = results.lock().unwrap();
    for l in lines.iter() {
        println!("{l}");
    }
    let fails = lines.iter().filter(|l| l.starts_with("FAIL")).count();
    println!("{} passed, {fails} failed", lines.iter().filter(|l| l.starts_with("PASS")).count());
    std::process::exit(if fails > 0 { 1 } else { 0 });
}
