//! travvault-collect run | plan | status [day] | check [day] | watchdog [--dry] [--now <UTC stamp>] | push-check
//!   push-test (only with TVC_PUSH_TOPIC=<throwaway topic>: shows the ntfy.sh route works without reaching the phone)
//! Common options: --spool <dir> (default /mnt/storage/plint/travmodellen/vault-spool)
//!                 --state <dir> (default /mnt/storage/plint/travmodellen/vault-collect)
//! run options:    --cap <requests per minute, default 30> --workers <in flight, default 3>
//!                 --for <seconds, then stop> --base <url> --only <kind,kind>
//!                 --sweep-from <YYYY-MM-DD, first race day the night sweep covers, default 2026-12-19>

use std::path::PathBuf;
use travvault_collect::{collector, status, timeutil, watchdog};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_default();
    let mut spool = PathBuf::from("/mnt/storage/plint/travmodellen/vault-spool");
    let mut state = PathBuf::from("/mnt/storage/plint/travmodellen/vault-collect");
    let mut cap = 30u32;
    let mut workers = 3usize;
    let mut run_for = None;
    let mut base = collector::BASE.to_string();
    let mut only = Vec::new();
    let mut sweep_from = "2026-12-19".to_string();
    let mut dry = false;
    let mut now_arg: Option<i64> = None;
    let mut rest = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let val = || args.get(i + 1).cloned().unwrap_or_else(|| die(&format!("{a} needs a value")));
        match a {
            "--spool" => { spool = PathBuf::from(val()); i += 1; }
            "--state" => { state = PathBuf::from(val()); i += 1; }
            "--cap" => { cap = val().parse().unwrap_or_else(|_| die("--cap: a number")); i += 1; }
            "--workers" => { workers = val().parse().unwrap_or_else(|_| die("--workers: a number")); i += 1; }
            "--for" => { run_for = Some(val().parse().unwrap_or_else(|_| die("--for: seconds"))); i += 1; }
            "--base" => { base = val(); i += 1; }
            "--sweep-from" => { sweep_from = val(); i += 1; }
            "--only" => { only = val().split(',').map(String::from).collect(); i += 1; }
            "--now" => { now_arg = Some(timeutil::parse_utc_stamp(&val()).unwrap_or_else(|| die("--now: YYYY-MM-DDTHH:MM:SSZ"))); i += 1; }
            "--dry" => dry = true,
            _ => rest.push(args[i].clone()),
        }
        i += 1;
    }
    let cfg = collector::Config { spool: spool.clone(), state_dir: state.clone(), cap, workers, run_for, base, only, sweep_from };
    match cmd.as_str() {
        "run" => {
            if let Err(e) = collector::Collector::new(cfg).run() {
                die(&e);
            }
        }
        "plan" => {
            for l in collector::plan(cfg) {
                println!("{l}");
            }
        }
        "status" => {
            let day = rest.first().cloned().unwrap_or_else(|| timeutil::utc_day(timeutil::now()));
            print!("{}", status::status(&spool, &state, &day));
        }
        "check" => {
            let day = rest.first().cloned().unwrap_or_else(|| timeutil::utc_day(timeutil::now()));
            let (n, problems) = status::check(&spool, &day);
            for p in &problems {
                println!("PROBLEM {p}");
            }
            println!("{n} index lines checked, {} problems", problems.len());
            if !problems.is_empty() {
                std::process::exit(1);
            }
        }
        "push-check" => println!("{}", travvault_collect::push::describe()),
        "push-test" => {
            // only with a throwaway topic: TVC_PUSH_TOPIC=<topic> travvault-collect push-test
            if std::env::var("TVC_PUSH_TOPIC").is_err() && std::env::var("TVC_PUSH_OUT").is_err() {
                die("push-test needs TVC_PUSH_TOPIC (a throwaway ntfy.sh topic) or TVC_PUSH_OUT; it never pushes to the phone");
            }
            match travvault_collect::push::send("Travvault route test", "a test of the route, not an alarm") {
                Ok(via) => println!("taken by {via}"),
                Err(e) => die(&e),
            }
        }
        "watchdog" => {
            let now = now_arg.unwrap_or_else(timeutil::now);
            match watchdog::run(&spool, &state, now, dry) {
                Ok(s) => println!("{s}"),
                Err(e) => die(&e),
            }
        }
        _ => die("usage: travvault-collect run|plan|status [day]|check [day]|watchdog [--dry] [--now T]  (see the head of src/main.rs)"),
    }
}

fn die(msg: &str) -> ! {
    eprintln!("travvault-collect: {msg}");
    std::process::exit(2)
}
