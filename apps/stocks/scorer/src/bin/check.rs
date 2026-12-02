//! Checks the scorer against the Python backtest's records (`stocks/search/reference.py`), and times it.
//!     check <panel dir> <reference dir>

use std::path::PathBuf;
use std::time::Instant;

use stocks_scorer::engine::{Every, TopK};
use stocks_scorer::market::{read_npy, Market};
use stocks_scorer::run::{run_index, run_topk, Record, Window};

fn compare(name: &str, rec: &Record, refdir: &PathBuf) -> f64 {
    let want = read_npy(&refdir.join(format!("{name}_equity.npy"))).unwrap().f64();
    let npos = read_npy(&refdir.join(format!("{name}_npos.npy"))).unwrap().i32();
    assert_eq!(want.len(), rec.equity.len(), "{name}: days differ");
    let mut worst = 0.0f64;
    let mut first_npos = None;
    for (i, (a, b)) in rec.equity.iter().zip(&want).enumerate() {
        worst = worst.max((a / b - 1.0).abs());
        if first_npos.is_none() && rec.npos[i] as i32 != npos[i] {
            first_npos = Some(i);
        }
    }
    println!(
        "{name:9} final {:12.4} vs {:12.4}  worst day {:.2e}  positions {}",
        rec.equity.last().unwrap(),
        want.last().unwrap(),
        worst,
        first_npos.map_or("same every day".to_string(), |i| format!("first differ on day {i}"))
    );
    worst
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let panel = PathBuf::from(&args[1]);
    let tic = Instant::now();
    let m = Market::load(&panel).expect("panel");
    println!("loaded {} days x {} symbols in {:.2}s", m.t, m.n, tic.elapsed().as_secs_f64());
    for refdir in &args[2..] {
        let refdir = PathBuf::from(refdir);
        let stats = std::fs::read_to_string(refdir.join("stats.json")).unwrap();
        let num = |k: &str| -> usize {
            let at = stats.find(&format!("\"{k}\"")).unwrap() + k.len() + 3;
            stats[at..].trim_start().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
        };
        let w = Window { t0: num("t0"), t1: num("t1"), cost_scale: 1.0, extra_bps: 0.0 };
        println!("-- {} (rows {}..{})", refdir.display(), w.t0, w.t1);
        let tic = Instant::now();
        let ix = run_index(&m, &w);
        let took = tic.elapsed().as_secs_f64();
        compare("index", &ix, &refdir);
        let models = [
            ("momentum", TopK { k: 40, hold_frac: 0.30, max_new: 40, every: Every::Month, ..Default::default() }),
            ("reversal", TopK { k: 40, hold_frac: 0.50, max_new: 10, every: Every::Day, max_hold: Some(7), ..Default::default() }),
        ];
        for (name, top) in models {
            let s = read_npy(&refdir.join(format!("{name}_S.npy"))).unwrap().f32();
            let mut t = f64::MAX;
            let mut rec = run_topk(&m, &s, &top, &w);
            for _ in 0..5 {
                let tic = Instant::now();
                rec = run_topk(&m, &s, &top, &w);
                t = t.min(tic.elapsed().as_secs_f64());
            }
            compare(name, &rec, &refdir);
            println!("          {} fills, replay {:.1} ms (index {:.1} ms)", rec.fills, t * 1e3, took * 1e3);
        }
    }
}
