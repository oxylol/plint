//! Print the analysis of a line: `english-cli "Got it? I'll be there at 3:45."`
//! Options: `--rate 1.2`, `--lyrics` (hyphens are syllables), `--words` (hyphens split
//! words), `--plain` (no allophones), `--norm` (only the normalised text), `--lts WORD` (the
//! letter-to-sound rules alone). Without a text argument, lines are read from stdin.

use english::{analyse_with, normalize, AllophoneRules, Hyphens, Options};
use std::io::BufRead;

fn main() {
    let mut opts = Options::default();
    let mut norm_only = false;
    let mut texts = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--rate" => opts.rate = args.next().and_then(|r| r.parse().ok()).unwrap_or(1.0),
            "--lyrics" => opts.hyphens = Hyphens::Syllables,
            "--words" => opts.hyphens = Hyphens::Words,
            "--plain" => opts.allophones = AllophoneRules::none(),
            "--norm" => norm_only = true,
            "--lts" => {
                for w in args.by_ref() {
                    let p = english::lexicon::letter_to_sound(&w);
                    println!("{w}: {}", english::phone::format_phonemes(&p));
                }
                return;
            }
            _ => texts.push(a),
        }
    }
    let run = |t: &str| {
        if norm_only {
            println!("{}", normalize::to_text(&normalize::normalize(t, opts.hyphens)));
        } else {
            let u = analyse_with(t, &opts);
            println!("{t}");
            print!("{u}");
            println!("total {:.0} ms", u.duration_ms());
        }
    };
    if texts.is_empty() {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            run(&line);
        }
    } else {
        run(&texts.join(" "));
    }
}
