//! Fits the English shapes and writes the speaker file `speaker/tract.speaker` (JD3 plus the new
//! shapes) and the fit report `speaker/fit.tsv`. With `--audio DIR` it also synthesizes every new
//! vowel as a sustained sound into DIR and compares its LPC formants with the tube's
//! (`speaker/audio.tsv`).
//!
//! fit_shapes [--fit men|ultron] [--speaker JD3.speaker] [--out FILE.speaker] [--threads 3]
//!            [--only NAME,...] [--audio DIR] [--audio-only] [--f0 HZ] [--f3-floor HZ]
//!
//! --fit ultron fits the vowels to the actor's (sources/ultron-vowel-targets.tsv) with the tube
//!   as the character speaks with it (6% longer), takes the consonants from
//!   `speaker/tract.speaker` as they are, and writes `speaker/ultron-all.speaker` (his vowels
//!   all the way), `speaker/ultron-fit.tsv`, `speaker/ultron-audio.tsv`, and the file to speak
//!   with, `speaker/ultron.speaker`: the vowels half of the way from the men's shapes to those
//!   (`ULTRON_SHARE`). Without it, the average American man's (`speaker/tract.speaker`,
//!   `fit.tsv`, `audio.tsv`).
//! --tube FILE.speaker writes nothing: it prints the tube's formants of every English shape of
//!   that speaker file, with the tube of the fit (--fit ultron: 6% longer), as a table.
//! --blend A.speaker,B.speaker,Q writes (to --out, which must be given) A with every English
//!   vowel shape moved the share Q of the way to B's, parameter by parameter: no fit, for trying
//!   how far toward B the voice can go before the words suffer (SHAPES.md, Ultron's vowels).
//! --only fits the named shapes and keeps the others from the existing output file.
//! --audio-only skips the fit and measures the shapes of the existing output file.
//! --f0 sets the mean F0 of the sustained sounds (105 Hz; it sweeps +-24% once a second).
//! --f3-floor HZ writes nothing: it fits /ɝ/ and /ɹ/ to F3 = HZ (F1 and F2 as before) under the
//!   same constraints, to see how low F3 can go in this vocal tract.

use std::collections::HashMap;
use std::time::Instant;
use voice::fit::{fit, run_parallel, seed_of, stored_shape, CmaOptions, Evaluator, Params, NUM_FORMANTS};
use voice::shapes::{all_specs_for, new_shape_names, ShapeSpec};
use voice::targets::{Fit, ULTRON_SHARE};
use voice::speaker_file::write_speaker_with_shapes;
use voice::{lpc, sustain};
use vtl::speaker::Speaker;
use vtl::vocal_tract::Shape;

struct Args {
    fit: Fit,
    speaker: String,
    out: Option<String>,
    threads: usize,
    only: Option<Vec<String>>,
    audio: Option<String>,
    audio_only: bool,
    f3_floor: Option<f64>,
    f0: f64,
    tube: Option<String>,
    blend: Option<String>,
}

fn args() -> Args {
    let mut a = Args {
        fit: Fit::Men,
        speaker: voice::jd3_speaker_path(),
        out: None,
        threads: 3,
        only: None,
        audio: None,
        audio_only: false,
        f3_floor: None,
        f0: sustain::SustainOptions::default().f0_mean_hz,
        tube: None,
        blend: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = |i: usize| v.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", v[i]));
        match v[i].as_str() {
            "--speaker" => a.speaker = next(i),
            "--fit" => a.fit = Fit::named(&next(i)).expect("--fit men or ultron"),
            "--out" => a.out = Some(next(i)),
            "--threads" => a.threads = next(i).parse().expect("a number of threads"),
            "--only" => a.only = Some(next(i).split(',').map(|s| s.to_string()).collect()),
            "--audio" => a.audio = Some(next(i)),
            "--tube" => a.tube = Some(next(i)),
            "--blend" => a.blend = Some(next(i)),
            "--f3-floor" => a.f3_floor = Some(next(i).parse().expect("a frequency")),
            "--f0" => a.f0 = next(i).parse().expect("a frequency"),
            "--audio-only" => {
                a.audio_only = true;
                i -= 1;
            }
            x => panic!("unknown argument {x}"),
        }
        i += 2;
    }
    a
}

/// The CMA-ES runs of each start: two step sizes (in units of the parameter ranges).
const RUNS: [f64; 2] = [0.04, 0.1];

fn options(name: &str, start: &str, run: usize) -> CmaOptions {
    CmaOptions {
        lambda: 14,
        sigma0: RUNS[run],
        max_generations: 260,
        tol_x: 1e-4,
        stall_generations: 60,
        seed: seed_of(&format!("{name}/{start}/{run}")),
    }
}

struct Fitted {
    name: String,
    is_vowel: bool,
    params: Params,
    start_name: String,
    cost: f64,
    problem_index: usize,
}

fn fmt_f(f: &[f64]) -> String {
    f.iter().map(|x| format!("{:.0}", x)).collect::<Vec<_>>().join(" ")
}

/// The report beside the speaker file: speaker/fit.tsv, speaker/audio.tsv for the men's fit,
/// speaker/ultron-fit.tsv, speaker/ultron-audio.tsv for Ultron's.
fn report_path(fit: Fit, what: &str) -> String {
    let crate_dir = env!("CARGO_MANIFEST_DIR");
    match fit {
        Fit::Men => format!("{crate_dir}/speaker/{what}.tsv"),
        _ => format!("{crate_dir}/speaker/{}-{what}.tsv", fit.file_stem()),
    }
}

fn main() {
    let a = args();
    if let Some(file) = &a.tube {
        let sp = Speaker::from_file(file).unwrap_or_else(|e| panic!("{e}"));
        let mut vt = sp.vocal_tract.clone();
        vt.tube_length_scale = a.fit.tube_length_scale();
        let mut ev = Evaluator::new(&vt);
        println!("shape\tF1\tF2\tF3\tF4");
        for name in new_shape_names() {
            let k = vt.get_shape_index(&name);
            assert!(k >= 0, "{file} has no shape {name}");
            let f = ev.evaluate(&vt.shapes[k as usize].param).formants;
            println!("{name}\t{}", f.iter().take(4).map(|x| format!("{x:.0}")).collect::<Vec<_>>().join("\t"));
        }
        return;
    }
    if let Some(blend) = &a.blend {
        let w: Vec<&str> = blend.split(',').collect();
        assert!(w.len() == 3, "--blend A.speaker,B.speaker,Q");
        let q: f64 = w[2].parse().expect("--blend: Q is a number");
        let out = a.out.clone().expect("--blend needs --out");
        write_blend(&a.speaker, w[0], w[1], q, &out);
        return;
    }
    let out = a.out.clone().unwrap_or_else(|| a.fit.fitted_path());
    let t_all = Instant::now();
    let jd3 = Speaker::from_file(&a.speaker).unwrap_or_else(|e| panic!("{e}"));
    // The tube the shapes are fitted with: JD3's, as long as the fit's voice speaks with it.
    let mut vt = jd3.vocal_tract.clone();
    vt.tube_length_scale = a.fit.tube_length_scale();
    let template = Evaluator::new(&vt);
    let mut specs: Vec<ShapeSpec> = all_specs_for(&vt, a.fit);
    if let Some(only) = &a.only {
        specs.retain(|s| only.iter().any(|o| s.name == *o || s.name.starts_with(&format!("{o}("))));
        assert!(!specs.is_empty(), "no shape matches --only");
    }

    if let Some(f3) = a.f3_floor {
        f3_floor(&a, &vt, &specs, f3);
        return;
    }

    // The shapes of the existing output (kept where they are not fitted now).
    let keep = (a.only.is_some() || a.audio_only) && std::path::Path::new(&out).exists();
    let mut shapes: Vec<Shape> = match keep.then(|| Speaker::from_file(&out)) {
        Some(Ok(s)) => s.vocal_tract.shapes.iter().filter(|x| vt.get_shape_index(&x.name) < 0).cloned().collect(),
        _ => Vec::new(),
    };
    // The new shapes this fit does not make (Ultron's consonants) are the men's.
    if a.fit != Fit::Men {
        let made: Vec<String> = all_specs_for(&vt, a.fit).into_iter().map(|s| s.name).collect();
        let men = Speaker::from_file(&Fit::Men.speaker_path()).unwrap_or_else(|e| panic!("{e}"));
        for name in new_shape_names().iter().filter(|n| !made.contains(n)) {
            if !shapes.iter().any(|s| s.name == *name) {
                let k = men.vocal_tract.get_shape_index(name);
                assert!(k >= 0, "speaker/tract.speaker has no shape {name}");
                shapes.push(men.vocal_tract.shapes[k as usize].clone());
            }
        }
    }

    if !a.audio_only {
        // One job per spec, start and run.
        let mut jobs = Vec::new();
        for (si, s) in specs.iter().enumerate() {
            for (pi, p) in s.problems.iter().enumerate() {
                for run in 0..RUNS.len() {
                    jobs.push((si, pi, options(&s.name, &p.start_name, run)));
                }
            }
        }
        println!("{} shapes, {} fits on {} threads", specs.len(), jobs.len(), a.threads);
        let t_fit = Instant::now();
        let results = run_parallel(&jobs, a.threads, &template, |ev, &(si, pi, opts)| {
            let p = &specs[si].problems[pi];
            let r = fit(p, ev, &opts);
            // The cost of the shape as it is stored (rounded).
            let stored = stored_shape(ev, &r.params);
            let (cost, _, _) = p.cost(ev, &stored);
            eprintln!(
                "  {:34} from {:52} sigma {:.2}: cost {:.4} ({} evaluations, {} generations)",
                specs[si].name, p.start_name, opts.sigma0, cost, r.evaluations, r.generations
            );
            (stored, cost)
        });
        let fit_s = t_fit.elapsed().as_secs_f64();

        // The best fit of each spec.
        let mut best: HashMap<usize, Fitted> = HashMap::new();
        for (j, &(si, pi, _)) in jobs.iter().enumerate() {
            let (params, cost) = results[j];
            let better = best.get(&si).map_or(true, |b| cost < b.cost);
            if better {
                best.insert(
                    si,
                    Fitted {
                        name: specs[si].name.clone(),
                        is_vowel: specs[si].is_vowel,
                        params,
                        start_name: specs[si].problems[pi].start_name.clone(),
                        cost,
                        problem_index: pi,
                    },
                );
            }
        }
        let mut fitted: Vec<Fitted> = (0..specs.len()).map(|i| best.remove(&i).unwrap()).collect();
        fitted.sort_by_key(|f| specs.iter().position(|s| s.name == f.name));

        // The report.
        let mut ev = template.clone();
        let mut tsv = String::from(
            "shape\tkind\tstart\ttarget F1-F4\tweights\tfitted F1-F4\terror F1 %\terror F2 %\terror F3 %\terror F4 %\tclosed glottis F1-F4\tclosed error F1 %\tclosed error F2 %\tclosed error F3 %\tmin area cm2\tat\tlip area cm2\tcost\tsource\n",
        );
        println!("\n{:34} {:24} {:22} {:22} {}", "shape", "target", "fitted", "error % F1 F2 F3", "start");
        for f in &fitted {
            let spec = specs.iter().find(|s| s.name == f.name).unwrap();
            let p = &spec.problems[f.problem_index];
            let (_, _, ac) = p.cost(&mut ev, &f.params);
            let (closed, _, _) = ev.formants_at(0.0);
            let t = &p.target;
            let closed_err: Vec<String> = (0..3)
                .map(|k| match closed.get(k) {
                    Some(x) if t.weights[k] > 0.0 => format!("{:+.1}", 100.0 * (x / t.formants[k] - 1.0)),
                    _ => "-".to_string(),
                })
                .collect();
            let err: Vec<String> = (0..NUM_FORMANTS)
                .map(|k| match (ac.formants.get(k), t.weights[k] > 0.0) {
                    (Some(x), true) => format!("{:+.1}", 100.0 * (x / t.formants[k] - 1.0)),
                    _ => "-".to_string(),
                })
                .collect();
            println!(
                "{:34} {:24} {:22} {:22} {}",
                f.name,
                fmt_f(&t.formants[..3]),
                fmt_f(&ac.formants[..ac.formants.len().min(3)]),
                err[..3].join(" "),
                f.start_name
            );
            tsv.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.1} cm {:?}\t{:.3}\t{:.4}\t{}\n",
                f.name,
                if f.is_vowel { "vowel" } else { "consonant" },
                f.start_name,
                fmt_f(&t.formants),
                t.weights.iter().map(|w| format!("{w}")).collect::<Vec<_>>().join(" "),
                fmt_f(&ac.formants[..ac.formants.len().min(4)]),
                err[0],
                err[1],
                err[2],
                err[3],
                fmt_f(&closed[..closed.len().min(4)]),
                closed_err[0],
                closed_err[1],
                closed_err[2],
                ac.min_area_cm2,
                ac.min_area_pos_cm,
                ac.min_area_articulator,
                ac.lip_area_cm2,
                f.cost,
                t.source
            ));
        }
        if a.only.is_none() {
            std::fs::write(report_path(a.fit, "fit"), &tsv).unwrap();
        } else {
            println!("\n(--only: {} is not rewritten)", report_path(a.fit, "fit"));
        }

        for f in &fitted {
            shapes.retain(|s| s.name != f.name);
            shapes.push(Shape { name: f.name.clone(), param: f.params });
        }
        // The order of the specs.
        let order = new_shape_names();
        shapes.sort_by_key(|s| order.iter().position(|n| *n == s.name).unwrap_or(usize::MAX));
        let mut base = Speaker::from_file(&a.speaker).unwrap();
        write_speaker_with_shapes(&mut base, &shapes, &out).unwrap();
        println!(
            "\nwrote {} ({} new shapes); fitting took {:.0} s on {} threads ({} fits)",
            out,
            shapes.len(),
            fit_s,
            a.threads,
            jobs.len()
        );
    }

    // The file to speak with, where it is not the fitted one: Ultron's vowels part of the way.
    if a.out.is_none() && a.fit.speaker_path() != out && !a.audio_only {
        write_blend(&a.speaker, &Fit::Men.speaker_path(), &out, ULTRON_SHARE, &a.fit.speaker_path());
    }

    if let Some(dir) = &a.audio {
        audio_check(&a, &out, dir, &shapes);
    }
    println!("total {:.0} s", t_all.elapsed().as_secs_f64());
}

/// Writes JD3 with the new shapes of `from`, its English vowels moved the share `q` of the way
/// to those of `to`, parameter by parameter (stored as a speaker file stores a shape).
fn write_blend(jd3_path: &str, from: &str, to: &str, q: f64, out: &str) {
    let a = Speaker::from_file(from).unwrap_or_else(|e| panic!("{e}"));
    let b = Speaker::from_file(to).unwrap_or_else(|e| panic!("{e}"));
    let jd3 = Speaker::from_file(jd3_path).unwrap_or_else(|e| panic!("{e}"));
    let mut ev = Evaluator::new(&jd3.vocal_tract);
    let mut shapes = Vec::new();
    for name in new_shape_names() {
        let (ka, kb) = (a.vocal_tract.get_shape_index(&name), b.vocal_tract.get_shape_index(&name));
        assert!(ka >= 0 && kb >= 0, "no shape {name}");
        let (pa, pb) = (a.vocal_tract.shapes[ka as usize].param, b.vocal_tract.shapes[kb as usize].param);
        let param = if name.starts_with("en-") {
            let mixed: Params = std::array::from_fn(|k| pa[k] + q * (pb[k] - pa[k]));
            stored_shape(&mut ev, &mixed)
        } else {
            pa
        };
        shapes.push(Shape { name, param });
    }
    let mut base = Speaker::from_file(jd3_path).unwrap();
    write_speaker_with_shapes(&mut base, &shapes, out).unwrap();
    println!("wrote {out}: the vowels {q} of the way from {from} to {to}");
}

/// Synthesizes every new vowel (and consonant) shape sustained, measures the formants of the
/// audio by LPC and compares them with the tube's.
fn audio_check(a: &Args, out: &str, dir: &str, shapes: &[Shape]) {
    std::fs::create_dir_all(dir).unwrap();
    let sp = Speaker::from_file(out).unwrap();
    let mut vt = sp.vocal_tract.clone();
    vt.tube_length_scale = a.fit.tube_length_scale();
    // A glottis model is not Sync: each job takes its own copy.
    let glottis = std::sync::Mutex::new(sp.glottis_models[sp.selected_glottis].clone_box());
    let template = Evaluator::new(&vt);
    let d = sustain::SustainOptions::default();
    let opts = sustain::SustainOptions { f0_mean_hz: a.f0, f0_depth_hz: d.f0_depth_hz * a.f0 / d.f0_mean_hz, ..d };
    let t = Instant::now();
    let results = run_parallel(shapes, a.threads, &template, |ev, s| {
        let g = glottis.lock().unwrap().clone_box();
        let audio = sustain::sustain(&ev.vocal_tract, &*g, &s.param, &opts);
        let path = format!("{dir}/{}.wav", s.name.replace(['(', ')'], "_"));
        vtl::api::Vtl::save_wav(&audio, &path);
        let f_audio = lpc::formants(&audio, sustain::SAMPLING_RATE, 0.2, opts.duration_s - 0.15, &lpc::LpcOptions::default());
        let f_tube = ev.evaluate(&s.param).formants;
        let (f_closed, _, _) = ev.formants_at(0.0);
        // The time-domain model's peaks also hold the subglottal and side-branch resonances:
        // take, for each formant of the tube, the nearest peak.
        let nearest = |peaks: &[f64], to: &[f64]| -> Vec<f64> {
            to.iter()
                .take(4)
                .map(|t| peaks.iter().cloned().min_by(|a, b| (a - t).abs().partial_cmp(&(b - t).abs()).unwrap()).unwrap_or(f64::NAN))
                .collect()
        };
        let f_tds = nearest(&sustain::impulse_formants(&ev.vocal_tract, voice::fit::PHONATION_GLOTTIS_AREA_CM2), &f_tube);
        let f_tds_closed = nearest(&sustain::impulse_formants(&ev.vocal_tract, 0.0), &f_closed);
        (f_tube, f_closed, f_audio, f_tds, f_tds_closed)
    });
    let diff = |a: &[f64], t: &[f64]| -> Vec<String> {
        (0..4)
            .map(|k| match (t.get(k), a.get(k)) {
                (Some(t), Some(x)) if x.is_finite() => format!("{:+.1}", 100.0 * (x / t - 1.0)),
                _ => "-".into(),
            })
            .collect()
    };
    let mut tsv = String::from(
        "shape\ttube F1-F4\taudio F1-F4 (LPC)\taudio vs tube F1 %\taudio vs tube F2 %\taudio vs tube F3 %\taudio vs tube F4 %\tclosed-glottis tube F1-F4\taudio vs closed tube F1 %\taudio vs closed tube F2 %\taudio vs closed tube F3 %\taudio vs closed tube F4 %\ttime-domain impulse F1-F4\timpulse vs tube F1 %\timpulse vs tube F2 %\timpulse vs tube F3 %\timpulse vs tube F4 %\ttime-domain impulse, closed glottis, F1-F4\tclosed impulse vs closed tube F1 %\tclosed impulse vs closed tube F2 %\tclosed impulse vs closed tube F3 %\tclosed impulse vs closed tube F4 %\n",
    );
    println!(
        "\n{:34} {:20} {:20} {:24} {:24} {}",
        "shape", "tube F1-F4", "audio F1-F4", "audio vs tube %", "TDS impulse vs tube %", "audio vs closed-glottis tube %"
    );
    let four = |f: &[f64]| fmt_f(&f[..f.len().min(4)]);
    for (s, (ft, fc, fa, fi, fic)) in shapes.iter().zip(results.iter()) {
        let d = diff(fa, ft);
        let dc = diff(fa, fc);
        let di = diff(fi, ft);
        let dic = diff(fic, fc);
        println!("{:34} {:20} {:20} {:24} {:24} {}", s.name, four(ft), fmt_f(fa), d.join(" "), di.join(" "), dc.join(" "));
        tsv.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            s.name,
            four(ft),
            fmt_f(fa),
            d.join("\t"),
            four(fc),
            dc.join("\t"),
            four(fi),
            di.join("\t"),
            four(fic),
            dic.join("\t")
        ));
    }
    std::fs::write(report_path(a.fit, "audio"), &tsv).unwrap();
    std::fs::write(format!("{dir}/audio.tsv"), &tsv).unwrap();
    println!("audio check: {} shapes in {:.0} s, WAV files in {dir}", shapes.len(), t.elapsed().as_secs_f64());
}

/// How low F3 can go: /ɝ/ and /ɹ/ fitted to a lower F3 (weight 1) with F1 and F2 kept, the pull
/// toward the start a quarter of the usual, the same constraints.
fn f3_floor(a: &Args, vt: &vtl::vocal_tract::VocalTract, specs: &[ShapeSpec], f3: f64) {
    let template = Evaluator::new(vt);
    let mut problems = Vec::new();
    for s in specs.iter().filter(|s| s.name == "en-ER" || s.name.starts_with("tt-postalveolar-approximant")) {
        for p in &s.problems {
            let mut q = p.clone();
            q.target.formants[2] = f3;
            q.target.weights = [1.0, if s.is_vowel { 1.0 } else { 0.3 }, 1.0, 0.0];
            q.tolerance = None;
            q.prior_weight = q.prior_weight.map(|w| 0.25 * w);
            problems.push(q);
        }
    }
    let jobs: Vec<(usize, usize)> = (0..problems.len()).flat_map(|i| (0..RUNS.len()).map(move |r| (i, r))).collect();
    let results = run_parallel(&jobs, a.threads, &template, |ev, &(i, run)| {
        let p = &problems[i];
        let r = fit(p, ev, &options(&format!("{}-floor", p.name), &p.start_name, run));
        let stored = stored_shape(ev, &r.params);
        let (cost, parts, ac) = p.cost(ev, &stored);
        (cost, parts, ac)
    });
    println!("F3 aimed at {f3} Hz:");
    let mut best: HashMap<String, (f64, String)> = HashMap::new();
    for (j, &(i, _)) in jobs.iter().enumerate() {
        let (cost, parts, ac) = &results[j];
        let p = &problems[i];
        let line = format!(
            "{:34} F1-F3 {:22} min area {:.3} cm2 lips {:.3} cm2 (penalties {:.3}) from {}",
            p.name,
            fmt_f(&ac.formants[..ac.formants.len().min(3)]),
            ac.min_area_cm2,
            ac.lip_area_cm2,
            parts.area + parts.lips + parts.closure + parts.correction,
            p.start_name
        );
        println!("  {line}  cost {cost:.3}");
        let e = best.entry(p.name.clone()).or_insert((f64::INFINITY, String::new()));
        if *cost < e.0 {
            *e = (*cost, line);
        }
    }
    println!("best:");
    let mut names: Vec<_> = best.keys().cloned().collect();
    names.sort();
    for n in names {
        println!("  {}", best[&n].1);
    }
}
