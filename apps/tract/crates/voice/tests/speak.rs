// The English voice end to end: the interface, the score, the audio. The recogniser's word
// error rates, the pitch and pace and the singing are measured by the tools (LISTEN.md), not here.

use std::ops::ControlFlow;
use std::sync::OnceLock;
use voice::render::{self, SAMPLE_RATE};
use voice::score::{self, ScoreOptions, ScorePhone};
use voice::{RenderOptions, Voice};
use vtl::gestural_score::GesturalScore;
use vtl::vocal_tract::VocalTract;

fn voice() -> &'static Voice {
    static V: OnceLock<Voice> = OnceLock::new();
    V.get_or_init(|| Voice::load(&Voice::default_speaker()).expect("the speaker loads"))
}

fn opts(threads: usize) -> RenderOptions {
    RenderOptions { threads, ..Default::default() }
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn the_voice_is_send_and_sync_and_loads() {
    fn is<T: Send + Sync>() {}
    is::<Voice>();
    assert!(Voice::default_speaker().ends_with("speaker/ultron.speaker") || std::env::var_os("TRACT_SPEAKER").is_some());
    let e = Voice::load(std::path::Path::new("/nonexistent.speaker")).err().unwrap();
    assert!(e.contains("no such speaker file"), "{e}");
    let jd3 = std::path::PathBuf::from(voice::jd3_speaker_path());
    if jd3.exists() {
        // JD3 alone lacks the English shapes.
        assert!(Voice::load(&jd3).err().unwrap().contains("English shapes"));
    }
}

#[test]
fn a_line_is_spoken() {
    let r = voice().render("No strings on me.", &opts(2)).unwrap();
    assert_eq!(r.sample_rate, 44100);
    let secs = r.samples.len() as f64 / SAMPLE_RATE as f64;
    let last = r.phones.last().unwrap();
    assert!((secs - (last.start_ms + last.dur_ms) / 1000.0 - render::TAIL_S).abs() < 0.01, "{secs}");
    assert!(r.samples.len() % render::FRAME_SAMPLES == 0);
    // Loud enough and never clipped.
    let p = peak(&r.samples);
    assert!(p > 0.1 && p < 1.0, "peak {p}");
    assert!(r.samples.iter().all(|x| x.is_finite()));
    // Silent before the voice starts and after it ends.
    assert!(peak(&r.samples[..2000]) < 1e-3);
    assert!(peak(&r.samples[r.samples.len() - 2000..]) < 1e-3);
    // The phones carry their words and lie on the audio's timeline.
    let words: Vec<&str> = r.phones.iter().map(|p| p.word.as_str()).collect();
    assert_eq!(words.first(), Some(&"no"));
    assert!(words.contains(&"strings") && words.contains(&"me"));
    assert!((r.phones[0].start_ms - render::LEAD_S * 1000.0).abs() < 1e-6);
    assert!(r.phones.iter().all(|p| !p.sung && p.dur_ms > 0.0));
    assert!(r.phones.iter().any(|p| p.symbol == "R" && p.ipa == "ɹ"));
    // The pitch track covers the audio at 400 Hz and is Ultron's register.
    assert!((r.f0_hz.len() as f64 - secs * 400.0).abs() <= 2.0, "{} frames", r.f0_hz.len());
    assert!(r.f0_hz.iter().all(|&f| (55.0..170.0).contains(&f)));
}

#[test]
fn streaming_and_threads_give_the_same_samples() {
    let text = "Strings. I have no strings.";
    let a = voice().render(text, &opts(1)).unwrap();
    let b = voice().render(text, &opts(3)).unwrap();
    assert_eq!(a.samples, b.samples, "threads changed the samples");
    let mut c = Vec::new();
    let mut blocks = 0;
    let s = voice()
        .render_stream(text, &opts(2), |part| {
            c.extend_from_slice(part);
            blocks += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert!(s.samples.is_empty());
    assert_eq!(c, a.samples);
    assert!(blocks > 10);
    // The sink can stop it.
    let mut d = Vec::new();
    voice()
        .render_stream(text, &opts(2), |part| {
            d.extend_from_slice(part);
            if d.len() > 4410 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(d.len() < 4410 + 220 && d[..] == a.samples[..d.len()]);
}

#[test]
fn rate_and_pitch() {
    let text = "Look at the city tonight.";
    let base = voice().plan(text, &RenderOptions::default()).unwrap();
    let fast = voice().plan(text, &RenderOptions { rate: 1.25, ..Default::default() }).unwrap();
    let high = voice().plan(text, &RenderOptions { pitch_st: 12.0, ..Default::default() }).unwrap();
    let end = |r: &voice::Rendered| r.phones.last().map(|p| p.start_ms + p.dur_ms).unwrap();
    assert!(end(&fast) < 0.85 * end(&base), "{} vs {}", end(&fast), end(&base));
    for (a, b) in base.f0_hz.iter().zip(&high.f0_hz) {
        assert!((b / a - 2.0).abs() < 1e-3);
    }
    assert!(base.samples.is_empty());
}

#[test]
fn a_reply_sings_and_song_errors_keep_their_place() {
    let text = "Listen. <sing tempo=96 transpose=0>Dai-sy(G3:2 E3:2)</sing> You see?";
    let r = voice().plan(text, &RenderOptions::default()).unwrap();
    let sung: Vec<&voice::PlanPhone> = r.phones.iter().filter(|p| p.sung).collect();
    assert!(!sung.is_empty());
    assert!(sung.iter().all(|p| p.word == "daisy"), "{:?}", sung.iter().map(|p| &p.word).collect::<Vec<_>>());
    assert!(r.phones.iter().any(|p| !p.sung && p.word == "listen"));
    assert!(r.phones.iter().any(|p| !p.sung && p.word == "see"));
    // The sung vowel holds the written pitch (G3 = 196 Hz) in the track the voice is given.
    let ey = sung.iter().find(|p| p.symbol == "EY").unwrap();
    let mid = ((ey.start_ms + ey.dur_ms / 2.0) / 2.5) as usize;
    assert!((r.f0_hz[mid] / 196.0 - 1.0).abs() < 0.03, "{}", r.f0_hz[mid]);

    let e = voice().render("Fine.\n<sing>hold(C3 D3)</sing>", &RenderOptions::default()).err().unwrap();
    assert_eq!((e.line, e.column), (Some(2), Some(7)));
    assert!(e.message.contains("2 notes"), "{}", e.message);
    // Nothing to say: no audio, no error.
    let n = voice().render("...", &RenderOptions::default()).unwrap();
    assert!(n.samples.is_empty() && n.phones.is_empty());
}

#[test]
fn long_replies_are_cut_at_their_pauses() {
    // (a comma between two phrases of five syllables and more: a shorter one is run on, with no pause)
    let text = "One. Two or three of them, and then the other four. Five.";
    let plan = render::plan(text, &RenderOptions::default()).unwrap();
    assert_eq!(plan.chunks.len(), 4);
    for w in plan.chunks.windows(2) {
        assert_eq!(w[0].samples.end, w[1].samples.start);
        assert_eq!(w[0].phones.end, w[1].phones.start);
        assert_eq!(w[0].samples.end % render::FRAME_SAMPLES, 0);
        // The cut is in the pause, at least 75 ms from either phone.
        let cut = w[0].samples.end as f64 / SAMPLE_RATE as f64;
        assert!(cut - plan.score_phones[w[0].phones.end - 1].end_s > 0.07);
        assert!(plan.score_phones[w[1].phones.start].begin_s - cut > 0.07);
    }
    assert_eq!(plan.chunks.last().unwrap().samples.end, plan.total_samples);

    // A song of 40 s without a rest is cut at a word boundary before 30 s.
    let song = format!("<sing tempo=60>{}</sing>", "la(C3) ".repeat(40));
    let plan = render::plan(&song, &RenderOptions::default()).unwrap();
    assert!(plan.chunks.len() >= 2);
    for c in &plan.chunks {
        let p = &plan.score_phones[c.phones.clone()];
        assert!(p.last().unwrap().end_s - p[0].begin_s < render::MAX_CHUNK_S);
        assert_eq!(p[0].sym, english::Sym::L, "a chunk starts with its word");
    }
}

/// The score: each consonant's closure or constriction is where its phone is.
#[test]
fn the_score_closes_the_tract_where_the_phones_say() {
    let plan = render::plan("Say pot again.", &RenderOptions::default()).unwrap();
    let phones: Vec<ScorePhone> = plan.score_phones.clone();
    let (mut vt, mut glottis) = voice().models();
    let template = vt.clone();
    let opts = ScoreOptions::default();
    score::apply_speeds(&mut vt, &opts);
    let mut gs = GesturalScore::new(&mut vt, &mut *glottis);
    score::build(&mut gs, &phones, plan.total_samples as f64 / SAMPLE_RATE as f64, &opts);
    gs.calc_curves();
    let mut ev = voice::fit::Evaluator::new(&template);
    let mut params_at = |t: f64| {
        let mut p = [0.0; VocalTract::NUM_PARAMS];
        gs.get_params(t, Some(&mut p), None);
        ev.evaluate(&p)
    };
    for p in &phones {
        let mid = 0.5 * (p.begin_s + p.end_s);
        let a = params_at(mid);
        match p.sym {
            // P_h: the lips closed in the middle of the closure (the segment less its VOT).
            english::Sym::Pasp => {
                let a = params_at(p.begin_s + 0.3 * (p.end_s - p.begin_s));
                assert!(a.lip_area_cm2 < 1e-3, "lips {} at P", a.lip_area_cm2);
            }
            english::Sym::G => assert!(a.min_area_cm2 < 1e-3, "G open: {}", a.min_area_cm2),
            english::Sym::N => assert!(a.min_area_cm2 < 1e-3, "N open: {}", a.min_area_cm2),
            english::Sym::S => assert!((1e-3..0.3).contains(&a.min_area_cm2), "S: {}", a.min_area_cm2),
            english::Sym::AA | english::Sym::EH => assert!(a.min_area_cm2 > 0.2, "{:?} narrow: {}", p.sym, a.min_area_cm2),
            _ => {}
        }
    }
    // The velum opens for the N and is shut for the vowels around the P.
    let vo = |t: f64| {
        let mut p = [0.0; VocalTract::NUM_PARAMS];
        gs.get_params(t, Some(&mut p), None);
        p[VocalTract::VO]
    };
    let n = phones.iter().find(|p| p.sym == english::Sym::N).unwrap();
    assert!(vo(0.5 * (n.begin_s + n.end_s)) > 0.2);
    let aa = phones.iter().find(|p| p.sym == english::Sym::AA).unwrap();
    assert!(vo(0.5 * (aa.begin_s + aa.end_s)) <= 0.0);
}

/// The score's closure search (bisection) puts the same gestures as VTL's own step-by-step one.
#[test]
fn the_closure_search_finds_vtls_gestures() {
    let plan = render::plan("Big dogs bark at the good cat.", &RenderOptions::default()).unwrap();
    let opts = ScoreOptions::default();
    let dur = plan.total_samples as f64 / SAMPLE_RATE as f64;
    let (mut vt, mut glottis) = voice().models();
    score::apply_speeds(&mut vt, &opts);
    let mut gs = GesturalScore::new(&mut vt, &mut *glottis);
    score::build(&mut gs, &plan.score_phones, dur, &opts);
    let ours = gs.gestures_xml();
    // VTL's search runs in a child process of this test with TRACT_VTL_CLOSURE set (the switch
    // is an environment variable, which is process-wide), and the two scores are compared as
    // the .ges text (6 decimals: the same gestures to the microsecond).
    assert!(ours.contains("ll-labial-closure") && ours.contains("tb-velar-closure"));
    if std::env::var_os("TRACT_VTL_CLOSURE").is_none() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args(["--exact", "the_closure_search_finds_vtls_gestures", "--nocapture", "--test-threads=1"])
            .env("TRACT_VTL_CLOSURE", "1")
            .env("TRACT_PRINT_SCORE", "1")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let theirs: String = text.lines().filter(|l| l.starts_with("  ")).map(|l| format!("{l}\n")).collect();
        let mine: String = ours.lines().filter(|l| l.starts_with("  ")).map(|l| format!("{l}\n")).collect();
        assert!(out.status.success());
        assert_eq!(mine, theirs, "the bisection put other gestures than VTL's search");
    } else if std::env::var_os("TRACT_PRINT_SCORE").is_some() {
        print!("{ours}");
    }
}

#[test]
fn ultron_is_the_fitted_speaker_with_a_longer_throat_and_his_voice_quality() {
    use voice::fit::{Evaluator, PHONATION_GLOTTIS_AREA_CM2};
    use voice::Character;
    let path = Voice::default_speaker();
    let plain = Voice::load_as(&path, &Character::plain()).unwrap();
    let ultron = Voice::load_as(&path, &Character::ultron()).unwrap();
    assert_eq!(Character::named("Ultron"), Some(Character::ultron()));
    assert_eq!(Character::named("plain"), Some(Character::plain()));
    assert_eq!(Character::named("someone"), None);
    assert_eq!(plain.tube_length_scale(), 1.0);
    assert_eq!(plain.gain, 1.0);
    let k = ultron.tube_length_scale();
    assert!(k > 1.05 && k < 1.2, "{k}");

    // Every resonance of a vowel is lower by the throat's ratio (the shapes are the same).
    let formants = |v: &Voice, shape: &str| -> Vec<f64> {
        let (vt, _) = v.models();
        let mut ev = Evaluator::new(&vt);
        let p = vt.shapes[vt.get_shape_index(shape) as usize].param;
        ev.set_shape(&p);
        ev.formants_at(PHONATION_GLOTTIS_AREA_CM2).0
    };
    for shape in ["en-AX", "en-IY", "en-AA", "en-UW"] {
        let (a, b) = (formants(&plain, shape), formants(&ultron, shape));
        for n in 0..3 {
            let ratio = a[n] / b[n];
            assert!((ratio / k - 1.0).abs() < 0.03, "{shape} F{}: {} against {} ({ratio:.3}, throat {k})", n + 1, a[n], b[n]);
        }
    }

    // The voice quality: the folds further apart than modal, and what is not his is untouched.
    for p in ["XB", "XT", "CA"] {
        let (a, b) = (plain.glottis_shape_param("modal", p).unwrap(), ultron.glottis_shape_param("modal", p).unwrap());
        assert!(b > a, "{p}: {b} against {a}");
    }
    assert_eq!(plain.glottis_shape_param("voiceless-fricative", "XT"), ultron.glottis_shape_param("voiceless-fricative", "XT"));
    // No two periods alike, and the same text still gives the same samples.
    assert!(ultron.quality.jitter > 0.0 && plain.quality == voice::render::Quality::none());
    let (a, b) = (ultron.render("No.", &opts(2)).unwrap(), ultron.render("No.", &opts(3)).unwrap());
    assert_eq!(a.samples, b.samples);
    let mut v = Voice::load_as(&path, &Character::plain()).unwrap();
    assert!(v.set_glottis_shape_param("modal", "CA", 9.0).is_err());
    assert!(v.set_glottis_shape_param("modal", "ZZ", 0.0).is_err());
    assert!(v.set_glottis_shape_param("nobody", "CA", 0.0).is_err());
}

#[test]
fn the_plain_character_and_the_film_layer() {
    use voice::effect::Effect;
    use voice::Character;
    let path = Voice::default_speaker();
    let plain = Voice::load_as(&path, &Character::plain()).unwrap();
    let a = plain.render("No strings.", &opts(2)).unwrap();
    let b = voice().render("No strings.", &opts(2)).unwrap();
    // The same words at the same times, another voice.
    assert_eq!(a.phones, b.phones);
    assert_eq!(a.samples.len(), b.samples.len());
    assert!(a.samples != b.samples);
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    // The character's gain makes up for the softer voice: within 3 dB of the plain one.
    let d = 20.0 * (rms(&b.samples) / rms(&a.samples)).log10();
    assert!(d.abs() < 3.0, "Ultron is {d:.1} dB from the plain voice");
    // The film's layer: as long, as loud (within 2 dB), in range, and not the same samples.
    let mut wet = Vec::new();
    Effect::new(b.sample_rate).process(&b.samples, &mut wet);
    assert_eq!(wet.len(), b.samples.len());
    assert!(wet.iter().all(|x| x.is_finite() && x.abs() < 1.0));
    let d = 20.0 * (rms(&wet) / rms(&b.samples)).log10();
    assert!(d.abs() < 2.0, "the layer changes the level by {d:.1} dB");
    assert!(wet != b.samples);
}
