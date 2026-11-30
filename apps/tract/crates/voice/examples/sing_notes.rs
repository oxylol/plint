//! Render a reply that sings and write, beside the WAV, the notes on the audio's timeline (for
//! `tools/sing_check.py`): `start_ms end_ms hz lyric slurred`, and the sung phones
//! (`phone start_ms end_ms symbol`).
//!
//! `cargo run --release -p voice --example sing_notes -- "<sing …>…</sing>" out.wav`

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = args.first().expect("a text with <sing>");
    let out = args.get(1).map(String::as_str).unwrap_or("sing.wav");
    let voice = voice::Voice::load(&voice::Voice::default_speaker()).unwrap();
    let opts = voice::RenderOptions::default();
    let r = voice.render(text, &opts).unwrap_or_else(|e| panic!("{e}"));
    vtl::api::Vtl::save_wav(&r.samples, out);
    let (perf, _, _) = voice::render::perform(text, &opts).unwrap();
    let lead = voice::render::LEAD_S * 1000.0;
    let mut s = String::new();
    for n in &perf.notes {
        s.push_str(&format!(
            "note\t{:.1}\t{:.1}\t{:.2}\t{}\t{}\n",
            n.start_ms + lead,
            n.end_ms + lead,
            n.hz * 2f64.powf(opts.pitch_st / 12.0),
            n.lyric,
            n.slurred as u8
        ));
    }
    for (i, f) in r.f0_hz.iter().enumerate() {
        s.push_str(&format!("f0\t{:.1}\t{:.3}\n", i as f64 * 2.5, f));
    }
    for p in &r.phones {
        if p.sung {
            s.push_str(&format!("phone\t{:.1}\t{:.1}\t{}\n", p.start_ms, p.start_ms + p.dur_ms, p.symbol));
        }
    }
    std::fs::write(format!("{}.notes.tsv", out.trim_end_matches(".wav")), s).unwrap();
    println!("{out}: {:.2} s, {} notes", r.samples.len() as f64 / 44100.0, perf.notes.len());
}
