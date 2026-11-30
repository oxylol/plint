//! How fit::PHONATION_GLOTTIS_AREA_CM2 was chosen: every vowel shape of a speaker file (JD3's
//! own, or tract.speaker's with the English ones) sustained by the time-domain synthesis, its
//! formants measured by LPC, and set beside the tube's formants for several static glottal
//! openings; the last lines give the mean difference per opening.
//!
//! cargo run --release -p voice --example glottis_area [-- speaker-file]

use voice::fit::Evaluator;
use voice::{lpc, sustain};
use vtl::speaker::Speaker;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(voice::jd3_speaker_path);
    let sp = Speaker::from_file(&path).unwrap();
    let vt = sp.vocal_tract.clone();
    let glottis = sp.glottis_models[sp.selected_glottis].clone_box();
    let mut ev = Evaluator::new(&vt);
    let areas = [0.0, 0.01, 0.02, 0.025, 0.03, 0.04];
    let mut err_sum = vec![[0.0f64; 3]; areas.len()];
    let mut count = 0;
    let names: Vec<String> =
        vt.shapes.iter().map(|s| s.name.clone()).filter(|n| vt.is_vowel_shape_name(n) && !n.ends_with("-raw")).collect();
    for name in &names {
        let p = vt.shapes[vt.get_shape_index(name) as usize].param;
        let opts = sustain::SustainOptions::default();
        let audio = sustain::sustain(&vt, &*glottis, &p, &opts);
        // The stretch fit_shapes measures: past the onset, before the fall of the pressure.
        let fa = lpc::formants(&audio, sustain::SAMPLING_RATE, 0.2, opts.duration_s - 0.15, &lpc::LpcOptions::default());
        ev.set_shape(&p);
        let mut line = format!("{name:8} audio {:.0} {:.0} {:.0}", fa[0], fa[1], fa[2]);
        for (ai, &area) in areas.iter().enumerate() {
            let (f, _, _) = ev.formants_at(area);
            line.push_str(&format!(
                " | {area:.3}: {}",
                f[..f.len().min(3)].iter().map(|x| format!("{:.0}", x)).collect::<Vec<_>>().join(" ")
            ));
            for k in 0..3 {
                err_sum[ai][k] += (f[k] / fa[k] - 1.0).abs();
            }
        }
        count += 1;
        println!("{line}");
    }
    for (ai, &area) in areas.iter().enumerate() {
        println!(
            "glottis {area:.3} cm^2: mean |tube/audio - 1| F1 {:.1}% F2 {:.1}% F3 {:.1}% ({count} vowels)",
            100.0 * err_sum[ai][0] / count as f64,
            100.0 * err_sum[ai][1] / count as f64,
            100.0 * err_sum[ai][2] / count as f64
        );
    }
}
