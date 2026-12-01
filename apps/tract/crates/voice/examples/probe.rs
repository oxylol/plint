//! What happens inside the tract while a line is said, frame by frame (2.5 ms): the phone, the
//! lung pressure and F0 given to the glottis, the glottal opening (XB), the narrowest section of
//! the pharynx and mouth (cm², where, which articulator), the pressure below the glottis, above
//! it and in the mouth behind the narrowest point, the velum (VO), and the level of the audio.
//! Sequential (one thread), for looking, not for speed.
//!
//! `cargo run --release -p voice --example probe -- "text" [from_ms to_ms] [--formants]
//! [--opt key=value] [--glottis shape.PARAM=value]` (`--opt`: a score setting; `--glottis`: a
//! control parameter of one of the glottis model's shapes, as `say` takes it). The columns
//! XB and CA are the folds' lower rest displacement and the chink as the score gives them.

use vtl::synthesizer::Synthesizer;
use vtl::tds::TdsModel;
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut voice = voice::Voice::load(&voice::Voice::default_speaker()).unwrap();
    while let Some(i) = args.iter().position(|a| a == "--opt") {
        let kv = args.remove(i + 1);
        args.remove(i);
        let (k, v) = kv.split_once('=').unwrap();
        voice.score_options.set(k, v).unwrap();
    }
    while let Some(i) = args.iter().position(|a| a == "--glottis") {
        let kv = args.remove(i + 1);
        args.remove(i);
        let (k, v) = kv.split_once('=').unwrap();
        let (shape, param) = k.split_once('.').unwrap();
        voice.set_glottis_shape_param(shape, param, v.parse().unwrap()).unwrap();
    }
    let formants = args.iter().any(|a| a == "--formants");
    args.retain(|a| a != "--formants");
    let text = args.first().cloned().unwrap_or_else(|| "Say beat again.".into());
    let from_ms: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let to_ms: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1e9);
    let opts = voice::RenderOptions::default();
    let plan = voice::render::plan(&text, &opts).unwrap();
    let (mut vt, mut glottis) = voice.models();
    let mut tds = TdsModel::new();
    let mut tube = Tube::new();
    let mut ev = voice::fit::Evaluator::new(&vt);
    if formants {
        println!("    ms phone   F1   F2   F3  (the tube's formants, glottis 0.025 cm²)   min_cm2  level");
    } else {
        println!("    ms phone      PR     F0     XB     CA   min_cm2  at(cm) art     Psub   Psupra   Pmouth    VO   level");
    }
    for chunk in &plan.chunks {
        let frames = voice::render::chunk_frames(&mut vt, &mut *glottis, &plan, chunk, &voice.score_options);
        let mut synth = Synthesizer::new();
        synth.init(&mut *glottis, &mut tds);
        let mut part = Vec::new();
        for (j, f) in frames.iter().enumerate() {
            synth.add_tract(&mut *glottis, &mut vt, &mut tds, &f.glottis_params, &f.tract_params, f.num_samples, &mut part);
            let t_ms = (chunk.samples.start + j * 110) as f64 / 44.1;
            if t_ms < from_ms || t_ms > to_ms || j == 0 {
                continue;
            }
            vt.get_tube(&mut tube);
            let (mut k_min, mut a_min) = (0, f64::MAX);
            for (k, s) in tube.pharynx_mouth_section.iter().enumerate() {
                if s.area_cm2 < a_min {
                    a_min = s.area_cm2;
                    k_min = k;
                }
            }
            let sec = &tube.pharynx_mouth_section[k_min];
            let behind = Tube::FIRST_PHARYNX_SECTION + k_min.saturating_sub(1);
            let rms = (part.iter().map(|x| x * x).sum::<f64>() / part.len().max(1) as f64).sqrt() * voice::render::GAIN;
            let phone = plan
                .phones
                .iter()
                .find(|p| t_ms >= p.start_ms && t_ms < p.start_ms + p.dur_ms)
                .map(|p| p.symbol.as_str())
                .unwrap_or("_");
            if formants {
                let a = ev.evaluate(&f.tract_params);
                let fm = |k: usize| a.formants.get(k).copied().unwrap_or(0.0);
                println!(
                    "{t_ms:6.1} {phone:<5} {:5.0} {:5.0} {:5.0}   {:9.4} {:7.1}",
                    fm(0),
                    fm(1),
                    fm(2),
                    a.min_area_cm2,
                    20.0 * rms.max(1e-9).log10()
                );
                continue;
            }
            println!(
                "{t_ms:6.1} {phone:<5} {:7.0} {:6.1} {:6.3} {:6.3} {a_min:9.4} {:7.2} {:<6} {:7.0} {:8.0} {:8.0} {:5.2} {:7.1}",
                f.glottis_params[1],
                f.glottis_params[0],
                f.glottis_params[2],
                f.glottis_params[4],
                sec.pos_cm,
                format!("{:?}", sec.articulator),
                tds.get_section_pressure(Tube::LAST_TRACHEA_SECTION as i32),
                tds.get_section_pressure(Tube::FIRST_PHARYNX_SECTION as i32),
                tds.get_section_pressure(behind as i32),
                f.tract_params[VocalTract::VO],
                20.0 * rms.max(1e-9).log10()
            );
        }
    }
}
