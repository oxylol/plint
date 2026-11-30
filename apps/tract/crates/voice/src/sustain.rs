//! A static shape in the time-domain simulation (TdsModel), two ways:
//!
//! - `sustain`: as a sustained sound, the speaker's selected glottis model in its "modal" shape,
//!   the lung pressure rising to 8000 dPa and falling at the end (as
//!   Synthesizer::synthesize_static_phoneme does), F0 sweeping slowly around a mean (so the
//!   harmonics cross the formants and an LPC estimate is not drawn to one of them);
//! - `impulse_formants`: the tube with a static glottis, excited by a flow impulse where the
//!   transfer function has its flow source; the peaks of the spectrum of the flow out of the
//!   mouth are the time-domain model's formants, without a voice source or LPC in between.

use crate::fit::Params;
use vtl::glottis::{Glottis, FREQUENCY, MAX_CONTROL_PARAMS, PRESSURE};
use vtl::synthesizer::Synthesizer;
use vtl::tds::TdsModel;
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;

pub const SAMPLING_RATE: f64 = vtl::constants::SAMPLING_RATE as f64;

#[derive(Clone, Copy, Debug)]
pub struct SustainOptions {
    pub duration_s: f64,
    pub f0_mean_hz: f64,
    /// F0 = mean + depth * sin(2 pi rate t).
    pub f0_depth_hz: f64,
    pub f0_rate_hz: f64,
    pub pressure_dpa: f64,
    /// The rise and the fall of the lung pressure.
    pub ramp_s: f64,
}

impl Default for SustainOptions {
    fn default() -> Self {
        SustainOptions { duration_s: 1.6, f0_mean_hz: 105.0, f0_depth_hz: 25.0, f0_rate_hz: 1.0, pressure_dpa: 8000.0, ramp_s: 0.05 }
    }
}

/// The samples (in [-1, 1], 44100 Hz) of the shape sustained.
pub fn sustain(vocal_tract: &VocalTract, glottis: &dyn Glottis, shape: &Params, opts: &SustainOptions) -> Vec<f64> {
    let mut vt = vocal_tract.clone();
    let mut glottis = glottis.clone_box();
    let mut tds = TdsModel::new();
    let mut synth = Synthesizer::new();
    synth.init(&mut *glottis, &mut tds);

    let mut gp = [0.0; MAX_CONTROL_PARAMS];
    let b = glottis.base();
    let modal = b.get_shape("modal").map(|s| s.control_param.clone());
    for (i, p) in b.control_param.iter().enumerate() {
        gp[i] = match &modal {
            Some(m) => m[i],
            None => p.neutral,
        };
    }

    let step = Synthesizer::NUM_CHUNCK_SAMPLES;
    let total = (opts.duration_s * SAMPLING_RATE) as i32;
    let mut audio = Vec::with_capacity(total as usize + step as usize);
    let mut part = Vec::new();
    let mut pos = 0;
    let mut first = true;
    while pos <= total {
        let t = pos as f64 / SAMPLING_RATE;
        let ramp_in = (t / opts.ramp_s).min(1.0);
        let ramp_out = ((opts.duration_s - t) / opts.ramp_s).clamp(0.0, 1.0);
        let r = ramp_in.min(ramp_out);
        gp[PRESSURE] = opts.pressure_dpa * 0.5 * (1.0 - (std::f64::consts::PI * r).cos());
        gp[FREQUENCY] = opts.f0_mean_hz + opts.f0_depth_hz * (2.0 * std::f64::consts::PI * opts.f0_rate_hz * t).sin();
        let n = if first { 0 } else { step };
        synth.add_tract(&mut *glottis, &mut vt, &mut tds, &gp, shape, n, &mut part);
        if !first {
            audio.extend_from_slice(&part);
        }
        first = false;
        pos += step;
    }
    audio
}

/// The magnitude spectrum of a real signal (radix-2 FFT, the length a power of two), bins 0..=n/2.
fn magnitude_spectrum(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert!(n.is_power_of_two());
    let mut re = x.to_vec();
    let mut im = vec![0.0; n];
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
    (0..=n / 2).map(|k| re[k].hypot(im[k])).collect()
}

/// The formants (Hz, below 5 kHz) of the time-domain model for the vocal tract as it is now,
/// with the given static glottal opening: the peaks of the spectrum of its impulse response
/// (2^15 samples, a flow impulse into the first pharynx section, no noise sources), each peak a
/// local maximum over +-60 Hz, interpolated on the log magnitude.
pub fn impulse_formants(vocal_tract: &VocalTract, glottis_area_cm2: f64) -> Vec<f64> {
    let mut tube = Tube::new();
    vocal_tract.get_tube(&mut tube);
    tube.set_glottis_area(glottis_area_cm2);
    let mut tds = TdsModel::new();
    tds.options.generate_noise_sources = false;
    tds.set_tube(&tube, false);
    const N: usize = 1 << 15;
    let mut out = vec![0.0; N];
    for (n, o) in out.iter_mut().enumerate() {
        tds.set_flow_source(if n == 0 { 1.0 } else { 0.0 }, Tube::FIRST_PHARYNX_SECTION as i32);
        *o = tds.proceed_time_step("").mouth_flow_cm3_s;
    }
    let m = magnitude_spectrum(&out);
    let df = SAMPLING_RATE / N as f64;
    let half = (60.0 / df).round() as usize;
    let mut f = Vec::new();
    for k in ((150.0 / df) as usize)..((5000.0 / df) as usize) {
        let lo = k.saturating_sub(half);
        let hi = (k + half).min(m.len() - 1);
        if (lo..=hi).all(|j| j == k || m[j] < m[k]) {
            let (a, b, c) = (m[k - 1].ln(), m[k].ln(), m[k + 1].ln());
            let d = 0.5 * (a - c) / (a - 2.0 * b + c);
            f.push((k as f64 + d) * df);
        }
    }
    f
}

#[cfg(test)]
mod tests {
    #[test]
    fn spectrum_of_a_cosine() {
        let n = 1024;
        let x: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 37.0 * i as f64 / n as f64).cos()).collect();
        let m = super::magnitude_spectrum(&x);
        let k = (0..m.len()).max_by(|&a, &b| m[a].partial_cmp(&m[b]).unwrap()).unwrap();
        assert_eq!(k, 37);
        assert!((m[37] - 512.0).abs() < 1e-6);
    }
}
