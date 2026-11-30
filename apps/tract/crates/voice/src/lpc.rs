//! Formants measured from audio by linear prediction, as Praat's "To Formant (burg)" measures
//! them: the signal resampled to 10 kHz, pre-emphasised, cut into Gaussian-windowed frames; each
//! frame's LPC polynomial (Burg's method, order 10) is solved for its roots (Aberth's method),
//! the roots' angles are the frame's formants. The result is the median over the frames of each
//! formant.

/// Complex numbers, only what root finding needs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn new(re: f64, im: f64) -> Self {
        C { re, im }
    }
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    fn div(self, o: C) -> C {
        let d = o.re * o.re + o.im * o.im;
        C::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// The roots of the polynomial c[0] z^n + c[1] z^(n-1) + ... + c[n] (c[0] != 0).
fn polynomial_roots(c: &[f64]) -> Vec<C> {
    let n = c.len() - 1;
    let a: Vec<f64> = c.iter().map(|x| x / c[0]).collect();
    // Start on a circle a little inside the bound of the roots, at irregular angles.
    let radius = 1.0 + a[1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let r0 = radius.min(1.5) * 0.9;
    let mut z: Vec<C> = (0..n)
        .map(|k| {
            let ang = 2.0 * std::f64::consts::PI * k as f64 / n as f64 + 0.4;
            C::new(r0 * ang.cos(), r0 * ang.sin())
        })
        .collect();
    let eval = |x: C| -> (C, C) {
        // Horner for p and p'.
        let mut p = C::new(a[0], 0.0);
        let mut dp = C::new(0.0, 0.0);
        for &ak in &a[1..] {
            dp = dp.mul(x).add(p);
            p = p.mul(x).add(C::new(ak, 0.0));
        }
        (p, dp)
    };
    for _ in 0..500 {
        let mut max_step = 0.0f64;
        for i in 0..n {
            let (p, dp) = eval(z[i]);
            if p.abs() == 0.0 {
                continue;
            }
            let ratio = p.div(dp);
            let mut s = C::new(0.0, 0.0);
            for j in 0..n {
                if j != i {
                    s = s.add(C::new(1.0, 0.0).div(z[i].sub(z[j])));
                }
            }
            let step = ratio.div(C::new(1.0, 0.0).sub(ratio.mul(s)));
            z[i] = z[i].sub(step);
            max_step = max_step.max(step.abs());
        }
        if max_step < 1e-13 {
            break;
        }
    }
    z
}

/// The prediction polynomial of a frame by Burg's method (Numerical Recipes' memcof): the
/// coefficients [1, -d1, ..., -dm] of A(z) = 1 - sum d_k z^-k.
fn burg(x: &[f64], m: usize) -> Vec<f64> {
    let n = x.len();
    let mut d = vec![0.0; m + 1];
    let mut wkm = vec![0.0; m + 1];
    let mut wk1: Vec<f64> = x[..n - 1].to_vec();
    let mut wk2: Vec<f64> = x[1..].to_vec();
    for k in 1..=m {
        let mut num = 0.0;
        let mut denom = 0.0;
        for j in 0..(n - k) {
            num += wk1[j] * wk2[j];
            denom += wk1[j] * wk1[j] + wk2[j] * wk2[j];
        }
        d[k] = if denom > 0.0 { 2.0 * num / denom } else { 0.0 };
        for i in 1..k {
            d[i] = wkm[i] - d[k] * wkm[k - i];
        }
        if k == m {
            break;
        }
        wkm[1..=k].copy_from_slice(&d[1..=k]);
        for j in 0..(n - k - 1) {
            wk1[j] -= wkm[k] * wk2[j];
            wk2[j] = wk2[j + 1] - wkm[k] * wk1[j + 1];
        }
    }
    let mut a = vec![1.0];
    a.extend(d[1..].iter().map(|x| -x));
    a
}

/// Formant analysis as Praat's "To Formant (burg)" does it: the signal resampled to twice the
/// highest formant frequency, pre-emphasised from 50 Hz, Gaussian-windowed frames, Burg's LPC
/// of order twice the number of formants, the roots as formants.
#[derive(Clone, Copy, Debug)]
pub struct LpcOptions {
    /// The ceiling of the formants looked for (Hz): the signal is resampled to twice this.
    pub max_formant_hz: f64,
    /// The number of formants below the ceiling (the LPC order is twice this).
    pub num_formants: usize,
    /// Praat's window length: the Gaussian window is twice as long.
    pub window_s: f64,
    pub hop_s: f64,
    /// Roots below this frequency are not formants.
    pub min_frequency_hz: f64,
}

impl Default for LpcOptions {
    /// Praat's standard for a man's voice: 5 formants below 5000 Hz, a 25 ms window.
    fn default() -> Self {
        LpcOptions { max_formant_hz: 5000.0, num_formants: 5, window_s: 0.025, hop_s: 0.005, min_frequency_hz: 90.0 }
    }
}

/// The signal resampled to `rate` (windowed-sinc interpolation, low-passed below 0.95 times the
/// new Nyquist frequency).
pub fn resample(signal: &[f64], fs: f64, rate: f64) -> Vec<f64> {
    use std::f64::consts::PI;
    let cutoff = 0.95 * 0.5 * rate.min(fs);
    let half_width = (40.0 * fs / rate.min(fs)).ceil() as isize; // input samples on each side
    let n_out = (signal.len() as f64 * rate / fs).floor() as usize;
    (0..n_out)
        .map(|n| {
            let t = n as f64 / rate * fs; // in input samples
            let c = t.floor() as isize;
            let mut acc = 0.0;
            for k in (c - half_width)..=(c + half_width) {
                if k < 0 || k as usize >= signal.len() {
                    continue;
                }
                let x = t - k as f64; // input samples
                let arg = 2.0 * cutoff / fs * x;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { (PI * arg).sin() / (PI * arg) };
                let w = 0.5 + 0.5 * (PI * x / (half_width as f64 + 1.0)).cos(); // Hann
                acc += signal[k as usize] * sinc * w * 2.0 * cutoff / fs;
            }
            acc
        })
        .collect()
}

/// The formants (Hz) of each frame of the signal, lowest first.
pub fn frame_formants(signal: &[f64], fs: f64, opts: &LpcOptions) -> Vec<Vec<f64>> {
    use std::f64::consts::PI;
    let rate = 2.0 * opts.max_formant_hz;
    let x = resample(signal, fs, rate);
    // Pre-emphasis from 50 Hz.
    let alpha = (-2.0 * PI * 50.0 / rate).exp();
    let y: Vec<f64> = (0..x.len()).map(|i| if i == 0 { x[0] } else { x[i] - alpha * x[i - 1] }).collect();
    // Praat's Gaussian window, twice the window length.
    let n = (2.0 * opts.window_s * rate).round() as usize;
    let hop = (opts.hop_s * rate).round().max(1.0) as usize;
    let e12 = (-12.0f64).exp();
    let window: Vec<f64> = (0..n)
        .map(|i| {
            let u = (i as f64 + 0.5) / n as f64 - 0.5;
            ((-48.0 * u * u).exp() - e12) / (1.0 - e12)
        })
        .collect();
    let mut frames = Vec::new();
    let mut start = 0;
    while start + n <= y.len() {
        let frame: Vec<f64> = (0..n).map(|i| y[start + i] * window[i]).collect();
        start += hop;
        if frame.iter().all(|v| *v == 0.0) {
            continue;
        }
        let a = burg(&frame, 2 * opts.num_formants);
        let mut f: Vec<f64> = polynomial_roots(&a)
            .into_iter()
            .filter(|z| z.im > 0.0)
            .map(|z| z.im.atan2(z.re) * rate / (2.0 * PI))
            .filter(|&freq| freq >= opts.min_frequency_hz && freq < rate / 2.0 - 50.0)
            .collect();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        frames.push(f);
    }
    frames
}

/// The median of each of the first `count` formants over the frames that have that many.
pub fn median_formants(frames: &[Vec<f64>], count: usize) -> Vec<f64> {
    (0..count)
        .map(|k| {
            let mut v: Vec<f64> = frames.iter().filter(|f| f.len() >= count).map(|f| f[k]).collect();
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = v.len() / 2;
            if v.len() % 2 == 1 {
                v[m]
            } else {
                0.5 * (v[m - 1] + v[m])
            }
        })
        .collect()
}

/// The median F1-F4 of a stretch of the signal (from `from_s` to `to_s`).
pub fn formants(signal: &[f64], fs: f64, from_s: f64, to_s: f64, opts: &LpcOptions) -> Vec<f64> {
    let a = ((from_s * fs) as usize).min(signal.len());
    let b = ((to_s * fs) as usize).min(signal.len()).max(a);
    median_formants(&frame_formants(&signal[a..b], fs, opts), 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_of_a_known_polynomial() {
        // (z - 0.5)(z + 0.25)(z^2 - 2*0.9*cos(1) z + 0.81)
        let c1 = 2.0 * 0.9 * 1.0f64.cos();
        let p1 = [1.0, -0.25, -0.125]; // (z-0.5)(z+0.25)
        let p2 = [1.0, -c1, 0.81];
        let mut c = [0.0; 5];
        for i in 0..3 {
            for j in 0..3 {
                c[i + j] += p1[i] * p2[j];
            }
        }
        let r = polynomial_roots(&c);
        let has = |re: f64, im: f64| r.iter().any(|z| (z.re - re).abs() < 1e-9 && (z.im - im).abs() < 1e-9);
        assert!(has(0.5, 0.0) && has(-0.25, 0.0));
        assert!(has(0.9 * 1.0f64.cos(), 0.9 * 1.0f64.sin()) && has(0.9 * 1.0f64.cos(), -0.9 * 1.0f64.sin()));
    }

    /// A pulse train with a gliding F0 (110 +- 15 Hz) through four resonators: the first three are
    /// found (the nearest root of each frame, the median over the frames) within 3% (the first at
    /// 486.6 Hz for 500, as Praat finds on the same signal: the bias of the harmonics). On this
    /// source Burg's method also puts spurious roots between them, as Praat's does, which pull
    /// the fourth; on the synthesizer's vowels this LPC and Praat 6 agree (SHAPES.md).
    #[test]
    fn finds_the_resonances_of_a_synthetic_vowel() {
        let fs = 44100.0;
        let res = [(500.0, 80.0), (1500.0, 100.0), (2500.0, 150.0), (3500.0, 200.0)];
        let n = (fs * 1.0) as usize;
        let mut x = vec![0.0; n];
        let mut phase = 0.0;
        for i in 0..n {
            let t = i as f64 / fs;
            let f0 = 110.0 + 15.0 * (2.0 * std::f64::consts::PI * 1.5 * t).sin();
            phase += f0 / fs;
            if phase >= 1.0 {
                phase -= 1.0;
                x[i] = 1.0;
            }
        }
        // The tilt of radiated speech (-12 dB/octave of the glottal flow, +6 of the radiation):
        // one pole at 100 Hz; then the resonators.
        for _ in 0..1 {
            let a = (-2.0 * std::f64::consts::PI * 100.0 / fs).exp();
            let mut y = 0.0;
            for v in x.iter_mut() {
                y = *v + a * y;
                *v = y;
            }
        }
        for (f, bw) in res {
            let r = (-std::f64::consts::PI * bw / fs).exp();
            let a1 = -2.0 * r * (2.0 * std::f64::consts::PI * f / fs).cos();
            let a2 = r * r;
            let (mut y1, mut y2) = (0.0, 0.0);
            for v in x.iter_mut() {
                let y = *v - a1 * y1 - a2 * y2;
                y2 = y1;
                y1 = y;
                *v = y;
            }
        }
        let frames = frame_formants(&x[(0.1 * fs) as usize..(0.9 * fs) as usize], fs, &LpcOptions::default());
        for (k, (want, _)) in res.iter().take(3).enumerate() {
            let mut near: Vec<f64> = frames
                .iter()
                .filter_map(|f| f.iter().cloned().min_by(|a, b| (a - want).abs().partial_cmp(&(b - want).abs()).unwrap()))
                .collect();
            near.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let got = near[near.len() / 2];
            let tol = 0.03;
            assert!((got / want - 1.0).abs() < tol, "F{}: {} vs {}", k + 1, got, want);
        }
    }
}
