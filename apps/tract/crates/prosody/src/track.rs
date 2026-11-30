//! Track helpers: frames, interpolation through targets, smoothing, soft limits, semitones and
//! cents, and a small seeded random source.

use crate::FRAME_MS;

/// Number of frames for a duration: frame `i` is the value at `i * FRAME_MS`, and the last
/// frame is at or after the end.
pub fn frame_count(duration_ms: f64) -> usize {
    if duration_ms <= 0.0 {
        0
    } else {
        (duration_ms / FRAME_MS).ceil() as usize + 1
    }
}

/// Time of frame `i` in ms.
pub fn frame_time(i: usize) -> f64 {
    i as f64 * FRAME_MS
}

/// The frame at a time (rounded to the nearest).
pub fn frame_at(t_ms: f64) -> usize {
    (t_ms / FRAME_MS).round().max(0.0) as usize
}

/// Semitones re 1 Hz.
pub fn hz_to_st(hz: f64) -> f64 {
    12.0 * hz.log2()
}

pub fn st_to_hz(st: f64) -> f64 {
    (st / 12.0).exp2()
}

/// MIDI note number (A4 = 69 = 440 Hz) to Hz, fractional notes allowed.
pub fn midi_to_hz(m: f64) -> f64 {
    440.0 * ((m - 69.0) / 12.0).exp2()
}

pub fn hz_to_midi(hz: f64) -> f64 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// A monotone piecewise cubic through `(t, v)` targets (Fritsch and Carlson 1980, "Monotone
/// piecewise cubic interpolation", SIAM J. Numer. Anal. 17(2), 238-246): smooth (C1), no
/// overshoot between targets, flat before the first and after the last. Targets must be sorted
/// by time; ones closer than 1 ms to the previous are dropped.
pub fn monotone_cubic(targets: &[(f64, f64)], n: usize) -> Vec<f64> {
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(targets.len());
    for &(t, v) in targets {
        match pts.last() {
            Some(&(lt, _)) if t < lt + 1.0 => {}
            _ => pts.push((t, v)),
        }
    }
    if pts.is_empty() {
        return vec![0.0; n];
    }
    if pts.len() == 1 {
        return vec![pts[0].1; n];
    }
    let k = pts.len();
    let h: Vec<f64> = (0..k - 1).map(|i| pts[i + 1].0 - pts[i].0).collect();
    let d: Vec<f64> = (0..k - 1).map(|i| (pts[i + 1].1 - pts[i].1) / h[i]).collect();
    let mut m = vec![0.0; k];
    for i in 1..k - 1 {
        if d[i - 1] * d[i] > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        }
    }
    // m[0] = m[k-1] = 0: the curve leaves and joins the held ends without a corner
    let mut out = Vec::with_capacity(n);
    let mut seg = 0usize;
    for f in 0..n {
        let t = frame_time(f);
        if t <= pts[0].0 {
            out.push(pts[0].1);
            continue;
        }
        if t >= pts[k - 1].0 {
            out.push(pts[k - 1].1);
            continue;
        }
        while seg + 1 < k - 1 && t >= pts[seg + 1].0 {
            seg += 1;
        }
        let (t0, v0) = pts[seg];
        let v1 = pts[seg + 1].1;
        let hh = h[seg];
        let s = (t - t0) / hh;
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        out.push(h00 * v0 + h10 * hh * m[seg] + h01 * v1 + h11 * hh * m[seg + 1]);
    }
    out
}

/// Zero-phase Gaussian smoothing with standard deviation `sigma_ms` (ends held).
pub fn gaussian_smooth(x: &[f64], sigma_ms: f64) -> Vec<f64> {
    let sigma = sigma_ms / FRAME_MS;
    if sigma < 0.3 || x.is_empty() {
        return x.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let w: Vec<f64> = (-r..=r).map(|k| (-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = w.iter().sum();
    let n = x.len() as isize;
    (0..n)
        .map(|i| {
            let mut acc = 0.0;
            for (j, wk) in w.iter().enumerate() {
                let idx = (i + j as isize - r).clamp(0, n - 1);
                acc += wk * x[idx as usize];
            }
            acc / sum
        })
        .collect()
}

/// A soft limit: `x` unchanged inside `[lo + knee, hi - knee]`, bending smoothly (C1) towards
/// `lo` and `hi`, which it never reaches.
pub fn soft_limit(x: f64, lo: f64, hi: f64, knee: f64) -> f64 {
    let knee = knee.min((hi - lo) / 2.0).max(1e-9);
    if x > hi - knee {
        hi - knee * (-(x - (hi - knee)) / knee).exp()
    } else if x < lo + knee {
        lo + knee * ((x - (lo + knee)) / knee).exp()
    } else {
        x
    }
}

/// A raised-cosine step from 0 to 1 as `u` goes from 0 to 1.
pub fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (std::f64::consts::PI * u).cos()
}

/// A raised-cosine bump of height 1 over `[a, b]` (0 outside).
pub fn bump(t: f64, a: f64, b: f64) -> f64 {
    if t <= a || t >= b || b <= a {
        0.0
    } else {
        let u = (t - a) / (b - a);
        0.5 - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
    }
}

/// A plateau: 0 before `a`, rising over `[a, a+rise]`, 1 until `b-fall`, falling to 0 at `b`.
pub fn plateau(t: f64, a: f64, b: f64, rise: f64, fall: f64) -> f64 {
    if t <= a || t >= b {
        return 0.0;
    }
    let up = if rise > 0.0 { smoothstep((t - a) / rise) } else { 1.0 };
    let down = if fall > 0.0 { smoothstep((b - t) / fall) } else { 1.0 };
    up.min(down)
}

/// SplitMix64 (Steele, Lea and Flood 2014): a small deterministic random source.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Slow random drift: white noise through two one-pole low-passes at `corner_hz`, scaled to
/// `rms`, and bent by tanh so it never exceeds `limit`.
pub fn drift(n: usize, corner_hz: f64, rms: f64, limit: f64, seed: u64) -> Vec<f64> {
    if n == 0 || rms <= 0.0 {
        return vec![0.0; n];
    }
    let mut rng = Rng::new(seed);
    let fs = 1000.0 / FRAME_MS;
    let a = (-2.0 * std::f64::consts::PI * corner_hz / fs).exp();
    // run the filters in for a second so the start is not special
    let warm = fs as usize;
    let (mut y1, mut y2) = (0.0, 0.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n + warm {
        let x = rng.normal();
        y1 = a * y1 + (1.0 - a) * x;
        y2 = a * y2 + (1.0 - a) * y1;
        if i >= warm {
            out.push(y2);
        }
    }
    let mean = out.iter().sum::<f64>() / n as f64;
    let var = out.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let scale = if var > 0.0 { rms / var.sqrt() } else { 0.0 };
    let lim = limit.max(1e-9);
    out.iter().map(|v| lim * ((v - mean) * scale / lim).tanh()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotone_between_targets() {
        let t = [(0.0, 0.0), (100.0, 10.0), (200.0, 10.0), (300.0, -5.0)];
        let y = monotone_cubic(&t, frame_count(400.0));
        for w in y.windows(2) {
            assert!((w[1] - w[0]).abs() < 1.0);
        }
        assert!(y.iter().all(|&v| (-5.0 - 1e-9..=10.0 + 1e-9).contains(&v)));
        assert!((y[frame_at(100.0)] - 10.0).abs() < 1e-9);
        assert!((y[frame_at(150.0)] - 10.0).abs() < 1e-9, "flat between equal targets");
    }

    #[test]
    fn soft_limit_bounds() {
        for i in -40..40 {
            let x = i as f64;
            let y = soft_limit(x, -10.0, 10.0, 2.0);
            assert!(y > -10.0 && y < 10.0);
        }
        assert_eq!(soft_limit(3.0, -10.0, 10.0, 2.0), 3.0);
    }

    #[test]
    fn drift_is_bounded_and_repeatable() {
        let a = drift(4000, 1.0, 3.0, 7.5, 7);
        let b = drift(4000, 1.0, 3.0, 7.5, 7);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.abs() < 7.5));
    }
}
