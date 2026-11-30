// Port of Dsp.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! Signal energy, Fourier transforms (FFT and plain DFT), windows, linear prediction, roots of
//! polynomials and the Hz/Bark/Mel/semitone scales.

pub use crate::signal::ComplexValue;
use crate::signal::{ComplexSignal, Signal, Signal16};
use std::f64::consts::PI; // M_PI

/// Reference frequency for the conversion between Hz and st.
const REFERENCE_FREQUENCY: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowType {
    RectangularWindow,
    HammingWindow,
    RightHalfOfHammingWindow,
    LeftHalfOfHammingWindow,
    RightHalfOfHannWindow,
    GaussWindow,
}

/// x mod y (y < 1 counts as 1).
///
/// C++: a negative multiple of y gives y, not 0 (kept).
pub fn modulo(x: i32, mut y: i32) -> i32 {
    if y < 1 {
        y = 1;
    }

    if x >= 0 {
        return x % y;
    }

    // x < 0:
    y.wrapping_sub(x.wrapping_neg() % y)
}

/// The signal energy of the samples `start_pos` to `start_pos + num_samples - 1`, the positions
/// taken modulo N.
///
/// C++: a position that is a negative multiple of N reads past the end (see `modulo`); here it
/// panics.
pub fn get_signal_energy(signal: &Signal, start_pos: i32, mut num_samples: i32) -> f64 {
    let mut energy = 0.0;

    if num_samples < 0 {
        num_samples = 0;
    }
    let end_pos = start_pos + num_samples - 1;

    for i in start_pos..=end_pos {
        let value = signal.x[modulo(i, signal.n()) as usize];
        energy += value * value;
    }

    energy
}

/// `getSignalEnergy` for a `Signal16`.
pub fn get_signal_energy_16(signal: &Signal16, start_pos: i32, mut num_samples: i32) -> f64 {
    let mut energy = 0.0;

    if num_samples < 0 {
        num_samples = 0;
    }
    let end_pos = start_pos + num_samples - 1;

    for i in start_pos..=end_pos {
        let value = signal.x[modulo(i, signal.n()) as usize] as f64;
        energy += value * value;
    }

    energy
}

/// The mean signal power between `start_pos` and `start_pos + num_samples - 1`.
pub fn get_mean_signal_power(signal: &Signal, start_pos: i32, mut num_samples: i32) -> f64 {
    let energy = get_signal_energy(signal, start_pos, num_samples);
    if num_samples < 1 {
        num_samples = 1;
    }
    energy / num_samples as f64
}

// ----------------------------------------------------------------------------
// Fourier transform.
// ----------------------------------------------------------------------------

/// Changes real and imaginary parts into magnitude (in `re`) and phase (in `im`).
pub fn rectangular_to_polar(s: &mut ComplexSignal, length: i32) {
    s.set_min_length(length);

    for i in 0..length.max(0) as usize {
        let re = s.re[i];
        let im = s.im[i];
        s.re[i] = (re * re + im * im).sqrt();
        s.im[i] = im.atan2(re);
    }
}

/// Changes magnitude (in `re`) and phase (in `im`) into real and imaginary parts.
pub fn polar_to_rectangular(s: &mut ComplexSignal, length: i32) {
    s.set_min_length(length);

    for i in 0..length.max(0) as usize {
        let mag = s.re[i];
        let phase = s.im[i];
        s.re[i] = mag * phase.cos();
        s.im[i] = mag * phase.sin();
    }
}

/// Generates the negative frequencies from the positive ones.
pub fn generate_negative_frequencies(spectrum: &mut ComplexSignal) {
    let n = spectrum.n();

    for i in (n / 2 + 1)..n {
        let (i, k) = (i as usize, (n - i) as usize);
        spectrum.re[i] = spectrum.re[k];
        spectrum.im[i] = -spectrum.im[k];
    }
}

/// The real DFT by plain correlation. `freq_signal` gets `length/2 + 1` values.
pub fn real_dft(time_signal: &mut Signal, freq_signal: &mut ComplexSignal, length: i32, normalize: bool) {
    // allocate at least N/2+1 values.
    time_signal.set_min_length(length);
    freq_signal.set_min_length(length / 2 + 1);

    let l2 = length / 2;

    for k in 0..=l2 {
        let mut re = 0.0;
        let mut im = 0.0;

        for i in 0..length {
            let angle = (2.0 * PI * k as f64 * i as f64) / length as f64;
            re += time_signal.x[i as usize] * angle.cos();
            // Imaginary part with negative sign for consistency with the complex DFT.
            im -= time_signal.x[i as usize] * angle.sin();
        }

        if normalize {
            im = -im;
            re /= l2 as f64;
            im /= l2 as f64;
            if (k == 0) || (k == l2) {
                re /= 2.0;
            }
        }

        freq_signal.re[k as usize] = re;
        freq_signal.im[k as usize] = im;
    }
}

/// The real inverse DFT by correlation.
pub fn real_idft(freq_signal: &mut ComplexSignal, time_signal: &mut Signal, length: i32, normalize: bool) {
    // allocate at least N/2+1 values.
    time_signal.set_min_length(length);
    freq_signal.set_min_length(length / 2 + 1);

    for i in 0..length.max(0) as usize {
        time_signal.x[i] = 0.0;
    }

    for k in 0..=length / 2 {
        let (re, im);
        let ku = k as usize;
        if normalize {
            // Negative sign for imaginary part!
            im = -freq_signal.im[ku] / (length / 2) as f64;
            let mut r = freq_signal.re[ku] / (length / 2) as f64;
            if (k == 0) || (k == length / 2) {
                r /= 2.0;
            }
            re = r;
        } else {
            re = freq_signal.re[ku];
            im = freq_signal.im[ku];
        }

        for i in 0..length {
            let angle = (2.0 * PI * k as f64 * i as f64) / length as f64;
            time_signal.x[i as usize] += re * angle.cos() + im * angle.sin();
        }
    }
}

/// The complex FFT of `s` with the length N = 2^`length_exponent`, written back to `s`.
pub fn complex_fft(s: &mut ComplexSignal, length_exponent: i32, normalize: bool) {
    let n = 1i32 << length_exponent;
    s.set_min_length(n);
    let ComplexSignal { re, im, .. } = s;

    // Bit reordering.
    let nm1 = n - 1;
    let nd2 = n / 2;

    let mut j = nd2;
    for i in 1..=n - 2 {
        if i < j {
            re.swap(i as usize, j as usize);
            im.swap(i as usize, j as usize);
        }
        let mut k = nd2;

        while k <= j {
            j -= k;
            k /= 2;
        }
        j += k;
    }

    for l in 1..=length_exponent {
        let le = 1i32 << l;
        let le2 = le / 2;
        let mut ur = 1.0;
        let mut ui = 0.0;
        let sr = (PI / le2 as f64).cos();
        let si = -(PI / le2 as f64).sin();

        for j in 1..=le2 {
            let jm1 = j - 1;
            let mut i = jm1;
            while i <= nm1 {
                let (iu, ip) = (i as usize, (i + le2) as usize);
                let tr = re[ip] * ur - im[ip] * ui;
                let ti = re[ip] * ui + im[ip] * ur;
                re[ip] = re[iu] - tr;
                im[ip] = im[iu] - ti;
                re[iu] += tr;
                im[iu] += ti;
                i += le;
            }

            let tr = ur;
            ur = tr * sr - ui * si;
            ui = tr * si + ui * sr;
        }
    }

    // Normalize the results?
    if normalize {
        for i in 0..n as usize {
            re[i] /= n as f64;
            im[i] /= n as f64;
        }
    }
}

/// The inverse complex FFT of `s`, of length 2^`length_exponent`.
pub fn complex_ifft(s: &mut ComplexSignal, length_exponent: i32, normalize: bool) {
    let n = 1i32 << length_exponent;
    s.set_min_length(n);

    for k in 0..n as usize {
        s.im[k] = -s.im[k];
    }

    complex_fft(s, length_exponent, normalize);

    for i in 0..n as usize {
        s.im[i] = -s.im[i];
    }
}

/// The inverse DFT by correlation (slow).
pub fn complex_idft(freq_signal: &mut ComplexSignal, time_signal: &mut ComplexSignal, length: i32, normalize: bool) {
    freq_signal.set_min_length(length);

    time_signal.reset(length);

    for i in 0..length {
        let iu = i as usize;
        for k in 0..length {
            let ku = k as usize;
            let angle = (2.0 * PI * k as f64 * i as f64) / length as f64;
            let sin = angle.sin();
            let cos = angle.cos();
            time_signal.re[iu] += freq_signal.re[ku] * cos - freq_signal.im[ku] * sin;
            time_signal.im[iu] += freq_signal.im[ku] * cos + freq_signal.re[ku] * sin;
        }

        if normalize {
            time_signal.re[iu] /= length as f64;
            time_signal.im[iu] /= length as f64;
        }
    }
}

/// The DFT of a complex signal by correlation.
pub fn complex_dft(time_signal: &mut ComplexSignal, freq_signal: &mut ComplexSignal, length: i32, normalize: bool) {
    time_signal.set_min_length(length);

    freq_signal.reset(length);

    for k in 0..length {
        let ku = k as usize;
        for i in 0..length {
            let iu = i as usize;
            let angle = (2.0 * PI * k as f64 * i as f64) / length as f64;
            let sin = angle.sin();
            let cos = angle.cos();
            freq_signal.re[ku] += time_signal.re[iu] * cos + time_signal.im[iu] * sin;
            freq_signal.im[ku] += time_signal.im[iu] * cos - time_signal.re[iu] * sin;
        }

        if normalize {
            freq_signal.re[ku] /= length as f64;
            freq_signal.im[ku] /= length as f64;
        }
    }
}

/// The smallest exponent e >= 1 for which `window_length_pt` <= 2^e (500 gives 9: 2^9 = 512).
pub fn get_frame_length_exponent(window_length_pt: i32) -> i32 {
    let mut e = 1;
    while (1i32 << e) < window_length_pt {
        e += 1;
    }
    e
}

/// The FFT of the real part of `s` (the imaginary part of the input is ignored), written back to
/// `s` with the negative frequencies. N = 2^`length_exponent`. About 30% faster than the complex
/// FFT.
pub fn real_fft(s: &mut ComplexSignal, length_exponent: i32, normalize: bool) {
    let n = 1i32 << length_exponent;
    s.set_min_length(n);

    for i in 0..(n / 2) as usize {
        s.re[i] = s.re[2 * i];
        s.im[i] = s.re[2 * i + 1];
    }

    complex_fft(s, length_exponent - 1, false); // Do not normalize here yet.

    let ComplexSignal { re, im, .. } = s;
    let nm1 = n - 1;
    let nd2 = n / 2;
    let n4 = (n / 4) - 1;

    for i in 1..=n4 {
        let imx = (nd2 - i) as usize;
        let ip2 = (i + nd2) as usize;
        let ipm = imx + nd2 as usize;
        let i = i as usize;
        re[ip2] = (im[i] + im[imx]) / 2.0;
        re[ipm] = re[ip2];
        im[ip2] = -(re[i] - re[imx]) / 2.0;
        im[ipm] = -im[ip2];

        re[i] = (re[i] + re[imx]) / 2.0;
        re[imx] = re[i];
        im[i] = (im[i] - im[imx]) / 2.0;
        im[imx] = -im[i];
    }

    let nu = n as usize;
    re[(nu * 3) / 4] = im[nu / 4];
    re[nd2 as usize] = im[0];
    im[(nu * 3) / 4] = 0.0;
    im[nd2 as usize] = 0.0;
    im[nu / 4] = 0.0;
    im[0] = 0.0;

    let l = length_exponent;
    let le = 1i32 << l;
    let le2 = le / 2;
    let mut ur = 1.0;
    let mut ui = 0.0;
    let sr = (PI / le2 as f64).cos();
    let si = -(PI / le2 as f64).sin();

    for j in 1..=le2 {
        let jm1 = j - 1;
        let mut i = jm1;
        while i <= nm1 {
            let (iu, ip) = (i as usize, (i + le2) as usize);
            let tr = re[ip] * ur - im[ip] * ui;
            let ti = re[ip] * ui + im[ip] * ur;
            re[ip] = re[iu] - tr;
            im[ip] = im[iu] - ti;
            re[iu] += tr;
            im[iu] += ti;
            i += le;
        }

        let tr = ur;
        ur = tr * sr - ui * si;
        ui = tr * si + ui * sr;
    }

    // Normalize the result?
    if normalize {
        for i in 0..nu {
            re[i] /= n as f64;
            im[i] /= n as f64;
        }
    }
}

/// The inverse FFT for a real signal. N = 2^`length_exponent`; `s` holds the spectrum from index 0
/// to N/2 (the rest is added here). The time signal ends up in `re`, and `im` is zero.
pub fn real_ifft(s: &mut ComplexSignal, length_exponent: i32, normalize: bool) {
    let n = 1i32 << length_exponent;
    s.set_min_length(n);
    let nu = n as usize;

    for k in (nu / 2 + 1)..nu {
        s.re[k] = s.re[nu - k];
        s.im[k] = -s.im[nu - k];
    }

    for k in 0..nu {
        s.re[k] += s.im[k];
    }

    real_fft(s, length_exponent, false);

    // Postprocessing.
    for i in 0..nu {
        s.re[i] = s.re[i] + s.im[i];
        s.im[i] = 0.0;
    }

    // Normalize the result?
    if normalize {
        for i in 0..nu {
            s.re[i] /= n as f64;
        }
    }
}

/// Fills `window` with `length` values of the window `type_`.
pub fn get_window(window: &mut Signal, length: i32, type_: WindowType) {
    window.reset(length);
    let x = &mut window.x;

    match type_ {
        WindowType::RectangularWindow => {
            for i in 0..length {
                x[i as usize] = 1.0;
            }
        }
        WindowType::HammingWindow => {
            for i in 0..length {
                x[i as usize] = 0.54 - 0.46 * ((2.0 * PI * i as f64) / (length - 1) as f64).cos();
            }
        }
        WindowType::RightHalfOfHammingWindow => {
            for i in 0..length {
                x[i as usize] = 0.54 - 0.46 * (PI + (PI * i as f64) / (length - 1) as f64).cos();
            }
        }
        WindowType::LeftHalfOfHammingWindow => {
            for i in 0..length {
                x[i as usize] = 0.54 - 0.46 * ((PI * i as f64) / (length - 1) as f64).cos();
            }
        }
        WindowType::RightHalfOfHannWindow => {
            for i in 0..length {
                x[i as usize] = 0.5 - 0.5 * (PI + (PI * i as f64) / (length - 1) as f64).cos();
            }
        }
        WindowType::GaussWindow => {
            const Y_EDGE: f64 = 0.01;
            // C++: int arithmetic, which overflows for length > 46340 (wrapping, as the machine does).
            let s = length.wrapping_mul(length) as f64 / (4.0 * Y_EDGE.ln());
            for i in 0..length {
                let d = i - length / 2;
                x[i as usize] = (d.wrapping_mul(d) as f64 / s).exp();
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Linear predictive coding.
// ----------------------------------------------------------------------------

/// LPC coefficients by the autocorrelation method and Levinson-Durbin. `coeff[0]` is set to 1;
/// `n` is the number of coefficients after it (at most 255).
pub fn get_lpc_coefficients(signal: &[f64], num_samples: i32, coeff: &mut [f64], mut n: i32) {
    const MAX_COEFF: usize = 256;

    let mut r = [0.0f64; MAX_COEFF];
    let mut alpha = [0.0f64; MAX_COEFF];
    let mut beta = [0.0f64; MAX_COEFF];
    let mut z = [0.0f64; MAX_COEFF]; // Reflection coefficients

    if n > MAX_COEFF as i32 - 1 {
        n = MAX_COEFF as i32 - 1;
    }

    for i in 0..=n {
        let iu = i as usize;
        r[iu] = 0.0;
        for j in 0..num_samples - i {
            let ju = j as usize;
            r[iu] += signal[ju] * signal[ju + iu];
        }
    }

    // Levinson-Durbin algorithm.

    let mut e = r[0];
    alpha[0] = 1.0;
    z[0] = 0.0;

    for p in 1..=n.max(0) as usize {
        let mut q = 0.0;
        for i in 0..p {
            q += alpha[i] * r[p - i];
        }
        if e == 0.0 {
            e = 0.0001;
        }
        z[p] = -q / e;
        alpha[p] = 0.0;
        for i in 0..=p {
            beta[i] = alpha[i] + z[p] * alpha[p - i];
        }
        alpha[..=p].copy_from_slice(&beta[..=p]);

        e = e * (1.0 - z[p] * z[p]);
    }

    coeff[0] = 1.0;
    for i in 1..=n.max(0) as usize {
        coeff[i] = -alpha[i];
    }
}

/// The LPC residual by inverse filtering.
pub fn get_lpc_residual(signal: &[f64], residual: &mut [f64], l: i64, coeff: &[f64], n: i64) {
    for i in 0..l {
        let iu = i as usize;
        residual[iu] = signal[iu];
        for j in 1..=n {
            if i - j >= 0 {
                residual[iu] -= signal[(i - j) as usize] * coeff[j as usize];
            }
        }
    }
}

/// The original signal from the residual and the coefficients.
pub fn predict_signal(signal: &mut [f64], residual: &[f64], l: i64, coeff: &[f64], n: i64) {
    for i in 0..l {
        let iu = i as usize;
        signal[iu] = residual[iu];
        for j in 1..=n {
            if i - j >= 0 {
                signal[iu] += coeff[j as usize] * signal[(i - j) as usize];
            }
        }
    }
}

/// Turns the predictor polynomial 1 - a1*z^-1 - ... - aN*z^-N, multiplied by z^N, into the
/// coefficients of a0*z^N + a1*z^(N-1) + ... + aN: coefficients 1..N are negated.
pub fn lpc_to_polynom_coefficients(lpc_coeff: &[f64], polynom_coeff: &mut [f64], n: i64) {
    polynom_coeff[0] = lpc_coeff[0];
    for i in 1..=n.max(0) as usize {
        polynom_coeff[i] = -lpc_coeff[i];
    }
}

// ----------------------------------------------------------------------------
// Roots of polynomials.
// ----------------------------------------------------------------------------

/// The zeros (x0, x1) of x^2 + beta*x + gamma.
pub fn get_square_roots(beta: f64, gamma: f64) -> (ComplexValue, ComplexValue) {
    let re = -0.5 * beta;
    let mut root = 0.25 * beta * beta - gamma;

    if root <= 0.0 {
        // Two complex zeros.
        root = -root;
        let im = root.sqrt();
        (ComplexValue::new(re, im), ComplexValue::new(re, -im))
    } else {
        // Two real zeros.
        root = root.sqrt();
        (ComplexValue::new(re + root, 0.0), ComplexValue::new(re - root, 0.0))
    }
}

/// The value at `x` of the polynomial a[0]*x^N + a[1]*x^(N-1) + ... + a[N].
pub fn get_polynom_value(a: &[f64], n: i64, x: ComplexValue) -> ComplexValue {
    let mut result = ComplexValue::new(0.0, 0.0);
    let mut power = ComplexValue::new(1.0, 0.0);

    let mut i = n;
    while i >= 0 {
        result += a[i as usize] * power;
        power *= x;
        i -= 1;
    }

    result
}

/// What `get_polynom_roots` and `get_real_polynom_roots` share: the M = N/2 quadratic factors
/// x^2 + beta[j]*x + gamma[j] (j = 1..M) of the polynomial `a` of order `n` (made even by a zero
/// at x = 0), found simultaneously. The C++ has this code twice, identically.
///
/// C++: with M = 1 and |a[0]| < 0.01 the determinant stays below epsilon and the loop never ends
/// (kept).
fn quadratic_factors(a: &mut [f64], n: &mut i32) -> (usize, [f64; 128], [f64; 128]) {
    const MAX_M: usize = 128; // max. number of quadratic factors

    let mut start_angle = [0.0f64; MAX_M]; // Where each first approximation lies on the unit circle.

    // If the order is odd, add a zero by multiplying the polynomial with x.
    if (*n & 1) == 1 {
        *n += 1;
        a[*n as usize] = 0.0;
    }

    let m_count = *n / 2; // Number of quadratic factors
    let big_m = m_count.max(0) as usize;

    // Factor[i] = x^2 + beta[i]*x + gamma[i]; indices 1 .. M are used.
    let mut beta = [0.0f64; MAX_M];
    let mut gamma = [0.0f64; MAX_M];

    // The complex roots of unity as first approximations.
    for m in 1..m_count {
        let mu = m as usize;
        start_angle[mu] = (PI * m as f64) / m_count as f64;
        beta[mu] = 2.0 * start_angle[mu].cos();
        gamma[mu] = 1.0;
    }
    start_angle[big_m] = 0.0;
    beta[big_m] = 0.0;
    gamma[big_m] = -1.0;

    // Relative accuracy bounds.
    let epsilon = 0.0001;
    let mut epsilon1 = 2.0 * epsilon;
    let mut epsilon2 = 2.0 * epsilon;
    let mut e1 = 0.0;
    let mut e2 = 0.0;
    const MAX: i64 = 32; // max. number of iterations for all quadratic factors

    let mut fertig = false;
    let mut l: i64 = 1;
    let nu = *n;

    while (l <= MAX) && !fertig {
        let mut e = 0; // Number of corrected quadratic factors
        let mut j = 1usize;

        // Go through all M quadratic factors.
        while j <= big_m {
            let p = beta[j];
            let q = gamma[j];

            // Two-row Horner scheme for c[0] and c[1].
            let mut c = [a[0], a[1] - p * a[0]];
            for i in 2..=nu {
                let temp = c[1];
                c[1] = a[i as usize] - p * c[1] - q * c[0];
                c[0] = temp;
            }
            c[1] = c[1] + p * c[0];

            // In the first pass of l, sum up the inaccuracies.
            if l == 1 {
                e2 += c[0].abs() + c[1].abs();
            }

            // A further correction is needed.
            if c[0].abs() + c[1].abs() >= epsilon2 {
                let u = -0.5 * p;
                let w = u * u - q;
                let mut s = a[0];
                let mut t = 0.0;

                // The product as S + v*T.
                for m in 1..=big_m {
                    if m != j {
                        let tm = beta[m] - p;
                        let sm = u * tm + gamma[m] - q;
                        let s_new = s * sm + w * t * tm;
                        let t_new = s * tm + t * sm;
                        s = s_new;
                        t = t_new;
                    }
                }

                let d = s * s - t * t * w;

                if d.abs() < epsilon {
                    // The determinant is near zero: change the start values and go again.
                    start_angle[j] += 0.012345; // A few degrees further on the unit circle.
                    beta[j] = 2.0 * start_angle[j].cos();
                    gamma[j] = 1.0;
                    // j is not increased!
                } else {
                    // The corrections for the j-th quadratic factor.
                    let h = (c[0] * (s - u * t) - t * c[1]) / d;
                    let k = (c[1] * (s + u * t) + c[0] * t * q) / d;
                    beta[j] += h;
                    gamma[j] += k;

                    if h.abs() + k.abs() >= epsilon1 {
                        e += 1;
                    }

                    if l == 1 {
                        e1 += h.abs() + k.abs();
                        epsilon1 = (epsilon * e1) / m_count as f64;
                        epsilon2 = (epsilon * e2) / m_count as f64;
                    }

                    j += 1; // On to the next quadratic factor.
                }
            } else {
                j += 1;
            }
        }

        if e == 0 {
            fertig = true;
        }
        l += 1;
    }

    (big_m, beta, gamma)
}

/// The roots of the polynomial a[0]*x^N + ... + a[N] (all N of them, complex), from its quadratic
/// factors. If N is odd, it is made even by a zero at x = 0: `n` and `a[n]` change.
pub fn get_polynom_roots(a: &mut [f64], n: &mut i32, roots: &mut [ComplexValue]) {
    let (m, beta, gamma) = quadratic_factors(a, n);

    // The roots from the M beta[j] and gamma[j].
    let mut next_root = 0;
    for j in 1..=m {
        let (x0, x1) = get_square_roots(beta[j], gamma[j]); // Zeros of the quadratic factor
        roots[next_root] = x0;
        roots[next_root + 1] = x1;
        next_root += 2;
    }
}

/// As `get_polynom_roots`, but returns only the real roots, and how many there are.
pub fn get_real_polynom_roots(a: &mut [f64], n: &mut i32, roots: &mut [f64], num_real_roots: &mut i32) {
    let (m, beta, gamma) = quadratic_factors(a, n);

    // The (real) roots from the M beta[j] and gamma[j].
    *num_real_roots = 0;
    for j in 1..=m {
        let re = -0.5 * beta[j];
        let mut wurzel = 0.25 * beta[j] * beta[j] - gamma[j];

        if wurzel >= 0.0 {
            wurzel = wurzel.sqrt();
            roots[*num_real_roots as usize] = re + wurzel;
            roots[*num_real_roots as usize + 1] = re - wurzel;
            *num_real_roots += 2;
        }
    }
}

// ----------------------------------------------------------------------------
// Frequency scales.
// ----------------------------------------------------------------------------

pub fn hz_to_bark(f: f64) -> f64 {
    (26.81 * f) / (1960.0 + f) - 0.53
}

pub fn bark_to_hz(z: f64) -> f64 {
    (1960.0 * (z + 0.53)) / (26.28 - z)
}

pub fn hz_to_mel(f: f64) -> f64 {
    hz_to_bark(f) * 100.0
}

pub fn mel_to_hz(m: f64) -> f64 {
    bark_to_hz(m / 100.0)
}

pub fn hertz_to_semitones(mut freq_hz: f64) -> f64 {
    if freq_hz < 1.0 {
        freq_hz = 1.0;
    }
    12.0 * (freq_hz / REFERENCE_FREQUENCY).ln() / 2.0f64.ln()
}

pub fn semitones_to_hertz(freq_st: f64) -> f64 {
    // black_box: LLVM would turn pow(2, x) into exp2(x), which can round differently; GCC calls pow.
    REFERENCE_FREQUENCY * std::hint::black_box(2.0f64).powf(freq_st / 12.0)
}
