// Port of IirFilter.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! A recursive (infinite impulse response) filter with the transfer function
//!
//! H(z) = [a0 + a1*z^(-1) + a2*z^(-2) + ...] / [1 - b1*z^(-1) - b2*z^(-2) - ...],
//!
//! so that y[n] = a0*x[n] + a1*x[n-1] + a2*x[n-2] + ... + b1*y[n-1] + b2*y[n-2] + ...

use crate::dsp::generate_negative_frequencies;
pub use crate::signal::ComplexValue;
use crate::signal::ComplexSignal;
use std::f64::consts::PI; // M_PI

pub const MAX_IIR_ORDER: i32 = 32;
pub const IIR_BUFFER_MASK: i32 = 63;
pub const IIR_BUFFER_LENGTH: i32 = 64;

const NUM_COEFF: usize = MAX_IIR_ORDER as usize + 1;
const BUFFER_LENGTH: usize = IIR_BUFFER_LENGTH as usize;

#[derive(Clone, Debug)]
pub struct IirFilter {
    pub a: [f64; NUM_COEFF],
    pub b: [f64; NUM_COEFF],
    pub order: i32,

    pos: i32,
    input_buffer: [f64; BUFFER_LENGTH],
    output_buffer: [f64; BUFFER_LENGTH],
}

impl Default for IirFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl IirFilter {
    pub fn new() -> Self {
        let mut f = IirFilter {
            a: [0.0; NUM_COEFF],
            b: [0.0; NUM_COEFF],
            order: 0,
            pos: 0,
            input_buffer: [0.0; BUFFER_LENGTH],
            output_buffer: [0.0; BUFFER_LENGTH],
        };
        f.reset_buffers(0.0);
        f.create_unity_filter();
        f
    }

    /// Resets the buffers of the input and output signals to `initial_value`: zero, or the first
    /// sample of the input signal (C++ default argument: 0.0).
    pub fn reset_buffers(&mut self, initial_value: f64) {
        self.input_buffer = [initial_value; BUFFER_LENGTH];
        self.output_buffer = [initial_value; BUFFER_LENGTH];
        self.pos = 0;
    }

    /// The private state (`pos`, `inputBuffer`, `outputBuffer`), for the tests.
    pub fn buffer_state(&self) -> (i32, &[f64], &[f64]) {
        (self.pos, &self.input_buffer, &self.output_buffer)
    }

    /// The next sample of the output signal.
    pub fn get_output_sample(&mut self, next_input_sample: f64) -> f64 {
        let at = |k: i32| (k & IIR_BUFFER_MASK) as usize;

        self.input_buffer[at(self.pos)] = next_input_sample;

        let mut sum = self.a[0] * next_input_sample;

        for i in 1..=self.order {
            let k = at(self.pos.wrapping_sub(i));
            sum += self.a[i as usize] * self.input_buffer[k];
            sum += self.b[i as usize] * self.output_buffer[k];
        }

        self.output_buffer[at(self.pos)] = sum;
        // C++: an int that overflows after 2^31 samples; it wraps there, as here.
        self.pos = self.pos.wrapping_add(1);

        sum
    }

    /// The transfer function at `freq_ratio`, the frequency divided by the sampling rate (0.5 is
    /// the Nyquist frequency; not Matlab's definition).
    pub fn get_frequency_response(&self, freq_ratio: f64) -> ComplexValue {
        let z = ComplexValue::new(0.0, 2.0 * PI * freq_ratio).exp();
        let mut factor = ComplexValue::new(1.0, 0.0);

        let mut numerator = ComplexValue::new(self.a[0], 0.0);
        let mut denominator = ComplexValue::new(1.0, 0.0);

        for i in 1..=self.order.max(0) as usize {
            factor /= z;
            numerator += self.a[i] * factor;
            denominator -= self.b[i] * factor;
        }

        numerator / denominator
    }

    /// The frequency response as a spectrum of `spectrum_length` points over the sampling rate
    /// (`getFrequencyResponse(ComplexSignal*, int)`).
    pub fn get_frequency_response_spectrum(&self, spectrum: &mut ComplexSignal, spectrum_length: i32) {
        spectrum.reset(spectrum_length);

        for i in 0..=spectrum_length / 2 {
            spectrum.set_value(i, self.get_frequency_response(i as f64 / spectrum_length as f64));
        }

        generate_negative_frequencies(spectrum);
    }

    /// The frequency response at multiples of `f0` for the sampling rate `sr`
    /// (`getFrequencyResponse(ComplexSignal*, int, int, double)`).
    pub fn get_frequency_response_spectrum_f0(
        &self,
        spectrum: &mut ComplexSignal,
        spectrum_length: i32,
        sr: i32,
        f0: f64,
    ) {
        spectrum.reset(spectrum_length);

        for i in 0..=spectrum_length / 2 {
            spectrum.set_value(i, self.get_frequency_response(i as f64 * f0 / sr as f64));
        }

        generate_negative_frequencies(spectrum);
    }

    /// Multiplies all a-coefficients with `gain`.
    pub fn set_gain(&mut self, gain: f64) {
        for i in 0..=self.order.max(-1) {
            self.a[i as usize] *= gain;
        }
    }

    /// Sets a[0..=order] and b[0..=order] from `a` and `b` (the order at most `MAX_IIR_ORDER`).
    pub fn set_coefficients(&mut self, a: &[f64], b: &[f64], new_order: i32) {
        self.clear_coefficients();
        self.order = new_order;
        if self.order > MAX_IIR_ORDER {
            self.order = MAX_IIR_ORDER;
        }

        for i in 0..=self.order.max(-1) {
            let i = i as usize;
            self.a[i] = a[i];
            self.b[i] = b[i];
        }
    }

    /// Combines this filter with `f`, in series (`cascade`) or in parallel. False (and nothing
    /// changed) when either order is above `MAX_IIR_ORDER`/2.
    pub fn combine_with_filter(&mut self, f: &IirFilter, cascade: bool) -> bool {
        const HALF: usize = (MAX_IIR_ORDER / 2) as usize;
        if (self.order > MAX_IIR_ORDER / 2) || (f.order > MAX_IIR_ORDER / 2) {
            return false;
        }

        let mut a2 = [0.0f64; NUM_COEFF];
        let mut b2 = [0.0f64; NUM_COEFF];
        let mut a3 = [0.0f64; NUM_COEFF];
        let mut b3 = [0.0f64; NUM_COEFF];

        // The recursion coefficients into a transfer function.
        for i in 0..NUM_COEFF {
            a2[i] = f.a[i];
            b2[i] = f.b[i];

            self.b[i] = -self.b[i];
            b2[i] = -b2[i];
        }
        self.b[0] = 1.0;
        b2[0] = 1.0;

        // Multiplication of the polynomials by convolution.
        for i in 0..NUM_COEFF {
            a3[i] = 0.0;
            b3[i] = 0.0;

            for j in 0..=HALF {
                if (i >= j) && (i - j <= HALF) {
                    if cascade {
                        a3[i] += self.a[j] * a2[i - j];
                    } else {
                        a3[i] += self.a[j] * b2[i - j] + a2[j] * self.b[i - j];
                    }

                    b3[i] += self.b[j] * b2[i - j];
                }
            }
        }

        // The new recursion coefficients for this filter.
        self.a = a3;
        self.b = b3;

        // The transfer function back into recursion coefficients.
        for i in 0..NUM_COEFF {
            self.b[i] = -self.b[i];
        }
        self.b[0] = 0.0;

        self.order += f.order;

        true
    }

    /// H(z) = 1.
    pub fn create_unity_filter(&mut self) {
        self.clear_coefficients();
        self.a[0] = 1.0;
        self.b[0] = 1.0;
        self.order = 0;
    }

    /// A single-pole low-pass; `cutoff_freq_ratio` is the cutoff frequency divided by the sampling
    /// rate (0.5 is the Nyquist frequency; not Matlab's definition).
    pub fn create_single_pole_lowpass(&mut self, cutoff_freq_ratio: f64) {
        self.clear_coefficients();
        let x = (-2.0 * PI * cutoff_freq_ratio).exp();

        self.order = 1;
        self.a[0] = 1.0 - x;
        self.b[1] = x;
    }

    /// A single-pole high-pass; `cutoff_freq_ratio` as for the low-pass.
    pub fn create_single_pole_highpass(&mut self, cutoff_freq_ratio: f64) {
        self.clear_coefficients();
        let x = (-2.0 * PI * cutoff_freq_ratio).exp();

        self.order = 1;
        self.a[0] = 0.5 * (1.0 + x);
        self.a[1] = -self.a[0];
        self.b[1] = x;
    }

    /// A 2nd-order low-pass with the quality factor `q` and the cutoff-frequency ratio `freq_ratio`
    /// (as for the single-pole filters), from the analog filter by the bilinear z-transform. For a
    /// 2nd-order Butterworth filter, Q = 1/sqrt(2).
    pub fn create_second_order_lowpass(&mut self, freq_ratio: f64, mut q: f64) {
        self.clear_coefficients();

        self.order = 2;

        let k = (PI * freq_ratio).tan();

        if q == 0.0 {
            q = 0.000001;
        }
        let denominator = k * k + k / q + 1.0;

        self.b[0] = 1.0;
        self.b[1] = -2.0 * (k * k - 1.0) / denominator;
        self.b[2] = -(k * k - k / q + 1.0) / denominator;

        self.a[0] = k * k / denominator;
        self.a[1] = 2.0 * self.a[0];
        self.a[2] = self.a[0];
    }

    /// A Chebyshev low- or high-pass with 0.5 % ripple and `num_poles` poles (made even, at most
    /// `MAX_IIR_ORDER`), as a cascade of 2-pole stages.
    pub fn create_chebyshev(&mut self, cutoff_freq_ratio: f64, is_highpass: bool, mut num_poles: i32) {
        const PERCENT_RIPPLE: f64 = 0.5; // in %

        // The number of poles must be even.
        if (num_poles & 1) != 0 {
            num_poles += 1;
        }
        if num_poles > MAX_IIR_ORDER {
            num_poles = MAX_IIR_ORDER;
        }

        self.order = num_poles;

        // Initialize the coefficients.
        self.a = [0.0; NUM_COEFF];
        self.b = [0.0; NUM_COEFF];
        self.a[2] = 1.0;
        self.b[2] = 1.0;

        // The main loop runs once per 2-pole stage.
        for pol in 1..=num_poles / 2 {
            // The pole position on the unit circle.
            let angle = PI / (2.0 * num_poles as f64) + (PI * (pol - 1) as f64) / num_poles as f64;
            let mut pol_real = -angle.cos();
            let mut pol_imag = angle.sin();

            if PERCENT_RIPPLE != 0.0 {
                // Warp from a circle to an ellipse.
                let temp = 100.0 / (100.0 - PERCENT_RIPPLE);
                let es = (temp * temp - 1.0).sqrt();

                let vx = (1.0 / num_poles as f64) * ((1.0 / es) + ((1.0 / (es * es)) + 1.0).sqrt()).ln();
                let mut kx = (1.0 / num_poles as f64) * ((1.0 / es) + ((1.0 / (es * es)) - 1.0).sqrt()).ln();
                kx = 0.5 * (kx.exp() + (-kx).exp());

                pol_real = pol_real * (0.5 * (vx.exp() - (-vx).exp())) / kx;
                pol_imag = pol_imag * (0.5 * (vx.exp() + (-vx).exp())) / kx;
            }

            // From the s- to the z-domain.
            let t = 2.0 * 0.5f64.tan();
            let w = 2.0 * PI * cutoff_freq_ratio;
            let m = pol_real * pol_real + pol_imag * pol_imag;
            let mut d = 4.0 - 4.0 * pol_real * t + m * t * t;

            let x0 = (t * t) / d;
            let x1 = (2.0 * t * t) / d;
            let x2 = (t * t) / d;
            let y1 = (8.0 - 2.0 * m * t * t) / d;
            let y2 = (-4.0 - 4.0 * pol_real * t - m * t * t) / d;

            // Low-pass to low-pass, or low-pass to high-pass.
            let k = if is_highpass {
                -(0.5 * w + 0.5).cos() / (0.5 * w - 0.5).cos()
            } else {
                (0.5 - 0.5 * w).sin() / (0.5 + 0.5 * w).sin()
            };

            d = 1.0 + y1 * k - y2 * k * k;
            let a0 = (x0 - x1 * k + x2 * k * k) / d;
            let mut a1 = (-2.0 * x0 * k + x1 + x1 * k * k - 2.0 * x2 * k) / d;
            let a2 = (x0 * k * k - x1 * k + x2) / d;
            let mut b1 = (2.0 * k + y1 + y1 * k * k - 2.0 * y2 * k) / d;
            let b2 = (-(k * k) - y1 * k + y2) / d;

            if is_highpass {
                a1 = -a1;
                b1 = -b1;
            }

            // Add the stage's coefficients to the cascade.
            let ta = self.a;
            let tb = self.b;

            for i in 2..NUM_COEFF {
                self.a[i] = a0 * ta[i] + a1 * ta[i - 1] + a2 * ta[i - 2];
                self.b[i] = tb[i] - b1 * tb[i - 1] - b2 * tb[i - 2];
            }
        }

        // Finish the combination of the coefficients.
        self.b[2] = 0.0;
        for i in 0..=NUM_COEFF - 3 {
            self.a[i] = self.a[i + 2];
            self.b[i] = -self.b[i + 2];
        }

        // Normalize.
        let mut sum_a = 0.0;
        let mut sum_b = 0.0;

        for i in 0..=NUM_COEFF - 3 {
            if !is_highpass {
                sum_a += self.a[i];
                sum_b += self.b[i];
            } else if (i & 1) == 0 {
                sum_a += self.a[i];
                sum_b += self.b[i];
            } else {
                sum_a -= self.a[i];
                sum_b -= self.b[i];
            }
        }

        let gain = sum_a / (1.0 - sum_b);
        for i in 0..=NUM_COEFF - 3 {
            self.a[i] /= gain;
        }
    }

    /// Sets all coefficients to zero, except b0 (1), and the order to 0.
    fn clear_coefficients(&mut self) {
        self.order = 0;
        self.a = [0.0; NUM_COEFF];
        self.b = [0.0; NUM_COEFF];
        self.b[0] = 1.0;
    }
}
