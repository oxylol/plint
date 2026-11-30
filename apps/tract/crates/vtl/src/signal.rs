// Port of Signal.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! Signals of real values (`Signal`, `Signal16`, `Signal32`, all `TemplateSignal<T>`) and of
//! complex values (`ComplexSignal`), and `ComplexValue`, VocalTractLab's name for
//! `std::complex<double>`, with the arithmetic GCC and its runtime give it.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

// ----------------------------------------------------------------------------
// ComplexValue: std::complex<double> (libstdc++) as GCC 13 builds it at -O2, i.e. with the
// C99 Annex G rules: a complex product is computed directly and handed to libgcc's __muldc3 when
// both parts come out NaN; a complex quotient is always libgcc's __divdc3; std::exp is glibc's
// cexp. A real operand is not widened to a complex one: (a+bi)*x is (ax)+(bx)i.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComplexValue {
    pub re: f64,
    pub im: f64,
}

impl ComplexValue {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn real(self) -> f64 {
        self.re
    }

    pub fn imag(self) -> f64 {
        self.im
    }

    /// std::norm: re*re + im*im.
    pub fn norm(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// std::abs: glibc's cabs, which is hypot.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// std::arg: glibc's carg, which is atan2.
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// std::conj.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// std::exp: glibc's cexp.
    pub fn exp(self) -> Self {
        cexp(self)
    }
}

fn copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}

/// libgcc's __muldc3 (GCC computes the four products inline and calls it only when both parts
/// are NaN; up to that point the two compute the same).
fn muldc3(mut a: f64, mut b: f64, mut c: f64, mut d: f64) -> ComplexValue {
    let ac = a * c;
    let bd = b * d;
    let ad = a * d;
    let bc = b * c;

    let mut x = ac - bd;
    let mut y = ad + bc;

    if x.is_nan() && y.is_nan() {
        // Recover infinities that computed as NaN + iNaN.
        let mut recalc = false;
        if a.is_infinite() || b.is_infinite() {
            // z is infinite. "Box" the infinity and change NaNs in the other factor to 0.
            a = copysign(if a.is_infinite() { 1.0 } else { 0.0 }, a);
            b = copysign(if b.is_infinite() { 1.0 } else { 0.0 }, b);
            if c.is_nan() {
                c = copysign(0.0, c);
            }
            if d.is_nan() {
                d = copysign(0.0, d);
            }
            recalc = true;
        }
        if c.is_infinite() || d.is_infinite() {
            // w is infinite. "Box" the infinity and change NaNs in the other factor to 0.
            c = copysign(if c.is_infinite() { 1.0 } else { 0.0 }, c);
            d = copysign(if d.is_infinite() { 1.0 } else { 0.0 }, d);
            if a.is_nan() {
                a = copysign(0.0, a);
            }
            if b.is_nan() {
                b = copysign(0.0, b);
            }
            recalc = true;
        }
        if !recalc && (ac.is_infinite() || bd.is_infinite() || ad.is_infinite() || bc.is_infinite()) {
            // Recover infinities from overflow by changing NaNs to 0.
            if a.is_nan() {
                a = copysign(0.0, a);
            }
            if b.is_nan() {
                b = copysign(0.0, b);
            }
            if c.is_nan() {
                c = copysign(0.0, c);
            }
            if d.is_nan() {
                d = copysign(0.0, d);
            }
            recalc = true;
        }
        if recalc {
            x = f64::INFINITY * (a * c - b * d);
            y = f64::INFINITY * (a * d + b * c);
        }
    }
    ComplexValue::new(x, y)
}

/// libgcc's __divdc3 as of GCC 12 (Smith's method with scaling against overflow and underflow).
fn divdc3(mut a: f64, mut b: f64, mut c: f64, mut d: f64) -> ComplexValue {
    const RBIG: f64 = f64::MAX / 2.0;
    const RMIN: f64 = f64::MIN_POSITIVE;
    const RMIN2: f64 = f64::EPSILON;
    const RMINSCAL: f64 = 1.0 / f64::EPSILON;
    const RMAX2: f64 = RBIG * RMIN2;

    let (mut x, mut y);

    // Scale by max(c,d) to reduce chances of denominator overflowing.
    if c.abs() < d.abs() {
        // Prevent underflow when denominator is near max representable.
        if d.abs() >= RBIG {
            a /= 2.0;
            b /= 2.0;
            c /= 2.0;
            d /= 2.0;
        }
        // Avoid overflow/underflow issues when c and d are small.
        if d.abs() < RMIN2 {
            a *= RMINSCAL;
            b *= RMINSCAL;
            c *= RMINSCAL;
            d *= RMINSCAL;
        } else if (a.abs() < RMIN && b.abs() < RMAX2 && d.abs() < RMAX2)
            || (b.abs() < RMIN && a.abs() < RMAX2 && d.abs() < RMAX2)
        {
            a *= RMINSCAL;
            b *= RMINSCAL;
            c *= RMINSCAL;
            d *= RMINSCAL;
        }
        let ratio = c / d;
        let denom = (c * ratio) + d;
        // Choose alternate order of computation if ratio is subnormal.
        if ratio.abs() > RMIN {
            x = ((a * ratio) + b) / denom;
            y = ((b * ratio) - a) / denom;
        } else {
            x = ((c * (a / d)) + b) / denom;
            y = ((c * (b / d)) - a) / denom;
        }
    } else {
        // Prevent underflow when denominator is near max representable.
        if c.abs() >= RBIG {
            a /= 2.0;
            b /= 2.0;
            c /= 2.0;
            d /= 2.0;
        }
        // Avoid overflow/underflow issues when both c and d are small.
        if c.abs() < RMIN2 {
            a *= RMINSCAL;
            b *= RMINSCAL;
            c *= RMINSCAL;
            d *= RMINSCAL;
        } else if (a.abs() < RMIN && b.abs() < RMAX2 && c.abs() < RMAX2)
            || (b.abs() < RMIN && a.abs() < RMAX2 && c.abs() < RMAX2)
        {
            a *= RMINSCAL;
            b *= RMINSCAL;
            c *= RMINSCAL;
            d *= RMINSCAL;
        }
        let ratio = d / c;
        let denom = (d * ratio) + c;
        // Choose alternate order of computation if ratio is subnormal.
        if ratio.abs() > RMIN {
            x = ((b * ratio) + a) / denom;
            y = (b - (a * ratio)) / denom;
        } else {
            x = (a + (d * (b / c))) / denom;
            y = (b - (d * (a / c))) / denom;
        }
    }

    // Recover infinities and zeros that computed as NaN+iNaN; the only cases are nonzero/zero,
    // infinite/finite, and finite/infinite.
    if x.is_nan() && y.is_nan() {
        if c == 0.0 && d == 0.0 && (!a.is_nan() || !b.is_nan()) {
            x = copysign(f64::INFINITY, c) * a;
            y = copysign(f64::INFINITY, c) * b;
        } else if (a.is_infinite() || b.is_infinite()) && c.is_finite() && d.is_finite() {
            a = copysign(if a.is_infinite() { 1.0 } else { 0.0 }, a);
            b = copysign(if b.is_infinite() { 1.0 } else { 0.0 }, b);
            x = f64::INFINITY * (a * c + b * d);
            y = f64::INFINITY * (b * c - a * d);
        } else if (c.is_infinite() || d.is_infinite()) && a.is_finite() && b.is_finite() {
            c = copysign(if c.is_infinite() { 1.0 } else { 0.0 }, c);
            d = copysign(if d.is_infinite() { 1.0 } else { 0.0 }, d);
            x = 0.0 * (a * c + b * d);
            y = 0.0 * (b * c - a * d);
        }
    }
    ComplexValue::new(x, y)
}

/// glibc's cexp (math/s_cexp_template.c). glibc's sincos gives the same bits as its sin and cos.
fn cexp(z: ComplexValue) -> ComplexValue {
    let (mut re, im) = (z.re, z.im);
    if re.is_finite() {
        if im.is_finite() {
            // t = (int)((DBL_MAX_EXP - 1) * ln 2)
            const T: i32 = 709;
            let (mut sinix, mut cosix);
            if im.abs() > f64::MIN_POSITIVE {
                sinix = im.sin();
                cosix = im.cos();
            } else {
                sinix = im;
                cosix = 1.0;
            }
            let t = T as f64;
            if re > t {
                let exp_t = t.exp();
                re -= t;
                sinix *= exp_t;
                cosix *= exp_t;
                if re > t {
                    re -= t;
                    sinix *= exp_t;
                    cosix *= exp_t;
                }
            }
            if re > t {
                // Overflow (original real part of x > 3t).
                ComplexValue::new(f64::MAX * cosix, f64::MAX * sinix)
            } else {
                let exp_val = re.exp();
                ComplexValue::new(exp_val * cosix, exp_val * sinix)
            }
        } else {
            // If the imaginary part is +-inf or NaN and the real part is not +-inf the result is
            // NaN + iNaN.
            ComplexValue::new(f64::NAN, f64::NAN)
        }
    } else if re.is_infinite() {
        if im.is_finite() {
            let value = if re.is_sign_negative() { 0.0 } else { f64::INFINITY };
            if im == 0.0 {
                ComplexValue::new(value, im)
            } else {
                let (sinix, cosix) =
                    if im.abs() > f64::MIN_POSITIVE { (im.sin(), im.cos()) } else { (im, 1.0) };
                ComplexValue::new(copysign(value, cosix), copysign(value, sinix))
            }
        } else if !re.is_sign_negative() {
            ComplexValue::new(f64::INFINITY, im - im)
        } else {
            ComplexValue::new(0.0, copysign(0.0, im))
        }
    } else {
        // If the real part is NaN the result is NaN + iNaN unless the imaginary part is zero.
        ComplexValue::new(f64::NAN, if im == 0.0 { im } else { f64::NAN })
    }
}

impl Neg for ComplexValue {
    type Output = ComplexValue;
    fn neg(self) -> ComplexValue {
        ComplexValue::new(-self.re, -self.im)
    }
}

impl AddAssign for ComplexValue {
    fn add_assign(&mut self, z: ComplexValue) {
        self.re += z.re;
        self.im += z.im;
    }
}

impl SubAssign for ComplexValue {
    fn sub_assign(&mut self, z: ComplexValue) {
        self.re -= z.re;
        self.im -= z.im;
    }
}

impl MulAssign for ComplexValue {
    fn mul_assign(&mut self, z: ComplexValue) {
        *self = muldc3(self.re, self.im, z.re, z.im);
    }
}

impl DivAssign for ComplexValue {
    fn div_assign(&mut self, z: ComplexValue) {
        *self = divdc3(self.re, self.im, z.re, z.im);
    }
}

impl AddAssign<f64> for ComplexValue {
    fn add_assign(&mut self, d: f64) {
        self.re += d;
    }
}

impl SubAssign<f64> for ComplexValue {
    fn sub_assign(&mut self, d: f64) {
        self.re -= d;
    }
}

impl MulAssign<f64> for ComplexValue {
    fn mul_assign(&mut self, d: f64) {
        self.re *= d;
        self.im *= d;
    }
}

impl DivAssign<f64> for ComplexValue {
    fn div_assign(&mut self, d: f64) {
        self.re /= d;
        self.im /= d;
    }
}

// The binary operators are libstdc++'s: copy the left side (or the complex side), then apply the
// compound assignment.

impl Add for ComplexValue {
    type Output = ComplexValue;
    fn add(mut self, z: ComplexValue) -> ComplexValue {
        self += z;
        self
    }
}

impl Sub for ComplexValue {
    type Output = ComplexValue;
    fn sub(mut self, z: ComplexValue) -> ComplexValue {
        self -= z;
        self
    }
}

impl Mul for ComplexValue {
    type Output = ComplexValue;
    fn mul(mut self, z: ComplexValue) -> ComplexValue {
        self *= z;
        self
    }
}

impl Div for ComplexValue {
    type Output = ComplexValue;
    fn div(mut self, z: ComplexValue) -> ComplexValue {
        self /= z;
        self
    }
}

impl Add<f64> for ComplexValue {
    type Output = ComplexValue;
    fn add(mut self, d: f64) -> ComplexValue {
        self += d;
        self
    }
}

impl Sub<f64> for ComplexValue {
    type Output = ComplexValue;
    fn sub(mut self, d: f64) -> ComplexValue {
        self -= d;
        self
    }
}

impl Mul<f64> for ComplexValue {
    type Output = ComplexValue;
    fn mul(mut self, d: f64) -> ComplexValue {
        self *= d;
        self
    }
}

impl Div<f64> for ComplexValue {
    type Output = ComplexValue;
    fn div(mut self, d: f64) -> ComplexValue {
        self /= d;
        self
    }
}

impl Add<ComplexValue> for f64 {
    type Output = ComplexValue;
    fn add(self, mut z: ComplexValue) -> ComplexValue {
        z += self;
        z
    }
}

impl Sub<ComplexValue> for f64 {
    type Output = ComplexValue;
    /// libstdc++: r = -z; r += x.
    fn sub(self, z: ComplexValue) -> ComplexValue {
        let mut r = -z;
        r += self;
        r
    }
}

impl Mul<ComplexValue> for f64 {
    type Output = ComplexValue;
    fn mul(self, mut z: ComplexValue) -> ComplexValue {
        z *= self;
        z
    }
}

impl Div<ComplexValue> for f64 {
    type Output = ComplexValue;
    /// libstdc++: r = x (an imaginary part of 0); r /= z.
    fn div(self, z: ComplexValue) -> ComplexValue {
        let mut r = ComplexValue::new(self, 0.0);
        r /= z;
        r
    }
}

impl From<f64> for ComplexValue {
    fn from(re: f64) -> Self {
        ComplexValue::new(re, 0.0)
    }
}

// ----------------------------------------------------------------------------
// Conversions as the C++ compiles them on x86-64.
// ----------------------------------------------------------------------------

/// `(int)x` for a double as x86-64 computes it (cvttsd2si): a value out of range, or NaN, gives
/// INT_MIN. (Rust's `as i32` saturates instead; the two agree for every value in range.)
pub fn double_to_int(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// `(signed short)x` for a double: GCC converts to int first and keeps the low 16 bits.
pub fn double_to_short(x: f64) -> i16 {
    double_to_int(x) as i16
}

// ----------------------------------------------------------------------------
// Template for signals with different element types.
// ----------------------------------------------------------------------------

/// What a `TemplateSignal` can hold, with the C++ arithmetic for that type.
pub trait SignalElement: Copy + Default + PartialOrd + Debug {
    /// `x += y`.
    fn add_to(self, y: Self) -> Self;
    /// `x *= y`.
    fn mul_by(self, y: Self) -> Self;
    /// `(ElementType)(x*factor)`.
    fn scaled(self, factor: f64) -> Self;
}

impl SignalElement for f64 {
    fn add_to(self, y: f64) -> f64 {
        self + y
    }
    fn mul_by(self, y: f64) -> f64 {
        self * y
    }
    fn scaled(self, factor: f64) -> f64 {
        self * factor
    }
}

/// `signed short`: the C++ computes in int and truncates the result to 16 bits.
impl SignalElement for i16 {
    fn add_to(self, y: i16) -> i16 {
        (self as i32 + y as i32) as i16
    }
    fn mul_by(self, y: i16) -> i16 {
        (self as i32 * y as i32) as i16
    }
    fn scaled(self, factor: f64) -> i16 {
        double_to_short(self as f64 * factor)
    }
}

/// `int`: overflow wraps, as the machine code does.
impl SignalElement for i32 {
    fn add_to(self, y: i32) -> i32 {
        self.wrapping_add(y)
    }
    fn mul_by(self, y: i32) -> i32 {
        self.wrapping_mul(y)
    }
    fn scaled(self, factor: f64) -> i32 {
        double_to_int(self as f64 * factor)
    }
}

/// A signal of real values. `N` may be negative after `reset` with a negative length, as in the
/// C++; `x` always holds `max(N, 0)` values.
#[derive(Clone, Debug, Default)]
pub struct TemplateSignal<T: SignalElement> {
    n: i32,
    /// The values.
    pub x: Vec<T>,
}

pub type Signal = TemplateSignal<f64>;
pub type Signal16 = TemplateSignal<i16>;
pub type Signal32 = TemplateSignal<i32>;

impl<T: SignalElement> TemplateSignal<T> {
    pub fn new(length: i32) -> Self {
        let mut s = Self { n: 0, x: Vec::new() };
        if length > 0 {
            s.reset(length);
        }
        s
    }

    /// Length of the signal (`N`).
    pub fn n(&self) -> i32 {
        self.n
    }

    /// Initialization with zeros.
    pub fn reset(&mut self, length: i32) {
        if self.n != length {
            self.n = length;
            self.x = vec![T::default(); length.max(0) as usize];
        }
        if self.n > 0 {
            self.set_zero();
        }
    }

    /// Free the memory.
    pub fn dispose(&mut self) {
        self.x = Vec::new();
        self.n = 0;
    }

    /// All signal values to zero.
    pub fn set_zero(&mut self) {
        for v in self.x.iter_mut() {
            *v = T::default();
        }
    }

    /// The length of the signal is changed to `new_length`. The content of the current signal is
    /// preserved (when `new_length` < current length, only the first `new_length` values are
    /// preserved). New additional values are set to zero.
    ///
    /// C++: the copy is made with the implicit copy constructor, which shares the array, so the
    /// C++ frees it twice and aborts whenever the signal was not empty. The port does what the
    /// comment says. From an empty signal the two agree.
    pub fn set_new_length(&mut self, new_length: i32) {
        if new_length != self.n {
            let copy_n = self.n;
            let copy = std::mem::take(&mut self.x);
            self.reset(new_length);

            let length = new_length.min(copy_n).max(0) as usize;
            self.x[..length].copy_from_slice(&copy[..length]);
        }
    }

    /// When the current signal length < `min_length`, it is set to `min_length` and the current
    /// values are kept. Afterwards the signal length is at least `min_length`.
    pub fn set_min_length(&mut self, min_length: i32) {
        if self.n < min_length {
            self.set_new_length(min_length);
        }
    }

    /// Makes sure that 0 <= index < N.
    ///
    /// C++: a negative multiple of N becomes N, one past the end (kept).
    pub fn limit_index(&self, index: i32) -> i32 {
        let n = self.n;
        if n > 0 {
            if index < 0 {
                n.wrapping_sub(index.wrapping_neg() % n)
            } else {
                index % n
            }
        } else {
            index
        }
    }

    /// Sets the value at `pos`; a position out of range is taken modulo N.
    /// C++: `pos` a negative multiple of N writes past the end; here it panics.
    pub fn set_value(&mut self, pos: i32, value: T) {
        if self.n > 0 {
            let pos = self.limit_index(pos);
            self.x[pos as usize] = value;
        }
    }

    /// Returns the value at `pos`; a position out of range is taken modulo N.
    /// C++: `pos` a negative multiple of N reads past the end; here it panics.
    pub fn get_value(&self, pos: i32) -> T {
        if self.n > 0 {
            let pos = self.limit_index(pos);
            return self.x[pos as usize];
        }
        T::default()
    }

    /// Returns the minimum and maximum values in the signal.
    ///
    /// C++: for N < 1 it sets both to 0 and then reads x[0] anyway (a null pointer); the port
    /// returns the zeros.
    pub fn get_min_max(&self) -> (T, T) {
        if self.n < 1 {
            return (T::default(), T::default());
        }
        let mut min = self.x[0];
        let mut max = self.x[0];
        for &v in &self.x[1..] {
            if v > max {
                max = v;
            }
            if v < min {
                min = v;
            }
        }
        (min, max)
    }

    /// Writes the entire signal to the position `start_pos` in the signal `s`, overwriting what
    /// is there. `wrap` tells whether points beyond the end of `s` go to its beginning.
    pub fn write_to(&self, s: &mut TemplateSignal<T>, start_pos: i32, wrap: bool) {
        if s.n > 0 {
            let mut start_pos = s.limit_index(start_pos);
            let mut i = 0;
            while i < self.n {
                s.x[start_pos as usize] = self.x[i as usize];
                start_pos += 1;
                if start_pos >= s.n {
                    if wrap {
                        start_pos = 0;
                    } else {
                        i = self.n;
                    }
                }
                i += 1;
            }
        }
    }

    /// `operator=`: this signal becomes a copy of `s`.
    pub fn assign(&mut self, s: &TemplateSignal<T>) {
        self.reset(s.n);
        self.x.copy_from_slice(&s.x);
    }
}

/// This signal is added value by value with `s`; its length becomes at least that of `s`.
impl<T: SignalElement> AddAssign<&TemplateSignal<T>> for TemplateSignal<T> {
    fn add_assign(&mut self, s: &TemplateSignal<T>) {
        self.set_min_length(s.n);
        for i in 0..s.x.len() {
            self.x[i] = self.x[i].add_to(s.x[i]);
        }
    }
}

/// This signal is multiplied value by value with `s`; its length becomes at least that of `s`.
impl<T: SignalElement> MulAssign<&TemplateSignal<T>> for TemplateSignal<T> {
    fn mul_assign(&mut self, s: &TemplateSignal<T>) {
        self.set_min_length(s.n);
        for i in 0..s.x.len() {
            self.x[i] = self.x[i].mul_by(s.x[i]);
        }
    }
}

/// All values are multiplied by `factor`.
impl<T: SignalElement> MulAssign<f64> for TemplateSignal<T> {
    fn mul_assign(&mut self, factor: f64) {
        for v in self.x.iter_mut() {
            *v = v.scaled(factor);
        }
    }
}

// ----------------------------------------------------------------------------
// Signals with complex values.
// ----------------------------------------------------------------------------

/// A signal of complex values, kept as real and imaginary parts. As with `TemplateSignal`, `N`
/// may be negative; `re` and `im` always hold `max(N, 0)` values.
#[derive(Clone, Debug, Default)]
pub struct ComplexSignal {
    n: i32,
    /// Real parts.
    pub re: Vec<f64>,
    /// Imaginary parts.
    pub im: Vec<f64>,
}

impl ComplexSignal {
    pub fn new(length: i32) -> Self {
        let mut s = Self { n: 0, re: Vec::new(), im: Vec::new() };
        if length > 0 {
            s.reset(length);
        }
        s
    }

    /// Length of the signal (`N`).
    pub fn n(&self) -> i32 {
        self.n
    }

    /// Resets the signal to a new length and fills it with zeros.
    pub fn reset(&mut self, length: i32) {
        if self.n != length {
            self.n = length;
            let len = length.max(0) as usize;
            self.re = vec![0.0; len];
            self.im = vec![0.0; len];
        }
        if self.n > 0 {
            self.set_zero();
        }
    }

    /// Clears the signal.
    pub fn dispose(&mut self) {
        self.re = Vec::new();
        self.im = Vec::new();
        self.n = 0;
    }

    /// Sets all values to zero.
    pub fn set_zero(&mut self) {
        for i in 0..self.re.len() {
            self.im[i] = 0.0;
            self.re[i] = 0.0;
        }
    }

    /// See `TemplateSignal::set_new_length`, with the same C++ fault (a double free when the
    /// signal was not empty) and the same remedy.
    pub fn set_new_length(&mut self, new_length: i32) {
        if new_length != self.n {
            let copy_n = self.n;
            let copy_re = std::mem::take(&mut self.re);
            let copy_im = std::mem::take(&mut self.im);
            self.reset(new_length);

            let length = new_length.min(copy_n).max(0) as usize;
            self.re[..length].copy_from_slice(&copy_re[..length]);
            self.im[..length].copy_from_slice(&copy_im[..length]);
        }
    }

    /// See `TemplateSignal::set_min_length`.
    pub fn set_min_length(&mut self, min_length: i32) {
        if self.n < min_length {
            self.set_new_length(min_length);
        }
    }

    /// See `TemplateSignal::limit_index`.
    pub fn limit_index(&self, index: i32) -> i32 {
        let n = self.n;
        if n > 0 {
            if index < 0 {
                n.wrapping_sub(index.wrapping_neg() % n)
            } else {
                index % n
            }
        } else {
            index
        }
    }

    /// Sets a value (`setValue(int, ComplexValue)`).
    pub fn set_value(&mut self, pos: i32, value: ComplexValue) {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            self.re[pos] = value.real();
            self.im[pos] = value.imag();
        }
    }

    /// Sets a value (`setValue(int, double, double)`).
    pub fn set_value_parts(&mut self, pos: i32, new_re: f64, new_im: f64) {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            self.re[pos] = new_re;
            self.im[pos] = new_im;
        }
    }

    pub fn get_value(&self, pos: i32) -> ComplexValue {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            return ComplexValue::new(self.re[pos], self.im[pos]);
        }
        ComplexValue::new(0.0, 0.0)
    }

    pub fn get_magnitude(&self, pos: i32) -> f64 {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            return (self.re[pos] * self.re[pos] + self.im[pos] * self.im[pos]).sqrt();
        }
        0.0
    }

    pub fn get_phase(&self, pos: i32) -> f64 {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            return self.im[pos].atan2(self.re[pos]);
        }
        0.0
    }

    pub fn get_real_part(&self, pos: i32) -> f64 {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            return self.re[pos];
        }
        0.0
    }

    pub fn get_imaginary_part(&self, pos: i32) -> f64 {
        if self.n > 0 {
            let pos = self.limit_index(pos) as usize;
            return self.im[pos];
        }
        0.0
    }

    /// `operator=`: this signal becomes a copy of `s`.
    pub fn assign(&mut self, s: &ComplexSignal) {
        self.reset(s.n);
        self.re.copy_from_slice(&s.re);
        self.im.copy_from_slice(&s.im);
    }
}

impl AddAssign<&ComplexSignal> for ComplexSignal {
    fn add_assign(&mut self, s: &ComplexSignal) {
        self.set_min_length(s.n);
        for i in 0..s.re.len() {
            self.re[i] += s.re[i];
            self.im[i] += s.im[i];
        }
    }
}

/// Multiplies value by value as complex numbers (plainly, not with the rules of `ComplexValue`).
impl MulAssign<&ComplexSignal> for ComplexSignal {
    fn mul_assign(&mut self, s: &ComplexSignal) {
        self.set_min_length(s.n);
        for i in 0..s.re.len() {
            let new_re = self.re[i] * s.re[i] - self.im[i] * s.im[i];
            let new_im = self.re[i] * s.im[i] + self.im[i] * s.re[i];
            self.re[i] = new_re;
            self.im[i] = new_im;
        }
    }
}

/// Multiplies with a real factor.
impl MulAssign<f64> for ComplexSignal {
    fn mul_assign(&mut self, factor: f64) {
        for i in 0..self.re.len() {
            self.re[i] *= factor;
            self.im[i] *= factor;
        }
    }
}
