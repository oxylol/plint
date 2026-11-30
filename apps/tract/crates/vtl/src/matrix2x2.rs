// Port of Matrix2x2.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// The header's `typedef std::complex<double> ComplexValue` is ported here as far as Matrix2x2
// uses it: +, -, unary -, and * as GCC computes it (the product, and libgcc's __muldc3 when
// both parts come out NaN, so infinities are recovered as in the C++).

use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComplexValue {
    pub re: f64,
    pub im: f64,
}

impl ComplexValue {
    pub fn new(re: f64, im: f64) -> Self {
        ComplexValue { re, im }
    }

    pub fn real(&self) -> f64 {
        self.re
    }

    pub fn imag(&self) -> f64 {
        self.im
    }
}

impl Add for ComplexValue {
    type Output = ComplexValue;
    fn add(self, y: ComplexValue) -> ComplexValue {
        ComplexValue::new(self.re + y.re, self.im + y.im)
    }
}

impl AddAssign for ComplexValue {
    fn add_assign(&mut self, y: ComplexValue) {
        self.re += y.re;
        self.im += y.im;
    }
}

impl Sub for ComplexValue {
    type Output = ComplexValue;
    fn sub(self, y: ComplexValue) -> ComplexValue {
        ComplexValue::new(self.re - y.re, self.im - y.im)
    }
}

impl SubAssign for ComplexValue {
    fn sub_assign(&mut self, y: ComplexValue) {
        self.re -= y.re;
        self.im -= y.im;
    }
}

impl Neg for ComplexValue {
    type Output = ComplexValue;
    fn neg(self) -> ComplexValue {
        ComplexValue::new(-self.re, -self.im)
    }
}

/// libgcc's __muldc3 (C99 Annex G), which GCC calls when the plain product is NaN + i NaN.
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
            // z is infinite: "box" the infinity and change NaNs in the other factor to 0.
            a = (if a.is_infinite() { 1.0f64 } else { 0.0 }).copysign(a);
            b = (if b.is_infinite() { 1.0f64 } else { 0.0 }).copysign(b);
            if c.is_nan() {
                c = 0.0f64.copysign(c);
            }
            if d.is_nan() {
                d = 0.0f64.copysign(d);
            }
            recalc = true;
        }
        if c.is_infinite() || d.is_infinite() {
            // w is infinite: "box" the infinity and change NaNs in the other factor to 0.
            c = (if c.is_infinite() { 1.0f64 } else { 0.0 }).copysign(c);
            d = (if d.is_infinite() { 1.0f64 } else { 0.0 }).copysign(d);
            if a.is_nan() {
                a = 0.0f64.copysign(a);
            }
            if b.is_nan() {
                b = 0.0f64.copysign(b);
            }
            recalc = true;
        }
        if !recalc && (ac.is_infinite() || bd.is_infinite() || ad.is_infinite() || bc.is_infinite()) {
            // Recover infinities from overflow by changing NaNs to 0.
            if a.is_nan() {
                a = 0.0f64.copysign(a);
            }
            if b.is_nan() {
                b = 0.0f64.copysign(b);
            }
            if c.is_nan() {
                c = 0.0f64.copysign(c);
            }
            if d.is_nan() {
                d = 0.0f64.copysign(d);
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

impl Mul for ComplexValue {
    type Output = ComplexValue;
    fn mul(self, y: ComplexValue) -> ComplexValue {
        let (a, b, c, d) = (self.re, self.im, y.re, y.im);
        let x = a * c - b * d;
        let yy = a * d + b * c;
        if x.is_nan() && yy.is_nan() {
            return muldc3(a, b, c, d);
        }
        ComplexValue::new(x, yy)
    }
}

impl MulAssign for ComplexValue {
    fn mul_assign(&mut self, y: ComplexValue) {
        *self = *self * y;
    }
}

// ****************************************************************************
// 2 x 2 matrices with complex numbers.
// ****************************************************************************

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix2x2 {
    pub a: ComplexValue,
    pub b: ComplexValue,
    pub c: ComplexValue,
    pub d: ComplexValue,
}

impl Matrix2x2 {
    pub fn new(a: ComplexValue, b: ComplexValue, c: ComplexValue, d: ComplexValue) -> Self {
        Matrix2x2 { a, b, c, d }
    }

    pub fn unit_matrix(&mut self) {
        self.a = ComplexValue::new(1.0, 0.0);
        self.b = ComplexValue::new(0.0, 0.0);
        self.c = ComplexValue::new(0.0, 0.0);
        self.d = ComplexValue::new(1.0, 0.0);
    }

    /// Inverts the matrix. A requirement is that the determinant = 1 !!
    pub fn invert(&mut self) {
        std::mem::swap(&mut self.a, &mut self.d);
        self.b = -self.b;
        self.c = -self.c;
    }
}

impl AddAssign for Matrix2x2 {
    fn add_assign(&mut self, x: Matrix2x2) {
        self.a += x.a;
        self.b += x.b;
        self.c += x.c;
        self.d += x.d;
    }
}

impl Add for Matrix2x2 {
    type Output = Matrix2x2;
    fn add(self, y: Matrix2x2) -> Matrix2x2 {
        let mut z = self;
        z += y;
        z
    }
}

impl MulAssign for Matrix2x2 {
    fn mul_assign(&mut self, x: Matrix2x2) {
        let a = self.a * x.a + self.b * x.c;
        let b = self.a * x.b + self.b * x.d;
        let c = self.c * x.a + self.d * x.c;
        let d = self.c * x.b + self.d * x.d;

        self.a = a;
        self.b = b;
        self.c = c;
        self.d = d;
    }
}

impl Mul for Matrix2x2 {
    type Output = Matrix2x2;
    fn mul(self, y: Matrix2x2) -> Matrix2x2 {
        let mut z = self;
        z *= y;
        z
    }
}
