// Port of Matrix2x2.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// The header's `typedef std::complex<double> ComplexValue` is `signal::ComplexValue`.

use std::ops::{Add, AddAssign, Mul, MulAssign};

// One complex type for the whole port: std::complex<double> as GCC computes it.
pub use crate::signal::ComplexValue;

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
