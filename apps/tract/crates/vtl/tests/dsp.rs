// Checks the dsp part (Signal.cpp, Dsp.cpp, IirFilter.cpp) against VocalTractLab's C++ through the
// oracle reference/oracle/dsp.cpp. Each test writes its cases (a fixed seed plus edge cases) to a
// file, runs the oracle on it and its port on the same cases, and asks for every number to the
// last bit (tolerance 0). The only thing checked without the C++ is set_new_length on a signal
// that is not empty, which the C++ cannot do (see the last test).

mod common;

use common::{assert_close, numbers, oracle, scratch};
use std::fmt::Write as _;
use vtl::dsp::*;
use vtl::iir::*;
use vtl::signal::*;

// ----------------------------------------------------------------------------
// Helpers.
// ----------------------------------------------------------------------------

/// The inputs' generator (splitmix64), seeded per test.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform in lo..=hi.
    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi as i64 - lo as i64 + 1) as u64;
        (lo as i64 + (self.next() % span) as i64) as i32
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.next() % v.len() as u64) as usize]
    }

    /// Any size and sign, now and then a special value.
    fn wild(&mut self) -> f64 {
        if self.chance(0.15) {
            return self.pick(&SPECIAL);
        }
        let mag = 10f64.powf(self.range(-320.0, 308.0));
        if self.chance(0.5) {
            -mag
        } else {
            mag
        }
    }

    /// Mostly ordinary values, sometimes wild ones.
    fn value(&mut self) -> f64 {
        match self.int(0, 9) {
            0 => self.wild(),
            1 => self.range(-1e6, 1e6),
            2 => self.int(-5, 5) as f64,
            _ => self.range(-10.0, 10.0),
        }
    }
}

const SPECIAL: [f64; 13] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    f64::MAX,
    -f64::MAX,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    5e-324,
    -5e-324,
];

/// An oracle input file: numbers as text that strtod reads back to the same bits.
#[derive(Default)]
struct Input(String);

impl Input {
    fn f(&mut self, v: f64) -> f64 {
        write!(self.0, "{v:e} ").unwrap();
        v
    }

    fn i(&mut self, v: i32) -> i32 {
        write!(self.0, "{v} ").unwrap();
        v
    }

    fn b(&mut self, v: bool) -> bool {
        self.i(v as i32);
        v
    }

    fn nl(&mut self) {
        self.0.push('\n');
    }
}

/// What the port computes, in the order the oracle prints it.
#[derive(Default)]
struct Out(Vec<f64>);

impl Out {
    fn f(&mut self, v: f64) {
        self.0.push(v);
    }

    fn c(&mut self, z: ComplexValue) {
        self.0.push(z.re);
        self.0.push(z.im);
    }

    fn cs(&mut self, s: &ComplexSignal) {
        self.f(s.n() as f64);
        for i in 0..s.re.len() {
            self.f(s.re[i]);
            self.f(s.im[i]);
        }
    }

    fn rs<T: Elem>(&mut self, s: &TemplateSignal<T>) {
        self.f(s.n() as f64);
        for &v in &s.x {
            self.f(v.out());
        }
    }
}

/// Runs oracle command `cmd` on `input` and asks `got` to equal what it prints, to the last bit.
fn compare(test: &str, cmd: &str, input: &Input, got: &[f64]) {
    let path = scratch("dsp").join(format!("{test}.txt"));
    std::fs::write(&path, &input.0).unwrap();
    let want = numbers(&oracle("dsp", &[cmd, path.to_str().unwrap()]));
    assert_close(test, got, &want, 0.0);
    eprintln!("{test}: {} numbers, all to the last bit", got.len());
}

/// Signal values as the oracle reads them: (int) first for the integer signals.
trait Elem: SignalElement {
    fn from_input(v: f64) -> Self;
    fn out(self) -> f64;
    fn random(r: &mut Rng) -> f64;
    fn factor(r: &mut Rng) -> f64;
}

impl Elem for f64 {
    fn from_input(v: f64) -> f64 {
        v
    }
    fn out(self) -> f64 {
        self
    }
    fn random(r: &mut Rng) -> f64 {
        r.value()
    }
    fn factor(r: &mut Rng) -> f64 {
        if r.chance(0.2) {
            r.wild()
        } else {
            r.range(-3.0, 3.0)
        }
    }
}

/// Factors for the integer signals: mostly in range, sometimes beyond 16 or 32 bits, or NaN, where
/// the C++ conversion keeps the low bits of cvttsd2si's result.
fn integer_factor(r: &mut Rng) -> f64 {
    match r.int(0, 9) {
        0 => r.pick(&[1e5, -1e5, 3e9, -3e9, 1e12, f64::NAN, f64::INFINITY]),
        1 => r.range(-1e4, 1e4),
        _ => r.range(-3.0, 3.0),
    }
}

impl Elem for i16 {
    fn from_input(v: f64) -> i16 {
        (v as i32) as i16
    }
    fn out(self) -> f64 {
        self as f64
    }
    fn random(r: &mut Rng) -> f64 {
        r.int(-32768, 32767) as f64
    }
    fn factor(r: &mut Rng) -> f64 {
        integer_factor(r)
    }
}

impl Elem for i32 {
    fn from_input(v: f64) -> i32 {
        v as i32
    }
    fn out(self) -> f64 {
        self as f64
    }
    fn random(r: &mut Rng) -> f64 {
        if r.chance(0.5) {
            r.int(-1000, 1000) as f64
        } else {
            r.int(i32::MIN + 1, i32::MAX) as f64
        }
    }
    fn factor(r: &mut Rng) -> f64 {
        integer_factor(r)
    }
}

fn two<T>(s: &mut [T; 2], slot: usize) -> (&mut T, &mut T) {
    let (x, y) = s.split_at_mut(1);
    if slot == 0 {
        (&mut x[0], &mut y[0])
    } else {
        (&mut y[0], &mut x[0])
    }
}

/// A position the C++ can use on a signal of length n: not a negative multiple of n, which
/// limitIndex turns into n, one past the end (see signal.rs).
fn position(r: &mut Rng, n: i32) -> i32 {
    loop {
        let p = if r.chance(0.1) {
            r.int(-2_000_000_000, 2_000_000_000)
        } else {
            r.int(-3 * n.max(1) - 5, 3 * n.max(1) + 5)
        };
        if n <= 0 || p >= 0 || p % n != 0 {
            return p;
        }
    }
}

fn random_complex_signal(r: &mut Rng, n: i32) -> ComplexSignal {
    let mut s = ComplexSignal::new(n);
    for i in 0..s.re.len() {
        s.re[i] = r.range(-1.0, 1.0);
        s.im[i] = r.range(-1.0, 1.0);
    }
    s
}

fn write_complex_signal(inp: &mut Input, s: &ComplexSignal) {
    inp.i(s.n());
    for i in 0..s.re.len() {
        inp.f(s.re[i]);
        inp.f(s.im[i]);
    }
}

fn write_signal(inp: &mut Input, s: &Signal) {
    inp.i(s.n());
    for &v in &s.x {
        inp.f(v);
    }
}

// ----------------------------------------------------------------------------
// Signal, Signal16, Signal32, ComplexSignal.
// ----------------------------------------------------------------------------

fn real_op<T: Elem>(r: &mut Rng, inp: &mut Input, out: &mut Out, s: &mut [TemplateSignal<T>; 2], kind: i32) {
    let slot = r.int(0, 1) as usize;
    let (a, b) = two(s, slot);
    let n = a.n();
    let code = r.pick(&[0, 1, 2, 3, 4, 5, 5, 5, 6, 6, 6, 7, 8, 8, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 16]);
    // Skip what the C++ cannot run (see signal.rs).
    if (code == 7 && n < 1) || ((code == 10 || code == 11) && !(n >= b.n() || n == 0)) {
        return;
    }
    inp.i(code);
    inp.i(kind);
    inp.i(slot as i32);
    match code {
        0 => {
            let len = inp.i(r.int(-3, 40));
            a.reset(len);
        }
        1 => a.set_zero(),
        2 => {
            // C++: only from an empty signal (to a length >= 0), or to the same length.
            let len = inp.i(if n == 0 { r.int(0, 30) } else { n });
            a.set_new_length(len);
        }
        3 => {
            let len = inp.i(if n == 0 { r.int(-3, 30) } else { r.int(n - 10, n) });
            a.set_min_length(len);
        }
        4 => {
            let m = n.max(1);
            let idx = inp.i(if r.chance(0.2) { r.int(-1_000_000_000, 1_000_000_000) } else { r.int(-3 * m - 5, 3 * m + 5) });
            out.f(a.limit_index(idx) as f64);
        }
        5 => {
            let pos = inp.i(position(r, n));
            let v = inp.f(T::random(r));
            a.set_value(pos, T::from_input(v));
        }
        6 => {
            let pos = inp.i(position(r, n));
            out.f(a.get_value(pos).out());
        }
        7 => {
            let (min, max) = a.get_min_max();
            out.f(min.out());
            out.f(max.out());
        }
        8 => {
            let start = inp.i(position(r, b.n()));
            let wrap = inp.b(r.chance(0.5));
            a.write_to(b, start, wrap);
        }
        9 => a.assign(b),
        10 => *a += &*b,
        11 => *a *= &*b,
        12 => {
            let factor = inp.f(T::factor(r));
            *a *= factor;
        }
        13 => out.rs(a),
        14 => {
            let cnt = inp.i(r.int(0, n.max(0)));
            for i in 0..cnt as usize {
                let v = inp.f(T::random(r));
                a.x[i] = T::from_input(v);
            }
        }
        15 => {
            let len = inp.i(r.int(-3, 30));
            *a = TemplateSignal::new(len);
        }
        16 => a.dispose(),
        _ => unreachable!(),
    }
    inp.nl();
}

fn complex_op(r: &mut Rng, inp: &mut Input, out: &mut Out, s: &mut [ComplexSignal; 2]) {
    let slot = r.int(0, 1) as usize;
    let (a, b) = two(s, slot);
    let n = a.n();
    let code = r.pick(&[0, 1, 2, 3, 4, 5, 5, 6, 6, 6, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 16, 17, 17]);
    if (code == 10 || code == 11) && !(n >= b.n() || n == 0) {
        return;
    }
    inp.i(code);
    inp.i(3);
    inp.i(slot as i32);
    match code {
        0 => {
            let len = inp.i(r.int(-3, 40));
            a.reset(len);
        }
        1 => a.set_zero(),
        2 => {
            let len = inp.i(if n == 0 { r.int(0, 30) } else { n });
            a.set_new_length(len);
        }
        3 => {
            let len = inp.i(if n == 0 { r.int(-3, 30) } else { r.int(n - 10, n) });
            a.set_min_length(len);
        }
        4 => {
            let m = n.max(1);
            let idx = inp.i(if r.chance(0.2) { r.int(-1_000_000_000, 1_000_000_000) } else { r.int(-3 * m - 5, 3 * m + 5) });
            out.f(a.limit_index(idx) as f64);
        }
        5 | 17 => {
            let pos = inp.i(position(r, n));
            let re = inp.f(r.value());
            let im = inp.f(r.value());
            if code == 5 {
                a.set_value_parts(pos, re, im);
            } else {
                a.set_value(pos, ComplexValue::new(re, im));
            }
        }
        6 => {
            let pos = inp.i(position(r, n));
            out.c(a.get_value(pos));
            out.f(a.get_magnitude(pos));
            out.f(a.get_phase(pos));
            out.f(a.get_real_part(pos));
            out.f(a.get_imaginary_part(pos));
        }
        9 => a.assign(b),
        10 => *a += &*b,
        11 => *a *= &*b,
        12 => {
            let factor = inp.f(f64::factor(r));
            *a *= factor;
        }
        13 => out.cs(a),
        14 => {
            let cnt = inp.i(r.int(0, n.max(0)));
            for i in 0..cnt as usize {
                a.re[i] = inp.f(r.value());
                a.im[i] = inp.f(r.value());
            }
        }
        15 => {
            let len = inp.i(r.int(-3, 30));
            *a = ComplexSignal::new(len);
        }
        16 => a.dispose(),
        _ => unreachable!(),
    }
    inp.nl();
}

#[test]
fn signal_operations() {
    let mut r = Rng::new(0x5167_4a1);
    let mut inp = Input::default();
    let mut out = Out::default();
    let mut s64: [Signal; 2] = Default::default();
    let mut s16: [Signal16; 2] = Default::default();
    let mut s32: [Signal32; 2] = Default::default();
    let mut sc: [ComplexSignal; 2] = Default::default();
    for _ in 0..12000 {
        match r.int(0, 3) {
            0 => real_op(&mut r, &mut inp, &mut out, &mut s64, 0),
            1 => real_op(&mut r, &mut inp, &mut out, &mut s16, 1),
            2 => real_op(&mut r, &mut inp, &mut out, &mut s32, 2),
            _ => complex_op(&mut r, &mut inp, &mut out, &mut sc),
        }
    }
    compare("signal_operations", "signal", &inp, &out.0);
}

/// set_new_length on a signal that is not empty keeps its values. The C++ aborts there (a double
/// free, see signal.rs), so this is checked against what its comment says, not against the C++.
#[test]
fn set_new_length_keeps_values() {
    let mut r = Rng::new(77);
    for _ in 0..200 {
        let n0 = r.int(1, 40);
        let n1 = r.int(-2, 60);
        let vals: Vec<f64> = (0..n0).map(|_| r.range(-1.0, 1.0)).collect();
        let keep = n1.min(n0).max(0) as usize;

        let mut s = Signal::new(n0);
        s.x.copy_from_slice(&vals);
        s.set_new_length(n1);
        assert_eq!(s.n(), n1);
        assert_eq!(s.x.len(), n1.max(0) as usize);
        assert_eq!(&s.x[..keep], &vals[..keep]);
        assert!(s.x[keep..].iter().all(|&v| v == 0.0));

        let mut c = ComplexSignal::new(n0);
        c.re.copy_from_slice(&vals);
        c.im.iter_mut().zip(&vals).for_each(|(d, v)| *d = -v);
        c.set_min_length(n1);
        let n = n0.max(n1);
        assert_eq!(c.n(), n);
        assert_eq!(&c.re[..n0 as usize], &vals[..]);
        assert!(c.im[..n0 as usize].iter().zip(&vals).all(|(a, b)| *a == -b));
        assert!(c.re[n0 as usize..].iter().chain(&c.im[n0 as usize..]).all(|&v| v == 0.0));
    }
}

// ----------------------------------------------------------------------------
// Fourier transforms.
// ----------------------------------------------------------------------------

#[test]
fn fft() {
    let mut r = Rng::new(0xff7);
    let mut inp = Input::default();
    let mut out = Out::default();
    for kind in 0..4 {
        let first = if kind >= 2 { 1 } else { 0 };
        for e in first..=13 {
            for normalize in [false, true] {
                for extra in [0, 3] {
                    let n = (1 << e) + extra;
                    let mut s = random_complex_signal(&mut r, n);
                    if r.chance(0.2) {
                        let scale = r.pick(&[1e-200, 1e-8, 1e8, 1e200]);
                        s *= scale;
                    }
                    inp.i(kind);
                    inp.i(e);
                    inp.b(normalize);
                    write_complex_signal(&mut inp, &s);
                    inp.nl();
                    match kind {
                        0 => complex_fft(&mut s, e, normalize),
                        1 => complex_ifft(&mut s, e, normalize),
                        2 => real_fft(&mut s, e, normalize),
                        _ => real_ifft(&mut s, e, normalize),
                    }
                    out.cs(&s);
                }
            }
        }
        // From an empty signal, which the transform makes long enough.
        let e = 4;
        let mut s = ComplexSignal::new(0);
        inp.i(kind);
        inp.i(e);
        inp.b(true);
        write_complex_signal(&mut inp, &s);
        inp.nl();
        match kind {
            0 => complex_fft(&mut s, e, true),
            1 => complex_ifft(&mut s, e, true),
            2 => real_fft(&mut s, e, true),
            _ => real_ifft(&mut s, e, true),
        }
        out.cs(&s);
    }
    compare("fft", "fft", &inp, &out.0);
}

#[test]
fn dft() {
    let mut r = Rng::new(0xdf7);
    let mut inp = Input::default();
    let mut out = Out::default();
    let mut lengths: Vec<i32> = (-1..=34).collect();
    lengths.extend([63, 64, 100, 127, 256, 301]);
    for &length in &lengths {
        for kind in 0..4 {
            for normalize in [false, true] {
                inp.i(kind);
                inp.i(length);
                inp.b(normalize);
                let l = length.max(0);
                // Inputs at least as long as the transform asks for, or empty (made long enough).
                let na = if r.chance(0.1) {
                    0
                } else {
                    match kind {
                        1 => l / 2 + 1 + r.int(0, 2),
                        _ => l + r.int(0, 2),
                    }
                };
                let nb = if r.chance(0.3) {
                    0
                } else {
                    match kind {
                        0 => l / 2 + 1 + r.int(0, 2),
                        1 => l + r.int(0, 2),
                        _ => r.int(0, l + 2),
                    }
                };
                match kind {
                    0 => {
                        let mut a = Signal::new(na);
                        a.x.iter_mut().for_each(|v| *v = r.range(-1.0, 1.0));
                        let mut b = random_complex_signal(&mut r, nb);
                        write_signal(&mut inp, &a);
                        write_complex_signal(&mut inp, &b);
                        real_dft(&mut a, &mut b, length, normalize);
                        out.rs(&a);
                        out.cs(&b);
                    }
                    1 => {
                        let mut a = random_complex_signal(&mut r, na);
                        let mut b = Signal::new(nb);
                        b.x.iter_mut().for_each(|v| *v = r.range(-1.0, 1.0));
                        write_complex_signal(&mut inp, &a);
                        write_signal(&mut inp, &b);
                        real_idft(&mut a, &mut b, length, normalize);
                        out.cs(&a);
                        out.rs(&b);
                    }
                    _ => {
                        let mut a = random_complex_signal(&mut r, na);
                        let mut b = random_complex_signal(&mut r, nb);
                        write_complex_signal(&mut inp, &a);
                        write_complex_signal(&mut inp, &b);
                        if kind == 2 {
                            complex_dft(&mut a, &mut b, length, normalize);
                        } else {
                            complex_idft(&mut a, &mut b, length, normalize);
                        }
                        out.cs(&a);
                        out.cs(&b);
                    }
                }
                inp.nl();
            }
        }
    }
    compare("dft", "dft", &inp, &out.0);
}

#[test]
fn windows() {
    use WindowType::*;
    let types = [
        RectangularWindow,
        HammingWindow,
        RightHalfOfHammingWindow,
        LeftHalfOfHammingWindow,
        RightHalfOfHannWindow,
        GaussWindow,
    ];
    let mut lengths: Vec<i32> = (-1..=40).collect();
    lengths.extend([63, 64, 100, 255, 256, 511, 512, 1000, 1023, 1024, 1025, 2048, 4096, 44100]);
    let mut inp = Input::default();
    let mut out = Out::default();
    for (code, &t) in types.iter().enumerate() {
        for &length in &lengths {
            inp.i(code as i32);
            inp.i(length);
            inp.nl();
            let mut w = Signal::new(3);
            get_window(&mut w, length, t);
            out.rs(&w);
        }
    }
    compare("windows", "window", &inp, &out.0);
}

// ----------------------------------------------------------------------------
// The rest of Dsp.cpp.
// ----------------------------------------------------------------------------

#[test]
fn modulo_scales_frame_exponent() {
    let mut r = Rng::new(0x3157);
    let mut inp = Input::default();
    let mut out = Out::default();

    // modulo, including y < 1 and negative multiples of y.
    for _ in 0..3000 {
        let y = if r.chance(0.1) { r.int(-3, 0) } else { r.int(1, 40) };
        let x = match r.int(0, 4) {
            0 => r.int(-1_000_000_000, 1_000_000_000),
            1 => -y.max(1) * r.int(0, 5),
            _ => r.int(-150, 150),
        };
        inp.i(0);
        inp.i(x);
        inp.i(y);
        inp.nl();
        out.f(modulo(x, y) as f64);
    }

    // The scales, over frequencies, Bark and Mel values, semitones and special values.
    let mut values: Vec<f64> = SPECIAL.to_vec();
    values.extend([26.28, -0.53, 0.5, 0.999, 1.0, 1.0001, 2.0, 440.0, 1960.0, -1960.0, 2628.0]);
    for _ in 0..2000 {
        values.push(match r.int(0, 4) {
            0 => r.range(0.0, 25.0),
            1 => r.range(0.0, 2500.0),
            2 => r.range(-120.0, 200.0),
            3 => r.wild(),
            _ => r.range(0.0, 22050.0),
        });
    }
    for &v in &values {
        inp.i(1);
        inp.f(v);
        inp.nl();
        out.f(hz_to_bark(v));
        out.f(bark_to_hz(v));
        out.f(hz_to_mel(v));
        out.f(mel_to_hz(v));
        out.f(hertz_to_semitones(v));
        out.f(semitones_to_hertz(v));
    }

    // getFrameLengthExponent.
    let mut lengths: Vec<i32> = (-2..=1100).collect();
    for e in 1..=29 {
        lengths.extend([(1 << e) - 1, 1 << e, (1 << e) + 1]);
    }
    for &n in &lengths {
        inp.i(2);
        inp.i(n);
        inp.nl();
        out.f(get_frame_length_exponent(n) as f64);
    }
    compare("modulo_scales_frame_exponent", "misc", &inp, &out.0);
}

#[test]
fn signal_energy() {
    let mut r = Rng::new(0xe4e);
    let mut inp = Input::default();
    let mut out = Out::default();
    for case in 0..400 {
        let kind = case % 2;
        let n = r.int(1, 60);
        inp.i(kind);
        inp.i(n);
        let mut s = Signal::new(n);
        let mut s16 = Signal16::new(n);
        for i in 0..n as usize {
            if kind == 0 {
                s.x[i] = inp.f(r.value());
            } else {
                s16.x[i] = (inp.f(r.int(-32768, 32767) as f64) as i32) as i16;
            }
        }
        let q = inp.i(20);
        for _ in 0..q {
            // From -(n-1) on: a position that is a negative multiple of n would read past the end.
            let start = inp.i(r.int(-(n - 1), 3 * n));
            let num = inp.i(r.int(-2, 3 * n));
            if kind == 0 {
                out.f(get_signal_energy(&s, start, num));
                out.f(get_mean_signal_power(&s, start, num));
            } else {
                out.f(get_signal_energy_16(&s16, start, num));
            }
        }
        inp.nl();
    }
    compare("signal_energy", "energy", &inp, &out.0);
}

#[test]
fn polar_and_negative_frequencies() {
    let mut r = Rng::new(0x9014);
    let mut inp = Input::default();
    let mut out = Out::default();
    for _ in 0..500 {
        let (n, length) = if r.chance(0.1) {
            (0, r.int(-1, 12))
        } else {
            let n = r.int(1, 60);
            (n, r.int(-1, n))
        };
        let mut s = ComplexSignal::new(n);
        for i in 0..s.re.len() {
            s.re[i] = if r.chance(0.1) { r.pick(&SPECIAL) } else { r.range(-5.0, 5.0) };
            s.im[i] = if r.chance(0.1) { r.pick(&SPECIAL) } else { r.range(-5.0, 5.0) };
        }
        inp.i(length);
        write_complex_signal(&mut inp, &s);
        inp.nl();
        let mut c = s.clone();
        rectangular_to_polar(&mut s, length);
        out.cs(&s);
        polar_to_rectangular(&mut s, length);
        out.cs(&s);
        generate_negative_frequencies(&mut c);
        out.cs(&c);
    }
    compare("polar_and_negative_frequencies", "polar", &inp, &out.0);
}

/// A signal for linear prediction: a few decaying sinusoids in noise, plain noise, or zeros.
fn lpc_signal(r: &mut Rng, n: usize) -> Vec<f64> {
    match r.int(0, 5) {
        0 => vec![0.0; n],
        1 => (0..n).map(|_| r.range(-1.0, 1.0)).collect(),
        _ => {
            let parts: Vec<(f64, f64, f64)> =
                (0..r.int(1, 5)).map(|_| (r.range(0.01, 0.5), r.range(0.1, 1.0), r.range(0.0, 0.02))).collect();
            let noise = r.range(0.0, 0.1);
            (0..n)
                .map(|i| {
                    let t = i as f64;
                    let mut v = 0.0;
                    for &(f, a, d) in &parts {
                        v += a * (2.0 * std::f64::consts::PI * f * t).sin() * (-d * t).exp();
                    }
                    v + noise * r.range(-1.0, 1.0)
                })
                .collect()
        }
    }
}

#[test]
fn lpc() {
    let mut r = Rng::new(0x19c);
    let mut inp = Input::default();
    let mut out = Out::default();
    for case in 0..300 {
        let num = match case % 10 {
            0 => r.int(0, 3),
            1 => 500,
            _ => r.int(4, 200),
        };
        let signal = lpc_signal(&mut r, num as usize);
        let order = match case % 25 {
            0 => 255,
            1 => 300,
            _ => r.int(0, 40),
        };
        let residual_too = order <= 255;
        inp.i(num);
        for &v in &signal {
            inp.f(v);
        }
        inp.i(order);
        inp.b(residual_too);
        inp.nl();

        let mut coeff = vec![0.0; 300];
        get_lpc_coefficients(&signal, num, &mut coeff, order);
        for &c in &coeff[..=order.min(255) as usize] {
            out.f(c);
        }
        if residual_too {
            let mut residual = vec![0.0; num as usize];
            let mut predicted = vec![0.0; num as usize];
            let mut poly = vec![0.0; order as usize + 1];
            get_lpc_residual(&signal, &mut residual, num as i64, &coeff, order as i64);
            residual.iter().for_each(|&v| out.f(v));
            predict_signal(&mut predicted, &residual, num as i64, &coeff, order as i64);
            predicted.iter().for_each(|&v| out.f(v));
            lpc_to_polynom_coefficients(&coeff, &mut poly, order as i64);
            poly.iter().for_each(|&v| out.f(v));
        }
    }
    compare("lpc", "lpc", &inp, &out.0);
}

/// A polynomial with a[0] = 1 for the root finders: from linear prediction, random, or a product
/// of known factors. (With a[0] near zero and one quadratic factor the C++ never ends.)
fn monic_polynomial(r: &mut Rng, order: i32) -> Vec<f64> {
    match r.int(0, 2) {
        0 => {
            let signal = lpc_signal(r, 300);
            let mut coeff = vec![0.0; 300];
            get_lpc_coefficients(&signal, 300, &mut coeff, order);
            let mut poly = vec![0.0; order as usize + 1];
            lpc_to_polynom_coefficients(&coeff, &mut poly, order as i64);
            poly
        }
        1 => {
            let mut a: Vec<f64> = (0..=order).map(|_| r.range(-1.5, 1.5)).collect();
            a[0] = 1.0;
            a
        }
        _ => {
            // Product of (x - root) for real roots and (x^2 - 2 Re x + |x|^2) for complex pairs.
            let mut a = vec![1.0];
            let mut left = order;
            while left > 0 {
                let factor: Vec<f64> = if left >= 2 && r.chance(0.6) {
                    let (re, im) = (r.range(-1.0, 1.0), r.range(0.01, 1.0));
                    left -= 2;
                    vec![1.0, -2.0 * re, re * re + im * im]
                } else {
                    left -= 1;
                    vec![1.0, -r.range(-2.0, 2.0)]
                };
                let mut p = vec![0.0; a.len() + factor.len() - 1];
                for (i, &x) in a.iter().enumerate() {
                    for (j, &y) in factor.iter().enumerate() {
                        p[i + j] += x * y;
                    }
                }
                a = p;
            }
            a
        }
    }
}

#[test]
fn polynomial_roots() {
    let mut r = Rng::new(0x2007);
    let mut inp = Input::default();
    let mut out = Out::default();

    // getSquareRoots, including a double root (root == 0) and large values.
    let mut pairs = vec![(2.0, 1.0), (-2.0, 1.0), (0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1e300, 1.0), (1e-300, -1e-300)];
    for _ in 0..1000 {
        pairs.push((r.value(), r.value()));
    }
    for &(beta, gamma) in &pairs {
        inp.i(0);
        inp.f(beta);
        inp.f(gamma);
        inp.nl();
        let (x0, x1) = get_square_roots(beta, gamma);
        out.c(x0);
        out.c(x1);
    }

    // getPolynomValue, with arguments up to overflow, where the complex product's NaN recovery acts.
    for _ in 0..1500 {
        let order = r.int(0, 20);
        let a: Vec<f64> = (0..=order).map(|_| if r.chance(0.05) { r.wild() } else { r.range(-2.0, 2.0) }).collect();
        let x = match r.int(0, 5) {
            0 => ComplexValue::new(r.wild(), r.wild()),
            1 => ComplexValue::new(r.range(-1e20, 1e20), r.range(-1e20, 1e20)),
            _ => ComplexValue::new(r.range(-2.0, 2.0), r.range(-2.0, 2.0)),
        };
        inp.i(1);
        inp.i(order);
        a.iter().for_each(|&v| {
            inp.f(v);
        });
        inp.f(x.re);
        inp.f(x.im);
        inp.nl();
        out.c(get_polynom_value(&a, order as i64, x));
    }

    // getPolynomRoots and getRealPolynomRoots, odd and even orders.
    for case in 0..600 {
        let code = 2 + case % 2;
        let order = if case < 8 { case / 2 } else { r.int(1, 30) };
        let poly = monic_polynomial(&mut r, order);
        inp.i(code);
        inp.i(order);
        poly.iter().for_each(|&v| {
            inp.f(v);
        });
        inp.nl();
        let mut a = poly.clone();
        a.push(0.0);
        let mut n = order;
        if code == 2 {
            let mut roots = vec![ComplexValue::default(); order as usize + 2];
            get_polynom_roots(&mut a, &mut n, &mut roots);
            out.f(n as f64);
            roots[..n as usize].iter().for_each(|&z| out.c(z));
        } else {
            let mut roots = vec![0.0; order as usize + 2];
            let mut num_real = -1;
            get_real_polynom_roots(&mut a, &mut n, &mut roots, &mut num_real);
            out.f(n as f64);
            out.f(num_real as f64);
            roots[..num_real as usize].iter().for_each(|&v| out.f(v));
        }
        a[..=n as usize].iter().for_each(|&v| out.f(v));
    }
    compare("polynomial_roots", "roots", &inp, &out.0);
}

/// std::complex<double> arithmetic: libgcc's __muldc3 and __divdc3 (with their scaling and NaN
/// recovery) and glibc's cexp, cabs, carg.
#[test]
fn complex_arithmetic() {
    let mut r = Rng::new(0xc0c);
    let mut inp = Input::default();
    let mut out = Out::default();
    let part = |r: &mut Rng| match r.int(0, 9) {
        0 | 1 => r.wild(),
        2 => r.pick(&SPECIAL),
        3 => r.range(-1e-300, 1e-300),
        4 => r.int(-3, 3) as f64,
        _ => r.range(-10.0, 10.0),
    };
    for case in 0..6000 {
        let mut a = ComplexValue::new(part(&mut r), part(&mut r));
        let b = ComplexValue::new(part(&mut r), part(&mut r));
        let x = part(&mut r);
        if case % 5 == 0 {
            // Every branch of cexp's real part: below and beyond t = 709, 2t, 3t.
            a.re = r.range(-800.0, 2300.0);
        }
        for v in [a.re, a.im, b.re, b.im, x] {
            inp.f(v);
        }
        inp.nl();
        out.c(a + b);
        out.c(a - b);
        out.c(a * b);
        out.c(a / b);
        out.c(-a);
        out.c(a + x);
        out.c(a - x);
        out.c(a * x);
        out.c(a / x);
        out.c(x + a);
        out.c(x - a);
        out.c(x * a);
        out.c(x / a);
        out.c(a.exp());
        out.f(a.abs());
        out.f(a.arg());
        out.f(a.norm());
        out.c(a.conj());
    }
    compare("complex_arithmetic", "complex", &inp, &out.0);
}

// ----------------------------------------------------------------------------
// IirFilter.
// ----------------------------------------------------------------------------

/// A program for the oracle's two filters, run on the port at the same time.
struct IirProg {
    inp: Input,
    out: Out,
    f: [IirFilter; 2],
}

impl IirProg {
    fn new() -> Self {
        IirProg { inp: Input::default(), out: Out::default(), f: [IirFilter::new(), IirFilter::new()] }
    }

    fn op(&mut self, code: i32, k: usize) {
        self.inp.nl();
        self.inp.i(code);
        self.inp.i(k as i32);
    }

    fn unity(&mut self, k: usize) {
        self.op(0, k);
        self.f[k].create_unity_filter();
    }

    fn lowpass1(&mut self, k: usize, ratio: f64) {
        self.op(1, k);
        self.inp.f(ratio);
        self.f[k].create_single_pole_lowpass(ratio);
    }

    fn highpass1(&mut self, k: usize, ratio: f64) {
        self.op(2, k);
        self.inp.f(ratio);
        self.f[k].create_single_pole_highpass(ratio);
    }

    fn lowpass2(&mut self, k: usize, ratio: f64, q: f64) {
        self.op(3, k);
        self.inp.f(ratio);
        self.inp.f(q);
        self.f[k].create_second_order_lowpass(ratio, q);
    }

    fn chebyshev(&mut self, k: usize, ratio: f64, highpass: bool, poles: i32) {
        self.op(4, k);
        self.inp.f(ratio);
        self.inp.b(highpass);
        self.inp.i(poles);
        self.f[k].create_chebyshev(ratio, highpass, poles);
    }

    fn coefficients(&mut self, k: usize, order: i32, a: &[f64; 33], b: &[f64; 33]) {
        self.op(5, k);
        self.inp.i(order);
        a.iter().chain(b).for_each(|&v| {
            self.inp.f(v);
        });
        self.f[k].set_coefficients(a, b, order);
    }

    fn gain(&mut self, k: usize, g: f64) {
        self.op(6, k);
        self.inp.f(g);
        self.f[k].set_gain(g);
    }

    fn reset(&mut self, k: usize, v: f64) {
        self.op(7, k);
        self.inp.f(v);
        self.f[k].reset_buffers(v);
    }

    fn filter(&mut self, k: usize, xs: &[f64]) {
        self.op(8, k);
        self.inp.i(xs.len() as i32);
        for &x in xs {
            self.inp.f(x);
            let y = self.f[k].get_output_sample(x);
            self.out.f(y);
        }
    }

    fn print(&mut self, k: usize) {
        self.op(9, k);
        let f = &self.f[k];
        self.out.f(f.order as f64);
        f.a.iter().chain(&f.b).for_each(|&v| self.out.f(v));
    }

    fn response(&mut self, k: usize, ratio: f64) {
        self.op(10, k);
        self.inp.f(ratio);
        let h = self.f[k].get_frequency_response(ratio);
        self.out.c(h);
    }

    fn spectrum(&mut self, k: usize, len: i32) {
        self.op(11, k);
        self.inp.i(len);
        let mut s = ComplexSignal::new(5);
        self.f[k].get_frequency_response_spectrum(&mut s, len);
        self.out.cs(&s);
    }

    fn spectrum_f0(&mut self, k: usize, len: i32, sr: i32, f0: f64) {
        self.op(12, k);
        self.inp.i(len);
        self.inp.i(sr);
        self.inp.f(f0);
        let mut s = ComplexSignal::new(5);
        self.f[k].get_frequency_response_spectrum_f0(&mut s, len, sr, f0);
        self.out.cs(&s);
    }

    fn combine(&mut self, k: usize, cascade: bool) {
        self.op(13, k);
        self.inp.b(cascade);
        let other = self.f[1 - k].clone();
        let ok = self.f[k].combine_with_filter(&other, cascade);
        self.out.f(ok as i32 as f64);
    }

    fn state(&mut self, k: usize) {
        self.op(14, k);
        let (pos, input, output) = self.f[k].buffer_state();
        self.out.f(pos as f64);
        input.iter().chain(output).for_each(|&v| self.out.f(v));
    }

    fn fresh(&mut self, k: usize) {
        self.op(15, k);
        self.f[k] = IirFilter::new();
    }

    fn finish(self, test: &str) {
        compare(test, "iir", &self.inp, &self.out.0);
    }
}

fn freq_ratio(r: &mut Rng) -> f64 {
    match r.int(0, 9) {
        0 => r.pick(&[0.0, 0.5, 0.25, -0.1, 0.7, 1e-6, 25.0 / 44100.0, 50.0 / 44100.0, 12000.0 / 44100.0]),
        1 => r.range(0.0, 0.01),
        _ => r.range(0.0001, 0.49),
    }
}

fn quality(r: &mut Rng) -> f64 {
    match r.int(0, 5) {
        0 => r.pick(&[0.0, 1.0 / 2f64.sqrt(), -1.0, 1e-9, 100.0]),
        _ => r.range(0.1, 10.0),
    }
}

/// A random coefficient set, small enough that most filters stay stable.
fn random_coefficients(r: &mut Rng) -> ([f64; 33], [f64; 33]) {
    let mut a = [0.0; 33];
    let mut b = [0.0; 33];
    for i in 0..33 {
        a[i] = r.range(-1.0, 1.0);
        b[i] = r.range(-0.3, 0.3) / (i + 1) as f64;
    }
    (a, b)
}

fn random_design(p: &mut IirProg, r: &mut Rng, k: usize) {
    match r.int(0, 5) {
        0 => p.unity(k),
        1 => p.lowpass1(k, freq_ratio(r)),
        2 => p.highpass1(k, freq_ratio(r)),
        3 => p.lowpass2(k, freq_ratio(r), quality(r)),
        4 => p.chebyshev(k, freq_ratio(r), r.chance(0.5), r.int(-1, 34)),
        _ => {
            let (a, b) = random_coefficients(r);
            p.coefficients(k, r.int(-2, 40), &a, &b);
        }
    }
}

/// The coupling filters of TdsModel (matched z-transform of the velum, Dang et al. 2016).
const COUPLING_A1: [f64; 5] = [5.027640021717718e-007, -7.995535578908732e-007, 2.967895557191014e-007, 0.0, 0.0];
const COUPLING_A2: [f64; 5] =
    [6.589309727087047e-004, -0.001972281980771, 0.001968000742164, -6.546497341015677e-004, 0.0];
const COUPLING_B: [f64; 5] = [0.0, 3.986308869708467, -5.959669638387298, 3.960408461107104, -0.987047716233603];

fn padded(v: &[f64]) -> [f64; 33] {
    let mut p = [0.0; 33];
    p[..v.len()].copy_from_slice(v);
    p
}

/// Every design, its coefficients and its frequency response (at single frequencies, as a
/// spectrum, and at multiples of F0).
#[test]
fn iir_designs() {
    let mut r = Rng::new(0x11e);
    let mut p = IirProg::new();
    p.print(0);
    for poles in -2..=36 {
        for hp in [false, true] {
            p.chebyshev(0, freq_ratio(&mut r), hp, poles);
            p.print(0);
        }
    }
    // VocalTractLab's own designs.
    p.chebyshev(0, 25.0 / 44100.0, false, 4);
    p.print(0);
    p.chebyshev(0, 12000.0 / 44100.0, false, 8);
    p.print(0);
    p.chebyshev(0, 50.0 / 44100.0, false, 4);
    p.print(0);
    for _ in 0..1500 {
        random_design(&mut p, &mut r, 0);
        p.print(0);
        if r.chance(0.3) {
            p.gain(0, r.value());
            p.print(0);
        }
        for _ in 0..3 {
            let ratio = if r.chance(0.2) { r.value() } else { r.range(-0.1, 0.6) };
            p.response(0, ratio);
        }
        if r.chance(0.2) {
            p.spectrum(0, r.pick(&[-2, 0, 1, 2, 3, 7, 8, 16, 64, 129, 512]));
        }
        if r.chance(0.1) {
            p.spectrum_f0(0, r.pick(&[0, 1, 9, 64, 256]), r.pick(&[44100, 22050, 8000]), r.range(20.0, 500.0));
        }
    }
    p.finish("iir_designs");
}

/// Filtering random signals sample by sample, in chunks, with the state carried from call to call,
/// across a change of coefficients or gain, and from a reset to the first sample.
#[test]
fn iir_filtering() {
    let mut r = Rng::new(0xf11);
    let mut p = IirProg::new();
    for case in 0..240 {
        let k = case % 2;
        match case % 8 {
            0 => p.chebyshev(k, r.pick(&[25.0 / 44100.0, 50.0 / 44100.0]), false, 4),
            1 => p.chebyshev(k, 12000.0 / 44100.0, false, 8),
            2 => p.coefficients(k, 4, &padded(&COUPLING_A1), &padded(&COUPLING_B)),
            3 => p.coefficients(k, 4, &padded(&COUPLING_A2), &padded(&COUPLING_B)),
            4 => p.lowpass2(k, r.range(1000.0, 8000.0) / 44100.0, 1.0 / 2f64.sqrt()),
            _ => random_design(&mut p, &mut r, k),
        }
        let signal: Vec<f64> = (0..r.int(50, 700)).map(|_| r.range(-1.0, 1.0)).collect();
        let first = if r.chance(0.5) { signal[0] } else { 0.0 };
        if r.chance(0.8) {
            p.reset(k, first);
        }
        let mut at = 0;
        while at < signal.len() {
            let len = r.int(1, 90).min((signal.len() - at) as i32) as usize;
            p.filter(k, &signal[at..at + len]);
            at += len;
            match r.int(0, 9) {
                0 => p.state(k),
                1 => p.gain(k, r.range(0.5, 2.0)),
                2 => random_design(&mut p, &mut r, k),
                3 if r.chance(0.3) => p.reset(k, r.range(-1.0, 1.0)),
                _ => {}
            }
        }
        p.state(k);
        if case % 37 == 0 {
            p.fresh(k);
            p.state(k);
        }
    }
    p.finish("iir_filtering");
}

/// setCoefficients and setGain with every order, and combineWithFilter in series and in parallel
/// (also where it refuses), followed by filtering and the response of the combination.
#[test]
fn iir_coefficients_and_combinations() {
    let mut r = Rng::new(0xc0b);
    let mut p = IirProg::new();
    for order in -2..=40 {
        let (a, b) = random_coefficients(&mut r);
        p.coefficients(0, order, &a, &b);
        p.print(0);
        p.gain(0, r.value());
        p.print(0);
    }
    for _ in 0..800 {
        for k in 0..2 {
            if r.chance(0.7) {
                // Mostly orders the combination accepts (at most 16 each).
                match r.int(0, 3) {
                    0 => p.chebyshev(k, freq_ratio(&mut r), r.chance(0.5), r.int(0, 16)),
                    1 => p.lowpass2(k, freq_ratio(&mut r), quality(&mut r)),
                    2 => p.lowpass1(k, freq_ratio(&mut r)),
                    _ => {
                        let (a, b) = random_coefficients(&mut r);
                        p.coefficients(k, r.int(0, 16), &a, &b);
                    }
                }
            } else {
                random_design(&mut p, &mut r, k);
            }
        }
        let k = r.int(0, 1) as usize;
        p.combine(k, r.chance(0.5));
        p.print(k);
        if r.chance(0.3) {
            p.combine(k, r.chance(0.5));
            p.print(k);
        }
        p.reset(k, 0.0);
        let signal: Vec<f64> = (0..20).map(|_| r.range(-1.0, 1.0)).collect();
        p.filter(k, &signal);
        p.response(k, r.range(0.0, 0.5));
    }
    p.finish("iir_coefficients_and_combinations");
}
