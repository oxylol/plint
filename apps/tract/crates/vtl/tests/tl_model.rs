// Checks the tl_model part (TlModel.cpp, and glibc's csqrt, ccosh and csinh behind std::sqrt,
// std::cosh and std::sinh of a complex<double>) against VocalTractLab's C++ through the oracle
// reference/oracle/tl_model.cpp. Each test writes a program of operations (a fixed seed plus edge
// cases), runs the oracle on it and its port on the same operations, and asks for every number to
// the last bit: the oracle prints the bits of each double, and they must be the same bits, the
// sign of a zero and the payload of a NaN included. Tolerance 0 throughout.
//
// The tubes are built by hand with Tube (no vocal tract model): uniform tubes of several lengths,
// two- and three-tube vowels, closures, an open velum, an open glottis under lung pressure, and
// random area functions, with every option combination.

mod common;

use common::{oracle, scratch};
use std::fmt::Write as _;
use vtl::signal::*;
use vtl::tl_model::*;
use vtl::tube::*;

// ----------------------------------------------------------------------------
// Harness.
// ----------------------------------------------------------------------------

/// The inputs' generator (splitmix64), seeded per test.
struct Rng(u64);

impl Rng {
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
}

const SPECIAL: [f64; 17] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    f64::MAX,
    -f64::MAX,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    5e-324,
    -5e-324,
    709.0,
    1418.5,
    2200.0,
];

/// What the oracle reads: ints in decimal, doubles as the hex digits of their bits.
#[derive(Default)]
struct Input(String);

impl Input {
    fn f(&mut self, v: f64) {
        write!(self.0, "{:016x} ", v.to_bits()).unwrap();
    }

    fn i(&mut self, v: i32) {
        write!(self.0, "{v} ").unwrap();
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
}

/// Runs oracle command `cmd` on `input` and asks `got` to have the bits it prints.
fn compare(test: &str, cmd: &str, input: &Input, got: &[f64]) {
    let path = scratch("tl_model").join(format!("{test}.txt"));
    std::fs::write(&path, &input.0).unwrap();
    let text = oracle("tl_model", &[cmd, path.to_str().unwrap()]);
    let want: Vec<u64> = text.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
    assert_eq!(got.len(), want.len(), "{test}: {} numbers, the C++ has {}", got.len(), want.len());
    let differ: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i]).collect();
    if let Some(&i) = differ.first() {
        let w = f64::from_bits(want[i]);
        let worst = differ
            .iter()
            .map(|&k| {
                let w = f64::from_bits(want[k]);
                (got[k] - w).abs() / w.abs().max(1e-300)
            })
            .fold(0.0, f64::max);
        panic!(
            "{test}: {} of {} numbers differ, first [{i}]: got {:e} ({:016x}), C++ {:e} ({:016x}); \
             largest relative difference {:e}",
            differ.len(),
            got.len(),
            got[i],
            got[i].to_bits(),
            w,
            want[i],
            worst
        );
    }
    std::fs::remove_file(&path).ok();
    eprintln!("{test}: {} numbers, all to the last bit", got.len());
}

// ----------------------------------------------------------------------------
// glibc's csqrt, ccosh, csinh.
// ----------------------------------------------------------------------------

/// std::sqrt, std::cosh and std::sinh of a complex<double>, each alone, on every pair of special
/// values (zeros of both signs, infinities, NaNs with other payloads and signs, the largest and
/// smallest normal and subnormal numbers) and on random values of every size, with every branch
/// of each function: csqrt's scalings near overflow and underflow, ccosh's and csinh's real parts
/// beyond t = 709, 2t and 3t, and imaginary parts below DBL_MIN.
#[test]
fn complex_functions() {
    let mut r = Rng(0xc5c);
    let mut inp = Input::default();
    let mut out = Out::default();
    let mut zs = Vec::new();

    let mut special = SPECIAL.to_vec();
    special.extend([
        f64::from_bits(0xfff8_0000_0000_0000), // -NaN, the x86 default
        f64::from_bits(0x7ff8_0000_0000_1234), // NaN with a payload
        f64::from_bits(0xfffc_0000_0000_0001),
        f64::MAX / 4.0,
        f64::MAX / 3.0,
        -f64::MAX / 3.0,
        2.0 * f64::MIN_POSITIVE,
        4.0 * f64::MIN_POSITIVE,
        3e-308,
        -1e-310,
        1e-300,
        -2127.0,
        2127.5,
        -709.5,
        3.0,
        -1e300,
    ]);
    for &a in &special {
        for &b in &special {
            zs.push(ComplexValue::new(a, b));
        }
    }

    for case in 0..40000 {
        let part = |r: &mut Rng| match r.int(0, 9) {
            0..=2 => r.wild(),
            3 => r.pick(&special),
            4 => r.range(-1e-300, 1e-300),
            5 => r.range(-5e-308, 5e-308),
            6 => r.range(-1e308, 1e308) * 1.7,
            _ => r.range(-10.0, 10.0),
        };
        let mut z = ComplexValue::new(part(&mut r), part(&mut r));
        match case % 6 {
            // Every branch of ccosh's and csinh's real part.
            0 => z.re = r.range(-2300.0, 2300.0),
            1 => z.re = r.pick(&[1.0, -1.0]) * (709.0 + r.range(-1.0, 1.0) * r.pick(&[1e-10, 1e-3, 1.0])),
            // Imaginary parts at and below DBL_MIN.
            2 if r.chance(0.3) => z.im = r.range(-3e-308, 3e-308),
            // What TlModel takes the square root of: z/y and z*y of a tube section.
            3 => {
                let mag = 10f64.powf(r.range(-14.0, 14.0));
                let ang = r.range(-std::f64::consts::PI, std::f64::consts::PI);
                z = ComplexValue::new(mag * ang.cos(), mag * ang.sin());
            }
            _ => {}
        }
        zs.push(z);
    }

    for z in zs {
        inp.f(z.re);
        inp.f(z.im);
        inp.nl();
        out.c(z.sqrt());
        out.c(z.cosh());
        out.c(z.sinh());
    }
    compare("complex_functions", "complexfn", &inp, &out.0);
}

// ----------------------------------------------------------------------------
// A program of operations on one TlModel, run on the port at the same time.
// ----------------------------------------------------------------------------

const NPM: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
const NS: i32 = Tube::NUM_SECTIONS as i32;
const FIRST_PHARYNX: i32 = Tube::FIRST_PHARYNX_SECTION as i32;
const LAST_PHARYNX: i32 = Tube::LAST_PHARYNX_SECTION as i32;
const FIRST_MOUTH: i32 = Tube::FIRST_MOUTH_SECTION as i32;
const LAST_MOUTH: i32 = Tube::LAST_MOUTH_SECTION as i32;
const FIRST_NOSE: i32 = Tube::FIRST_NOSE_SECTION as i32;
const LAST_NOSE: i32 = Tube::LAST_NOSE_SECTION as i32;
const LAST_TRACHEA: i32 = Tube::LAST_TRACHEA_SECTION as i32;

const TYPES: [SpectrumType; 5] = [
    SpectrumType::InputImpedance,
    SpectrumType::OutputImpedance,
    SpectrumType::FlowSourceTf,
    SpectrumType::PressureSourceTf,
    SpectrumType::Radiation,
];

/// Sections of every branch and at every edge, and indices outside all of them.
const SECTIONS: [i32; 17] = [
    -1,
    0,
    11,
    LAST_TRACHEA,
    LAST_TRACHEA + 1,
    FIRST_PHARYNX,
    FIRST_PHARYNX + 3,
    LAST_PHARYNX,
    FIRST_MOUTH,
    FIRST_MOUTH + 10,
    LAST_MOUTH,
    FIRST_NOSE,
    FIRST_NOSE + 2,
    LAST_NOSE,
    LAST_NOSE + 1,
    NS - 1,
    NS,
];

fn type_code(t: SpectrumType) -> i32 {
    match t {
        SpectrumType::InputImpedance => 0,
        SpectrumType::OutputImpedance => 1,
        SpectrumType::FlowSourceTf => 2,
        SpectrumType::PressureSourceTf => 3,
        SpectrumType::Radiation => 4,
    }
}

/// The options TlModel starts with.
fn default_options() -> Options {
    TlModel::new().options
}

fn random_options(r: &mut Rng) -> Options {
    Options {
        radiation: RadiationType::from_i32(r.int(0, 4)).unwrap(),
        boundary_layer: r.chance(0.5),
        heat_conduction: r.chance(0.5),
        soft_walls: r.chance(0.5),
        hagen_resistance: r.chance(0.5),
        inner_length_corrections: r.chance(0.5),
        lumped_elements: r.chance(0.5),
        paranasal_sinuses: r.chance(0.5),
        piriform_fossa: r.chance(0.5),
        static_pressure_drops: r.chance(0.5),
    }
}

/// Option set number `c` of all 5 * 2^9 (radiation 0..=4, then the nine switches as bits).
fn options_number(c: usize) -> Options {
    let bit = |k: usize| (c / 5) >> k & 1 == 1;
    Options {
        radiation: RadiationType::from_i32((c % 5) as i32).unwrap(),
        boundary_layer: bit(0),
        heat_conduction: bit(1),
        soft_walls: bit(2),
        hagen_resistance: bit(3),
        inner_length_corrections: bit(4),
        lumped_elements: bit(5),
        paranasal_sinuses: bit(6),
        piriform_fossa: bit(7),
        static_pressure_drops: bit(8),
    }
}

/// A pharynx-mouth area function: 40 lengths and areas, articulators, incisor position, TS3.
#[derive(Clone)]
struct Shape {
    length: [f64; NPM],
    area: [f64; NPM],
    articulator: [i32; NPM],
    incisor: f64,
    ttse: f64,
}

impl Shape {
    /// A tube of total length `l` cm and the area `a` in every section.
    fn uniform(l: f64, a: f64) -> Shape {
        Shape { length: [l / NPM as f64; NPM], area: [a; NPM], articulator: [4; NPM], incisor: l - 1.0, ttse: 0.0 }
    }

    /// Tubes one after the other: (number of sections, area), with the total length `l`.
    fn tubes(l: f64, parts: &[(usize, f64)]) -> Shape {
        let mut s = Shape::uniform(l, 1.0);
        let mut k = 0;
        for &(n, a) in parts {
            for _ in 0..n {
                s.area[k] = a;
                s.articulator[k] = if k < 16 { 1 } else { 3 };
                k += 1;
            }
        }
        assert_eq!(k, NPM);
        s
    }

    fn random(r: &mut Rng) -> Shape {
        let mut s = Shape::uniform(17.0, 1.0);
        let smooth = r.chance(0.5);
        let mut a = r.range(0.2, 5.0);
        for k in 0..NPM {
            s.length[k] = r.range(0.1, 0.9);
            a = if smooth { (a + r.range(-1.0, 1.0)).clamp(0.0, 12.0) } else { r.range(0.0, 10.0) };
            s.area[k] = match r.int(0, 19) {
                0 => 0.0,
                1 => r.range(0.0, 0.0002),
                2 => r.range(0.0, 0.05),
                _ => a,
            };
            s.articulator[k] = r.int(0, 4);
        }
        s.incisor = r.range(10.0, 18.0);
        s.ttse = r.range(-1.0, 1.0);
        s
    }
}

/// The tubes of the checks, with what each sets besides its area function.
struct Case {
    name: &'static str,
    shape: Shape,
    velum: f64,
    glottis: f64,
    lung_pressure: f64,
}

fn cases(r: &mut Rng) -> Vec<Case> {
    let case = |name, shape, velum, glottis, lung_pressure| Case { name, shape, velum, glottis, lung_pressure };
    let mut closure_mid = Shape::uniform(17.5, 3.0);
    closure_mid.area[30] = 0.0;
    let mut closure_lips = Shape::uniform(17.5, 3.0);
    closure_lips.area[NPM - 1] = 0.0;
    closure_lips.area[NPM - 2] = 0.00005;
    let mut fricative = Shape::uniform(16.0, 2.5);
    fricative.area[36] = 0.05;
    let mut v = vec![
        case("uniform 14 cm", Shape::uniform(14.0, 3.0), 0.0, 0.0, 0.0),
        case("uniform 17.5 cm", Shape::uniform(17.5, 3.0), 0.0, 0.0, 0.0),
        case("uniform 20 cm", Shape::uniform(20.0, 4.0), 0.0, 0.0, 0.0),
        case("two tubes /a/", Shape::tubes(17.0, &[(20, 1.0), (20, 7.0)]), 0.0, 0.0, 0.0),
        case("two tubes /i/", Shape::tubes(15.0, &[(24, 8.0), (16, 1.0)]), 0.0, 0.0, 0.0),
        case("three tubes /u/", Shape::tubes(18.0, &[(16, 5.0), (8, 0.6), (12, 6.0), (4, 0.4)]), 0.0, 0.0, 0.0),
        case("closure in the mouth", closure_mid, 0.0, 0.0, 0.0),
        case("closure at the lips", closure_lips, 0.0, 0.3, 8000.0),
        case("velum open", Shape::tubes(17.0, &[(20, 1.5), (20, 4.0)]), 1.0, 0.0, 0.0),
        case("velum slightly open", Shape::uniform(17.5, 3.0), 0.05, 0.2, 8000.0),
        case("glottis open, pressure", fricative, 0.0, 0.3, 8000.0),
    ];
    for _ in 0..6 {
        let velum = if r.chance(0.4) { r.range(0.0, 2.0) } else { 0.0 };
        let glottis = if r.chance(0.5) { r.range(0.0, 0.5) } else { 0.0 };
        let p = if r.chance(0.5) { r.range(0.0, 10000.0) } else { 0.0 };
        v.push(case("random", Shape::random(r), velum, glottis, p));
    }
    v
}

struct Prog {
    inp: Input,
    out: Out,
    m: TlModel,
}

impl Prog {
    fn new() -> Prog {
        Prog { inp: Input::default(), out: Out::default(), m: TlModel::new() }
    }

    fn check(self, test: &str) {
        compare(test, "run", &self.inp, &self.out.0);
    }

    fn new_model(&mut self) {
        self.inp.i(0);
        self.inp.nl();
        self.m = TlModel::new();
    }

    fn options(&mut self, o: Options) {
        self.inp.i(1);
        self.inp.i(o.radiation as i32);
        for b in [
            o.boundary_layer,
            o.heat_conduction,
            o.soft_walls,
            o.hagen_resistance,
            o.inner_length_corrections,
            o.lumped_elements,
            o.paranasal_sinuses,
            o.piriform_fossa,
            o.static_pressure_drops,
        ] {
            self.inp.i(b as i32);
        }
        self.inp.nl();
        self.m.options = o;
    }

    fn shape(&mut self, s: &Shape) {
        self.inp.i(2);
        s.length.iter().for_each(|&v| self.inp.f(v));
        s.area.iter().for_each(|&v| self.inp.f(v));
        s.articulator.iter().for_each(|&v| self.inp.i(v));
        self.inp.f(s.incisor);
        self.inp.f(s.ttse);
        self.inp.nl();
        let art: Vec<Articulator> = s.articulator.iter().map(|&a| Articulator::from_i32(a).unwrap()).collect();
        self.m.tube.set_pharynx_mouth_geometry(&s.length, &s.area, &art, s.incisor, s.ttse);
    }

    fn glottis_geometry(&mut self, l: [f64; 2], a: [f64; 2]) {
        self.inp.i(3);
        [l[0], l[1], a[0], a[1]].iter().for_each(|&v| self.inp.f(v));
        self.inp.nl();
        self.m.tube.set_glottis_geometry(&l, &a);
    }

    fn velum(&mut self, a: f64) {
        self.inp.i(4);
        self.inp.f(a);
        self.inp.nl();
        self.m.tube.set_velum_opening(a);
    }

    fn glottis_area(&mut self, a: f64) {
        self.inp.i(5);
        self.inp.f(a);
        self.inp.nl();
        self.m.tube.set_glottis_area(a);
    }

    /// Sets the fields of tube section k: area, length, volume, wall mass, stiffness, resistance.
    fn section(&mut self, k: i32, v: [f64; 6]) {
        self.inp.i(6);
        self.inp.i(k);
        v.iter().for_each(|&x| self.inp.f(x));
        self.inp.nl();
        let s = self.m.tube.section_mut(k as usize);
        s.area_cm2 = v[0];
        s.length_cm = v[1];
        s.volume_cm3 = v[2];
        s.wall_mass_cgs = v[3];
        s.wall_stiffness_cgs = v[4];
        s.wall_resistance_cgs = v[5];
    }

    fn lung_pressure(&mut self, p: f64) {
        self.inp.i(7);
        self.inp.f(p);
        self.inp.nl();
        self.m.set_lung_pressure(p);
    }

    fn spectrum(&mut self, t: SpectrumType, len: i32, section: i32) {
        self.inp.i(8);
        self.inp.i(type_code(t));
        self.inp.i(len);
        self.inp.i(section);
        self.inp.nl();
        let mut s = ComplexSignal::default();
        self.m.get_spectrum(t, &mut s, len, section);
        self.out.f(s.n() as f64);
        for i in 0..s.re.len() {
            self.out.f(s.re[i]);
            self.out.f(s.im[i]);
        }
    }

    fn mean_flow(&mut self, p: f64) {
        self.inp.i(9);
        self.inp.f(p);
        self.inp.nl();
        let v = self.m.get_mean_flow(p);
        self.out.f(v);
    }

    fn most_constricted(&mut self) {
        self.inp.i(10);
        self.inp.nl();
        self.out.f(self.m.get_most_constricted_section() as f64);
    }

    fn formants(&mut self, max_f: i32) {
        self.inp.i(11);
        self.inp.i(max_f);
        self.inp.nl();
        let mut freq = vec![-1.0; max_f as usize];
        let mut bw = vec![-1.0; max_f as usize];
        let info = self.m.get_formants(&mut freq, &mut bw, max_f);
        self.out.f(info.num_formants as f64);
        freq.iter().for_each(|&v| self.out.f(v));
        bw.iter().for_each(|&v| self.out.f(v));
        self.out.f(info.friction_noise as i32 as f64);
        self.out.f(info.is_closure as i32 as f64);
        self.out.f(info.is_nasal as i32 as f64);
    }

    fn impulse_response(&mut self, e: i32) {
        self.inp.i(12);
        self.inp.i(e);
        self.inp.nl();
        let mut s = Signal::default();
        self.m.get_impulse_response(&mut s, e);
        self.out.f(s.n() as f64);
        s.x.iter().for_each(|&v| self.out.f(v));
    }

    fn window(&mut self, len: i32) {
        self.inp.i(13);
        self.inp.i(len);
        self.inp.nl();
        let mut s = Signal::default();
        self.m.get_impulse_response_window(&mut s, len);
        self.out.f(s.n() as f64);
        s.x.iter().for_each(|&v| self.out.f(v));
    }

    /// What vtlGetTLIntermediateValues reads: every matrix product and three impedances.
    fn intermediates(&mut self, f: i32) {
        self.inp.i(14);
        self.inp.i(f);
        self.inp.nl();
        for k in 0..NS {
            let m = self.m.get_matrix_product(k, f);
            for z in [m.a, m.b, m.c, m.d] {
                self.out.c(z);
            }
        }
        self.out.c(self.m.get_fossa_input_impedance(f));
        self.out.c(self.m.get_nose_radiation_impedance(f));
        self.out.c(self.m.get_mouth_radiation_impedance(f));
    }

    fn circumference(&mut self, a: f64) {
        self.inp.i(15);
        self.inp.f(a);
        self.inp.nl();
        self.out.f(TlModel::get_circumference(a));
    }

    fn section_matrix(&mut self, omega: f64, k: i32) {
        self.inp.i(16);
        self.inp.f(omega);
        self.inp.i(k);
        self.inp.nl();
        let m = self.m.get_section_matrix(omega, k);
        for z in [m.a, m.b, m.c, m.d] {
            self.out.c(z);
        }
    }

    fn radiation_impedance(&mut self, omega: f64, a: f64) {
        self.inp.i(17);
        self.inp.f(omega);
        self.inp.f(a);
        self.inp.nl();
        self.out.c(self.m.get_radiation_impedance(omega, a));
    }

    fn junction_impedance(&mut self, omega: f64, a1: f64, a2: f64) {
        self.inp.i(18);
        [omega, a1, a2].iter().for_each(|&v| self.inp.f(v));
        self.inp.nl();
        self.out.c(self.m.get_junction_impedance(omega, a1, a2));
    }

    fn radiation_characteristic(&mut self, omega: f64) {
        self.inp.i(19);
        self.inp.f(omega);
        self.inp.nl();
        self.out.c(self.m.get_radiation_characteristic(omega));
    }

    fn lumped_impedances(&mut self, omega: f64, k: i32) {
        self.inp.i(20);
        self.inp.f(omega);
        self.inp.i(k);
        self.inp.nl();
        let (za, zb) = self.m.get_lumped_section_impedances(omega, self.m.tube.section(k as usize));
        self.out.c(za);
        self.out.c(zb);
    }

    /// One of the four per-frequency functions (21 input impedance, 22 output impedance,
    /// 23 pressure source TF, 24 flow source TF) called directly.
    fn at(&mut self, code: i32, f: i32, k: i32) {
        self.inp.i(code);
        self.inp.i(f);
        self.inp.i(k);
        self.inp.nl();
        let v = match code {
            21 => self.m.get_input_impedance(f, k),
            22 => self.m.get_output_impedance(f, k),
            23 => self.m.get_pressure_source_tf(f, k),
            _ => self.m.get_flow_source_tf(f, k),
        };
        self.out.c(v);
    }

    fn positions(&mut self, teeth: f64, ttse: f64) {
        self.inp.i(25);
        self.inp.f(teeth);
        self.inp.f(ttse);
        self.inp.nl();
        self.m.tube.teeth_position_cm = teeth;
        self.m.tube.tongue_tip_side_elevation = ttse;
    }

    /// Puts a case's tube into the model.
    fn tube(&mut self, c: &Case) {
        self.shape(&c.shape);
        self.velum(c.velum);
        self.glottis_area(c.glottis);
        self.lung_pressure(c.lung_pressure);
    }
}

/// Random changes to the static parts of the tube (trachea, nose, sinuses, fossa) and walls.
fn disturb_static_parts(r: &mut Rng, p: &mut Prog) {
    for _ in 0..r.int(1, 6) {
        let k = match r.int(0, 3) {
            0 => r.int(0, LAST_TRACHEA),
            1 => r.int(FIRST_NOSE, LAST_NOSE),
            2 => r.int(Tube::FIRST_FOSSA_SECTION as i32, Tube::LAST_FOSSA_SECTION as i32),
            _ => r.int(Tube::FIRST_SINUS_SECTION as i32, Tube::LAST_SINUS_SECTION as i32),
        };
        let area = if r.chance(0.1) { 0.0 } else { r.range(0.01, 6.0) };
        let length = r.range(0.2, 2.0);
        let volume = if r.chance(0.5) { area * length } else { r.range(0.1, 30.0) };
        p.section(k, [area, length, volume, r.range(0.1, 5.0), r.range(1e4, 2e5), r.range(500.0, 9000.0)]);
    }
}

// ----------------------------------------------------------------------------
// The checks.
// ----------------------------------------------------------------------------

/// Every spectrum type at every kind of section, for each hand-built tube, with TlModel's own
/// options and random ones: the spectra getSpectrum gives (512 points), the four per-frequency
/// functions called directly for every section index from -1 to NUM_SECTIONS, and the matrix
/// products and impedances vtlGetTLIntermediateValues reads.
#[test]
fn spectra_of_hand_built_tubes() {
    let mut r = Rng(0x71);
    let mut p = Prog::new();
    let cases = cases(&mut r);
    for (n, c) in cases.iter().enumerate() {
        let mut option_sets = vec![default_options()];
        for _ in 0..3 {
            option_sets.push(random_options(&mut r));
        }
        for (j, &o) in option_sets.iter().enumerate() {
            p.options(o);
            p.tube(c);
            if n >= 11 && j == 3 {
                disturb_static_parts(&mut r, &mut p);
            }
            // The transfer function the API asks for first: it prepares the matrices.
            p.spectrum(SpectrumType::FlowSourceTf, 512, FIRST_PHARYNX);
            p.spectrum(SpectrumType::Radiation, 512, 0);
            for t in TYPES {
                for _ in 0..2 {
                    p.spectrum(t, 512, r.pick(&SECTIONS));
                }
            }
            let num_freq = if o.lumped_elements { 116 } else { 255 };
            for code in 21..=24 {
                for f in [0, 1, r.int(2, num_freq - 1), num_freq - 1] {
                    for k in -1..=NS {
                        p.at(code, f, k);
                    }
                }
            }
            for f in [0, r.int(1, num_freq - 1), r.int(num_freq, 4095)] {
                p.intermediates(f);
            }
            p.most_constricted();
        }
        eprintln!("case {n}: {}", c.name);
    }
    p.check("spectra_of_hand_built_tubes");
}

/// All 5 * 2^9 option combinations (the four radiations, NUM_RADIATION_OPTIONS, and every set
/// of the nine switches), each on one of the tubes, with the API's transfer function and one
/// other spectrum (128 points).
#[test]
fn every_option_combination() {
    let mut r = Rng(0x0b7);
    let mut p = Prog::new();
    let cases = cases(&mut r);
    for c in 0..5 * 512 {
        p.options(options_number(c));
        let case = &cases[c % cases.len()];
        p.tube(case);
        p.spectrum(SpectrumType::FlowSourceTf, 128, FIRST_PHARYNX);
        let t = TYPES[(c / 7) % TYPES.len()];
        p.spectrum(t, 128, r.pick(&SECTIONS));
    }
    p.check("every_option_combination");
}

/// Spectrum sizes from 2 to 32768 points, powers of two and others, with and without lumped
/// elements: the frequency raster, the cutoff at 10 or 22.05 kHz, the limit of MAX_NUM_FREQ and
/// the small value above the cutoff. C++: up to 8 points, index 0 reads index 1, which the
/// calculation did not prepare (what earlier spectra left there, or what a new TlModel holds).
#[test]
fn spectrum_sizes() {
    let mut r = Rng(0x5153);
    let mut p = Prog::new();
    let cases = cases(&mut r);
    let sizes = [
        16, 2, 3, 4, 5, 8, 9, 17, 32, 64, 100, 128, 256, 511, 512, 1000, 1024, 2048, 3000, 4096, 8192, 8193, 8194, 16384,
        32768,
    ];
    for (n, &len) in sizes.iter().enumerate() {
        for lumped in [true, false] {
            let mut o = default_options();
            o.lumped_elements = lumped;
            if n % 3 == 1 {
                o = random_options(&mut r);
                o.lumped_elements = lumped;
            }
            p.options(o);
            p.tube(&cases[n % cases.len()]);
            p.spectrum(SpectrumType::FlowSourceTf, len, FIRST_PHARYNX);
            if len <= 4096 {
                p.spectrum(SpectrumType::Radiation, len, 0);
                p.spectrum(r.pick(&TYPES), len, r.pick(&SECTIONS));
            }
            p.intermediates(r.int(0, 4095));
        }
        if n == 6 {
            // The same small sizes on a new TlModel, whose unprepared values are its initial ones.
            p.new_model();
            for len in [2, 3, 4, 5, 8] {
                p.spectrum(SpectrumType::FlowSourceTf, len, FIRST_PHARYNX);
                p.spectrum(SpectrumType::InputImpedance, len, FIRST_PHARYNX);
            }
            p.new_model();
            let mut o = default_options();
            o.lumped_elements = false;
            p.options(o);
            p.spectrum(SpectrumType::FlowSourceTf, 4, FIRST_PHARYNX);
        }
    }
    p.check("spectrum_sizes");
}

/// getFormants (with the closure, nasality and friction checks; it leaves the lung pressure at
/// 8000 dPa, which the spectra after it show), getImpulseResponse at 64 to 16384 points, its
/// window, getMeanFlow, getMostConstrictedSection and getCircumference, for every tube.
#[test]
fn formants_impulse_responses_and_flow() {
    let mut r = Rng(0xf0f);
    let mut p = Prog::new();
    let cases = cases(&mut r);
    for (n, c) in cases.iter().enumerate() {
        let o = if n % 2 == 0 { default_options() } else { random_options(&mut r) };
        p.options(o);
        p.tube(c);
        for max_f in [8, 0, 1, 3, 5, 12, 32] {
            p.formants(max_f);
        }
        p.spectrum(SpectrumType::FlowSourceTf, 256, FIRST_PHARYNX);
        p.impulse_response(6 + (n as i32 % 9));
        p.impulse_response(11);
        p.most_constricted();
        for pr in [0.0, 8000.0, r.range(0.0, 20000.0)] {
            p.mean_flow(pr);
        }
        p.lung_pressure(c.lung_pressure);
        p.spectrum(SpectrumType::PressureSourceTf, 256, -1);
    }
    for len in [0, 1, 2, 3, 100, 1024, 4096] {
        p.window(len);
    }
    for a in [0.0, -0.0, 1e-12, 0.0001, 1.0, 3.7, 1e6, -1.0, f64::INFINITY, f64::NAN] {
        p.circumference(a);
    }
    p.check("formants_impulse_responses_and_flow");
}

/// The parts of a section matrix one by one, for random frequencies, areas, lengths, volumes
/// and wall properties, every section type (lumped, wave, Helmholtz resonator of a sinus) and
/// random options: getSectionMatrix, getLumpedSectionImpedances, getRadiationImpedance (every
/// radiation, areas and frequencies below their minimum), getJunctionImpedance,
/// getRadiationCharacteristic.
#[test]
fn section_matrices_and_impedances() {
    let mut r = Rng(0x5ec);
    let mut p = Prog::new();
    for round in 0..400 {
        p.options(random_options(&mut r));
        if round % 4 == 0 {
            disturb_static_parts(&mut r, &mut p);
            let s = Shape::random(&mut r);
            p.shape(&s);
        }
        let omega = |r: &mut Rng| match r.int(0, 9) {
            0 => 0.0,
            1 => r.range(0.0, 0.0002),
            2 => 10f64.powf(r.range(-6.0, 7.0)),
            _ => 2.0 * std::f64::consts::PI * r.range(0.0, 22050.0),
        };
        for _ in 0..8 {
            let w = omega(&mut r);
            p.section_matrix(w, r.int(0, NS - 1));
            let w = omega(&mut r);
            p.lumped_impedances(w, r.int(0, NS - 1));
            let a = match r.int(0, 5) {
                0 => 0.0,
                1 => r.range(0.0, 0.0002),
                _ => r.range(0.0, 12.0),
            };
            let w = omega(&mut r);
            p.radiation_impedance(w, a);
            let w = omega(&mut r);
            let a1 = if r.chance(0.2) { 0.0 } else { r.range(0.0, 8.0) };
            let a2 = if r.chance(0.3) { a1 } else { r.range(0.0, 8.0) };
            p.junction_impedance(w, a1, a2);
            let w = omega(&mut r);
            p.radiation_characteristic(w);
        }
    }
    // Every section at a few frequencies, with TlModel's own options and pure wave propagation.
    for lumped in [true, false] {
        let mut o = default_options();
        o.lumped_elements = lumped;
        o.heat_conduction = true;
        o.hagen_resistance = true;
        p.options(o);
        for k in 0..NS {
            for w in [0.0, 1.0, 2.0 * std::f64::consts::PI * 500.0, 2.0 * std::f64::consts::PI * 9000.0] {
                p.section_matrix(w, k);
            }
        }
    }
    p.check("section_matrices_and_impedances");
}

/// The model's memory between calls: options switched and switched back, the tube changed in
/// each of the ways the comparison with the previous tube looks at (areas, lengths, volumes,
/// walls, incisor position, TS3), the lung pressure changed, spectra of other sizes in between,
/// and matrix products read beyond the frequencies of the current spectrum.
#[test]
fn state_between_calls() {
    let mut r = Rng(0x57a7e);
    let mut p = Prog::new();
    let cases = cases(&mut r);
    let base = &cases[3];
    p.tube(base);
    p.spectrum(SpectrumType::FlowSourceTf, 1024, FIRST_PHARYNX);
    for step in 0..120 {
        match r.int(0, 9) {
            0 => p.options(random_options(&mut r)),
            1 => {
                let mut o = p.m.options;
                o.lumped_elements = !o.lumped_elements;
                p.options(o);
            }
            2 => p.tube(&cases[r.int(0, cases.len() as i32 - 1) as usize]),
            3 => disturb_static_parts(&mut r, &mut p),
            4 => p.positions(r.range(10.0, 18.0), r.range(-1.0, 1.0)),
            5 => {
                let pr = r.range(0.0, 10000.0);
                p.lung_pressure(r.pick(&[0.0, 8000.0, pr]));
            }
            6 => p.glottis_geometry([r.range(0.1, 0.5), r.range(0.1, 0.5)], [r.range(0.0, 0.4), r.range(0.0, 0.4)]),
            7 => {
                let a = r.range(0.0, 2.0);
                p.velum(r.pick(&[0.0, a]));
            }
            8 => p.intermediates(r.int(0, 4095)),
            _ => p.formants(6),
        }
        let len = r.pick(&[64, 256, 1024, 2048]);
        p.spectrum(r.pick(&TYPES), len, r.pick(&SECTIONS));
        if step % 10 == 0 {
            p.spectrum(SpectrumType::FlowSourceTf, 2048, FIRST_PHARYNX);
        }
    }
    p.check("state_between_calls");
}

/// Speed, not a check (`--ignored --nocapture`; `--release` for the optimised build): the time
/// of one transfer function (getSpectrum, FLOW_SOURCE_TF, as the API asks for it) with a changed
/// tube, so all matrices again, and with the same tube, the transfer function only; the C++ beside
/// it (the oracle, built at -O2), and the time of a new TlModel (24 MB of matrices).
#[test]
#[ignore]
fn speed() {
    use std::time::Instant;
    let runs = [(2000, 512, true), (500, 2048, true), (300, 2048, false)];
    let mut inp = Input::default();
    for (repeats, len, lumped) in runs {
        inp.i(repeats);
        inp.i(len);
        inp.i(lumped as i32);
        inp.nl();
    }
    let path = scratch("tl_model").join("speed.txt");
    std::fs::write(&path, &inp.0).unwrap();
    let cpp: Vec<f64> = oracle("tl_model", &["bench", path.to_str().unwrap()])
        .split_whitespace()
        .map(|w| w.parse().unwrap())
        .collect();
    std::fs::remove_file(&path).ok();

    for (n, (repeats, len, lumped)) in runs.into_iter().enumerate() {
        let t0 = Instant::now();
        let mut m = TlModel::new();
        let t_new = t0.elapsed().as_secs_f64();
        m.options.lumped_elements = lumped;
        let mut s = ComplexSignal::default();
        m.get_spectrum(SpectrumType::FlowSourceTf, &mut s, len, FIRST_PHARYNX);
        let t0 = Instant::now();
        for i in 0..repeats {
            m.tube.pharynx_mouth_section[20].area_cm2 = 1.0 + i as f64 * 1e-6;
            m.get_spectrum(SpectrumType::FlowSourceTf, &mut s, len, FIRST_PHARYNX);
        }
        let t_changed = t0.elapsed().as_secs_f64() / repeats as f64;
        let t0 = Instant::now();
        for _ in 0..repeats {
            m.get_spectrum(SpectrumType::FlowSourceTf, &mut s, len, FIRST_PHARYNX);
        }
        let t_same = t0.elapsed().as_secs_f64() / repeats as f64;
        let c = &cpp[3 * n..3 * n + 3];
        eprintln!(
            "{len} points, {}: new tube {:.0} us (C++ {:.0}), same tube {:.0} us (C++ {:.0}); \
             new TlModel {:.1} ms (C++ {:.1})",
            if lumped { "lumped elements" } else { "wave propagation" },
            t_changed * 1e6,
            c[0] * 1e6,
            t_same * 1e6,
            c[1] * 1e6,
            t_new * 1e3,
            c[2] * 1e3
        );
    }
}
