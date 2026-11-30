// Checks the `base` part of the port against VocalTractLab's C++ (reference/oracle/base.cpp):
// Constants, Geometry, Splines, XmlNode/XmlHelper, Matrix2x2, TimeFunction, Tube, AudioFile.
//
// Every number is asked for to the last bit: tolerance 0, and the sign of a zero counts too
// (NaN equals NaN, whatever its payload). Text and files are compared byte for byte.
// The inputs come from fixed seeds, with edge values mixed in.

mod common;
use common::*;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use vtl::constants::*;
use vtl::geometry::*;
use vtl::matrix2x2::*;
use vtl::splines::*;
use vtl::time_function::*;
use vtl::tube::*;
use vtl::wav::*;
use vtl::xml::*;

// ----------------------------------------------------------------------------
// Harness.
// ----------------------------------------------------------------------------

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }
    fn int(&mut self, a: i64, b: i64) -> i64 {
        a + (self.next() % ((b - a + 1) as u64)) as i64
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[(self.next() % xs.len() as u64) as usize]
    }
}

const SPECIAL: [f64; 16] = [
    0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e-300, -1e-300, 1e300, -1e300, 1e-9, 0.01, -0.01, 1.01, 0.125,
];

/// Writes a script for the oracle while it draws the inputs.
struct Gen {
    rng: Rng,
    script: String,
    last: f64,
}

impl Gen {
    fn new(seed: u64) -> Self {
        Gen { rng: Rng(seed), script: String::new(), last: 1.0 }
    }
    fn op(&mut self, s: &str) {
        self.script.push('\n');
        self.script.push_str(s);
    }
    /// A number into the script ({:e} is the shortest exact form, which strtod reads back).
    fn put(&mut self, x: f64) -> f64 {
        write!(self.script, " {:e}", x).unwrap();
        x
    }
    fn put_i(&mut self, i: i64) -> i64 {
        write!(self.script, " {}", i).unwrap();
        i
    }
    fn val(&mut self) -> f64 {
        let v = match self.rng.int(0, 19) {
            0 => self.rng.pick(&SPECIAL),
            1 | 2 => self.rng.int(-3, 3) as f64,
            3 => self.last,
            4 => self.rng.int(-80, 80) as f64 / 8.0,
            _ => self.rng.uniform(-10.0, 10.0),
        };
        self.last = v;
        v
    }
    /// A value, now and then NaN or infinite.
    fn wild(&mut self) -> f64 {
        if self.rng.chance(0.03) {
            self.rng.pick(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
        } else {
            self.val()
        }
    }
    /// An angle: finite (the C++ normalizes angles in loops) but now and then NaN.
    fn angle(&mut self) -> f64 {
        if self.rng.chance(0.15) {
            self.rng.pick(&[0.0, M_PI, 2.0 * M_PI, -2.0 * M_PI, 0.5 * M_PI, -M_PI, 4.0 * M_PI, 1e-17, f64::NAN, -0.0])
        } else {
            self.rng.uniform(-20.0, 20.0)
        }
    }
    /// A curve parameter around [0, 1].
    fn param(&mut self) -> f64 {
        if self.rng.chance(0.25) {
            self.rng.pick(&[
                0.0, 1.0, 0.5, 1e-7, -1e-7, 1.0 - 1e-7, 1.0 + 1e-7, 2.0, -1.0, 1e10, -1e10, f64::NAN, 0.25, 0.75,
                1.0 / 3.0, -0.0,
            ])
        } else {
            self.rng.uniform(-0.3, 1.3)
        }
    }
    fn w(&mut self) -> f64 {
        let v = self.wild();
        self.put(v)
    }
    fn a(&mut self) -> f64 {
        let v = self.angle();
        self.put(v)
    }
    fn t(&mut self) -> f64 {
        let v = self.param();
        self.put(v)
    }
    fn u(&mut self, a: f64, b: f64) -> f64 {
        let v = self.rng.uniform(a, b);
        self.put(v)
    }
    fn i(&mut self, a: i64, b: i64) -> i64 {
        let v = self.rng.int(a, b);
        self.put_i(v)
    }
    fn p2(&mut self) -> Point2D {
        Point2D::new(self.w(), self.w())
    }
    fn p3(&mut self) -> Point3D {
        Point3D::new(self.w(), self.w(), self.w())
    }
}

/// The numbers of one result, in the order the oracle prints them.
struct O {
    op: String,
    v: Vec<f64>,
}

impl O {
    fn new(op: &str) -> Self {
        O { op: op.to_string(), v: Vec::new() }
    }
    fn d(&mut self, x: f64) {
        self.v.push(x);
    }
    fn b(&mut self, b: bool) {
        self.v.push(if b { 1.0 } else { 0.0 });
    }
    fn i(&mut self, i: i64) {
        self.v.push(i as f64);
    }
    fn p2(&mut self, p: Point2D) {
        self.d(p.x);
        self.d(p.y);
    }
    fn p3(&mut self, p: Point3D) {
        self.d(p.x);
        self.d(p.y);
        self.d(p.z);
    }
}

/// A scratch folder for one test, emptied first.
fn dir(test: &str) -> PathBuf {
    let d = scratch(&format!("base-{test}"));
    for e in std::fs::read_dir(&d).unwrap() {
        let _ = std::fs::remove_file(e.unwrap().path());
    }
    d
}

/// Removes a passed test's scratch folder.
fn done(d: &Path) {
    let _ = std::fs::remove_dir_all(d);
}

fn path_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Runs the oracle on a script file and returns all it printed.
fn run_script(cmd: &str, d: &Path, name: &str, script: &str) -> String {
    let p = d.join(name);
    std::fs::write(&p, script).unwrap();
    oracle("base", &[cmd, path_str(&p)])
}

/// The "R <op> numbers..." lines.
fn r_lines(text: &str) -> Vec<(String, Vec<f64>)> {
    text.lines()
        .filter(|l| l.starts_with("R "))
        .map(|l| {
            let mut t = l.split_whitespace();
            t.next();
            let op = t.next().unwrap().to_string();
            let v = t.map(|w| w.parse::<f64>().unwrap_or_else(|_| panic!("not a number in {l:?}: {w}"))).collect();
            (op, v)
        })
        .collect()
}

/// Bit for bit: assert_close with tolerance 0, and the sign of zero.
fn exact(what: &str, got: &[f64], want: &[f64]) {
    assert_close(what, got, want, 0.0);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        assert!(same, "{what}: [{i}] differs in the last bit (got {g:?}, C++ {w:?})");
    }
}

/// Compares every result with the C++; returns how many numbers were compared.
fn compare(what: &str, rust: &[O], cpp: &[(String, Vec<f64>)]) -> usize {
    assert_eq!(rust.len(), cpp.len(), "{what}: {} results, the C++ has {}", rust.len(), cpp.len());
    let mut n = 0;
    for (k, (r, (op, c))) in rust.iter().zip(cpp).enumerate() {
        assert_eq!(&r.op, op, "{what} #{k}: another operation");
        exact(&format!("{what} #{k} {op}"), &r.v, c);
        n += c.len();
    }
    n
}

// ----------------------------------------------------------------------------
// Constants.
// ----------------------------------------------------------------------------

#[test]
fn constants() {
    let mut o = O::new("constants");
    for x in [
        STATIC_PRESSURE_CGS,
        AMBIENT_DENSITY_CGS,
        ADIABATIC_CONSTANT,
        SOUND_VELOCITY_CGS,
        AIR_VISCOSITY_CGS,
        SPECIFIC_HEAT_CGS,
        HEAT_CONDUCTION_CGS,
        CRITICAL_REYNOLDS_NUMBER,
    ] {
        o.d(x);
    }
    o.i(SAMPLING_RATE as i64);
    o.d(SYNTHETIC_SPEECH_BANDWIDTH_HZ);
    o.d(M_PI);
    o.i(MAX_SPLINE_POINTS as i64);
    o.i(MAX_SPLINE_SEGMENTS as i64);
    o.i(NUM_ELLIPSE_PROPS as i64);
    for k in [
        Tube::NUM_TRACHEA_SECTIONS,
        Tube::NUM_GLOTTIS_SECTIONS,
        Tube::NUM_PHARYNX_SECTIONS,
        Tube::NUM_MOUTH_SECTIONS,
        Tube::NUM_PHARYNX_MOUTH_SECTIONS,
        Tube::NUM_NOSE_SECTIONS,
        Tube::NUM_SINUS_SECTIONS,
        Tube::NUM_FOSSA_SECTIONS,
        Tube::NUM_SECTIONS,
        Tube::FIRST_TRACHEA_SECTION,
        Tube::FIRST_GLOTTIS_SECTION,
        Tube::LOWER_GLOTTIS_SECTION,
        Tube::UPPER_GLOTTIS_SECTION,
        Tube::FIRST_PHARYNX_SECTION,
        Tube::FIRST_MOUTH_SECTION,
        Tube::FIRST_NOSE_SECTION,
        Tube::FIRST_FOSSA_SECTION,
        Tube::FIRST_SINUS_SECTION,
        Tube::LAST_TRACHEA_SECTION,
        Tube::LAST_PHARYNX_SECTION,
        Tube::LAST_MOUTH_SECTION,
        Tube::LAST_NOSE_SECTION,
        Tube::LAST_FOSSA_SECTION,
        Tube::LAST_SINUS_SECTION,
        Tube::FOSSA_COUPLING_SECTION,
    ] {
        o.i(k as i64);
    }
    for k in Tube::SINUS_COUPLING_SECTION {
        o.i(k as i64);
    }
    for x in [
        Tube::STANDARD_WALL_MASS_CGS,
        Tube::STANDARD_WALL_RESISTANCE_CGS,
        Tube::STANDARD_WALL_STIFFNESS_CGS,
        Tube::MIN_AREA_CM2,
        Tube::DEFAULT_ASPIRATION_STRENGTH_DB,
        Tube::DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM,
        Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM,
        Tube::DEFAULT_PIRIFORM_FOSSA_LENGTH_CM,
        Tube::DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3,
    ] {
        o.d(x);
    }
    o.i(Articulator::NUM_ARTICULATORS as i64);
    for c in Tube::ARTICULATOR_LETTER {
        o.i(c as i64);
    }
    let cpp = r_lines(&oracle("base", &["constants"]));
    let n = compare("constants", &[o], &cpp);
    println!("constants: {n} numbers, bit-exact");
}

// ----------------------------------------------------------------------------
// Geometry.
// ----------------------------------------------------------------------------

fn geometry_case(g: &mut Gen, kind: usize) -> O {
    match kind {
        0 => {
            g.op("p2");
            let p = g.p2();
            let q = g.p2();
            let d = g.w();
            let ang = g.a();
            let mut o = O::new("p2");
            o.p2(p + q);
            o.p2(p - q);
            o.p2(p * d);
            o.p2(d * p);
            o.p2(p / d);
            o.p2(-p);
            o.b(p == q);
            o.b(p != q);
            let mut t = p;
            t += q;
            o.p2(t);
            t = p;
            t -= q;
            o.p2(t);
            t = p;
            t *= d;
            o.p2(t);
            t = p;
            t /= d;
            o.p2(t);
            o.d(p.magnitude());
            o.d(p.square_magnitude());
            t = p;
            let r = t.normalize();
            o.p2(r);
            o.p2(t);
            t = p;
            let r = t.turn_right();
            o.p2(r);
            o.p2(t);
            t = p;
            let r = t.turn_left();
            o.p2(r);
            o.p2(t);
            t = p;
            t.turn(ang);
            o.p2(t);
            o.d(scalar_product_2d(&p, &q));
            o.p3(p.to_point3d());
            t.set(d, ang);
            o.p2(t);
            o
        }
        1 => {
            g.op("p2v");
            let p = g.p2();
            let vp = g.p2();
            let vv = g.p2();
            let a = if g.rng.chance(0.1) { p } else { Point2D::new(g.wild(), g.wild()) };
            g.put(a.x);
            g.put(a.y);
            let v = Vector2D::new(vp, vv);
            let mut o = O::new("p2v");
            o.b(p.is_right_from(&v));
            o.b(p.is_left_from(&v));
            o.d(p.get_distance_from(v));
            let mut t = p;
            t.lean_on(v, a);
            o.p2(t);
            o
        }
        2 => {
            g.op("p3");
            let p = g.p3();
            let q = if g.rng.chance(0.1) { p } else { Point3D::new(g.wild(), g.wild(), g.wild()) };
            g.put(q.x);
            g.put(q.y);
            g.put(q.z);
            let d = g.w();
            let vp = g.p2();
            let vv = g.p2();
            let v = Vector2D::new(vp, vv);
            let mut o = O::new("p3");
            o.p3(p + q);
            o.p3(p - q);
            o.p3(p * d);
            o.p3(d * p);
            o.p3(p / d);
            o.p3(-p);
            o.b(p == q);
            o.b(p != q);
            let mut t = p;
            t += q;
            o.p3(t);
            t = p;
            t -= q;
            o.p3(t);
            t = p;
            t *= d;
            o.p3(t);
            t = p;
            t /= d;
            o.p3(t);
            o.d(p.magnitude());
            t = p;
            let r = t.normalize();
            o.p3(r);
            o.p3(t);
            o.p2(p.to_point2d());
            o.b(p.is_right_from(&v));
            o.d(scalar_product_3d(&p, &q));
            o.p3(cross_product(&p, &q));
            t.set(d, d, d);
            o.p3(t);
            o
        }
        3 => {
            g.op("v2");
            let p = g.p2();
            let v = g.p2();
            let bp = g.p2();
            let w = if g.rng.chance(0.1) { v * 2.0 } else { Point2D::new(g.wild(), g.wild()) };
            g.put(w.x);
            g.put(w.y);
            let l0 = g.p2();
            let l1 = if g.rng.chance(0.1) { l0 } else { Point2D::new(g.wild(), g.wild()) };
            g.put(l1.x);
            g.put(l1.y);
            let m0 = g.p3();
            let m1 = g.p3();
            let t = g.t();
            let vv = Vector2D::new(p, v);
            let mut o = O::new("v2");
            let (x, tt) = vv.get_intersection_vector(Vector2D::new(bp, w));
            o.p2(x);
            o.d(tt);
            let (x, tt, ok) = vv.get_intersection_line2d(Line2D::new(l0, l1));
            o.p2(x);
            o.d(tt);
            o.b(ok);
            let (x, tt, ok) = vv.get_intersection_line3d(Line3D::new(m0, m1));
            o.p3(x);
            o.d(tt);
            o.b(ok);
            o.p2(vv.get_point(t));
            o.d(vv.get_length(t));
            o.b(vv.is_not_null());
            let mut ww = vv;
            ww.normalize();
            o.p2(ww.p);
            o.p2(ww.v);
            let mut z = Vector2D::default();
            o.p2(z.p);
            o.p2(z.v);
            z.set(bp, w);
            o.p2(z.p);
            o.p2(z.v);
            z = vv;
            o.p2(z.p);
            o.p2(z.v);
            o
        }
        4 => {
            g.op("l2");
            let a0 = g.p2();
            let a1 = if g.rng.chance(0.1) { a0 } else { Point2D::new(g.wild(), g.wild()) };
            g.put(a1.x);
            g.put(a1.y);
            let bp = g.p2();
            let w = if g.rng.chance(0.1) { a1 - a0 } else { Point2D::new(g.wild(), g.wild()) };
            g.put(w.x);
            g.put(w.y);
            let l0 = g.p2();
            let l1 = g.p2();
            let t = g.t();
            let q = g.p2();
            let l = Line2D::new(a0, a1);
            let mut o = O::new("l2");
            let (x, tt, ok) = l.get_intersection_vector(Vector2D::new(bp, w));
            o.p2(x);
            o.d(tt);
            o.b(ok);
            let (x, tt, ok) = l.get_intersection_line2d(Line2D::new(l0, l1));
            o.p2(x);
            o.d(tt);
            o.b(ok);
            o.p2(l.get_point(t));
            o.d(l.get_length());
            o.b(l.encloses(q));
            let mut z = Line2D::default();
            o.p2(z.p[0]);
            o.p2(z.p[1]);
            z.set(l0, l1);
            o.p2(z.p[0]);
            o.p2(z.p[1]);
            o
        }
        5 => {
            g.op("l3");
            let a0 = g.p3();
            let a1 = g.p3();
            let bp = g.p2();
            let w = g.p2();
            let t = g.t();
            let l = Line3D::new(a0, a1);
            let mut o = O::new("l3");
            let (x, tt, ok) = l.get_intersection_vector(Vector2D::new(bp, w));
            o.p3(x);
            o.d(tt);
            o.b(ok);
            o.p3(l.get_point(t));
            o.d(l.get_length());
            let mut z = Line3D::default();
            o.p3(z.p[0]);
            o.p3(z.p[1]);
            z.set(a1, a0);
            o.p3(z.p[0]);
            o.p3(z.p[1]);
            o
        }
        6 => {
            g.op("circ");
            let m = g.p2();
            let r = if g.rng.chance(0.1) { g.rng.pick(&[0.0, -1.0, 1e-9]) } else { g.rng.uniform(0.1, 6.0) };
            g.put(r);
            let a0 = g.a();
            let a1 = if g.rng.chance(0.1) { a0 } else { g.angle() };
            g.put(a1);
            let ang = g.a();
            // Points and lines near the circle, so that it is intersected.
            let near = |g: &mut Gen| {
                let p = Point2D::new(m.x + g.rng.uniform(-8.0, 8.0), m.y + g.rng.uniform(-8.0, 8.0));
                let p = if g.rng.chance(0.05) { Point2D::new(g.wild(), g.wild()) } else { p };
                g.put(p.x);
                g.put(p.y);
                p
            };
            let p = near(g);
            let v = g.p2();
            let l0 = near(g);
            let l1 = near(g);
            let h = near(g);
            let km = near(g);
            let kr = g.u(0.0, 5.0);
            let b0 = g.a();
            let b1 = g.a();
            let mut c = Circle::new(m, r);
            let mut o = O::new("circ");
            o.d(c.get_length());
            c.set_valid_arc(a0, a1);
            o.d(c.arc_angle[0]);
            o.d(c.arc_angle[1]);
            o.d(c.get_length());
            o.d(c.get_length_between(b0, b1));
            o.p2(c.get_point(ang));
            let n = c.get_normal(ang);
            o.p2(n.p);
            o.p2(n.v);
            let (x, ia, ok) = c.get_intersection_vector(Vector2D::new(p, v));
            o.p2(x);
            o.d(ia);
            o.b(ok);
            let (x, ia, ok) = c.get_intersection_line2d(Line2D::new(l0, l1));
            o.p2(x);
            o.d(ia);
            o.b(ok);
            o.d(c.get_tangent_contact_angle(h, false));
            o.d(c.get_tangent_contact_angle(h, true));
            o.d(c.get_bend());
            o.b(c.is_including_point(h));
            o.b(c.is_including_line(Line2D::new(l0, l1)));
            o.b(c.has_intersection_with(Line2D::new(l0, l1)));
            let tl = c.get_common_left_tangent_with(Circle::new(km, kr));
            o.p2(tl.p[0]);
            o.p2(tl.p[1]);
            o.d(get_circle_tangent(h, m, r, false));
            o.d(get_circle_tangent(h, m, r, true));
            let z = Circle::default();
            o.p2(z.m);
            o.d(z.r);
            o.d(z.arc_angle[0]);
            o.d(z.arc_angle[1]);
            o
        }
        _ => {
            g.op("ell");
            let m = g.p2();
            let hw = g.w();
            let hh = g.w();
            let t1 = g.t();
            let t2 = g.t();
            let t3 = g.t();
            let ang = g.a();
            let h = g.p2();
            let cc = g.p2();
            let a = g.w();
            let b = g.w();
            let el = Ellipse2D::new(m, hw, hh);
            let mut o = O::new("ell");
            o.p2(el.m);
            o.d(el.half_width);
            o.d(el.half_height);
            o.p2(el.get_point(ang));
            o.d(el.get_perimeter());
            o.d(el.get_angle(t1));
            o.d(el.get_angle(t2));
            o.d(el.get_angle(t3));
            o.d(get_ellipse_tangent(h, cc, a, b, false));
            o.d(get_ellipse_tangent(h, cc, a, b, true));
            let mut z = Ellipse2D::default();
            o.d(z.get_perimeter());
            o.d(z.get_angle(t1));
            z.set(cc, a, b);
            o.d(z.get_perimeter());
            o.d(z.get_angle(t2));
            o
        }
    }
}

#[test]
fn geometry() {
    let d = dir("geometry");
    let mut g = Gen::new(0x6765_6f6d);
    let mut rust = Vec::new();
    const PER_KIND: usize = 3000;
    for k in 0..8 * PER_KIND {
        rust.push(geometry_case(&mut g, k % 8));
    }
    let cpp = r_lines(&run_script("geometry", &d, "geometry.txt", &g.script));
    let n = compare("geometry", &rust, &cpp);
    println!("geometry: {} cases, {n} numbers, bit-exact", rust.len());
    done(&d);
}

// ----------------------------------------------------------------------------
// Splines.
// ----------------------------------------------------------------------------

/// A number of control points (C++ int), and how many points follow it in the script.
fn point_count(g: &mut Gen) -> (i64, usize) {
    let n = if g.rng.chance(0.03) {
        g.rng.pick(&[255, 256, 257, 300, -1, -5])
    } else {
        g.rng.pick(&[0, 1, 2, 2, 3, 3, 4, 5, 6, 8, 12, 20, 40])
    };
    g.put_i(n);
    (n, n.clamp(0, MAX_SPLINE_POINTS as i64) as usize)
}

fn spline_p2s(g: &mut Gen, count: usize) -> Vec<Point2D> {
    let mut v: Vec<Point2D> = Vec::new();
    for _ in 0..count {
        let p = if !v.is_empty() && g.rng.chance(0.08) {
            *v.last().unwrap()
        } else {
            Point2D::new(g.rng.uniform(-5.0, 5.0), if g.rng.chance(0.1) { g.val() } else { g.rng.uniform(-5.0, 5.0) })
        };
        g.put(p.x);
        g.put(p.y);
        v.push(p);
    }
    v
}

fn spline_p3s(g: &mut Gen, count: usize) -> Vec<Point3D> {
    let mut v: Vec<Point3D> = Vec::new();
    for _ in 0..count {
        let p = if !v.is_empty() && g.rng.chance(0.08) {
            *v.last().unwrap()
        } else {
            Point3D::new(g.rng.uniform(-5.0, 5.0), g.rng.uniform(-5.0, 5.0), if g.rng.chance(0.1) { g.val() } else { g.rng.uniform(-5.0, 5.0) })
        };
        g.put(p.x);
        g.put(p.y);
        g.put(p.z);
        v.push(p);
    }
    v
}

fn weights(g: &mut Gen, count: usize) -> Vec<f64> {
    (0..count)
        .map(|_| {
            let w = if g.rng.chance(0.1) { g.rng.pick(&[0.0, 1.0, -1.0, 2.0]) } else { g.rng.uniform(0.1, 3.0) };
            g.put(w)
        })
        .collect()
}

fn curve<'a>(k: i64, s3: &'a mut Spline3D, b3: &'a mut BezierCurve3D, l3: &'a mut LineStrip3D) -> &'a mut dyn Spline3DCurve {
    match k {
        0 => s3,
        1 => b3,
        _ => l3,
    }
}

#[test]
fn splines() {
    let d = dir("splines");
    let mut g = Gen::new(0x7370_6c69);
    let mut rust = Vec::new();
    let mut l2 = LineStrip2D::new();
    let mut s3 = Spline3D::new();
    let mut b3 = BezierCurve3D::new();
    let mut l3 = LineStrip3D::new();

    for _ in 0..12000 {
        let r = g.rng.int(0, 99);
        if r < 45 {
            // LineStrip2D.
            let o = match g.rng.int(0, 21) {
                0 => {
                    g.op("new2");
                    l2 = LineStrip2D::new();
                    let mut o = O::new("new2");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                1 => {
                    g.op("new2p");
                    let (n, c) = point_count(&mut g);
                    let p = spline_p2s(&mut g, c);
                    l2 = LineStrip2D::with_points(n as i32, Some(&p));
                    let mut o = O::new("new2p");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                2 | 3 => {
                    g.op("l2 set");
                    let (n, c) = point_count(&mut g);
                    let p = spline_p2s(&mut g, c);
                    l2.set_points(n as i32, Some(&p));
                    let mut o = O::new("set");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                4 => {
                    g.op("l2 setnull");
                    let n = g.i(-1, 5);
                    l2.set_points(n as i32, None);
                    let mut o = O::new("setnull");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                5 => {
                    g.op("l2 reset");
                    let n = g.i(-2, 6);
                    l2.reset(n as i32);
                    let mut o = O::new("reset");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                6 => {
                    g.op("l2 setp");
                    let i = g.i(-1, l2.get_num_points() as i64);
                    let p = g.p2();
                    l2.set_point(i as i32, p);
                    let mut o = O::new("setp");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                7 => {
                    g.op("l2 add");
                    let p = Point2D::new(g.u(-5.0, 5.0), g.u(-5.0, 5.0));
                    l2.add_point(p);
                    let mut o = O::new("add");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                8 => {
                    g.op("l2 del");
                    l2.del_point();
                    let mut o = O::new("del");
                    o.i(l2.get_num_points() as i64);
                    o
                }
                9..=11 => {
                    g.op("l2 pt");
                    let t = g.t();
                    let mut o = O::new("pt");
                    o.p2(l2.get_point(t));
                    o
                }
                12 | 13 => {
                    g.op("l2 fv");
                    let x = if g.rng.chance(0.2) && l2.get_num_points() > 0 {
                        let i = g.rng.int(0, l2.get_num_points() as i64 - 1) as i32;
                        l2.get_control_point(i).x
                    } else {
                        g.wild()
                    };
                    g.put(x);
                    let mut o = O::new("fv");
                    o.d(l2.get_function_value(x));
                    o
                }
                14 => {
                    g.op("l2 tan");
                    let t = g.t();
                    let mut o = O::new("tan");
                    o.p2(l2.get_tangent(t));
                    o
                }
                15 => {
                    // With no points the C++ reads pos[-1]; not asked.
                    if l2.get_num_points() < 1 {
                        continue;
                    }
                    g.op("l2 cp");
                    let i = g.i(-2, l2.get_num_points() as i64 + 2);
                    let mut o = O::new("cp");
                    o.d(l2.get_curve_param(i as i32));
                    o
                }
                16 => {
                    g.op("l2 ctl");
                    let i = g.i(-2, l2.get_num_points() as i64 + 2);
                    let mut o = O::new("ctl");
                    o.p2(l2.get_control_point(i as i32));
                    o
                }
                k => {
                    let f = ["ci", "fi", "si"][(k % 3) as usize];
                    g.op(&format!("l2 {f}"));
                    let q = if g.rng.chance(0.2) && l2.get_num_points() > 0 {
                        let i = g.rng.int(0, l2.get_num_points() as i64 - 1) as i32;
                        let p = l2.get_control_point(i);
                        g.put(p.x);
                        g.put(p.y);
                        p
                    } else {
                        Point2D::new(g.u(-6.0, 6.0), g.u(-6.0, 6.0))
                    };
                    let v = if g.rng.chance(0.05) { Point2D::new(g.put(0.0), g.put(0.0)) } else { g.p2() };
                    let (ok, t, x) = match f {
                        "ci" => l2.get_closest_intersection(q, v),
                        "fi" => l2.get_first_intersection(q, v),
                        _ => l2.get_special_intersection(q, v),
                    };
                    let mut o = O::new(f);
                    o.b(ok);
                    o.d(t);
                    o.p2(x);
                    o
                }
            };
            rust.push(o);
        } else {
            // Spline3D (0), BezierCurve3D (1), LineStrip3D (2).
            let k = g.rng.int(0, 2);
            // Many Bezier points make each change cost n^3: keep them few.
            let o = match g.rng.int(0, 21) {
                0 => {
                    g.op("new3");
                    g.put_i(k);
                    match k {
                        0 => s3 = Spline3D::new(),
                        1 => b3 = BezierCurve3D::new(),
                        _ => l3 = LineStrip3D::new(),
                    }
                    let mut o = O::new("new3");
                    o.i(curve(k, &mut s3, &mut b3, &mut l3).spline().get_num_points() as i64);
                    o
                }
                1 => {
                    g.op("new3p");
                    g.put_i(k);
                    let (n, c) = point_count(&mut g);
                    let p = spline_p3s(&mut g, c);
                    match k {
                        0 => s3 = Spline3D::with_points(n as i32, Some(&p)),
                        1 => b3 = BezierCurve3D::with_points(n as i32, Some(&p)),
                        _ => l3 = LineStrip3D::with_points(n as i32, Some(&p)),
                    }
                    let mut o = O::new("new3p");
                    o.i(curve(k, &mut s3, &mut b3, &mut l3).spline().get_num_points() as i64);
                    o
                }
                2 => {
                    let k = k % 2;
                    g.op("new3w");
                    g.put_i(k);
                    let (n, c) = point_count(&mut g);
                    let p = spline_p3s(&mut g, c);
                    let w = weights(&mut g, c);
                    match k {
                        0 => s3 = Spline3D::with_points_weighted(n as i32, Some(&p), Some(&w)),
                        _ => b3 = BezierCurve3D::with_points_weighted(n as i32, Some(&p), Some(&w)),
                    }
                    let mut o = O::new("new3w");
                    o.i(curve(k, &mut s3, &mut b3, &mut l3).spline().get_num_points() as i64);
                    o
                }
                3 | 4 => {
                    g.op(&format!("c3 {k} set"));
                    let (n, c) = point_count(&mut g);
                    let p = spline_p3s(&mut g, c);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().set_points(n as i32, Some(&p));
                    let mut o = O::new("set");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                5 => {
                    g.op(&format!("c3 {k} setw"));
                    let (n, c) = point_count(&mut g);
                    let p = spline_p3s(&mut g, c);
                    let w = weights(&mut g, c);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().set_points_weighted(n as i32, Some(&p), Some(&w));
                    let mut o = O::new("setw");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                6 => {
                    g.op(&format!("c3 {k} setnull"));
                    let n = g.i(-1, 5);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().set_points(n as i32, None);
                    let mut o = O::new("setnull");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                7 => {
                    g.op(&format!("c3 {k} setnullw"));
                    let n = g.i(0, 4);
                    let p = spline_p3s(&mut g, n as usize);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().set_points_weighted(n as i32, Some(&p), None);
                    let mut o = O::new("setnullw");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                8 => {
                    g.op(&format!("c3 {k} reset"));
                    let n = g.i(-2, 6);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().reset(n as i32);
                    let mut o = O::new("reset");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                9 => {
                    g.op(&format!("c3 {k} setp"));
                    let np = curve(k, &mut s3, &mut b3, &mut l3).spline().get_num_points() as i64;
                    let i = g.i(-1, np);
                    let p = g.p3();
                    let w = g.u(0.0, 2.0);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().set_point(i as i32, p, w);
                    let mut o = O::new("setp");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                10 => {
                    g.op(&format!("c3 {k} add"));
                    let p = Point3D::new(g.u(-5.0, 5.0), g.u(-5.0, 5.0), g.u(-5.0, 5.0));
                    let w = g.u(0.1, 2.0);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    cv.spline_mut().add_point(p, w);
                    let mut o = O::new("add");
                    o.i(cv.spline().get_num_points() as i64);
                    o
                }
                11..=13 => {
                    g.op(&format!("c3 {k} pt"));
                    let t = g.t();
                    let mut o = O::new("pt");
                    o.p3(curve(k, &mut s3, &mut b3, &mut l3).get_point(t));
                    o
                }
                14 => {
                    g.op(&format!("c3 {k} tan"));
                    let t = g.t();
                    let mut o = O::new("tan");
                    o.p3(curve(k, &mut s3, &mut b3, &mut l3).get_tangent(t));
                    o
                }
                15 => {
                    g.op(&format!("c3 {k} up"));
                    let t = g.t();
                    let mut o = O::new("up");
                    o.d(curve(k, &mut s3, &mut b3, &mut l3).get_uniform_param(t));
                    o
                }
                16 | 17 => {
                    g.op(&format!("c3 {k} is"));
                    let pp = Point3D::new(g.u(-4.0, 4.0), g.u(-4.0, 4.0), g.u(-4.0, 4.0));
                    let pn = if g.rng.chance(0.1) { Point3D::new(g.put(0.0), g.put(0.0), g.put(0.0)) } else { g.p3() };
                    let (t0, t1) = if g.rng.chance(0.8) { (g.put(0.0), g.put(1.0)) } else { (g.t(), g.t()) };
                    let mut o = O::new("is");
                    o.d(curve(k, &mut s3, &mut b3, &mut l3).get_intersection(pp, pn, t0, t1));
                    o
                }
                18 => {
                    g.op(&format!("c3 {k} ctl"));
                    let np = curve(k, &mut s3, &mut b3, &mut l3).spline().get_num_points() as i64;
                    let i = g.i(-2, np + 1);
                    let cv = curve(k, &mut s3, &mut b3, &mut l3);
                    let mut o = O::new("ctl");
                    o.p3(cv.spline().get_control_point(i as i32));
                    let (p, w) = cv.spline().get_control_point_weighted(i as i32);
                    o.p3(p);
                    o.d(w);
                    o
                }
                19 => {
                    // LineStrip3D::getCurveParam; with no points the C++ reads pos[-1]: not asked.
                    if l3.get_num_points() < 1 {
                        continue;
                    }
                    g.op("c3 2 cp");
                    let i = g.i(-2, l3.get_num_points() as i64 + 2);
                    let mut o = O::new("cp");
                    o.d(l3.get_curve_param(i as i32));
                    o
                }
                _ => {
                    g.op("c3 2 is2");
                    let pp = Point3D::new(g.u(-4.0, 4.0), g.u(-4.0, 4.0), g.u(-4.0, 4.0));
                    let pn = if g.rng.chance(0.1) { Point3D::new(g.put(0.0), g.put(0.0), g.put(1.0)) } else { g.p3() };
                    let mut o = O::new("is2");
                    o.d(l3.get_intersection(pp, pn));
                    o
                }
            };
            rust.push(o);
        }
    }
    let cpp = r_lines(&run_script("splines", &d, "splines.txt", &g.script));
    let n = compare("splines", &rust, &cpp);
    println!("splines: {} operations, {n} numbers, bit-exact", rust.len());
    done(&d);
}

// ----------------------------------------------------------------------------
// Matrix2x2.
// ----------------------------------------------------------------------------

fn complex_value(g: &mut Gen) -> ComplexValue {
    let part = |g: &mut Gen| {
        let x = if g.rng.chance(0.12) {
            g.rng.pick(&[0.0, -0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e300, -1e300, 1e-300, 1e200])
        } else {
            g.rng.uniform(-3.0, 3.0)
        };
        g.put(x)
    };
    let re = part(g);
    let im = part(g);
    ComplexValue::new(re, im)
}

fn put_c(o: &mut O, c: ComplexValue) {
    o.d(c.real());
    o.d(c.imag());
}

fn put_m(o: &mut O, m: &Matrix2x2) {
    put_c(o, m.a);
    put_c(o, m.b);
    put_c(o, m.c);
    put_c(o, m.d);
}

#[test]
fn matrix2x2() {
    let d = dir("matrix");
    let mut g = Gen::new(0x6d61_7472);
    let mut rust = Vec::new();
    for _ in 0..5000 {
        g.op("m");
        let v: Vec<ComplexValue> = (0..8).map(|_| complex_value(&mut g)).collect();
        let x = Matrix2x2::new(v[0], v[1], v[2], v[3]);
        let y = Matrix2x2::new(v[4], v[5], v[6], v[7]);
        let (a, e) = (v[0], v[4]);
        let mut o = O::new("m");
        put_c(&mut o, a * e);
        put_c(&mut o, a + e);
        put_c(&mut o, a - e);
        put_c(&mut o, -a);
        let mut t = a;
        t *= e;
        put_c(&mut o, t);
        t = a;
        t += e;
        put_c(&mut o, t);
        t = a;
        t -= e;
        put_c(&mut o, t);
        put_m(&mut o, &(x * y));
        put_m(&mut o, &(x + y));
        let mut z = x;
        z *= y;
        put_m(&mut o, &z);
        z = x;
        z += y;
        put_m(&mut o, &z);
        z = x;
        z.invert();
        put_m(&mut o, &z);
        z = x;
        z.unit_matrix();
        put_m(&mut o, &z);
        let mut z = Matrix2x2::default();
        put_m(&mut o, &z);
        z = y;
        put_m(&mut o, &z);
        rust.push(o);
    }
    let cpp = r_lines(&run_script("matrix", &d, "matrix.txt", &g.script));
    let n = compare("matrix2x2", &rust, &cpp);
    println!("matrix2x2: {} cases, {n} numbers, bit-exact", rust.len());
    done(&d);
}

// ----------------------------------------------------------------------------
// TimeFunction.
// ----------------------------------------------------------------------------

#[test]
fn time_function() {
    let d = dir("timefn");
    let mut g = Gen::new(0x7469_6d65);
    let mut rust = Vec::new();
    let mut invalid = 0;
    for k in 0..4000 {
        let op = if k % 2 == 0 { "tf" } else { "tfv" };
        g.op(op);
        let n = if g.rng.chance(0.1) { g.rng.int(0, 2) } else { g.rng.int(0, 20) };
        g.put_i(n);
        // Ascending times with repeats, or now and then not ascending.
        let mut nodes = Vec::new();
        let mut time = g.rng.uniform(-5.0, 5.0);
        let unsorted = g.rng.chance(0.1);
        for _ in 0..n {
            let step = if g.rng.chance(0.15) { 0.0 } else if g.rng.chance(0.05) { 1e-10 } else { g.rng.uniform(0.0, 2.0) };
            time += if unsorted && g.rng.chance(0.3) { -step - 0.1 } else { step };
            let value = if g.rng.chance(0.05) { g.wild() } else { g.rng.uniform(-10.0, 10.0) };
            g.put(time);
            g.put(value);
            nodes.push(Node { time, value });
        }
        let m = 30;
        g.put_i(m);
        let mut xs = Vec::new();
        for j in 0..m {
            let x = if !nodes.is_empty() && j % 3 == 0 {
                nodes[g.rng.int(0, n - 1) as usize].time
            } else if g.rng.chance(0.08) {
                g.rng.pick(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0])
            } else {
                g.rng.uniform(-7.0, 7.0 + 2.0 * n as f64)
            };
            xs.push(g.put(x));
        }
        let mut f = TimeFunction::new();
        let ok = if op == "tf" { f.set_nodes_array(&nodes, n as i32) } else { f.set_nodes(nodes.clone()) };
        if !ok {
            invalid += 1;
        }
        let got = f.get_nodes();
        let mut o = O::new(op);
        o.b(ok);
        o.i(got.len() as i64);
        for nd in got.iter() {
            o.d(nd.time);
            o.d(nd.value);
        }
        for x in xs {
            o.d(f.get_value(x));
        }
        rust.push(o);
    }
    let out = run_script("timefn", &d, "timefn.txt", &g.script);
    let cpp = r_lines(&out);
    let n = compare("time function", &rust, &cpp);
    // The C++ prints an error for each invalid node list, as the Rust does.
    let errors = out.lines().filter(|l| *l == "ERROR: Invalid node list for time function!").count();
    assert_eq!(errors, invalid, "time function: invalid node lists");
    assert!(invalid > 0);

    // TimeFunction::test() prints the same text.
    assert_eq!(TimeFunction::test_text(), oracle("base", &["timefn-test"]), "TimeFunction::test()");
    println!("time function: {} node lists ({invalid} invalid), {n} numbers, bit-exact; test() text equal", rust.len());
    done(&d);
}

// ----------------------------------------------------------------------------
// Tube.
// ----------------------------------------------------------------------------

fn dump_tube(o: &mut O, t: &Tube) {
    for i in 0..Tube::NUM_SECTIONS {
        let s = t.section(i);
        o.d(s.pos_cm);
        o.d(s.area_cm2);
        o.d(s.length_cm);
        o.d(s.volume_cm3);
        o.d(s.wall_mass_cgs);
        o.d(s.wall_stiffness_cgs);
        o.d(s.wall_resistance_cgs);
        o.i(s.articulator as i64);
    }
    o.d(t.teeth_position_cm);
    o.d(t.aspiration_strength_db);
    o.d(t.tongue_tip_side_elevation);
    o.d(t.get_velum_opening_cm2());
    let (a, b, c, d) = t.get_static_tube_dimensions();
    o.d(a);
    o.d(b);
    o.d(c);
    o.d(d);
}

/// A length or area, with values that print as ties in "%6.2f" and values below the minimum.
fn tube_value(g: &mut Gen, lo: f64, hi: f64) -> f64 {
    let x = match g.rng.int(0, 9) {
        0 => g.rng.pick(&[0.0, -0.0, 0.125, 0.375, 0.625, 2.5, 1e-5, Tube::MIN_AREA_CM2, 0.005, 0.015]),
        1 => (g.rng.int((lo * 16.0) as i64, (hi * 16.0) as i64) as f64) / 16.0,
        _ => g.rng.uniform(lo, hi),
    };
    g.put(x)
}

#[test]
fn tube() {
    let d = dir("tube");
    let mut g = Gen::new(0x7475_6265);
    const NT: usize = 4;
    let mut tubes: Vec<Tube> = (0..NT).map(|_| Tube::new()).collect();
    let mut rust = Vec::new();
    let mut prints: Vec<Vec<u8>> = Vec::new();

    for _ in 0..1500 {
        let k = g.rng.int(0, NT as i64 - 1) as usize;
        let op = match g.rng.int(0, 29) {
            0 => "new",
            1..=6 => "pmg",
            7 | 8 => "gg",
            9 => "ga",
            10 | 11 => "velum",
            12 => "asp",
            13 => "sub",
            14 => "subd",
            15 => "nasal",
            16 => "nasald",
            17 => "fossa",
            18 => "fossad",
            19 => "reset",
            20 => "calc",
            21..=23 => "interp",
            24 => "assign",
            25 | 26 => "eq",
            _ => "print",
        };
        g.op(op);
        g.put_i(k as i64);
        match op {
            "new" => tubes[k] = Tube::new(),
            "pmg" => {
                let n = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
                let l: Vec<f64> = (0..n).map(|_| tube_value(&mut g, 0.0, 1.0)).collect();
                let a: Vec<f64> = (0..n).map(|_| tube_value(&mut g, -1.0, 5.0)).collect();
                let art: Vec<Articulator> =
                    (0..n).map(|_| Articulator::from_i32(g.i(0, 4) as i32).unwrap()).collect();
                let inc = g.u(10.0, 20.0);
                let tts = g.u(-1.0, 1.0);
                tubes[k].set_pharynx_mouth_geometry(&l, &a, &art, inc, tts);
            }
            "gg" => {
                let l = [tube_value(&mut g, 0.0, 0.5), tube_value(&mut g, 0.0, 0.5)];
                let a = [tube_value(&mut g, -0.1, 0.5), tube_value(&mut g, -0.1, 0.5)];
                tubes[k].set_glottis_geometry(&l, &a);
            }
            "ga" => {
                let a = tube_value(&mut g, -0.1, 0.5);
                tubes[k].set_glottis_area(a);
            }
            "velum" => {
                let a = tube_value(&mut g, -0.5, 2.0);
                tubes[k].set_velum_opening(a);
            }
            "asp" => {
                let a = g.u(-60.0, 0.0);
                tubes[k].set_aspiration_strength(a);
            }
            "sub" => {
                let l = if g.rng.chance(0.2) { g.put(23.0) } else { g.u(10.0, 30.0) };
                tubes[k].init_subglottal_cavity(l);
            }
            "subd" => tubes[k].init_subglottal_cavity(Tube::DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM),
            "nasal" => {
                let l = if g.rng.chance(0.2) { g.put(11.4) } else { g.u(8.0, 14.0) };
                tubes[k].init_nasal_cavity(l);
            }
            "nasald" => tubes[k].init_nasal_cavity(Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM),
            "fossa" => {
                let l = if g.rng.chance(0.05) { g.put(0.0) } else { g.u(1.0, 5.0) };
                let v = if g.rng.chance(0.2) { g.put(2.0) } else { g.u(0.5, 4.0) };
                tubes[k].init_piriform_fossa(l, v);
            }
            "fossad" => {
                tubes[k].init_piriform_fossa(Tube::DEFAULT_PIRIFORM_FOSSA_LENGTH_CM, Tube::DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3)
            }
            "reset" => tubes[k].reset_dynamic_part(),
            "calc" => tubes[k].calc_positions(),
            "interp" => {
                let l = g.i(0, NT as i64 - 1) as usize;
                let r = g.i(0, NT as i64 - 1) as usize;
                let ratio = if g.rng.chance(0.3) { g.rng.pick(&[0.0, 0.5, 1.0, 0.25]) } else { g.rng.uniform(-0.5, 1.5) };
                g.put(ratio);
                // The C++ may interpolate a tube with itself: it reads both before writing.
                let (lt, rt) = (tubes[l].clone(), tubes[r].clone());
                tubes[k].interpolate(&lt, &rt, ratio);
            }
            "assign" => {
                let j = g.i(0, NT as i64 - 1) as usize;
                tubes[k] = tubes[j].clone();
            }
            "eq" => {
                let j = g.i(0, NT as i64 - 1) as usize;
                let mut o = O::new("eq");
                o.b(tubes[k] == tubes[j]);
                o.b(tubes[k] != tubes[j]);
                rust.push(o);
                continue;
            }
            _ => {
                let mut p = Vec::new();
                tubes[k].print_to(&mut p).unwrap();
                prints.push(p);
                continue;
            }
        }
        let mut o = O::new(op);
        dump_tube(&mut o, &tubes[k]);
        rust.push(o);
    }

    let out = run_script("tube", &d, "tube.txt", &g.script);
    let n = compare("tube", &rust, &r_lines(&out));

    // Tube::print() text, between the oracle's markers.
    let mut cpp_prints: Vec<String> = Vec::new();
    let mut cur: Option<String> = None;
    for line in out.split_inclusive('\n') {
        if line == "P begin\n" {
            cur = Some(String::new());
        } else if line == "P end\n" {
            cpp_prints.push(cur.take().unwrap());
        } else if let Some(c) = cur.as_mut() {
            c.push_str(line);
        }
    }
    assert_eq!(prints.len(), cpp_prints.len(), "tube: print() calls");
    for (k, (r, c)) in prints.iter().zip(&cpp_prints).enumerate() {
        assert_eq!(std::str::from_utf8(r).unwrap(), c, "tube: print() #{k}");
    }
    let eqs = rust.iter().filter(|o| o.op == "eq").count();
    let equal = rust.iter().filter(|o| o.op == "eq" && o.v[0] == 1.0).count();
    assert!(equal > 0 && equal < eqs, "tube: == should see both equal and different tubes");
    println!(
        "tube: {} operations ({eqs} comparisons, {equal} equal), {n} numbers bit-exact, {} print() texts equal",
        rust.len(),
        prints.len()
    );
    done(&d);
}

// ----------------------------------------------------------------------------
// AudioFile (wav).
// ----------------------------------------------------------------------------

fn load_o<T: Sample>(path: &str) -> O {
    let mut a = AudioFile::<T>::new();
    let ok = a.load(path);
    let mut o = O::new("load");
    o.b(ok);
    o.i(a.get_num_channels() as i64);
    o.i(a.get_num_samples_per_channel() as i64);
    o.i(a.get_sample_rate() as i64);
    o.i(a.get_bit_depth() as i64);
    o.d(a.get_length_in_seconds());
    o.b(a.is_mono());
    o.b(a.is_stereo());
    for ch in a.samples.iter() {
        for s in ch.iter() {
            o.d(s.to_f64());
        }
    }
    o
}

fn save_rust<T: Sample>(script: &[f64], fmt: AudioFileFormat, bits: i32, rate: u32, nc: i32, ns: i32, path: &str) -> (bool, String) {
    let mut a = AudioFile::<T>::new();
    a.set_audio_buffer_size(nc, ns);
    let mut k = 0;
    for c in 0..nc as usize {
        for i in 0..ns as usize {
            a.samples[c][i] = T::from_f64(script[k]);
            k += 1;
        }
    }
    a.set_bit_depth(bits);
    a.set_sample_rate(rate);
    (a.save(path, fmt), a.summary_text())
}

fn wav_sample(g: &mut Rng) -> f64 {
    if g.chance(0.1) {
        g.pick(&[
            -1.0,
            1.0,
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0 / 32768.0,
            -1.0 / 32768.0,
            0.99999,
            -0.99999,
            f64::NAN,
            300.0,
            -300.0,
            1e-30,
            1.5,
            -1.5,
            1.0 / 8388608.0,
            -1.0 / 255.0,
        ])
    } else {
        g.uniform(-1.2, 1.2)
    }
}

#[test]
fn wav_save_and_load() {
    let d = dir("wav");
    let mut rng = Rng(0x7761_7621);
    let mut files = 0;
    let mut numbers = 0;
    let mut cases = Vec::new();
    for ty in ["d", "f"] {
        for fmt in ["wave", "aiff"] {
            for bits in [8, 16, 24] {
                for nc in [1, 2] {
                    for ns in [0, 1, 777] {
                        for rate in [44100u32, 8000, 12345] {
                            cases.push((ty, fmt, bits, nc, ns, rate));
                        }
                    }
                }
            }
        }
        // No channels; bit depths the writer does not know (only without samples: with samples
        // the C++ build asserts); no format.
        cases.push((ty, "wave", 16, 0, 0, 44100));
        cases.push((ty, "aiff", 16, 0, 0, 44100));
        cases.push((ty, "wave", 12, 1, 0, 44100));
        cases.push((ty, "wave", 32, 2, 0, 48000));
        cases.push((ty, "aiff", 12, 1, 0, 44100));
        cases.push((ty, "error", 16, 1, 5, 44100));
    }
    for (k, &(ty, fmt, bits, nc, ns, rate)) in cases.iter().enumerate() {
        let mut script = format!("{ty} {fmt} {bits} {rate} {nc} {ns}");
        let mut samples = Vec::new();
        for _ in 0..nc * ns {
            let s = wav_sample(&mut rng);
            write!(script, " {:e}", s).unwrap();
            samples.push(s);
        }
        let cpp_file = d.join(format!("c{k}.{fmt}"));
        let rust_file = d.join(format!("r{k}.{fmt}"));
        let sp = d.join(format!("s{k}.txt"));
        std::fs::write(&sp, &script).unwrap();
        let out = oracle("base", &["wav-save", path_str(&sp), path_str(&cpp_file)]);
        let format = match fmt {
            "wave" => AudioFileFormat::Wave,
            "aiff" => AudioFileFormat::Aiff,
            _ => AudioFileFormat::Error,
        };
        let (ok, summary) = if ty == "d" {
            save_rust::<f64>(&samples, format, bits, rate, nc, ns, path_str(&rust_file))
        } else {
            save_rust::<f32>(&samples, format, bits, rate, nc, ns, path_str(&rust_file))
        };
        let what = format!("wav {ty} {fmt} {bits} bit, {nc} ch, {ns} samples, {rate} Hz");
        let cpp = r_lines(&out);
        let mut o = O::new("save");
        o.b(ok);
        numbers += compare(&what, &[o], &cpp[..1]);
        // printSummary() text: what the oracle printed after the R line, less the C++ save's
        // own error message.
        let cpp_summary: String = out
            .split_inclusive('\n')
            .filter(|l| !l.starts_with("R ") && !l.starts_with("ERROR: couldn't save"))
            .collect();
        assert_eq!(summary, cpp_summary, "{what}: printSummary()");
        assert_eq!(cpp_file.exists(), rust_file.exists(), "{what}: whether a file was written");
        if ok {
            let (c, r) = (std::fs::read(&cpp_file).unwrap(), std::fs::read(&rust_file).unwrap());
            assert!(c == r, "{what}: the written files differ ({} and {} bytes)", c.len(), r.len());
            files += 1;
            // Load the file the C++ wrote, in both.
            let cpp = r_lines(&oracle("base", &["wav-load", ty, path_str(&cpp_file)]));
            let o = if ty == "d" { load_o::<f64>(path_str(&cpp_file)) } else { load_o::<f32>(path_str(&cpp_file)) };
            numbers += compare(&format!("{what}: load"), &[o], &cpp);
        }
    }
    println!("wav: {} save cases, {files} files byte-equal and loaded, {numbers} numbers bit-exact", cases.len());
    done(&d);
}

fn le16(v: &mut Vec<u8>, x: i16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn le32(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn be16(v: &mut Vec<u8>, x: i16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn be32(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&x.to_be_bytes());
}

/// A WAV file with the given header fields and data.
fn wav_bytes(format: i16, nc: i16, rate: i32, byte_rate: i32, block: i16, bits: i16, data: &[u8], data_id: &[u8]) -> Vec<u8> {
    let mut v = b"RIFF".to_vec();
    le32(&mut v, 36 + data.len() as i32);
    v.extend_from_slice(b"WAVEfmt ");
    le32(&mut v, 16);
    le16(&mut v, format);
    le16(&mut v, nc);
    le32(&mut v, rate);
    le32(&mut v, byte_rate);
    le16(&mut v, block);
    le16(&mut v, bits);
    v.extend_from_slice(data_id);
    if !data_id.is_empty() {
        le32(&mut v, data.len() as i32);
        v.extend_from_slice(data);
    }
    v
}

fn aiff_bytes(nc: i16, frames: i32, bits: i16, rate: &[u8; 10], ssnd_size: i32, data: &[u8]) -> Vec<u8> {
    let mut v = b"FORM".to_vec();
    be32(&mut v, 46 + data.len() as i32);
    v.extend_from_slice(b"AIFFCOMM");
    be32(&mut v, 18);
    be16(&mut v, nc);
    be32(&mut v, frames);
    be16(&mut v, bits);
    v.extend_from_slice(rate);
    v.extend_from_slice(b"SSND");
    be32(&mut v, ssnd_size);
    be32(&mut v, 0);
    be32(&mut v, 0);
    v.extend_from_slice(data);
    v
}

#[test]
fn wav_load_odd_files() {
    let d = dir("wavodd");
    let mut rng = Rng(0x6f64_6421);
    let data: Vec<u8> = (0..96).map(|_| rng.next() as u8).collect();
    let r44100 = [64u8, 14, 172, 68, 0, 0, 0, 0, 0, 0];
    let odd_rate = [64u8, 14, 172, 69, 0, 0, 0, 0, 0, 0];
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("junk", [b"JUNK".to_vec(), data.clone()].concat()),
        ("pcm16", wav_bytes(1, 2, 44100, 44100 * 4, 4, 16, &data, b"data")),
        ("pcm8", wav_bytes(1, 1, 8000, 8000, 1, 8, &data, b"data")),
        ("pcm24", wav_bytes(1, 2, 22050, 22050 * 6, 6, 24, &data, b"data")),
        ("float", wav_bytes(3, 1, 44100, 44100 * 4, 4, 32, &data, b"data")),
        ("3ch", wav_bytes(1, 3, 44100, 44100 * 6, 6, 16, &data, b"data")),
        ("0ch", wav_bytes(1, 0, 44100, 0, 0, 16, &data, b"data")),
        ("byterate", wav_bytes(1, 1, 44100, 44101 * 2, 2, 16, &data, b"data")),
        ("block", wav_bytes(1, 1, 44100, 44100 * 2, 3, 16, &data, b"data")),
        ("32bit", wav_bytes(1, 1, 44100, 44100 * 4, 4, 32, &data, b"data")),
        ("12bit", wav_bytes(1, 1, 44100, 44100 * 12 / 8, 1, 12, &data, b"data")),
        ("nodata", wav_bytes(1, 1, 44100, 44100 * 2, 2, 16, &data, b"")),
        // "data" as the last four bytes: the C++ search stops one short of it.
        ("dataatend", [wav_bytes(1, 1, 44100, 44100 * 2, 2, 16, &data, b""), b"data".to_vec()].concat()),
        ("notwave", [b"RIFF".to_vec(), vec![0; 4], b"WAVXfmt ".to_vec(), data.clone(), b"data".to_vec(), vec![0; 8]].concat()),
        ("aiff16", aiff_bytes(2, 24, 16, &r44100, 96 + 8, &data)),
        ("aiff8", aiff_bytes(1, 96, 8, &r44100, 96 + 8, &data)),
        ("aiff24", aiff_bytes(1, 32, 24, &r44100, 96 + 8, &data)),
        ("aiffrate", aiff_bytes(1, 48, 16, &odd_rate, 96 + 8, &data)),
        ("aiff3ch", aiff_bytes(3, 16, 16, &r44100, 96 + 8, &data)),
        ("aiffsize", aiff_bytes(1, 48, 16, &r44100, 96, &data)),
        ("aiffshort", aiff_bytes(1, 60, 16, &r44100, 120 + 8, &data)),
        ("aiff12", aiff_bytes(1, 48, 12, &r44100, 96 + 8, &data)),
        ("notaiff", [b"FORM".to_vec(), vec![0; 4], b"AIFC".to_vec(), data.clone(), b"COMMSSND".to_vec()].concat()),
    ];
    let mut numbers = 0;
    let mut loaded = 0;
    for (name, bytes) in files.iter() {
        let p = d.join(format!("{name}.bin"));
        std::fs::write(&p, bytes).unwrap();
        for ty in ["d", "f"] {
            let cpp = r_lines(&oracle("base", &["wav-load", ty, path_str(&p)]));
            let o = if ty == "d" { load_o::<f64>(path_str(&p)) } else { load_o::<f32>(path_str(&p)) };
            if o.v[0] == 1.0 {
                loaded += 1;
            }
            numbers += compare(&format!("wav load {name} ({ty})"), &[o], &cpp);
        }
    }
    // A file that does not exist.
    let missing = d.join("missing.wav");
    let cpp = r_lines(&oracle("base", &["wav-load", "d", path_str(&missing)]));
    numbers += compare("wav load missing", &[load_o::<f64>(path_str(&missing))], &cpp);
    assert!(loaded > 0);
    println!("wav odd files: {} files, {loaded} loads succeeded, {numbers} numbers bit-exact", files.len() + 1);
    done(&d);
}

#[test]
fn wav_buffer() {
    let d = dir("wavbuf");
    let mut g = Gen::new(0x6275_6621);
    let mut a = AudioFile::<f64>::new();
    let mut rust = Vec::new();
    for _ in 0..600 {
        let op = ["size", "nspc", "nch", "fill", "grow", "buf"][g.rng.int(0, 5) as usize];
        match op {
            "size" => {
                g.op("size");
                let c = g.i(0, 3);
                let n = g.i(0, 6);
                a.set_audio_buffer_size(c as i32, n as i32);
            }
            "nspc" => {
                g.op("nspc");
                let n = g.i(0, 7);
                a.set_num_samples_per_channel(n as i32);
            }
            "nch" => {
                g.op("nch");
                let c = g.i(0, 3);
                a.set_num_channels(c as i32);
            }
            "fill" => {
                g.op("fill");
                let mut v = g.u(-5.0, 5.0);
                for ch in a.samples.iter_mut() {
                    for s in ch.iter_mut() {
                        *s = v;
                        v += 1.0;
                    }
                }
            }
            "grow" => {
                if a.samples.is_empty() {
                    continue;
                }
                g.op("grow");
                let c = g.i(0, a.samples.len() as i64 - 1) as usize;
                let n = g.i(0, 3) as usize;
                let len = a.samples[c].len();
                a.samples[c].resize(len + n, 9.0);
            }
            _ => {
                // With no channels the C++ build asserts: not asked.
                g.op("buf");
                let c = g.i(1, 3) as usize;
                let n = g.i(0, 5) as usize;
                let b: Vec<Vec<f64>> = (0..c).map(|_| (0..n).map(|_| g.u(-1.0, 1.0)).collect()).collect();
                let mut o = O::new("bufok");
                o.b(a.set_audio_buffer(&b));
                rust.push(o);
            }
        }
        let mut o = O::new(op);
        o.i(a.get_num_channels() as i64);
        o.i(a.get_num_samples_per_channel() as i64);
        for ch in a.samples.iter() {
            o.i(ch.len() as i64);
            for &s in ch.iter() {
                o.d(s);
            }
        }
        rust.push(o);
    }
    let cpp = r_lines(&run_script("wavbuf", &d, "wavbuf.txt", &g.script));
    let n = compare("wav buffer", &rust, &cpp);
    println!("wav buffer: {} operations, {n} numbers bit-exact", rust.len());
    done(&d);
}

#[test]
fn format_g6_like_cout() {
    // printSummary() writes the length in seconds with cout's default format; the save test
    // compares it for a few lengths, these are more.
    let d = dir("g6");
    let mut rng = Rng(0x6736);
    let mut lens = vec![0.0, 1.0, 0.5, 1e-5, 1.23456789e-5, 0.0001, 123456.5, 999999.5, 1e6, 1.5e7, 0.1, 2.0 / 3.0];
    for _ in 0..200 {
        let e = rng.int(-8, 9) as f64;
        lens.push(rng.uniform(0.5, 10.0) * 10f64.powf(e));
    }
    // A file of n samples at rate r has n / r seconds: fit both.
    let mut checked = 0;
    for (k, len) in lens.iter().enumerate() {
        let rate = [44100u32, 8000, 48000, 1, 7][k % 5];
        let ns = (len * rate as f64).round().min(200_000.0) as i32;
        let script = format!("d wave 16 {rate} 1 {ns}{}", " 0e0".repeat(ns as usize));
        let sp = d.join("s.txt");
        std::fs::write(&sp, &script).unwrap();
        let f = d.join("x.wav");
        let out = oracle("base", &["wav-save", path_str(&sp), path_str(&f)]);
        let mut a = AudioFile::<f64>::new();
        a.set_audio_buffer_size(1, ns);
        a.set_sample_rate(rate);
        let cpp: String = out.split_inclusive('\n').filter(|l| !l.starts_with("R ")).collect();
        assert_eq!(a.summary_text(), cpp, "printSummary() for {ns} samples at {rate} Hz");
        checked += 1;
        if checked >= 40 {
            break;
        }
    }
    println!("printSummary(): {checked} lengths, text equal");
    done(&d);
}

// ----------------------------------------------------------------------------
// XML.
// ----------------------------------------------------------------------------

fn s_(out: &mut String, x: &str) {
    write!(out, " {}:", x.len()).unwrap();
    out.push_str(x);
}

fn hexd(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str(if v.is_sign_negative() { " -nan" } else { " nan" });
    } else {
        write!(out, " {:016x}", v.to_bits()).unwrap();
    }
}

fn attr_int(out: &mut String, n: &XmlNode, name: &str) {
    match n.get_attribute_int(name) {
        Ok(v) => write!(out, " I{v}").unwrap(),
        Err(XmlException::BadAttribute) => out.push_str(" Ibad"),
        Err(XmlException::AttributeNotFound(_)) => out.push_str(" Imissing"),
        Err(e) => panic!("{e:?}"),
    }
}

fn attr_double(out: &mut String, n: &XmlNode, name: &str) {
    match n.get_attribute_double(name) {
        Ok(v) => {
            out.push_str(" D");
            hexd(out, v);
        }
        Err(XmlException::BadAttribute) => out.push_str(" Dbad"),
        Err(XmlException::AttributeNotFound(_)) => out.push_str(" Dmissing"),
        Err(e) => panic!("{e:?}"),
    }
}

fn attr_string(out: &mut String, n: &XmlNode, name: &str) {
    match n.get_attribute_string(name) {
        Ok(v) => {
            out.push_str(" T");
            s_(out, &v);
        }
        Err(XmlException::AttributeNotFound(_)) => out.push_str(" Tmissing"),
        Err(e) => panic!("{e:?}"),
    }
}

fn failure(out: &mut String, e: XmlFailure) {
    match e {
        XmlFailure::Message(m) => s_(out, &m),
        XmlFailure::Exception(e) => {
            out.push_str(" exc");
            s_(out, &e.what());
        }
    }
}

fn node_type(t: NodeType) -> i32 {
    match t {
        NodeType::Element => 0,
        NodeType::Text => 1,
        NodeType::Other => 2,
    }
}

/// The same dump as the oracle's dumpNode().
fn dump_node(out: &mut String, n: &XmlNode, depth: i32) {
    write!(out, "N {} {}", node_type(n.node_type), depth).unwrap();
    s_(out, &n.name);
    s_(out, &n.text);
    writeln!(out, " {} {} {}", n.attribute.len(), n.child.len(), n.child_element.len()).unwrap();
    for a in n.attribute.iter() {
        out.push('@');
        s_(out, &a.name);
        s_(out, &a.value);
        write!(out, " {}", n.has_attribute(&a.name) as i32).unwrap();
        attr_int(out, n, &a.name);
        attr_double(out, n, &a.name);
        attr_string(out, n, &a.name);
        out.push('\n');
    }
    if n.node_type == NodeType::Element {
        write!(out, "@missing {}", n.has_attribute("zz-missing") as i32).unwrap();
        attr_int(out, n, "zz-missing");
        attr_double(out, n, "zz-missing");
        attr_string(out, n, "zz-missing");
        failure(out, XmlHelper::read_attribute_double(n, "zz-missing").unwrap_err());
        out.push('\n');
        let mut names: Vec<String> = Vec::new();
        for c in n.child_element.iter() {
            if !names.contains(&c.name) {
                names.push(c.name.clone());
            }
        }
        names.push("zz-none".to_string());
        for name in names.iter() {
            let count = n.num_child_elements(name);
            out.push('#');
            s_(out, name);
            write!(out, " {count}").unwrap();
            for i in -1..=count {
                match n.get_child_element(name, i) {
                    None => out.push_str(" NULL"),
                    Some(c) => {
                        write!(out, " {}", c.attribute.len()).unwrap();
                        s_(out, &c.name);
                    }
                }
            }
            match XmlHelper::get_child_node(n, name, count) {
                Ok(c) => {
                    out.push_str(" ok");
                    s_(out, &c.name);
                }
                Err(m) => s_(out, &m),
            }
            if count > 0 {
                let c = XmlHelper::get_child_node(n, name, 0).unwrap();
                out.push_str(" first");
                s_(out, &c.name);
            }
            out.push('\n');
        }
        for a in n.attribute.iter() {
            out.push('H');
            match XmlHelper::read_attribute_double(n, &a.name) {
                Ok(v) => hexd(out, v),
                Err(e) => failure(out, e),
            }
            match XmlHelper::read_attribute_int(n, &a.name) {
                Ok(v) => write!(out, " {v}").unwrap(),
                Err(e) => failure(out, e),
            }
            match XmlHelper::read_attribute_string(n, &a.name) {
                Ok(v) => s_(out, &v),
                Err(e) => failure(out, e),
            }
            out.push('\n');
        }
    }
    for c in n.child.iter() {
        dump_node(out, c, depth + 1);
    }
}

/// Parses as the oracle does ("file", "string" or "noerr"), returns the dump and writes
/// toXmlString() to `out` (removes it without a root).
fn xml_dump(file: &Path, tag: &str, mode: &str, out_file: &Path) -> String {
    let mut errors = Vec::new();
    let text = || String::from_utf8(std::fs::read(file).unwrap()).unwrap();
    let root = match mode {
        "file" => xml_parse_file(path_str(file), tag, Some(&mut errors)),
        "string" => xml_parse_string(&text(), tag, Some(&mut errors)),
        _ => xml_parse_string(&text(), tag, None),
    };
    let mut out = String::new();
    writeln!(out, "E {}", errors.len()).unwrap();
    for e in errors.iter() {
        write!(out, "e {} {}", e.line, e.column).unwrap();
        s_(&mut out, &e.text);
        out.push('\n');
    }
    out.push_str("X\n");
    out.push_str(&xml_errors_text(&errors));
    out.push_str("X\n");
    match root {
        None => {
            out.push_str("NULL\n");
            let _ = std::fs::remove_file(out_file);
        }
        Some(r) => {
            dump_node(&mut out, &r, 0);
            std::fs::write(out_file, r.to_xml_string()).unwrap();
        }
    }
    out
}

/// Parses `file` in all three modes in both, compares the dumps and the written text.
fn xml_compare(d: &Path, file: &Path, tag: &str, name: &str) -> (usize, usize) {
    let mut written = 0;
    let mut bytes = 0;
    for mode in ["file", "string", "noerr"] {
        let c_out = d.join(format!("{name}.{mode}.c.xml"));
        let r_out = d.join(format!("{name}.{mode}.r.xml"));
        let cpp = oracle("base", &["xml", path_str(file), tag, mode, path_str(&c_out)]);
        let rust = xml_dump(file, tag, mode, &r_out);
        if rust != cpp {
            let at = rust.bytes().zip(cpp.bytes()).position(|(a, b)| a != b).unwrap_or(rust.len().min(cpp.len()));
            let from = at.saturating_sub(200);
            let part = |s: &str| String::from_utf8_lossy(&s.as_bytes()[from..(at + 200).min(s.len())]).into_owned();
            panic!("xml {name} ({mode}): the dumps differ at byte {at}\nRust: {:?}\nC++:  {:?}", part(&rust), part(&cpp));
        }
        bytes += cpp.len();
        assert_eq!(c_out.exists(), r_out.exists(), "xml {name} ({mode}): written or not");
        if c_out.exists() {
            let (c, r) = (std::fs::read(&c_out).unwrap(), std::fs::read(&r_out).unwrap());
            assert!(c == r, "xml {name} ({mode}): toXmlString() differs");
            bytes += c.len();
            written += 1;
        }
    }
    (written, bytes)
}

/// XmlHelper::formatXmlString in both; returns whether it threw.
fn format_compare(d: &Path, text: &str, name: &str) -> bool {
    let rust = XmlHelper::format_xml_string(text);
    if let Err(e) = &rust {
        // A closing tag at indentation 0 makes the C++ allocate 4 GB of spaces: not asked.
        if e.starts_with("std::string(4294967294") {
            return true;
        }
    }
    let p = d.join(format!("{name}.fmt"));
    std::fs::write(&p, text).unwrap();
    let cpp = oracle("base", &["xml-format", path_str(&p)]);
    let mut want = String::new();
    match &rust {
        Ok(s) => {
            want.push_str("OK");
            s_(&mut want, s);
        }
        Err(e) => {
            want.push_str("EXC");
            s_(&mut want, e);
        }
    }
    want.push('\n');
    assert_eq!(want, cpp, "formatXmlString {name}");
    rust.is_err()
}

#[test]
fn xml_vtl_files() {
    let d = dir("xmlfiles");
    let files = [
        ("JD3.speaker", "resources/JD3.speaker", "speaker"),
        ("ala.ges", "examples/ala.ges", "gestural_score"),
        ("example01.ges", "test/resources/example01.ges", "gestural_score"),
        // Not XML: the parser's errors for them.
        ("apfelsine.seg", "examples/apfelsine.seg", "segment_sequence"),
        ("example01.seg", "test/resources/example01.seg", "segment_sequence"),
        // The right file, another root tag.
        ("JD3.speaker-anatomy", "resources/JD3.speaker", "anatomy"),
    ];
    let mut written = 0;
    let mut bytes = 0;
    for (name, rel, tag) in files {
        let f = vtl_file(rel);
        assert!(f.exists(), "{}", f.display());
        let (w, b) = xml_compare(&d, &f, tag, name);
        written += w;
        bytes += b;
        let text = String::from_utf8(std::fs::read(&f).unwrap()).unwrap();
        format_compare(&d, &text, name);
        if let Some(root) = xml_parse_file(path_str(&f), tag, None) {
            format_compare(&d, &root.to_xml_string(), &format!("{name}-tree"));
        }
    }
    // The speaker file has its whole tree: check it is all there.
    let root = xml_parse_file(path_str(&vtl_file("resources/JD3.speaker")), "speaker", None).unwrap();
    assert!(root.get_child_element("vocal_tract_model", 0).is_some());
    assert_eq!(xml_test_text(), oracle("base", &["xml-test"]), "xmlTest()");
    println!("xml VTL files: {} parses, {written} trees written byte-equal, {bytes} bytes compared; xmlTest() text equal", files.len() * 3);
    done(&d);
}

const XML_CASES: &[&str] = &[
    "<a/>",
    "<a></a>",
    "<a>text</a>",
    "<a>  lots   of\n\t white  space  </a>",
    "<a x=\"1\" y='2' z = \"3\"/>",
    "<a x=1/>",
    "<a x/>",
    "<a 1x=\"1\"/>",
    "<1a/>",
    "<a x=\"1/>",
    "<a x='1/>",
    "<a>",
    "<a><b></a>",
    "<a></b>",
    "<a",
    "</a>",
    "",
    "   ",
    "no tags",
    "<b/><a/>",
    "<b/><c/>",
    "<?xml version=\"1.0\"?><a/>",
    "<!-- <a/> --><a/>",
    "<a><!-- comment --><b/>t<c>u</c></a>",
    "<a>\n<b/>\n</a>\n",
    "<a>\r\n<b/>\r\n</a>",
    "<a>\n\r<b x=\"1\" x=\"2\"/>\n\r</a>",
    "<a><b <c/> d=\"1\"/></a>",
    "<a/ >",
    "<a / >",
    "<a>x</a >",
    "<a>x</ a>",
    "<a>x</a b>",
    "<a>x<",
    "<a>x</",
    "<a>x</a",
    "<a b=\"é\">é ü</a>",
    "<a><![CDATA[ x < y ]]></a>",
    "<!DOCTYPE a><a/>",
    "<a:b c:d=\"1\"/>",
    "<_a/>",
    "<a.b/>",
    "<a-b/>",
    "<a>  </a>",
    "<a>\n</a>",
    "<a b=\"\"/>",
    "<a b=''/>",
    "<a = \"1\"/>",
    "<a b==\"1\"/>",
    "<a b=\"1\"c=\"2\"/>",
    "<a b=\"1\" / c=\"2\"/>",
    "<a><a><a>deep</a></a></a>",
    "<a>one<b/>two<b/>three</a>",
    "<a><b i=\"0\"/><c/><b i=\"1\"/><b i=\"2\"/></a>",
    "<a v=\" 12\" w=\"0x1p3\" x=\"1e400\" y=\"-nan\" z=\"abc\"/>",
    "<a>\n\n<b>\n\n</b>\n\n</a>\n\n",
    "x<a/>",
    "<x/><a>1</a><a>2</a>",
    "<a>\t</a>",
    "<a><?pi x?></a>",
    "<a>&amp; &lt;</a>",
];

const XML_TOKENS: &[&str] = &[
    "<", ">", "/", "=", "\"", "'", " ", "\n", "\r", "\t", "a", "b", "ab", "x", "1", "!", "?", "-", "<a", "</a>",
    "<b>", "</b>", "<a/>", "<?xml version=\"1.0\"?>", "<!-- c -->", " k=\"v\"", " k='v'", " k=v", "é", "text", "  ",
    "<a ", "/>", ":", "_n", "<!DOCTYPE a>", "<![CDATA[x]]>", "\n\r", "&amp;", "<a>", "</", " n=\"3\"",
];

#[test]
fn xml_cases_and_fuzz() {
    let d = dir("xmlcases");
    let mut inputs: Vec<(String, &str)> = XML_CASES.iter().map(|s| (s.to_string(), "a")).collect();
    inputs.push(("<b/><a/>".to_string(), "b"));
    let mut rng = Rng(0x786d_6c21);
    for _ in 0..1500 {
        let n = rng.int(1, 40);
        let s: String = (0..n).map(|_| rng.pick(XML_TOKENS)).collect();
        let tag = rng.pick(&["a", "a", "b"]);
        inputs.push((s, tag));
    }
    let mut parsed = 0;
    let mut bytes = 0;
    let mut with_errors = 0;
    for (k, (text, tag)) in inputs.iter().enumerate() {
        let f = d.join(format!("in{k}.xml"));
        std::fs::write(&f, text).unwrap();
        // Two of the three modes (the file mode only appends "\n").
        for mode in ["string", "noerr"] {
            let c_out = d.join(format!("in{k}.{mode}.c.xml"));
            let r_out = d.join(format!("in{k}.{mode}.r.xml"));
            let cpp = oracle("base", &["xml", path_str(&f), tag, mode, path_str(&c_out)]);
            let rust = xml_dump(&f, tag, mode, &r_out);
            assert_eq!(rust, cpp, "xml case {k} {text:?} ({mode})");
            assert_eq!(c_out.exists(), r_out.exists(), "xml case {k}: written or not");
            if c_out.exists() {
                assert!(std::fs::read(&c_out).unwrap() == std::fs::read(&r_out).unwrap(), "xml case {k}: toXmlString()");
                parsed += 1;
            }
            if mode == "string" && !cpp.starts_with("E 0\n") {
                with_errors += 1;
            }
            bytes += cpp.len();
        }
        if k % 4 == 0 {
            let (_, b) = xml_compare(&d, &f, tag, &format!("f{k}"));
            bytes += b;
        }
    }
    assert!(parsed > 100 && with_errors > 100, "the fuzz should give both trees and errors");
    println!("xml cases: {} inputs, {parsed} trees written byte-equal, {with_errors} with errors, {bytes} bytes compared", inputs.len());
    done(&d);
}

#[test]
fn xml_format_cases() {
    let d = dir("xmlformat");
    let cases = [
        "",
        "\n",
        "a",
        "ab\n",
        "<a>\n<b/>\n</a>\n",
        "<a>\n  <b>\n</b>\n</a>",
        "x\n\n\n  y",
        "<a>\r\n<b/>\r\n</a>",
        "\n\t\x0b\x0c\r <a>",
        "<a>\n<b>\nc\n</b>\n</a>",
        "<a>\n<b/>\nx\n</a>",
        "<a/>\nx",
        "<a>\n<b></b>\n</a>",
        "<speaker>\n  <a x=\"1\"/>\n    <b>\n    </b>\n</speaker>\n",
        "<a>\n\u{a0}<b/>\n</a>",
    ];
    let mut threw = 0;
    for (k, c) in cases.iter().enumerate() {
        if format_compare(&d, c, &format!("c{k}")) {
            threw += 1;
        }
    }
    assert!(threw > 0);
    println!("formatXmlString: {} cases ({threw} throw), text equal", cases.len());
    done(&d);
}

/// 2^-1074 * k as an exact decimal string.
fn exact_subnormal(k: u32) -> String {
    // 2^-1074 = 5^1074 / 10^1074.
    let mut digits = vec![k as u8 % 10];
    let mut carry = k / 10;
    while carry > 0 {
        digits.push((carry % 10) as u8);
        carry /= 10;
    }
    for _ in 0..1074 {
        let mut c = 0u32;
        for x in digits.iter_mut() {
            let v = *x as u32 * 5 + c;
            *x = (v % 10) as u8;
            c = v / 10;
        }
        while c > 0 {
            digits.push((c % 10) as u8);
            c /= 10;
        }
    }
    let s: String = digits.iter().rev().map(|d| (b'0' + d) as char).collect();
    format!("0.{}{}", "0".repeat(1074 - s.len()), s)
}

#[test]
fn xml_attribute_values() {
    let d = dir("xmlattr");
    let mut values: Vec<String> = [
        "0", "1", "-1", "+5", " 42", "\t-7x", "abc", "", " ", "2147483647", "2147483648", "-2147483648",
        "-2147483649", "99999999999999999999", "0x10", "1e5", "1.5", "-0", "+", "-", "3.14159", ".5", "5.", ".",
        "-.5e-3", "1e", "1e+", "1e+3x", "1E3", "inf", "-INF", "Infinity", "infinit", "nan", "-nan", "NaN(123)",
        "nanx", "0x1.8p3", "0X1P-2", "0x", "0xg", "-0x", "0x.8", "0x.", "0x1p", "0x1p+", "0xffffffffffffffffffffp0",
        "0x1p1024", "0x1p1023", "0x1p-1074", "0x1p-1075", "0x1.8p-1075", "0x1p-1076", "0x0.0000000000001p-1022",
        "0x1.fffffffffffffp1023", "0x1.fffffffffffff8p1023", "0x1.fffffffffffff7p1023", "0x1.0000000000000801p0",
        "0x1.00000000000008p0", "0x1.00000000000018p0", "0x.000000000000000000000000001p0", "0x1p-1022",
        "0x1.ffffffffffffffp-1023", "0x1.fffffffffffff0p-1023", "1e308", "1e309", "-1e309", "1e-307", "1e-308",
        "2.2250738585072014e-308", "2.2250738585072011e-308", "4.9406564584124654e-324", "5e-324", "2e-324",
        "3e-324", "2.4703282292062327e-324", "2.4703282292062328e-324", "1e-400", "0e-400", "0.000e999", "1e99999",
        "  \x0b\x0c 12", "12abc", "1_000", "\u{661}", "\u{a0}5", "7\u{0}9", "0.2000", "-2.3000", "120.000000",
        "1.7976931348623157e308", "1.7976931348623159e308", "0.1", "1e-5", "00012", "-00", "+-1", "1e0001",
        "18446744073709551616", "-9223372036854775809",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    values.push("1".to_string() + &"0".repeat(400));
    values.push("0.".to_string() + &"0".repeat(400) + "1");
    values.push("1".repeat(1000));
    values.push(exact_subnormal(1));
    values.push(exact_subnormal(3));
    values.push(exact_subnormal(1 << 20));
    values.push(exact_subnormal(1) + "1");
    values.push(exact_subnormal(5) + "e0");
    let mut rng = Rng(0x6174_7472);
    for _ in 0..500 {
        let x = f64::from_bits(rng.next());
        values.push(match rng.int(0, 3) {
            0 => format!("{:e}", x),
            1 => format!("{}", rng.uniform(-1e6, 1e6)),
            2 => format!("{:.3}", rng.uniform(-100.0, 100.0)),
            _ => format!("{}", rng.int(-5_000_000_000, 5_000_000_000)),
        });
    }
    let file = d.join("values.txt");
    std::fs::write(&file, values.join("\n") + "\n").unwrap();
    let cpp = oracle("base", &["xmlattr", path_str(&file)]);

    let mut want = String::new();
    for v in values.iter() {
        let mut n = XmlNode::new(NodeType::Element);
        n.name = "a".to_string();
        n.attribute.push(XmlAttribute { name: "v".to_string(), value: v.clone() });
        want.push('A');
        s_(&mut want, v);
        attr_int(&mut want, &n, "v");
        attr_double(&mut want, &n, "v");
        attr_string(&mut want, &n, "v");
        if let Err(e) = XmlHelper::read_attribute_double(&n, "v") {
            failure(&mut want, e);
        }
        if let Err(e) = XmlHelper::read_attribute_int(&n, "v") {
            failure(&mut want, e);
        }
        want.push('\n');
    }
    want.push('W');
    s_(&mut want, &XmlException::new().what());
    s_(&mut want, &XmlException::with_message("msg").what());
    s_(&mut want, &XmlException::BadAttribute.what());
    want.push('\n');
    for (k, (r, c)) in want.lines().zip(cpp.lines()).enumerate() {
        assert_eq!(r, c, "attribute value #{k}");
    }
    assert_eq!(want, cpp);
    let missing = XmlException::AttributeNotFound("x".to_string()).what();
    assert_eq!(missing, "Tag 'x' could not be found in node!");
    println!("xml attribute values: {} values through stoi/stod/string, text equal", values.len());
    done(&d);
}
