// Checks the vocal_tract part (Surface.cpp, VocalTract.cpp) against VocalTractLab's C++ through the
// oracle reference/oracle/vocal_tract.cpp, with JD3.speaker loaded on both sides.
//
// A frame is setParams() + calculateAll(), then a dump of everything the calculation leaves:
// every vertex of all 32 surfaces, the tile tables of the 11 intersected surfaces, the outlines,
// lip corner paths and gum edges, the tongue ribs, the rough and the final center line, the
// cross-sections, the upper and lower profile of every cross-section (and of every tongue rib,
// without the tongue), the tube sections, the nasal port, the incisor position, the Tube that
// getTube() makes (every section, the nose, sinus and fossa parts), getHyoidTongueTangent,
// getCenterLinePos, getCutVector, the EMA points and getRawCuts; some frames also the normals and
// paint sequences of all surfaces. The frames run one after another on one VocalTract on each
// side, so state carried from frame to frame is carried the same way. The oracle writes the C++
// numbers as raw doubles (about 60,000 per frame); every number must match to the last bit
// (tolerance 0, NaN equal to NaN). The frames: every shape of JD3, every parameter alone at its
// minimum and maximum, all at once, beyond the limits, the tongue against the palate, closed
// lips, the velum open and shut, and 300 random parameter sets (fixed seed).
//
// Besides: the limit functions on random input, writing the vocal tract to XML (byte for byte,
// for JD3, the default anatomy, and a perturbed anatomy that is then read back), reading broken
// files (the error and the state it leaves), the SVG and cross-section exports, whether a frame
// computed on a fresh VocalTract equals the same frame computed after others (the state
// question), and the time per frame of both.

mod common;

use common::{assert_close, oracle, scratch, speaker_file};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use vtl::geometry::Point2D;
use vtl::splines::{LineStrip2D, LineStrip3D};
use vtl::surface::Surface;
use vtl::tube::Tube;
use vtl::vocal_tract::VocalTract;
use vtl::xml::{xml_parse_file, XmlException, XmlFailure};

type V = VocalTract;
const NP: usize = VocalTract::NUM_PARAMS;

// ----------------------------------------------------------------------------
// Helpers.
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
}

fn path_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// JD3's vocal tract.
fn load_jd3() -> VocalTract {
    let mut vt = VocalTract::new();
    vt.read_from_xml_file(path_str(&speaker_file())).expect("JD3.speaker");
    vt
}

/// The values of the oracle's "R ..." lines.
fn r_lines(text: &str) -> Vec<String> {
    text.lines().filter_map(|l| l.strip_prefix("R ")).map(|l| l.to_string()).collect()
}

/// Reads the oracle's binary file section by section.
struct Sections {
    r: BufReader<File>,
}

impl Sections {
    fn open(path: &Path) -> Self {
        Sections { r: BufReader::new(File::open(path).expect("oracle output")) }
    }

    fn f64(&mut self) -> Option<f64> {
        let mut b = [0u8; 8];
        match self.r.read_exact(&mut b) {
            Ok(()) => Some(f64::from_le_bytes(b)),
            Err(_) => None,
        }
    }

    fn section(&mut self, what: &str) -> Vec<f64> {
        let n = self.f64().unwrap_or_else(|| panic!("{what}: the C++ output ends here"));
        (0..n as usize).map(|_| self.f64().expect("short section")).collect()
    }

    fn at_end(&mut self) -> bool {
        self.f64().is_none()
    }
}

/// Named sections of numbers, in the order the oracle writes them.
#[derive(Default)]
struct Dump {
    secs: Vec<(String, Vec<f64>)>,
}

impl Dump {
    fn sec(&mut self, name: impl Into<String>) -> &mut Vec<f64> {
        self.secs.push((name.into(), Vec::new()));
        &mut self.secs.last_mut().unwrap().1
    }

    /// Compares every section with the next one of the C++ output, to the last bit.
    fn compare(&self, what: &str, c: &mut Sections) {
        for (name, got) in self.secs.iter() {
            let label = format!("{what}: {name}");
            let want = c.section(&label);
            assert_close(&label, got, &want, 0.0);
        }
    }
}

trait Push {
    fn p2(&mut self, p: Point2D);
    fn p3(&mut self, p: vtl::geometry::Point3D);
}

impl Push for Vec<f64> {
    fn p2(&mut self, p: Point2D) {
        self.push(p.x);
        self.push(p.y);
    }
    fn p3(&mut self, p: vtl::geometry::Point3D) {
        self.push(p.x);
        self.push(p.y);
        self.push(p.z);
    }
}

const TILE_SURFACES: [usize; 11] = [
    V::UPPER_COVER,
    V::UPPER_TEETH,
    V::UPPER_LIP,
    V::UVULA,
    V::LOWER_COVER,
    V::LOWER_TEETH,
    V::LOWER_LIP,
    V::EPIGLOTTIS,
    V::LEFT_COVER,
    V::RADIATION,
    V::TONGUE,
];

fn dump_line_strip_2d(d: &mut Dump, name: &str, l: &LineStrip2D) {
    let s = d.sec(name);
    s.push(l.get_num_points() as f64);
    for i in 0..l.get_num_points() {
        s.p2(l.get_control_point(i));
    }
}

fn dump_line_strip_3d(d: &mut Dump, name: &str, l: &LineStrip3D) {
    let s = d.sec(name);
    s.push(l.get_num_points() as f64);
    for i in 0..l.get_num_points() {
        s.p3(l.get_control_point(i));
    }
}

fn dump_profiles(d: &mut Dump, name: String, vt: &mut VocalTract, p: Point2D, v: Point2D, consider_tongue: bool) {
    let mut upper = [0.0; 96];
    let mut lower = [0.0; 96];
    let art = vt.get_cross_profiles(p, v, &mut upper, &mut lower, consider_tongue);
    let s = d.sec(name);
    s.extend_from_slice(&upper);
    s.extend_from_slice(&lower);
    s.push(art as i32 as f64);
}

/// What the oracle's dumpFrame() writes.
fn dump_frame(vt: &mut VocalTract, render: bool) -> Dump {
    let mut d = Dump::default();
    const NCP: usize = V::NUM_CENTERLINE_POINTS as usize;
    const NTR: usize = V::NUM_TONGUE_RIBS as usize;

    let s = d.sec("params (x, limitedX)");
    for p in vt.param.iter() {
        s.push(p.x);
        s.push(p.limited_x);
    }

    for k in 0..V::NUM_SURFACES {
        let sf = &vt.surface[k];
        let s = d.sec(format!("vertices of surface {k}"));
        s.push(sf.num_ribs as f64);
        s.push(sf.num_rib_points as f64);
        for v in sf.vertex.iter() {
            s.p3(v.coord);
        }
    }

    for &k in TILE_SURFACES.iter() {
        let sf = &vt.surface[k];
        let s = d.sec(format!("tiles of surface {k}"));
        s.extend_from_slice(&[
            sf.num_tiles_x as f64,
            sf.num_tiles_y as f64,
            sf.left_border,
            sf.right_border,
            sf.bottom_border,
            sf.top_border,
            sf.tile_width,
            sf.tile_height,
        ]);
        for x in 0..sf.num_tiles_x {
            for y in 0..sf.num_tiles_y {
                let t = &sf.tile[(x * Surface::MAX_TILES_Y + y) as usize];
                s.push(t.num_triangles() as f64);
                s.extend(t.triangle.iter().map(|&i| i as f64));
            }
        }
    }

    dump_line_strip_2d(&mut d, "upper outline", &vt.upper_outline);
    dump_line_strip_2d(&mut d, "lower outline", &vt.lower_outline);
    dump_line_strip_2d(&mut d, "tongue outline", &vt.tongue_outline);
    dump_line_strip_2d(&mut d, "epiglottis outline", &vt.epiglottis_outline);
    dump_line_strip_3d(&mut d, "wide lip corner path", &vt.wide_lip_corner_path);
    dump_line_strip_3d(&mut d, "narrow lip corner path", &vt.narrow_lip_corner_path);
    dump_line_strip_3d(&mut d, "lip corner path", &vt.lip_corner_path);

    let s = d.sec("gum edges");
    for i in 0..V::NUM_JAW_RIBS as usize {
        s.p3(vt.upper_gums_inner_edge[i]);
        s.p3(vt.upper_gums_outer_edge[i]);
        s.p3(vt.lower_gums_inner_edge[i]);
        s.p3(vt.lower_gums_outer_edge[i]);
        s.p3(vt.lower_gums_inner_edge_orig[i]);
        s.p3(vt.lower_gums_outer_edge_orig[i]);
    }

    let s = d.sec("tongue ribs");
    for (i, r) in vt.tongue_rib.iter().take(NTR).enumerate() {
        s.p2(r.point);
        s.push(r.left_side_height);
        s.push(r.right_side_height);
        s.p2(r.left);
        s.p2(r.right);
        s.p2(r.normal);
        s.push(r.min_x);
        s.push(r.max_x);
        if i < V::NUM_DYNAMIC_TONGUE_RIBS as usize {
            s.push(r.min_y);
            s.push(r.max_y);
        }
    }

    let s = d.sec("rough center line");
    for c in vt.rough_center_line.iter() {
        s.p2(c.point);
        s.p2(c.normal);
        s.extend_from_slice(&[c.pos, c.min, c.max]);
    }

    let s = d.sec("center line");
    for c in vt.center_line.iter() {
        s.p2(c.point);
        s.p2(c.normal);
        s.extend_from_slice(&[c.pos, c.min, c.max, c.reserved]);
    }
    s.push(vt.center_line_length);

    let s = d.sec("cross-sections");
    for c in vt.cross_section.iter() {
        s.extend_from_slice(&[c.area, c.circ, c.pos, c.articulator as i32 as f64]);
    }

    for i in 0..NCP {
        let (p, n) = (vt.center_line[i].point, vt.center_line[i].normal);
        dump_profiles(&mut d, format!("profiles of cross-section {i}"), vt, p, n, true);
    }
    for i in 1..NTR {
        let (p, n) = (vt.tongue_rib[i].point, vt.tongue_rib[i].normal);
        dump_profiles(&mut d, format!("profiles at tongue rib {i} (without the tongue)"), vt, p, n, false);
    }

    let s = d.sec("tube sections, nasal port, incisors");
    for t in vt.tube_section.iter() {
        s.extend_from_slice(&[t.area, t.circ, t.pos, t.length, t.articulator as i32 as f64]);
    }
    s.extend_from_slice(&[vt.nasal_port_pos_cm, vt.nasal_port_area_cm2, vt.incisor_pos_cm]);

    let mut tube = Tube::new();
    vt.get_tube(&mut tube);
    let s = d.sec("tube (getTube)");
    for i in 0..Tube::NUM_SECTIONS {
        let t = tube.section(i);
        s.extend_from_slice(&[
            t.pos_cm,
            t.area_cm2,
            t.length_cm,
            t.volume_cm3,
            t.wall_mass_cgs,
            t.wall_stiffness_cgs,
            t.wall_resistance_cgs,
            t.articulator as i32 as f64,
        ]);
    }
    s.extend_from_slice(&[tube.teeth_position_cm, tube.aspiration_strength_db, tube.tongue_tip_side_elevation]);
    s.push(tube.get_velum_opening_cm2());
    let (a, b, c, e) = tube.get_static_tube_dimensions();
    s.extend_from_slice(&[a, b, c, e]);

    let (h, t) = vt.get_hyoid_tongue_tangent();
    let s = d.sec("hyoid tongue tangent");
    s.p2(h);
    s.p2(t);

    let mut points: Vec<Point2D> = vt.tongue_rib.iter().take(NTR).map(|r| r.point).collect();
    points.extend([Point2D::new(0.0, 0.0), Point2D::new(100.0, 100.0), Point2D::new(-100.0, -100.0)]);
    let s = d.sec("getCenterLinePos");
    for q in points {
        let (pos, best_index, best_t) = vt.get_center_line_pos(q);
        s.extend_from_slice(&[pos, best_index as f64, best_t]);
    }

    let s = d.sec("getCutVector");
    for i in 0..=50 {
        let (p, v) = vt.get_cut_vector(-0.5 + (vt.center_line_length + 1.0) * i as f64 / 50.0);
        s.p2(p);
        s.p2(v);
    }

    let s = d.sec("EMA points");
    for i in 0..vt.ema_points.len() {
        s.p3(vt.get_ema_point_coord(i as i32));
    }
    for i in 0..5 {
        let (mn, mx) = vt.get_ema_surface_vertex_range(i).unwrap_or((-7, -7));
        s.push(mn as f64);
        s.push(mx as f64);
    }

    const MAX_RAW: i32 = 4096;
    let mut cut_data = vec![0.0; (MAX_RAW * 8) as usize];
    for i in (0..NCP).step_by(16) {
        let (p, v) = (vt.center_line[i].point, vt.center_line[i].normal);
        let n = vt.get_raw_cuts(p, v, &mut cut_data, MAX_RAW);
        let s = d.sec(format!("raw cuts at cross-section {i}"));
        s.push(n as f64);
        s.extend_from_slice(&cut_data[..(n * 8) as usize]);
    }

    if render {
        let matrix = [0.9, 0.1, -0.2, 0.0, 0.05, 0.8, 0.3, 0.001, 0.2, -0.3, 0.7, 0.002, 0.5, -0.4, -3.0, 1.0];
        for k in 0..V::NUM_SURFACES {
            let sf = &mut vt.surface[k];
            sf.calculate_normals();
            let s = d.sec(format!("normals and paint sequence of surface {k}"));
            for t in sf.triangle.iter() {
                for c in t.corner_normal.iter() {
                    s.p3(*c);
                }
                s.p3(t.plane_normal);
                s.push(t.area);
            }
            for x in 0..sf.num_ribs {
                for y in 0..sf.num_rib_points {
                    s.p3(sf.get_normal(x, y));
                }
            }
            sf.flip_normals();
            for x in 0..sf.num_ribs {
                for y in 0..sf.num_rib_points {
                    s.p3(sf.get_normal(x, y));
                }
            }
            sf.calculate_paint_sequence(&matrix);
            for i in 0..sf.num_triangles as usize {
                s.push(sf.sequence[i] as f64);
                s.push(sf.triangle[i].distance);
            }
            sf.reverse_paint_sequence();
            s.extend(sf.sequence.iter().map(|&i| i as f64));
        }
    }

    d
}

/// A frame: the parameters of a shape of JD3, or explicit parameters; `render` also dumps
/// the normals and paint sequences.
#[derive(Clone, Copy)]
enum Params {
    Shape(usize),
    Values([f64; NP]),
}

#[derive(Clone, Copy)]
struct Frame {
    params: Params,
    render: bool,
}

fn frames_script(frames: &[Frame]) -> String {
    let mut s = String::new();
    for f in frames {
        if f.render {
            s.push_str("X\n");
        }
        match f.params {
            Params::Shape(k) => writeln!(s, "S {k}").unwrap(),
            Params::Values(v) => {
                s.push('P');
                for x in v {
                    write!(s, " {x:?}").unwrap();
                }
                s.push('\n');
            }
        }
    }
    s
}

fn frame_params(vt: &VocalTract, f: &Frame) -> [f64; NP] {
    match f.params {
        Params::Shape(k) => vt.shapes[k].param,
        Params::Values(v) => v,
    }
}

/// Runs the frames on JD3 in the oracle and here, one after another, and compares each dump.
fn check_frames(name: &str, frames: &[Frame]) {
    let dir = scratch("vocal_tract");
    let script = dir.join(format!("{name}.txt"));
    let out = dir.join(format!("{name}.bin"));
    std::fs::write(&script, frames_script(frames)).unwrap();
    oracle("vocal_tract", &["frames", path_str(&speaker_file()), path_str(&script), path_str(&out)]);

    let mut c = Sections::open(&out);
    let mut vt = load_jd3();
    for (i, f) in frames.iter().enumerate() {
        let p = frame_params(&vt, f);
        vt.set_params(&p);
        vt.calculate_all();
        dump_frame(&mut vt, f.render).compare(&format!("{name} frame {i}"), &mut c);
    }
    assert!(c.at_end(), "{name}: the C++ wrote more frames");
    let _ = std::fs::remove_file(&out);
}

/// All shapes of the speaker.
fn shape_frames(vt: &VocalTract) -> Vec<Frame> {
    (0..vt.shapes.len()).map(|k| Frame { params: Params::Shape(k), render: false }).collect()
}

fn neutral(vt: &VocalTract) -> [f64; NP] {
    std::array::from_fn(|i| vt.param[i].neutral)
}

fn values(p: [f64; NP], render: bool) -> Frame {
    Frame { params: Params::Values(p), render }
}

/// Every parameter alone at its minimum and maximum, all at once, beyond the limits, the
/// tongue against the palate, closed lips, the velum open and shut, and more extremes.
fn edge_frames(vt: &VocalTract) -> Vec<Frame> {
    let n = neutral(vt);
    let min: [f64; NP] = std::array::from_fn(|i| vt.param[i].min);
    let max: [f64; NP] = std::array::from_fn(|i| vt.param[i].max);
    let mut f = vec![values(n, true)];

    for i in 0..NP {
        let mut p = n;
        p[i] = min[i];
        f.push(values(p, false));
        p[i] = max[i];
        f.push(values(p, false));
    }
    f.push(values(min, true));
    f.push(values(max, true));
    f.push(values(std::array::from_fn(|i| min[i] - 1.0), false));
    f.push(values(std::array::from_fn(|i| max[i] + 1.0), false));

    let with = |base: [f64; NP], changes: &[(usize, f64)]| {
        let mut p = base;
        for &(i, x) in changes {
            p[i] = x;
        }
        values(p, false)
    };
    let shape = |name: &str| vt.shapes[vt.get_shape_index(name) as usize].param;

    // The tongue against the palate.
    f.push(with(n, &[(V::TCX, 0.5), (V::TCY, 1.0), (V::TTX, 4.5), (V::TTY, 2.5), (V::TBX, 3.0), (V::TBY, 5.0)]));
    f.push(with(shape("i"), &[(V::TCY, 1.0), (V::TBY, 5.0)]));
    f.push(with(shape("tt-alveolar-closure(a)"), &[(V::TTY, 2.5), (V::TTX, 5.5)]));
    f.push(with(n, &[(V::TCX, -3.0), (V::TCY, 1.0)]));
    f.push(with(n, &[(V::TCX, 4.0), (V::TCY, -3.0), (V::TTX, 1.5), (V::TTY, -3.0)]));
    // Closed lips, and the lips at their extremes.
    f.push(with(n, &[(V::LD, -2.0)]));
    f.push(with(n, &[(V::LD, -0.5), (V::LP, 1.0)]));
    f.push(with(n, &[(V::LD, 0.0), (V::LP, -1.0)]));
    f.push(with(shape("ll-labial-closure(a)"), &[(V::LD, -2.0), (V::LP, 1.0)]));
    // The velum open and shut.
    f.push(with(n, &[(V::VO, 1.0), (V::VS, 0.0)]));
    f.push(with(n, &[(V::VO, 1.0), (V::VS, 1.0)]));
    f.push(with(n, &[(V::VO, -0.1), (V::VS, 0.5)]));
    f.push(with(shape("a"), &[(V::VO, 0.5)]));
    // The jaw and hyoid limits.
    f.push(with(n, &[(V::JA, 0.0), (V::HY, -3.5)]));
    f.push(with(n, &[(V::JA, -7.0), (V::HY, -3.5), (V::JX, -0.5)]));
    f.push(with(n, &[(V::HX, 1.0), (V::HY, -3.5), (V::JA, 0.0)]));
    // The tongue sides.
    f.push(with(n, &[(V::TS1, 1.0), (V::TS2, 1.0), (V::TS3, 1.0)]));
    f.push(with(n, &[(V::TS3, -1.0)]));
    f.push(with(n, &[(V::TS2, -0.2), (V::TS3, -0.2)]));
    f.push(with(shape("tt-alveolar-lateral(a)"), &[(V::TS3, -1.0)]));
    // The first frame again, after all the others.
    f.push(values(n, false));
    f
}

/// Parameter sets within the limits; every seventh has one parameter up to half its range
/// beyond a limit.
fn random_frames(vt: &VocalTract, seed: u64, count: usize) -> Vec<Frame> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|k| {
            let mut p: [f64; NP] =
                std::array::from_fn(|i| rng.range(vt.param[i].min, vt.param[i].max));
            if k % 7 == 3 {
                let i = (rng.next() % NP as u64) as usize;
                let range = vt.param[i].max - vt.param[i].min;
                p[i] = rng.range(vt.param[i].min - 0.5 * range, vt.param[i].max + 0.5 * range);
            }
            values(p, k % 50 == 0)
        })
        .collect()
}

// ----------------------------------------------------------------------------
// The frames.
// ----------------------------------------------------------------------------

#[test]
fn every_shape_of_jd3() {
    let vt = load_jd3();
    assert_eq!(vt.shapes.len(), 69);
    let mut frames = shape_frames(&vt);
    for f in frames.iter_mut().step_by(10) {
        f.render = true;
    }
    check_frames("shapes", &frames);
}

#[test]
fn edge_cases() {
    let vt = load_jd3();
    check_frames("edges", &edge_frames(&vt));
}

#[test]
fn random_parameters_1() {
    let vt = load_jd3();
    check_frames("random1", &random_frames(&vt, 0x7AC7_0001, 150));
}

#[test]
fn random_parameters_2() {
    let vt = load_jd3();
    check_frames("random2", &random_frames(&vt, 0x7AC7_0002, 150));
}

/// The default vocal tract (the anatomy of init(), never loaded from a file), at its neutral
/// shape and a few others.
#[test]
fn default_anatomy() {
    let dir = scratch("vocal_tract");
    let mut vt = VocalTract::new();
    let n = neutral(&vt);
    let mut frames = vec![values(n, true)];
    frames.extend(random_frames(&vt, 0x7AC7_0003, 10));
    let script = dir.join("default.txt");
    let out = dir.join("default.bin");
    std::fs::write(&script, frames_script(&frames)).unwrap();
    oracle("vocal_tract", &["frames", "-", path_str(&script), path_str(&out)]);
    let mut c = Sections::open(&out);
    for (i, f) in frames.iter().enumerate() {
        let p = frame_params(&vt, f);
        vt.set_params(&p);
        vt.calculate_all();
        dump_frame(&mut vt, f.render).compare(&format!("default frame {i}"), &mut c);
    }
    assert!(c.at_end());
}

/// The edge cases reach the limits they are meant to reach (checked here only; the
/// comparison with the C++ is edge_cases()).
#[test]
fn edge_cases_reach_the_limits() {
    let mut vt = load_jd3();
    let mut seen = [false; 8];
    for f in edge_frames(&vt.clone()) {
        let p = frame_params(&vt, &f);
        vt.set_params(&p);
        vt.calculate_all();
        let pm = &vt.param;
        seen[0] |= pm[V::HY].limited_x < pm[V::HY].x; // the hyoid below the jaw
        seen[1] |= pm[V::HX].limited_x < pm[V::HX].x; // the hyoid behind the jaw
        seen[2] |= pm[V::TTY].limited_x != pm[V::TTY].x; // the tongue tip held in the hull
        seen[3] |= pm[V::TCY].limited_x < pm[V::TCY].x; // the tongue body held below the palate
        let closed = |a| vt.cross_section.iter().any(|c| c.area == 0.0 && c.articulator == a);
        seen[4] |= closed(vtl::tube::Articulator::LowerLip); // closed lips
        seen[5] |= closed(vtl::tube::Articulator::Tongue); // the tongue against the palate
        seen[6] |= vt.nasal_port_area_cm2 > 0.0; // the velum open
        seen[7] |= vt.nasal_port_area_cm2 == 0.0; // and shut
    }
    assert_eq!(seen, [true; 8], "not every limit is reached");
}

#[test]
fn vowel_shape_names() {
    let vt = VocalTract::new();
    let names = [
        ("a", true),
        ("tt", true),
        ("", true),
        ("tt-x", false),
        ("tb-", false),
        ("ll-labial", false),
        ("tl-x", true),
        ("Tt-x", true),
    ];
    for (name, vowel) in names {
        assert_eq!(vt.is_vowel_shape_name(name), vowel, "{name}");
    }
}

// ----------------------------------------------------------------------------
// The state question: is a frame on a fresh vocal tract the same as after other frames?
// ----------------------------------------------------------------------------

/// calculateAll() on JD3 just loaded and on JD3 after a long run of other frames, for the same
/// parameters (set anew for every frame: calculateAll() writes back into param[].x). The one
/// state that carries over is incisor_pos_cm: calcCrossSections() only sets it when a center line
/// segment crosses the x of the upper incisors, and otherwise keeps the old value, which then also
/// decides where the minimum incisor area of 0.15 cm^2 applies (cross-sections, tube sections)
/// and is the Tube's teeth position. With incisor_pos_cm carried over by hand, a frame on a fresh
/// copy equals the frame after the others to the last bit.
#[test]
fn a_frame_depends_on_the_frames_before_only_through_the_incisor_position() {
    let fresh = load_jd3();
    let mut seq = load_jd3();
    let mut frames = shape_frames(&fresh);
    frames.extend(edge_frames(&fresh));
    frames.extend(random_frames(&fresh, 0x7AC7_0004, 60));
    let teeth_x = fresh.surface[V::UPPER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, 2).x;
    let mut kept = Vec::new();

    for (i, f) in frames.iter().enumerate() {
        let p = frame_params(&fresh, f);
        let incisor_before = seq.incisor_pos_cm;
        seq.set_params(&p);
        seq.calculate_all();
        let a = dump_frame(&mut seq, false);

        let crosses = seq.center_line.windows(2).any(|w| (w[0].point.x < teeth_x) && (w[1].point.x >= teeth_x));
        if !crosses {
            assert_eq!(seq.incisor_pos_cm.to_bits(), incisor_before.to_bits(), "frame {i}");
            kept.push(i);
        }

        let mut one = fresh.clone();
        one.incisor_pos_cm = incisor_before;
        one.set_params(&p);
        one.calculate_all();
        let b = dump_frame(&mut one, false);

        for ((name, x), (_, y)) in a.secs.iter().zip(b.secs.iter()) {
            assert_close(&format!("frame {i}, after others vs. fresh: {name}"), x, y, 0.0);
        }
    }
    println!("incisor_pos_cm kept from the frame before in {} of {} frames: {kept:?}", kept.len(), frames.len());
    assert!(!kept.is_empty(), "no frame without the incisor crossing: the case is not tested");
}

// ----------------------------------------------------------------------------
// The limit and tongue functions on given input.
// ----------------------------------------------------------------------------

#[test]
fn limit_functions() {
    let dir = scratch("vocal_tract");
    let vt = load_jd3();
    let mut rng = Rng(0x7AC7_0005);
    let mut script = String::new();
    let mut d = Dump::default();

    for k in 0..400 {
        let c = Point2D::new(rng.range(-4.0, 6.0), rng.range(-5.0, 3.0));
        let (rx, ry) = if k % 5 == 0 { (0.2, 0.2) } else { (rng.range(0.05, 2.5), rng.range(0.05, 2.5)) };
        let a = if k % 17 == 0 { c } else { Point2D::new(rng.range(-4.0, 6.0), rng.range(-5.0, 1000.0)) };
        let n = (rng.next() % 12) as usize;
        let mut border = LineStrip2D::new();
        write!(script, "E {:?} {:?} {:?} {:?} {:?} {:?} {n}", c.x, c.y, rx, ry, a.x, a.y).unwrap();
        let mut last = Point2D::new(rng.range(-4.0, 6.0), rng.range(-5.0, 3.0));
        for j in 0..n {
            if j % 4 != 3 {
                last = Point2D::new(rng.range(-4.0, 6.0), rng.range(-5.0, 3.0));
            }
            border.add_point(last);
            write!(script, " {:?} {:?}", last.x, last.y).unwrap();
        }
        script.push('\n');
        d.sec(format!("limitEllipsePos {k}")).p2(VocalTract::limit_ellipse_pos(c, rx, ry, &border, a));
    }

    let mut tongue_side = vec![0.0, 0.2, -0.05, 0.3, -0.3, 0.4, -0.25, 1.0, -1.0, -0.0, 0.1, -0.1];
    tongue_side.extend((0..200).map(|_| rng.range(-1.5, 1.5)));
    for v in tongue_side {
        writeln!(script, "T {v:?}").unwrap();
        let s = d.sec(format!("tongue side {v}"));
        s.push(vt.tongue_side_param_to_elevation_cm(v));
        s.push(vt.tongue_side_param_to_min_area_cm2(v));
    }

    for _ in 0..100 {
        let y = rng.range(-8.0, 4.0);
        writeln!(script, "B {y:?}").unwrap();
        d.sec(format!("getPharynxBackX {y}")).push(vt.get_pharynx_back_x(y));
    }

    let script_file = dir.join("limits.txt");
    let out = dir.join("limits.bin");
    std::fs::write(&script_file, script).unwrap();
    oracle("vocal_tract", &["limits", path_str(&speaker_file()), path_str(&script_file), path_str(&out)]);
    let mut c = Sections::open(&out);
    d.compare("limits", &mut c);
    assert!(c.at_end());
}

// ----------------------------------------------------------------------------
// XML.
// ----------------------------------------------------------------------------

/// Calls f on every number of the anatomy, the parameter limits and the shapes, in the order
/// of the oracle's anatomyValues().
fn visit_anatomy(vt: &mut VocalTract, f: &mut dyn FnMut(&mut f64)) {
    let a = &mut vt.anatomy;
    for i in 0..V::NUM_PALATE_RIBS as usize {
        f(&mut a.palate_points[i].x);
        f(&mut a.palate_points[i].z);
        f(&mut a.palate_angle_deg[i]);
        f(&mut a.palate_height_cm[i]);
        f(&mut a.upper_teeth_height_cm[i]);
        f(&mut a.upper_teeth_width_top_cm[i]);
        f(&mut a.upper_teeth_width_bottom_cm[i]);
    }
    f(&mut a.jaw_fulcrum.x);
    f(&mut a.jaw_fulcrum.y);
    f(&mut a.jaw_rest_pos.x);
    f(&mut a.jaw_rest_pos.y);
    f(&mut a.tooth_root_length_cm);
    for i in 0..V::NUM_JAW_RIBS as usize {
        f(&mut a.jaw_points[i].x);
        f(&mut a.jaw_points[i].z);
        f(&mut a.jaw_angle_deg[i]);
        f(&mut a.jaw_height_cm[i]);
        f(&mut a.lower_teeth_height_cm[i]);
        f(&mut a.lower_teeth_width_top_cm[i]);
        f(&mut a.lower_teeth_width_bottom_cm[i]);
    }
    f(&mut a.tongue_tip_radius_cm);
    f(&mut a.tongue_center_radius_x_cm);
    f(&mut a.tongue_center_radius_y_cm);
    f(&mut a.tongue_root_trx_slope);
    f(&mut a.tongue_root_trx_intercept);
    f(&mut a.tongue_root_try_slope);
    f(&mut a.tongue_root_try_intercept);
    f(&mut a.lips_width_cm);
    f(&mut a.uvula_width_cm);
    f(&mut a.uvula_height_cm);
    f(&mut a.uvula_depth_cm);
    for i in 0..(V::NUM_VELUM_RIBS - 1) as usize {
        f(&mut a.velum_low_points[i].x);
        f(&mut a.velum_low_points[i].y);
        f(&mut a.velum_mid_points[i].x);
        f(&mut a.velum_mid_points[i].y);
        f(&mut a.velum_high_points[i].x);
        f(&mut a.velum_high_points[i].y);
    }
    f(&mut a.max_nasal_port_area_cm2);
    f(&mut a.pharynx_fulcrum.x);
    f(&mut a.pharynx_fulcrum.y);
    f(&mut a.pharynx_rotation_angle_deg);
    f(&mut a.pharynx_top_rib_y_cm);
    f(&mut a.pharynx_upper_depth_cm);
    f(&mut a.pharynx_lower_depth_cm);
    f(&mut a.pharynx_back_width_cm);
    f(&mut a.epiglottis_width_cm);
    f(&mut a.epiglottis_height_cm);
    f(&mut a.epiglottis_depth_cm);
    f(&mut a.epiglottis_angle_deg);
    f(&mut a.larynx_upper_depth_cm);
    f(&mut a.larynx_lower_depth_cm);
    for i in 0..8 {
        f(&mut a.larynx_wide_points[i].x);
        f(&mut a.larynx_wide_points[i].y);
        f(&mut a.larynx_narrow_points[i].x);
        f(&mut a.larynx_narrow_points[i].y);
    }
    f(&mut a.piriform_fossa_length_cm);
    f(&mut a.piriform_fossa_volume_cm3);
    f(&mut a.subglottal_cavity_length_cm);
    f(&mut a.nasal_cavity_length_cm);
    for i in 0..NP {
        f(&mut vt.anatomy.positive_velocity_factor[i]);
        f(&mut vt.anatomy.negative_velocity_factor[i]);
        f(&mut vt.param[i].min);
        f(&mut vt.param[i].max);
        f(&mut vt.param[i].neutral);
    }
    for s in vt.shapes.iter_mut() {
        for x in s.param.iter_mut() {
            f(x);
        }
    }
}

fn anatomy_values(vt: &mut VocalTract) -> Vec<f64> {
    let mut v = Vec::new();
    visit_anatomy(vt, &mut |x| v.push(*x));
    v
}

#[test]
fn write_xml_of_jd3_and_the_default_anatomy() {
    let dir = scratch("vocal_tract");
    for (name, speaker) in [("jd3", path_str(&speaker_file()).to_string()), ("default", "-".to_string())] {
        let out = dir.join(format!("{name}.xml"));
        oracle("vocal_tract", &["xml", &speaker, path_str(&out)]);
        let vt = if speaker == "-" { VocalTract::new() } else { load_jd3() };
        let mut s = String::new();
        vt.write_to_xml(&mut s, 0);
        let want = std::fs::read_to_string(&out).unwrap();
        assert_eq!(s, want, "{name}: writeToXml differs");
        assert_eq!(format!("{vt}"), want, "{name}: Display differs");
    }
}

/// Every number of the anatomy, the limits and the shapes perturbed (and some special values for
/// the %2.4f and %.4g formats), written; then read back on both sides.
#[test]
fn write_and_read_back_a_perturbed_anatomy() {
    let dir = scratch("vocal_tract");
    let mut vt = load_jd3();
    let mut rng = Rng(0x7AC7_0006);
    let special = [
        0.00005, 0.00015, -0.00005, -0.0, 1e-5, 123456.789, 0.125, 2.5e-7, 1e7, 0.99995, -1.00005, 0.0625, 12345.6789,
        0.000123456, 99999.5, -2.5e-5,
    ];
    let new: Vec<f64> = anatomy_values(&mut vt)
        .iter()
        .enumerate()
        .map(|(i, &x)| if i % 5 == 2 { special[(i / 5) % special.len()] } else { x * (1.0 + 0.3 * (rng.unit() - 0.5)) })
        .collect();
    let mut it = new.iter();
    visit_anatomy(&mut vt, &mut |x| *x = *it.next().unwrap());

    let script = dir.join("xml-mod.txt");
    let out = dir.join("xml-mod.xml");
    std::fs::write(&script, new.iter().map(|x| format!("{x:?}\n")).collect::<String>()).unwrap();
    oracle("vocal_tract", &["xml-mod", path_str(&speaker_file()), path_str(&script), path_str(&out)]);
    let mut s = String::new();
    vt.write_to_xml(&mut s, 2);
    assert_eq!(s, std::fs::read_to_string(&out).unwrap(), "writeToXml of the perturbed anatomy differs");

    // C++: writeAnatomyXml() writes no "unit" attribute in the <param> lines, which
    // readAnatomyXml() requires, so VocalTractLab cannot read back what it wrote: both sides
    // stop at the first <param>.
    check_read(&out, "vocal_tract_model", "read back");

    // With the units put in, everything is read back.
    let text = std::fs::read_to_string(&out).unwrap().replace("\"  min=\"", "\"  unit=\"cm\"  min=\"");
    let with_units = dir.join("xml-mod-units.xml");
    std::fs::write(&with_units, text).unwrap();
    check_read(&with_units, "vocal_tract_model", "read back with units");
}

/// What the oracle's `read` dumps of a vocal tract after reading.
fn dump_read(vt: &mut VocalTract) -> Dump {
    let mut d = Dump::default();
    let s = d.sec("anatomy, limits, shapes, parameters");
    s.extend(anatomy_values(vt));
    s.push(vt.anatomy.automatic_tongue_root_calc as i32 as f64);
    for p in vt.param.iter() {
        s.push(p.x);
        s.push(p.limited_x);
    }
    let reference = [
        V::NARROW_LARYNX_FRONT,
        V::NARROW_LARYNX_BACK,
        V::WIDE_LARYNX_FRONT,
        V::WIDE_LARYNX_BACK,
        V::EPIGLOTTIS_ORIGINAL,
        V::PALATE,
        V::MANDIBLE,
        V::UPPER_TEETH,
        V::LOWER_TEETH_ORIGINAL,
        V::LOW_VELUM,
        V::MID_VELUM,
        V::HIGH_VELUM,
        V::UVULA_ORIGINAL,
    ];
    for k in reference {
        let s = d.sec(format!("reference surface {k}"));
        for v in vt.surface[k].vertex.iter() {
            s.p3(v.coord);
        }
    }
    dump_line_strip_3d(&mut d, "wide lip corner path", &vt.wide_lip_corner_path);
    dump_line_strip_3d(&mut d, "narrow lip corner path", &vt.narrow_lip_corner_path);
    d
}

/// Reads the file into a new VocalTract on both sides and compares the outcome (the error, as
/// the oracle names it) and the state it leaves.
fn check_read(file: &Path, tag: &str, what: &str) {
    let out = file.with_extension("read.bin");
    let text = oracle("vocal_tract", &["read", path_str(file), tag, path_str(&out)]);
    let lines = r_lines(&text);

    let mut vt = VocalTract::new();
    let result = if tag == "speaker" {
        vt.read_from_xml_file(path_str(file))
    } else {
        match xml_parse_file(path_str(file), tag, None) {
            Some(root) => vt.read_from_xml(&root),
            None => Err(XmlFailure::Message("no root".into())),
        }
    };
    let msg = match result {
        Ok(()) => "ok".to_string(),
        Err(XmlFailure::Message(m)) if m == "no root" => m,
        Err(XmlFailure::Message(m)) => format!("string {m}"),
        Err(XmlFailure::Exception(XmlException::AttributeNotFound(_))) => "XmlAttributeNotFound".to_string(),
        Err(XmlFailure::Exception(XmlException::BadAttribute)) => "XmlBadAttribute".to_string(),
        Err(XmlFailure::Exception(XmlException::Exception(m))) => format!("XmlException {m}"),
    };

    let mut mine = vec![msg];
    for p in vt.param.iter() {
        mine.push(format!("param {}|{}|{}", p.name, p.description, p.unit));
    }
    for s in vt.shapes.iter() {
        mine.push(format!("shape {}", s.name));
    }
    assert_eq!(mine, lines, "{what}: the outcome of reading differs");

    let mut c = Sections::open(&out);
    dump_read(&mut vt).compare(what, &mut c);
    assert!(c.at_end());
}

/// Broken vocal tract files: the error each gives, and how far the anatomy was read.
#[test]
fn read_broken_files() {
    let dir = scratch("vocal_tract");
    let jd3 = std::fs::read_to_string(speaker_file()).unwrap();
    let start = jd3.find("<vocal_tract_model>").unwrap();
    let end = jd3.find("</vocal_tract_model>").unwrap() + "</vocal_tract_model>".len();
    let model = &jd3[start..end];

    let low = "<low points=\"-1.25 -0.7 -1 -0.3 -0.7 0 -0.3 0.35 0 0.55 \"/>";
    assert!(model.contains(low));
    let ts3 = model.lines().find(|l| l.contains("name=\"TS3\" description")).unwrap();
    let velum = |points: &str| model.replacen(low, &format!("<low points=\"{points}\"/>"), 1);
    let jx = |param: &str| model.replacen("<param name=\"JX\" value=\"0.0000\"/>", param, 1);
    let cases: Vec<(&str, String)> = vec![
        ("intact", model.to_string()),
        ("missing attribute", model.replacen("teeth_height=\"0.5000\"", "teeth_heigth=\"0.5000\"", 3)),
        ("bad number", model.replacen("x=\"0.2000\"", "x=\"abc\"", 1)),
        ("short velum points", velum("-1.25 -0.7 -1")),
        ("velum points without trailing space", velum("-1.25 -0.7 -1 -0.3 -0.7 0 -0.3 0.35 0 0.55")),
        ("velum points with a word", velum("-1.25 x -1 -0.3 -0.7 0 -0.3 0.35 0 0.55 ")),
        ("velum points with exponents", velum("-1.25e0 -7e-1 -1. -.3 -0.7 +0 -3E-1 0.35 0e5 55e-2 ")),
        ("parameter index out of range", model.replacen("index=\"18\"", "index=\"19\"", 1)),
        ("missing parameter", model.replacen(ts3, "", 1)),
        ("missing shapes", model.replacen("<shapes>", "<shapez>", 1).replacen("</shapes>", "</shapez>", 1)),
        ("shape parameter without value", jx("<param name=\"JX\"/>")),
        ("shape parameter with a bad value", jx("<param name=\"JX\" value=\"zero\"/>")),
        ("shape parameter without name", jx("<param value=\"0.0000\"/>")),
        ("missing palate", model.replacen("<palate>", "<palette>", 1).replacen("</palate>", "</palette>", 1)),
        ("missing anatomy", model.replacen("<anatomy>", "<anatomie>", 1).replacen("</anatomy>", "</anatomie>", 1)),
        ("larynx points out of order", model.replacen("<narrow points=\"1.8 0 ", "<narrow points=\"1.8 -2 ", 1)),
    ];
    for (i, (name, text)) in cases.iter().enumerate() {
        let file = dir.join(format!("broken{i}.xml"));
        std::fs::write(&file, text).unwrap();
        check_read(&file, "vocal_tract_model", name);
    }

    // The speaker file itself, and a missing file.
    check_read(&speaker_file(), "speaker", "JD3.speaker");
    check_read(&dir.join("no-such-file.speaker"), "speaker", "a missing file");
}

// ----------------------------------------------------------------------------
// Exports.
// ----------------------------------------------------------------------------

#[test]
fn svg_and_cross_section_exports() {
    let dir = scratch("vocal_tract");
    let mut vt = load_jd3();
    for name in ["a", "i", "tt-alveolar-fricative(i)", "ll-labial-closure(u)"] {
        let k = vt.get_shape_index(name);
        assert!(k >= 0, "no shape {name}");
        let (svg, txt) = (dir.join("c.svg"), dir.join("c.txt"));
        let (speaker, shape) = (speaker_file(), k.to_string());
        let args = ["export", path_str(&speaker), &shape, path_str(&svg), path_str(&txt)];
        let text = oracle("vocal_tract", &args);
        assert_eq!(r_lines(&text), vec!["export 1 1"]);

        let p = vt.shapes[k as usize].param;
        vt.set_params(&p);
        vt.calculate_all();
        let (my_svg, my_txt) = (dir.join("r.svg"), dir.join("r.txt"));
        assert!(vt.export_tract_contour_svg(path_str(&my_svg), true, true));
        assert!(vt.export_cross_sections(path_str(&my_txt)));
        let read = |p: &Path| std::fs::read_to_string(p).unwrap();
        assert_eq!(read(&my_svg), read(&svg), "{name}: SVG");
        assert_eq!(read(&my_txt), read(&txt), "{name}: cross-sections");
    }
}

/// Surface::appendToFile / readFromFile: the binary vertex file round-trips (Rust only; the
/// layout is the C++ one: two ints, then x, y, z per vertex, rib points outer).
#[test]
fn surface_vertex_file_round_trip() {
    let vt = load_jd3();
    let s = &vt.surface[V::TONGUE];
    let mut bytes = Vec::new();
    s.append_to_file(&mut bytes);
    assert_eq!(bytes.len(), 8 + (s.num_vertices as usize) * 24);
    let mut t = Surface::new();
    t.read_from_file(&mut bytes.as_slice(), true);
    assert_eq!((t.num_ribs, t.num_rib_points), (s.num_ribs, s.num_rib_points));
    for (a, b) in t.vertex.iter().zip(s.vertex.iter()) {
        assert_eq!(a.coord, b.coord);
    }
}

// ----------------------------------------------------------------------------
// Timing.
// ----------------------------------------------------------------------------

/// The time of one calculateAll() (setParams + calculateAll over the shapes of JD3 and random
/// parameter sets), in the C++ oracle (-O2) and here. Prints both; checks nothing. For the
/// release figure: cargo test --release -p vtl --test vocal_tract timing -- --nocapture
#[test]
fn timing() {
    let dir = scratch("vocal_tract");
    let vt = load_jd3();
    let mut frames = shape_frames(&vt);
    frames.extend(random_frames(&vt, 0x7AC7_0007, 106));
    let reps = 5;

    let script = dir.join("timing.txt");
    std::fs::write(&script, frames_script(&frames)).unwrap();
    let text = oracle("vocal_tract", &["time", path_str(&speaker_file()), path_str(&script), &reps.to_string()]);
    let cpp_ms: f64 = r_lines(&text)[0].split_whitespace().nth(1).unwrap().parse().unwrap();

    let mut vt = load_jd3();
    let params: Vec<[f64; NP]> = frames.iter().map(|f| frame_params(&vt, f)).collect();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        for p in params.iter() {
            vt.set_params(p);
            vt.calculate_all();
        }
    }
    let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps * params.len()) as f64;
    println!("calculateAll per frame: C++ {cpp_ms:.3} ms, Rust {rust_ms:.3} ms ({} frames)", reps * params.len());
}
