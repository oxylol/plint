// Checks the tds part (TdsModel.cpp, with libstdc++'s std::mt19937 and std::normal_distribution
// as it uses them) against VocalTractLab's C++ through the oracle reference/oracle/tds.cpp. The
// oracle writes every number as its IEEE bits, and every test asks for the last bit (tolerance 0):
//
// - the random generator alone, a million draws of each kind, and scripted edge cases;
// - tubes built by hand (a vowel, fricatives at the teeth, further back (/x/), at the lips and
//   with two tongue constrictions, a lateral, a closure and release, nasals, a closed tract,
//   random tubes that change every few hundred samples, flow and pressure sources), driven
//   sample by sample as the synthesizer and vtlTdsSetTubeAndRun() drive the model: every output
//   sample and the whole state of the model (matrices included) at checkpoints;
// - every combination of the seven options with both solvers;
// - the files the SOR solver and saveConstrictionBuffer() write, byte for byte.
//
// Each run must also stay stable (a simulation that blows up would compare NaN with NaN), and
// each test asserts that it reaches what it is for: noise sources of each kind, nasal and skin
// radiation, SOR iterations.
//
// The timing comparison is an ignored test: `cargo test --release -p vtl --test tds -- --ignored`.

mod common;

use common::{oracle, scratch};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;
use vtl::constants::SAMPLING_RATE;
use vtl::tds::*;
use vtl::tube::{Articulator, Tube};

const NPM: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
const NBC: usize = TdsModel::NUM_BRANCH_CURRENTS;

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

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo + 1) as u64) as i32
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

/// The numbers of an oracle output file (one IEEE bit pattern in hex per line).
fn read_hex(path: &Path) -> Vec<f64> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines().map(|l| f64::from_bits(u64::from_str_radix(l, 16).expect("a hex number"))).collect()
}

enum Label {
    Sample(usize),
    Text(String),
}

/// Numbers in the oracle's order, with labels to say where a difference is.
#[derive(Default)]
struct Out {
    v: Vec<f64>,
    marks: Vec<(usize, Label)>,
}

impl Out {
    fn put(&mut self, x: f64) {
        self.v.push(x);
    }

    fn puti(&mut self, x: i32) {
        self.v.push(x as f64);
    }

    fn mark(&mut self, label: Label) {
        self.marks.push((self.v.len(), label));
    }

    fn text(&mut self, s: String) {
        self.mark(Label::Text(s));
    }

    /// Where index `i` is: the last label at or before it, and the offset from there.
    fn locate(&self, i: usize) -> String {
        let k = self.marks.partition_point(|(at, _)| *at <= i);
        if k == 0 {
            return format!("[{i}]");
        }
        let (at, label) = &self.marks[k - 1];
        let name = match label {
            Label::Sample(n) => format!("output of sample {n}"),
            Label::Text(s) => s.clone(),
        };
        format!("{name}, number {} (index {i})", i - at)
    }
}

/// Asks for every number to the last bit (NaN equals NaN) and names the first difference.
fn compare(what: &str, got: &Out, want: &[f64]) {
    let n = got.v.len().min(want.len());
    for i in 0..n {
        let (g, w) = (got.v[i], want[i]);
        if g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan()) {
            panic!("{what}: differs first at {}: Rust {g:e}, C++ {w:e}", got.locate(i));
        }
    }
    assert_eq!(got.v.len(), want.len(), "{what}: {} numbers, the C++ has {}", got.v.len(), want.len());
}

// ----------------------------------------------------------------------------
// The random generator.
// ----------------------------------------------------------------------------

#[test]
fn random_generator_matches_libstdcpp() {
    const N: usize = 1_000_000;
    let dir = scratch("tds");
    let file = dir.join("rng.out");
    oracle("tds", &["rng", &N.to_string(), file.to_str().unwrap()]);
    let want = read_hex(&file);
    let _ = std::fs::remove_file(&file);

    let mut out = Out::default();
    let raw = |out: &mut Out, g: &mut Mt19937, n: usize| {
        for _ in 0..n {
            out.put(g.next_u32() as f64);
        }
    };

    for seed in [10u32, 5489, 0, 1, 4294967295, 123456789] {
        out.text(format!("2000 raw draws from seed {seed}"));
        raw(&mut out, &mut Mt19937::new(seed), 2000);
    }
    out.text(format!("{N} raw draws from seed 10"));
    raw(&mut out, &mut Mt19937::new(10), N);

    out.text(format!("{N} generate_canonical"));
    let mut g = Mt19937::new(10);
    for _ in 0..N {
        out.put(generate_canonical(&mut g));
    }

    out.text(format!("{N} draws of one normal_distribution"));
    let mut g = Mt19937::new(10);
    let mut nd = NormalDistribution::new(0.0, 1.0 / 12.0f64.sqrt());
    for _ in 0..N {
        out.put(nd.sample(&mut g));
    }

    out.text(format!("{N} draws as calcNoiseSample makes them"));
    let mut g = Mt19937::new(10);
    for _ in 0..N {
        let mut nd = NormalDistribution::new(0.0, 1.0 / 12.0f64.sqrt());
        let mut x;
        loop {
            x = nd.sample(&mut g);
            if !((x < -1.0) || (x > 1.0)) {
                break;
            }
        }
        out.put(x);
    }
    out.put(g.next_u32() as f64);

    out.text("normal_distribution(1.5, 2.0) with reset()".into());
    let mut g = Mt19937::new(7);
    let mut nd = NormalDistribution::new(1.5, 2.0);
    for i in 0..10000 {
        if i % 7 == 0 {
            nd.reset();
        }
        out.put(nd.sample(&mut g));
    }

    out.text("seed(10) again".into());
    let mut g = Mt19937::new(10);
    raw(&mut out, &mut g, 1000);
    g.seed(10);
    raw(&mut out, &mut g, 1000);

    compare("random generator", &out, &want);
}

/// A generator that hands out a script of numbers.
struct Script(Vec<u32>, usize);

impl UniformRandomBitGenerator for Script {
    fn next_u32(&mut self) -> u32 {
        let x = self.0[self.1];
        self.1 += 1;
        x
    }
}

#[test]
fn random_edge_cases_match_libstdcpp() {
    // Pairs for generate_canonical: zero, the largest values (which round up to 1 and give
    // nextafter(1, 0)), one half, powers of two, and random ones.
    let mut rng = Rng(77);
    let mut canonical = vec![
        0, 0, 0xFFFF_FFFF, 0xFFFF_FFFF, 0, 0x8000_0000, 0xFFFF_FC00, 0xFFFF_FFFF, 0xFFFF_FBFF, 0xFFFF_FFFF, 1, 0,
        0, 1, 0xFFFF_FFFF, 0, 0x8000_0000, 0x7FFF_FFFF, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FE00, 0xFFFF_FFFF,
    ];
    for _ in 0..2000 {
        canonical.push(rng.next() as u32);
        canonical.push(rng.next() as u32);
    }
    let num_canonical = canonical.len() / 2;

    // A script for the polar method: x = y = 0 (r2 == 0, redrawn), points outside the unit
    // circle (redrawn), points on its edge, then random draws.
    let half = [0u32, 0x8000_0000];
    let mut normal: Vec<u32> = Vec::new();
    normal.extend(half.iter().chain(half.iter()));
    normal.extend([0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF]); // (1, 1): r2 = 2
    normal.extend([0, 0, 0, 0]); // (-1, -1)
    normal.extend([0, 0, 0, 0x8000_0000]); // (-1, 0): r2 = 1, kept
    normal.extend(half.iter().chain([0xFFFF_FFFF, 0xFFFF_FFFF].iter())); // (0, 1)
    normal.extend([0, 0x8000_0001, 0, 0x8000_0000]); // a tiny x, y = 0
    for _ in 0..40000 {
        normal.push(rng.next() as u32);
    }
    let num_normal = 9000;

    let mut script = canonical.clone();
    script.extend(&normal);
    let mut text = String::new();
    writeln!(text, "{}", script.len()).unwrap();
    for x in &script {
        writeln!(text, "{x}").unwrap();
    }
    writeln!(text, "{num_canonical} {num_normal}").unwrap();
    let dir = scratch("tds");
    let (input, file) = (dir.join("fake.in"), dir.join("fake.out"));
    std::fs::write(&input, text).unwrap();
    oracle("tds", &["fake", input.to_str().unwrap(), file.to_str().unwrap()]);
    let want = read_hex(&file);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&file);

    let mut g = Script(script, 0);
    let mut out = Out::default();
    out.text("generate_canonical".into());
    for _ in 0..num_canonical {
        out.put(generate_canonical(&mut g));
    }
    out.text("normal_distribution(0, 1)".into());
    let mut nd = NormalDistribution::new(0.0, 1.0);
    for _ in 0..num_normal {
        out.put(nd.sample(&mut g));
    }
    out.text("numbers used".into());
    out.put(g.1 as f64);

    compare("scripted generator", &out, &want);
    assert_eq!(want[1], 1.0f64.next_down(), "the largest pair should round to 1 and give nextafter(1, 0)");
}

// ----------------------------------------------------------------------------
// Scenarios: tubes and sources, sample by sample (the format is described in the oracle).
// ----------------------------------------------------------------------------

#[derive(Clone)]
struct KeyTube {
    sub: f64,
    nasal: f64,
    fossa_len: f64,
    fossa_vol: f64,
    len: [f64; NPM],
    area: [f64; NPM],
    artic: [i32; NPM],
    incisor: f64,
    ttse: f64,
    velum: f64,
    asp: f64,
}

#[derive(Clone, Copy)]
struct Glottis {
    low_len: f64,
    up_len: f64,
    base: f64,
    amp: f64,
    up_ratio: f64,
    period: i32,
    oq: f64,
}

#[derive(Clone)]
struct Segment {
    n: i32,
    reset: bool,
    mode: i32,
    filtering: i32,
    key: KeyTube,
    glottis: Glottis,
    p_section: i32,
    p_start: f64,
    p_end: f64,
    f_section: i32,
    f_base: f64,
    f_pulse: f64,
    f_period: i32,
}

#[derive(Clone)]
struct Scenario {
    opt: [bool; 7],
    solver: SolverType,
    monitor: i32,
    output_mode: i32,
    checkpoint_every: i32,
    detail: bool,
    write_files: bool,
    seg: Vec<Segment>,
}

/// TdsModel's default options.
const DEFAULT_OPTIONS: [bool; 7] = [true, true, true, true, true, false, false];

impl Scenario {
    fn new(seg: Vec<Segment>) -> Self {
        Scenario {
            opt: DEFAULT_OPTIONS,
            solver: SolverType::CholeskyFactorization,
            monitor: 30,
            output_mode: 0,
            checkpoint_every: 5000,
            detail: true,
            write_files: false,
            seg,
        }
    }

    fn samples(&self) -> usize {
        self.seg.iter().map(|g| g.n as usize).sum()
    }

    fn write(&self, path: &Path) {
        let b = |x: bool| x as i32;
        let mut t = String::new();
        for o in self.opt {
            write!(t, "{} ", b(o)).unwrap();
        }
        writeln!(
            t,
            "{} {} {} {} {} {} {}",
            self.solver as i32,
            self.monitor,
            self.output_mode,
            self.checkpoint_every,
            b(self.detail),
            b(self.write_files),
            self.seg.len()
        )
        .unwrap();
        for g in &self.seg {
            let k = &g.key;
            writeln!(t, "{} {} {} {}", g.n, b(g.reset), g.mode, g.filtering).unwrap();
            writeln!(t, "{:?} {:?} {:?} {:?}", k.sub, k.nasal, k.fossa_len, k.fossa_vol).unwrap();
            for i in 0..NPM {
                writeln!(t, "{:?} {:?} {}", k.len[i], k.area[i], k.artic[i]).unwrap();
            }
            writeln!(t, "{:?} {:?} {:?} {:?}", k.incisor, k.ttse, k.velum, k.asp).unwrap();
            let gl = &g.glottis;
            writeln!(
                t,
                "{:?} {:?} {:?} {:?} {:?} {} {:?}",
                gl.low_len, gl.up_len, gl.base, gl.amp, gl.up_ratio, gl.period, gl.oq
            )
            .unwrap();
            writeln!(t, "{} {:?} {:?}", g.p_section, g.p_start, g.p_end).unwrap();
            writeln!(t, "{} {:?} {:?} {}", g.f_section, g.f_base, g.f_pulse, g.f_period).unwrap();
        }
        std::fs::write(path, t).unwrap();
    }
}

/// A glottal pulse in [0, 1] at sample k (as the oracle's pulse()).
fn pulse(k: i32, period: i32, oq: f64) -> f64 {
    if period <= 0 {
        return 0.0;
    }
    let t = (k % period) as f64 / period as f64;
    if t >= oq {
        return 0.0;
    }
    let u = t / oq;
    16.0 * u * u * (1.0 - u) * (1.0 - u)
}

fn build_tube(k: &KeyTube) -> Tube {
    let mut t = Tube::new();
    t.init_subglottal_cavity(k.sub);
    t.init_nasal_cavity(k.nasal);
    t.init_piriform_fossa(k.fossa_len, k.fossa_vol);
    let a: Vec<Articulator> = k.artic.iter().map(|&x| Articulator::from_i32(x).unwrap()).collect();
    t.set_pharynx_mouth_geometry(&k.len, &k.area, &a, k.incisor, k.ttse);
    t.set_velum_opening(k.velum);
    t.set_aspiration_strength(k.asp);
    t
}

fn put_noise(o: &mut Out, s: &NoiseSource) {
    o.put(s.is_first_order as i32 as f64);
    o.put(s.cutoff_freq);
    o.put(s.target_amp_1khz);
    o.put(s.current_amp_1khz);
    s.input_buffer.iter().for_each(|&x| o.put(x));
    s.output_buffer.iter().for_each(|&x| o.put(x));
    o.put(s.sample);
}

fn put_constriction(o: &mut Out, c: &Constriction) {
    o.puti(c.first_section);
    o.puti(c.last_section);
    o.puti(c.narrowest_section);
    o.put(c.obstacle_pos);
    o.puti(c.obstacle_section);
    o.put(c.area);
    o.put(c.flow);
    o.put(c.velocity);
    o.put(c.cutoff_freq);
    o.put(c.gain);
    o.put(c.full_amp);
    o.puti(c.articulator as i32);
}

fn put_filter(o: &mut Out, f: &vtl::iir::IirFilter) {
    o.puti(f.order);
    f.a.iter().for_each(|&x| o.put(x));
    f.b.iter().for_each(|&x| o.put(x));
    let (pos, input, output) = f.buffer_state();
    o.puti(pos);
    input.iter().for_each(|&x| o.put(x));
    output.iter().for_each(|&x| o.put(x));
}

/// The whole state of the model, in the order of the oracle's dumpState().
fn dump_state(o: &mut Out, m: &TdsModel, global: usize, detail: bool) {
    let at = format!("checkpoint after {global} samples");
    o.text(format!("{at}: header"));
    o.put(global as f64);
    o.puti(m.get_sample_index());

    for (i, t) in m.tube_section.iter().enumerate() {
        o.text(format!(
            "{at}: tubeSection[{i}] (pos area length volume articulator pressure pressureRate currentIn \
             currentOut0 currentOut1 Mw Bw Kw wallCurrent wallCurrentRate wallCurrentRate2 L C R0 R1 S alpha beta D E, \
             then the monopole and dipole sources: isFirstOrder cutoffFreq targetAmp currentAmp input[8] output[8] sample)"
        ));
        for x in [t.pos, t.area, t.length, t.volume, t.articulator as i32 as f64, t.pressure, t.pressure_rate] {
            o.put(x);
        }
        for x in [t.current_in, t.current_out[0], t.current_out[1]] {
            o.puti(x);
        }
        for x in [
            t.mw, t.bw, t.kw, t.wall_current, t.wall_current_rate, t.wall_current_rate2, t.l, t.c, t.r[0], t.r[1], t.s,
            t.alpha, t.beta, t.d, t.e,
        ] {
            o.put(x);
        }
        put_noise(o, &t.monopole_source);
        put_noise(o, &t.dipole_source);
    }
    o.text(format!("{at}: lipsDipoleSource"));
    put_noise(o, &m.lips_dipole_source);

    o.text(format!("{at}: branch currents (source target magnitude magnitudeRate noiseMagnitude, by current)"));
    for b in &m.branch_current {
        o.puti(b.source_section);
        o.puti(b.target_section);
        o.put(b.magnitude);
        o.put(b.magnitude_rate);
        o.put(b.noise_magnitude);
    }
    o.text(format!("{at}: solutionVector"));
    m.solution_vector.iter().for_each(|&x| o.put(x));
    o.text(format!("{at}: flowVector"));
    m.flow_vector.iter().for_each(|&x| o.put(x));

    if detail {
        for (name, mat) in [("matrix", &m.matrix), ("factorizationMatrix", &m.factorization_matrix)] {
            for (i, row) in mat.iter().enumerate() {
                o.text(format!("{at}: {name} row {i}"));
                row.iter().for_each(|&x| o.put(x));
            }
        }
    }

    o.text(format!("{at}: numConstrictions and the constrictions"));
    o.puti(m.num_constrictions);
    for c in &m.constriction[..m.num_constrictions as usize] {
        put_constriction(o, c);
    }
    o.text(format!("{at}: the constriction buffer entry of the last sample"));
    let k = (m.get_sample_index() - 1) & TdsModel::CONSTRICTION_BUFFER_SIZE_MASK;
    put_constriction(o, &m.constriction_buffer[k as usize]);

    o.text(format!(
        "{at}: flowSourceAmp flowSourceSection pressureSourceAmp pressureSourceSection timeStep aspirationStrength_dB \
         doNetworkInitialization SORIterations glottalBernoulliFactor teethPosition tongueTipSideElevation \
         constrictionMonitorTubeSection"
    ));
    o.put(m.flow_source_amp);
    o.puti(m.flow_source_section);
    o.put(m.pressure_source_amp);
    o.puti(m.pressure_source_section);
    o.put(m.time_step);
    o.put(m.aspiration_strength_db);
    o.puti(m.do_network_initialization as i32);
    o.puti(m.sor_iterations);
    o.put(m.glottal_bernoulli_factor);
    o.put(m.teeth_position());
    o.put(m.tongue_tip_side_elevation());
    o.puti(m.constriction_monitor_tube_section);

    for (name, f) in [
        ("glottalToneFilter", &m.glottal_tone_filter),
        ("transglottalPressureFilter", &m.transglottal_pressure_filter),
        ("transvelarCouplingFilter1", &m.transvelar_coupling_filter1),
        ("transvelarCouplingFilter2", &m.transvelar_coupling_filter2),
    ] {
        o.text(format!("{at}: {name} (order a[33] b[33] pos input[64] output[64])"));
        put_filter(o, f);
    }

    o.text(format!("{at}: the next 3 draws of the random generator"));
    let mut g = m.random_number_generator().clone();
    for _ in 0..3 {
        o.put(g.next_u32() as f64);
    }

    o.text(format!("{at}: getSectionPressure(-1..=NUM_SECTIONS)"));
    for i in -1..=Tube::NUM_SECTIONS as i32 {
        o.put(m.get_section_pressure(i));
    }
    o.text(format!("{at}: getSectionFlow(-1..=NUM_SECTIONS)"));
    for i in -1..=Tube::NUM_SECTIONS as i32 {
        let (inflow, outflow) = m.get_section_flow(i);
        o.put(inflow);
        o.put(outflow);
    }

    if detail {
        for i in 0..NBC {
            o.text(format!("{at}: the solvers' index tables, row {i}"));
            o.puti(m.num_filled_row_values[i]);
            m.filled_row_index[i].iter().for_each(|&x| o.puti(x));
            o.puti(m.num_filled_row_values_symmetric_envelope[i]);
            m.filled_row_index_symmetric_envelope[i].iter().for_each(|&x| o.puti(x));
            o.puti(m.num_filled_column_values_symmetric_envelope[i]);
            m.filled_column_index_symmetric_envelope[i].iter().for_each(|&x| o.puti(x));
        }

        o.text(format!("{at}: getTube()"));
        let mut t = Tube::new();
        m.get_tube(&mut t);
        for i in 0..Tube::NUM_SECTIONS {
            let s = t.section(i);
            for x in [s.pos_cm, s.area_cm2, s.length_cm, s.volume_cm3, s.wall_mass_cgs, s.wall_resistance_cgs, s.wall_stiffness_cgs] {
                o.put(x);
            }
            o.puti(s.articulator as i32);
        }
        o.put(t.teeth_position_cm);
        o.put(t.aspiration_strength_db);
        o.put(t.tongue_tip_side_elevation);
    }
}

/// What a run went through, so that each test can show it covers what it is meant to.
#[derive(Default, Debug)]
struct Stats {
    /// Samples with any dipole noise source active.
    noise: usize,
    /// Samples with an active source of each kind: aspiration at the glottis, a tongue
    /// constriction at the teeth, a tongue constriction away from them (a wall source), the lower
    /// lip, and two tongue constrictions at once.
    aspiration: usize,
    teeth: usize,
    wall: usize,
    lip: usize,
    two_tongue: usize,
    /// Samples where a second tongue constriction was found next to the first and removed again.
    removed_second: usize,
    max_mouth: f64,
    max_nostril: f64,
    max_skin: f64,
    max_sor_iterations: i32,
    non_finite: usize,
    /// The first sample whose radiated flow is above 10^5 cm^3/s (a simulation gone unstable).
    first_wild: Option<usize>,
    samples: usize,
}

impl Stats {
    fn add(&mut self, m: &TdsModel, r: &RadiatedFlow) {
        if self.first_wild.is_none() && !(r.radiated_flow.abs() <= 1e5) {
            self.first_wild = Some(self.samples);
        }
        self.samples += 1;
        let mut sources = m.tube_section.iter().map(|t| &t.dipole_source).chain([&m.lips_dipole_source]);
        self.noise += sources.any(|s| s.sample != 0.0) as usize;
        let active = &m.constriction[..m.num_constrictions as usize];
        for c in active.iter().filter(|c| c.full_amp >= 0.001) {
            match c.articulator {
                Articulator::VocalFolds => self.aspiration += 1,
                Articulator::LowerLip => self.lip += 1,
                Articulator::Tongue if (c.obstacle_pos - m.teeth_position()).abs() < 0.0001 => self.teeth += 1,
                Articulator::Tongue => self.wall += 1,
                _ => {}
            }
        }
        let tongue = active.iter().filter(|c| c.articulator == Articulator::Tongue).count();
        self.two_tongue += (tongue >= 2) as usize;
        if tongue == 1 && m.constriction[1].articulator == Articulator::Tongue {
            let first = &m.constriction[1];
            let pharynx_mouth = Tube::FIRST_PHARYNX_SECTION as i32..=Tube::LAST_MOUTH_SECTION as i32;
            let second = pharynx_mouth.into_iter().any(|i| {
                let t = &m.tube_section[i as usize];
                t.articulator == Articulator::Tongue && t.area < 1.0 && (i < first.first_section || i > first.last_section)
            });
            self.removed_second += second as usize;
        }
        self.max_mouth = self.max_mouth.max(r.mouth_flow_cm3_s.abs());
        self.max_nostril = self.max_nostril.max(r.nostril_flow_cm3_s.abs());
        self.max_skin = self.max_skin.max(r.skin_flow_cm3_s.abs());
        self.max_sor_iterations = self.max_sor_iterations.max(m.sor_iterations);
        self.non_finite += (!r.radiated_flow.is_finite()) as usize;
    }
}

/// Runs a scenario as the oracle's runScenario() does. With `out`, writes the outputs there;
/// returns the seconds spent in proceed_time_step() and what the run went through.
fn run_rust(s: &Scenario, mut out: Option<&mut Out>, files: Option<(&str, &str)>) -> (f64, Stats) {
    let mut tds = Box::new(TdsModel::new());
    tds.options = Options {
        turbulence_losses: s.opt[0],
        soft_walls: s.opt[1],
        generate_noise_sources: s.opt[2],
        radiation_from_skin: s.opt[3],
        piriform_fossa: s.opt[4],
        inner_length_corrections: s.opt[5],
        transvelar_coupling: s.opt[6],
        solver_type: s.solver,
    };
    tds.constriction_monitor_tube_section = s.monitor;

    let total = s.samples();
    let (matrix_file, constriction_file) = files.unwrap_or(("", ""));
    let mut cur = Tube::new();
    let mut prev_key = Tube::new();
    let mut global = 0usize;
    let mut seconds = 0.0;
    let mut stats = Stats::default();

    for g in &s.seg {
        if g.reset {
            tds.reset_motion();
        }
        let key = build_tube(&g.key);

        for k in 0..g.n {
            if g.mode == 0 {
                if k == 0 {
                    cur = key.clone();
                }
            } else {
                cur.interpolate(&prev_key, &key, (k + 1) as f64 / g.n as f64);
            }

            let gl = &g.glottis;
            let p = pulse(k, gl.period, gl.oq);
            let lengths = [gl.low_len, gl.up_len];
            let areas = [gl.base + gl.amp * p, gl.base + gl.amp * p * gl.up_ratio];
            cur.set_glottis_geometry(&lengths, &areas);

            let filtering = if g.filtering == 2 { tds.get_sample_index() != 0 } else { g.filtering == 1 };
            tds.set_tube(&cur, filtering);

            if g.f_section >= 0 {
                tds.set_flow_source(g.f_base + g.f_pulse * pulse(k, g.f_period, 0.6), g.f_section);
            } else {
                tds.set_flow_source(0.0, -1);
            }

            let pa = g.p_start + (g.p_end - g.p_start) * (k as f64 / g.n as f64);
            if g.p_section >= 0 {
                tds.set_pressure_source(pa, g.p_section);
            } else {
                tds.pressure_source_section = -1;
                tds.pressure_source_amp = 0.0;
            }

            let mf = if s.write_files && global == total - 1 { matrix_file } else { "" };
            let t0 = Instant::now();
            let r = tds.proceed_time_step(mf);
            seconds += t0.elapsed().as_secs_f64();
            global += 1;

            if let Some(o) = out.as_deref_mut() {
                stats.add(&tds, &r);
                o.mark(Label::Sample(global - 1));
                if s.output_mode == 0 {
                    for x in [r.mouth_flow_cm3_s, r.nostril_flow_cm3_s, r.skin_flow_cm3_s, r.radiated_flow] {
                        o.put(x);
                    }
                } else {
                    o.put(r.radiated_flow);
                    o.put(tds.get_section_pressure(Tube::FIRST_PHARYNX_SECTION as i32));
                }

                if (s.checkpoint_every > 0 && global % s.checkpoint_every as usize == 0) || k == g.n - 1 {
                    dump_state(o, &tds, global, s.detail);
                }
            }
        }
        prev_key = key;
    }

    if s.write_files {
        tds.save_constriction_buffer(constriction_file);
    }
    (seconds, stats)
}

/// Runs a scenario in the C++ and in Rust and compares every number.
fn check(name: &str, s: &Scenario) -> Stats {
    let dir = scratch("tds");
    let (input, file) = (dir.join(format!("{name}.in")), dir.join(format!("{name}.out")));
    s.write(&input);
    oracle("tds", &["run", input.to_str().unwrap(), file.to_str().unwrap()]);
    let want = read_hex(&file);
    let mut got = Out::default();
    let (_, stats) = run_rust(s, Some(&mut got), None);
    compare(name, &got, &want);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&file);
    println!("{name}: {stats:?}");
    assert_eq!(stats.first_wild, None, "{name}: the simulation goes unstable");
    stats
}

// ----------------------------------------------------------------------------
// The tubes.
// ----------------------------------------------------------------------------

const LEN: f64 = 0.42;

/// The articulator of each pharynx and mouth section: other, then the tongue, the lower incisors
/// and the lower lip, as the vocal tract model assigns them.
fn articulators() -> [i32; NPM] {
    std::array::from_fn(|i| match i {
        0..=5 => Articulator::OtherArticulator as i32,
        6..=33 => Articulator::Tongue as i32,
        34..=35 => Articulator::LowerIncisors as i32,
        _ => Articulator::LowerLip as i32,
    })
}

fn key(area: [f64; NPM]) -> KeyTube {
    KeyTube {
        sub: Tube::DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM,
        nasal: Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM,
        fossa_len: Tube::DEFAULT_PIRIFORM_FOSSA_LENGTH_CM,
        fossa_vol: Tube::DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3,
        len: [LEN; NPM],
        area,
        artic: articulators(),
        incisor: 34.0 * LEN,
        ttse: 1.0,
        velum: 0.0,
        asp: -40.0,
    }
}

/// An open /a/: a narrow pharynx and a wide mouth.
fn vowel_a() -> [f64; NPM] {
    std::array::from_fn(|i| match i {
        0..=9 => 0.6 + 0.08 * i as f64,
        10..=15 => 1.5 + 0.7 * (i - 10) as f64,
        16..=35 => 5.0 + 0.1 * (i % 4) as f64,
        _ => 3.2,
    })
}

/// An /i/: a wide pharynx and a narrow palatal passage.
fn vowel_i() -> [f64; NPM] {
    std::array::from_fn(|i| match i {
        0..=13 => 4.5,
        14..=22 => 3.0 - 0.25 * (i - 14) as f64,
        23..=32 => 0.4,
        _ => 1.6,
    })
}

/// A tube with the given sections set to `area`.
fn with(mut a: [f64; NPM], sections: std::ops::RangeInclusive<usize>, area: f64) -> [f64; NPM] {
    for i in sections {
        a[i] = area;
    }
    a
}

const VOICED: Glottis = Glottis { low_len: 0.3, up_len: 0.3, base: 0.0, amp: 0.18, up_ratio: 0.8, period: 200, oq: 0.6 };

fn voiceless(area: f64) -> Glottis {
    Glottis { low_len: 0.3, up_len: 0.3, base: area, amp: 0.0, up_ratio: 1.0, period: 0, oq: 0.6 }
}

/// A segment of `n` samples with the key tube `key`, the glottis `glottis` and a pressure source
/// of 8000 dPa in the trachea.
fn seg(n: i32, key: KeyTube, glottis: Glottis) -> Segment {
    Segment {
        n,
        reset: false,
        mode: 0,
        filtering: 2,
        key,
        glottis,
        p_section: Tube::FIRST_TRACHEA_SECTION as i32,
        p_start: 8000.0,
        p_end: 8000.0,
        f_section: -1,
        f_base: 0.0,
        f_pulse: 0.0,
        f_period: 0,
    }
}

impl Segment {
    fn ramp(mut self, from: f64, to: f64) -> Self {
        self.p_start = from;
        self.p_end = to;
        self
    }

    fn glide(mut self) -> Self {
        self.mode = 1;
        self
    }
}

fn fricative_s() -> KeyTube {
    key(with(vowel_i(), 31..=32, 0.05))
}

fn plosive_scenario() -> Vec<Segment> {
    let a = key(vowel_a());
    let closed = key(with(vowel_a(), 37..=38, 0.0));
    let mut aspirated = a.clone();
    aspirated.asp = 0.0;
    vec![
        seg(2000, a.clone(), VOICED).ramp(0.0, 8000.0),
        seg(600, closed.clone(), VOICED).glide(),
        seg(3000, closed, VOICED),
        seg(400, aspirated.clone(), voiceless(0.3)).glide(),
        seg(2500, aspirated, voiceless(0.3)),
        seg(3000, a, VOICED).glide(),
    ]
}

fn nasal_scenario() -> Vec<Segment> {
    let mut m = key(with(vowel_a(), 37..=38, 0.0));
    m.velum = 1.2;
    let mut nasalized = key(vowel_a());
    nasalized.velum = 0.5;
    let mut n = key(with(vowel_i(), 30..=32, 0.0));
    n.velum = 1.5;
    vec![
        seg(3000, m, VOICED).ramp(0.0, 8000.0),
        seg(3000, nasalized, VOICED).glide(),
        seg(4000, n, VOICED).glide(),
    ]
}

/// Random tubes that change every few hundred samples, jumping or gliding, with or without
/// filtering, now and then a new trachea, nasal cavity or fossa, a reset, a flow source or a
/// pressure source somewhere else.
fn changing_scenario(seed: u64, n: usize) -> Vec<Segment> {
    let mut rng = Rng(seed);
    let mut segs = Vec::new();
    let mut total = 0;
    let mut velum = 0.0;
    while total < n {
        let len = rng.int(100, 500);
        let mut k = key(std::array::from_fn(|_| {
            if rng.chance(0.08) {
                0.0
            } else if rng.chance(0.15) {
                rng.range(0.0, 0.3)
            } else {
                rng.range(0.2, 6.0)
            }
        }));
        for l in k.len.iter_mut() {
            *l = rng.range(0.3, 0.5);
        }
        k.incisor = k.len[..34].iter().sum::<f64>() + rng.range(-1.0, 1.0);
        k.ttse = rng.range(-0.5, 1.5);
        k.velum = if rng.chance(0.5) { 0.0 } else { rng.range(0.0, 2.0) };
        k.asp = rng.range(-40.0, 0.0);
        if rng.chance(0.15) {
            k.sub = rng.range(18.0, 25.0);
            k.nasal = rng.range(9.0, 13.0);
            k.fossa_len = rng.range(2.0, 4.0);
            k.fossa_vol = rng.range(1.0, 3.0);
        }
        let glottis = if rng.chance(0.6) {
            Glottis {
                low_len: rng.range(0.2, 0.4),
                up_len: rng.range(0.2, 0.4),
                base: rng.range(0.0, 0.05),
                amp: rng.range(0.05, 0.3),
                up_ratio: rng.range(0.5, 1.2),
                period: rng.int(90, 400),
                oq: rng.range(0.4, 0.8),
            }
        } else {
            voiceless(rng.range(0.0, 0.5))
        };
        let mut s = seg(len, k, glottis);
        s.mode = rng.int(0, 1);
        // The velum only glides, and the other areas jump only with setTube()'s filtering (as in
        // the synthesizer): a jump of the velum opening (which is not filtered), or an unfiltered
        // jump to a tube with closed sections, makes the simulation unstable, in the C++ as well.
        if s.mode == 0 {
            s.key.velum = velum;
        }
        velum = s.key.velum;
        s.filtering = rng.int(if s.mode == 0 { 1 } else { 0 }, 2);
        s.reset = rng.chance(0.03);
        s.p_start = rng.range(0.0, 12000.0);
        s.p_end = rng.range(0.0, 12000.0);
        if rng.chance(0.15) {
            s.p_section = rng.int(-1, Tube::NUM_SECTIONS as i32 - 1);
        }
        if rng.chance(0.25) {
            s.f_section = rng.int(0, Tube::NUM_SECTIONS as i32 - 1);
            s.f_base = rng.range(-50.0, 50.0);
            s.f_pulse = rng.range(0.0, 500.0);
            s.f_period = rng.int(0, 300);
        }
        total += len as usize;
        segs.push(s);
    }
    segs
}

/// A bit of everything, for the option combinations: a nasalized vowel, /s/, a lip closure and
/// release, a nasal, a flow source, and gliding tubes.
fn mixed_scenario(n_scale: i32) -> Vec<Segment> {
    let mut nasalized = key(vowel_a());
    nasalized.velum = 0.4;
    let s = fricative_s();
    let closed = key(with(vowel_a(), 37..=38, 0.0));
    let mut m = closed.clone();
    m.velum = 1.2;
    let mut f = key(with(vowel_a(), 36..=39, 0.12));
    f.area[34] = 0.15;
    f.area[35] = 0.15;
    let mut flow = seg(n_scale, key(vowel_i()), voiceless(0.0));
    flow.p_section = -1;
    flow.f_section = Tube::LOWER_GLOTTIS_SECTION as i32;
    flow.f_pulse = 400.0;
    flow.f_period = 180;
    vec![
        seg(n_scale, nasalized, VOICED).ramp(0.0, 8000.0),
        seg(n_scale, s, voiceless(0.25)).glide(),
        seg(n_scale / 2, closed, VOICED).glide(),
        seg(n_scale / 2, f, voiceless(0.3)).glide(),
        seg(n_scale, m, VOICED).glide(),
        flow,
    ]
}

// ----------------------------------------------------------------------------
// The comparisons.
// ----------------------------------------------------------------------------

#[test]
fn vowel() {
    let a = key(vowel_a());
    let i = key(vowel_i());
    let st = check(
        "vowel",
        &Scenario::new(vec![
            seg(1500, a.clone(), VOICED).ramp(0.0, 8000.0),
            seg(8500, a, VOICED),
            seg(2000, i.clone(), VOICED).glide(),
            seg(8000, i, VOICED),
        ]),
    );
    assert!(st.max_mouth > 10.0 && st.max_skin > 0.0 && st.aspiration > 0 && st.noise > 0, "{st:?}");
}

#[test]
fn fricatives() {
    // /s/ at the teeth.
    let s = fricative_s();
    // /x/ far from the teeth: the obstacle is the section downstream of the constriction.
    let x = key(with(vowel_a(), 18..=19, 0.12));
    // Two constrictions along the tongue.
    let two = key(with(with(vowel_a(), 14..=14, 0.25), 30..=30, 0.18));
    // /f/: the lower lip against the incisors.
    let mut f = key(with(vowel_a(), 36..=39, 0.1));
    f.area[34] = 0.12;
    f.area[35] = 0.12;
    // A lateral: a tongue constriction at the teeth with the tongue sides down.
    let mut l = fricative_s();
    l.ttse = -0.5;
    // Between fricative and plosive at the teeth.
    let mut t = fricative_s();
    t.ttse = 0.4;
    t.asp = -10.0;
    let mut segs = vec![seg(1000, key(vowel_a()), voiceless(0.25)).ramp(0.0, 8000.0)];
    for (k, voicing) in [(s, voiceless(0.25)), (x, voiceless(0.3)), (two, VOICED), (f, voiceless(0.3)), (l, VOICED), (t, voiceless(0.4))] {
        segs.push(seg(600, k.clone(), voicing).glide());
        segs.push(seg(4000, k, voicing));
    }
    let st = check("fricatives", &Scenario::new(segs));
    assert!(st.teeth > 1000 && st.wall > 1000 && st.lip > 1000 && st.two_tongue > 1000, "{st:?}");
}

#[test]
fn closure_and_release() {
    let st = check("closure_and_release", &Scenario::new(plosive_scenario()));
    assert!(st.lip > 0 && st.aspiration > 0 && st.max_mouth > 10.0, "{st:?}");
}

#[test]
fn nasals() {
    let st = check("nasals", &Scenario::new(nasal_scenario()));
    assert!(st.max_nostril > 10.0, "{st:?}");
}

#[test]
fn changing_tubes() {
    let mut s = Scenario::new(changing_scenario(2026, 30000));
    s.monitor = 20;
    let st = check("changing_tubes", &s);
    assert!(st.teeth > 0 && st.wall > 0 && st.lip > 0 && st.two_tongue > 0 && st.removed_second > 0, "{st:?}");
    assert!(st.max_nostril > 1.0, "{st:?}");
}

#[test]
fn flow_source_and_closed_tract() {
    // A flow source at the glottis with the trachea closed, then everything closed with a
    // pressure source, then opened again.
    let mut flow = seg(6000, key(vowel_a()), voiceless(0.0));
    flow.p_section = -1;
    flow.f_section = Tube::LOWER_GLOTTIS_SECTION as i32;
    flow.f_pulse = 400.0;
    flow.f_period = 180;
    let mut flow2 = flow.clone();
    flow2.f_section = Tube::FIRST_PHARYNX_SECTION as i32;
    flow2.f_base = 20.0;
    flow2.key = key(vowel_i());
    flow2.mode = 1;
    let closed = key([0.0; NPM]);
    let st = check(
        "flow_source_and_closed_tract",
        &Scenario::new(vec![
            flow,
            flow2,
            seg(3000, closed, voiceless(0.0)),
            seg(3000, key(vowel_a()), VOICED).glide(),
        ]),
    );
    assert!(st.max_mouth > 10.0, "{st:?}");
}

#[test]
fn like_vtl_tds_set_tube_and_run() {
    // As vtlTdsSetTubeAndRun(): a pressure source somewhere in the tube, set with each tube,
    // the glottis as the API's tube has it (closed), with and without filtering.
    let mut segs = Vec::new();
    for (k, (sec, filtering)) in [(48, 0), (30, 1), (60, 0), (0, 1)].into_iter().enumerate() {
        let mut s = seg(2500, if k % 2 == 0 { fricative_s() } else { key(vowel_a()) }, voiceless(0.0));
        s.p_section = sec;
        s.p_start = 2000.0;
        s.p_end = 6000.0;
        s.filtering = filtering;
        s.mode = (k % 2) as i32;
        segs.push(s);
    }
    let st = check("like_vtl_tds_set_tube_and_run", &Scenario::new(segs));
    assert!(st.max_mouth > 1.0 && st.noise > 0, "{st:?}");
}

#[test]
fn every_option_combination() {
    // 128 option sets times 2 solvers, 10000 samples each.
    let base = mixed_scenario(2000);
    let combos: Vec<(u32, SolverType)> = (0..128u32)
        .flat_map(|bits| [(bits, SolverType::CholeskyFactorization), (bits, SolverType::SorGaussSeidel)])
        .collect();
    let threads = 2;
    std::thread::scope(|scope| {
        for part in combos.chunks(combos.len().div_ceil(threads)) {
            let base = &base;
            scope.spawn(move || {
                for &(bits, solver) in part {
                    let mut s = Scenario::new(base.clone());
                    s.opt = std::array::from_fn(|k| (bits >> k) & 1 != 0);
                    s.solver = solver;
                    s.output_mode = 1;
                    s.checkpoint_every = 0;
                    s.detail = false;
                    let st = check(&format!("options_{bits:03}_{}", solver as i32), &s);
                    if s.opt[2] {
                        assert!(st.teeth > 0 && st.lip > 0, "options {bits:03}: {st:?}");
                    }
                }
            });
        }
    });
}

#[test]
fn sor_solver_and_files() {
    // The SOR solver over a whole utterance, and the two text files the model writes. With the
    // Cholesky solver, more than 65536 samples, so that the constriction buffer wraps around and
    // saveConstrictionBuffer() writes only its size.
    for solver in [SolverType::SorGaussSeidel, SolverType::CholeskyFactorization] {
        let mut segs = plosive_scenario();
        if solver == SolverType::CholeskyFactorization {
            segs.extend(changing_scenario(7, 56000));
        }
        let mut s = Scenario::new(segs);
        s.checkpoint_every = 20000;
        s.solver = solver;
        s.write_files = true;
        s.monitor = 37;
        let name = format!("files_{}", solver as i32);
        let dir = scratch("tds");
        let input = dir.join(format!("{name}.in"));
        let file = dir.join(format!("{name}.out"));
        let paths = |who: &str| {
            (
                dir.join(format!("{name}_{who}_matrix.txt")).to_str().unwrap().to_string(),
                dir.join(format!("{name}_{who}_constrictions.txt")).to_str().unwrap().to_string(),
            )
        };
        let (cpp_matrix, cpp_cons) = paths("cpp");
        let (rust_matrix, rust_cons) = paths("rust");
        s.write(&input);
        oracle("tds", &["run", input.to_str().unwrap(), file.to_str().unwrap(), &cpp_matrix, &cpp_cons]);
        let want = read_hex(&file);
        let mut got = Out::default();
        let (_, stats) = run_rust(&s, Some(&mut got), Some((&rust_matrix, &rust_cons)));
        compare(&name, &got, &want);
        assert_eq!(stats.first_wild, None, "{name}: the simulation goes unstable");
        if solver == SolverType::SorGaussSeidel {
            assert!(stats.max_sor_iterations > 1, "{name}: {stats:?}");
        }

        // Only the SOR solver writes the matrix file.
        assert_eq!(Path::new(&cpp_matrix).exists(), solver == SolverType::SorGaussSeidel);
        for (r, c) in [(&rust_matrix, &cpp_matrix), (&rust_cons, &cpp_cons)] {
            let exists = Path::new(c).exists();
            assert_eq!(Path::new(r).exists(), exists, "{r}: written by one side only");
            if exists {
                let (rt, ct) = (std::fs::read_to_string(r).unwrap(), std::fs::read_to_string(c).unwrap());
                assert!(rt.lines().count() > 90, "{c}: too short to say much");
                if let Some((n, (a, b))) = rt.lines().zip(ct.lines()).enumerate().find(|(_, (a, b))| a != b) {
                    panic!("{r}: line {} differs from the C++:\n{a}\n{b}", n + 1);
                }
                assert_eq!(rt, ct, "{r}: differs from the C++ file");
            }
            let _ = std::fs::remove_file(r);
            let _ = std::fs::remove_file(c);
        }
        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&file);
    }
}

// ----------------------------------------------------------------------------
// Timing (ignored: run with --release --ignored).
// ----------------------------------------------------------------------------

#[test]
#[ignore]
fn timing() {
    let mut segs = plosive_scenario();
    segs.extend(nasal_scenario());
    let s = Scenario::new(segs);
    let repeats = 5;
    let dir = scratch("tds");
    let input = dir.join("timing.in");
    s.write(&input);
    let cpp = common::numbers(&oracle("tds", &["bench", input.to_str().unwrap(), &repeats.to_string()]));
    let _ = std::fs::remove_file(&input);

    let audio = (s.samples() * repeats) as f64 / SAMPLING_RATE as f64;
    let t0 = Instant::now();
    let mut step = 0.0;
    for _ in 0..repeats {
        step += run_rust(&s, None, None).0;
    }
    let total = t0.elapsed().as_secs_f64();
    println!(
        "seconds per second of audio ({:.1} s of audio): C++ {:.4} (proceedTimeStep {:.4}), Rust {:.4} (proceed_time_step {:.4})",
        audio,
        cpp[0],
        cpp[1],
        total / audio,
        step / audio
    );
}
