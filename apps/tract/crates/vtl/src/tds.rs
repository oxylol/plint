// Port of TdsModel.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3; the Cholesky solver by
// Johann Marwitz).
//
// The simulation of vocal tract acoustics in the time domain, on a branched tube model of the
// vocal tract, in CGS units. Each tube section is a node of an electrical network (pressure ~
// voltage, volume velocity ~ current); every sample the network's currents are solved from a
// symmetric system of equations (Cholesky factorization or SOR), with noise sources for
// frication, radiation at the mouth, nostrils and skin, and losses in the walls and the flow.
//
// The C++ includes GeometricGlottis.h but uses nothing from it. `std::mt19937` and
// `std::normal_distribution<double>` are ported here as libstdc++ (GCC 13) has them, so the noise
// is the same as the C++'s, sample for sample. Section and current indices stay `i32` with -1 for
// "none", as in the C++.

use crate::constants::{
    AIR_VISCOSITY_CGS, AMBIENT_DENSITY_CGS, M_PI, SAMPLING_RATE, SOUND_VELOCITY_CGS,
};
use crate::iir::IirFilter;
use crate::tube::{Articulator, Tube};
use std::io::Write;

// ****************************************************************************
// std::mt19937, std::generate_canonical and std::normal_distribution (libstdc++).
// ****************************************************************************

/// A source of uniformly distributed 32-bit numbers (min 0, max 2^32-1), as the C++ named
/// requirement UniformRandomBitGenerator for std::mt19937.
pub trait UniformRandomBitGenerator {
    fn next_u32(&mut self) -> u32;
}

/// std::mt19937 (the 32-bit Mersenne Twister) as libstdc++ implements it.
#[derive(Clone, Debug, PartialEq)]
pub struct Mt19937 {
    x: [u32; Mt19937::N],
    p: usize,
}

impl Default for Mt19937 {
    fn default() -> Self {
        Mt19937::new(Mt19937::DEFAULT_SEED)
    }
}

impl Mt19937 {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_b0df;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7fff_ffff;
    pub const DEFAULT_SEED: u32 = 5489;

    pub fn new(seed: u32) -> Self {
        let mut g = Mt19937 { x: [0; Mt19937::N], p: Mt19937::N };
        g.seed(seed);
        g
    }

    pub fn seed(&mut self, value: u32) {
        self.x[0] = value;
        for i in 1..Mt19937::N {
            let mut x = self.x[i - 1];
            x ^= x >> 30;
            x = x.wrapping_mul(1_812_433_253);
            x = x.wrapping_add(i as u32);
            self.x[i] = x;
        }
        self.p = Mt19937::N;
    }

    fn gen_rand(&mut self) {
        let mag = |y: u32| if (y & 1) != 0 { Mt19937::MATRIX_A } else { 0 };
        for k in 0..(Mt19937::N - Mt19937::M) {
            let y = (self.x[k] & Mt19937::UPPER_MASK) | (self.x[k + 1] & Mt19937::LOWER_MASK);
            self.x[k] = self.x[k + Mt19937::M] ^ (y >> 1) ^ mag(y);
        }
        for k in (Mt19937::N - Mt19937::M)..(Mt19937::N - 1) {
            let y = (self.x[k] & Mt19937::UPPER_MASK) | (self.x[k + 1] & Mt19937::LOWER_MASK);
            self.x[k] = self.x[k + Mt19937::M - Mt19937::N] ^ (y >> 1) ^ mag(y);
        }
        let y = (self.x[Mt19937::N - 1] & Mt19937::UPPER_MASK) | (self.x[0] & Mt19937::LOWER_MASK);
        self.x[Mt19937::N - 1] = self.x[Mt19937::M - 1] ^ (y >> 1) ^ mag(y);
        self.p = 0;
    }
}

impl UniformRandomBitGenerator for Mt19937 {
    fn next_u32(&mut self) -> u32 {
        if self.p >= Mt19937::N {
            self.gen_rand();
        }
        let mut z = self.x[self.p];
        self.p += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c_5680;
        z ^= (z << 15) & 0xefc6_0000;
        z ^= z >> 18;
        z
    }
}

/// std::generate_canonical<double, 53> on a 32-bit generator (libstdc++): two draws, the first
/// as the low word, so a uniform number in [0, 1).
pub fn generate_canonical<G: UniformRandomBitGenerator>(urng: &mut G) -> f64 {
    let r = 4294967296.0; // max - min + 1 = 2^32 (a long double in the C++, exact here)
    let mut sum = 0.0;
    let mut tmp = 1.0;
    for _ in 0..2 {
        sum += urng.next_u32() as f64 * tmp;
        tmp *= r;
    }
    let mut ret = sum / tmp;
    if ret >= 1.0 {
        ret = 1.0f64.next_down(); // std::nextafter(1.0, 0.0)
    }
    ret
}

/// std::normal_distribution<double> (libstdc++): Marsaglia's polar method, which makes two
/// numbers at a time and keeps the second for the next call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalDistribution {
    mean: f64,
    stddev: f64,
    saved: f64,
    saved_available: bool,
}

impl NormalDistribution {
    pub fn new(mean: f64, stddev: f64) -> Self {
        NormalDistribution { mean, stddev, saved: 0.0, saved_available: false }
    }

    /// Forgets the saved second number (reset()).
    pub fn reset(&mut self) {
        self.saved_available = false;
    }

    pub fn sample<G: UniformRandomBitGenerator>(&mut self, urng: &mut G) -> f64 {
        let ret;
        if self.saved_available {
            self.saved_available = false;
            ret = self.saved;
        } else {
            let (mut x, mut y, mut r2);
            loop {
                x = 2.0 * generate_canonical(urng) - 1.0;
                y = 2.0 * generate_canonical(urng) - 1.0;
                r2 = x * x + y * y;
                if !(r2 > 1.0 || r2 == 0.0) {
                    break;
                }
            }

            let mult = (-2.0 * r2.ln() / r2).sqrt();
            self.saved = x * mult;
            self.saved_available = true;
            ret = y * mult;
        }

        ret * self.stddev + self.mean
    }
}

// ****************************************************************************
// The model.
// ****************************************************************************

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SolverType {
    SorGaussSeidel = 0,
    CholeskyFactorization = 1,
    /// Plint's own, not in the C++ (and not counted in NUM_SOLVER_TYPES): the same equations
    /// solved exactly too, but in another order, so the flows differ from Cholesky's in their
    /// last bits (see LeavesFirst). About a tenth of the time of the Cholesky factorization.
    LeavesFirst = 2,
}

impl SolverType {
    pub const NUM_SOLVER_TYPES: usize = 2;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Consider fluid dynamic losses due to turbulence.
    pub turbulence_losses: bool,
    /// Consider losses due to soft walls.
    pub soft_walls: bool,
    /// Generate noise sources during the simulation.
    pub generate_noise_sources: bool,
    /// Allow sound radiation from the skin.
    pub radiation_from_skin: bool,
    /// Include the piriform fossa.
    pub piriform_fossa: bool,
    /// Additional inductivities between adjacent sections.
    pub inner_length_corrections: bool,
    /// Sound transmission through the velum tissue.
    pub transvelar_coupling: bool,
    pub solver_type: SolverType,
}

/// One lumped noise source.
// The members in memory as they are written here (the C++ has the sample after the buffers):
// every time step reads and writes the amplitudes and the sample of every source, and the
// buffers only of the few that are on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct NoiseSource {
    pub is_first_order: bool,
    pub cutoff_freq: f64,
    /// Amplitude for 1 kHz bandwidth of the noise shaping filter.
    pub target_amp_1khz: f64,
    pub current_amp_1khz: f64,
    /// The current sample of the noise source.
    pub sample: f64,
    /// Input and output sample buffers of the spectral shaping filter.
    pub input_buffer: [f64; TdsModel::NUM_NOISE_BUFFER_SAMPLES],
    pub output_buffer: [f64; TdsModel::NUM_NOISE_BUFFER_SAMPLES],
}

/// A supraglottal constriction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Constriction {
    pub first_section: i32,
    pub last_section: i32,
    pub narrowest_section: i32,
    pub obstacle_pos: f64,
    pub obstacle_section: i32,
    /// In cm^2.
    pub area: f64,
    /// In cm^3/s.
    pub flow: f64,
    /// In cm/s.
    pub velocity: f64,
    /// In Hz.
    pub cutoff_freq: f64,
    pub gain: f64,
    pub full_amp: f64,
    pub articulator: Articulator,
}

/// One branch current of the network, identified by the tube sections it comes from and goes to
/// (-1: free space).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BranchCurrent {
    pub source_section: i32,
    pub target_section: i32,

    pub magnitude: f64,
    pub magnitude_rate: f64,
    /// The flow low-pass filtered at NOISE_CUTOFF_FREQ.
    pub noise_magnitude: f64,
}

/// A short homogeneous tube section.
// The members in memory as they are written here (the C++ has the noise sources after the
// articulator): what every time step goes through first, the two noise sources with their
// buffers last.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct TubeSection {
    pub pos: f64,
    pub area: f64,
    pub length: f64,
    pub volume: f64,
    pub articulator: Articulator,

    pub pressure: f64,
    pub pressure_rate: f64,

    /// Indices of the inflowing and outflowing currents.
    pub current_in: i32,
    pub current_out: [i32; 2],

    /// Wall mass per unit area (Mw).
    pub mw: f64,
    /// Wall resistance per unit area (Bw).
    pub bw: f64,
    /// Wall stiffness per unit area (Kw).
    pub kw: f64,

    /// Current flow "into" the walls, its 1st and 2nd derivatives.
    pub wall_current: f64,
    pub wall_current_rate: f64,
    pub wall_current_rate2: f64,

    /// Inductivity (L).
    pub l: f64,
    /// Capacity (C).
    pub c: f64,
    /// Ohmic resistance left and right (R).
    pub r: [f64; 2],
    /// Pressure source at the inlet of the section (S, a constant in the pressure difference eq.).
    pub s: f64,

    // For the wall vibration.
    pub alpha: f64,
    pub beta: f64,

    // Temporary values.
    pub d: f64,
    pub e: f64,

    /// Created in the center of the tube section.
    pub monopole_source: NoiseSource,
    /// Created at the entrance of the tube section.
    pub dipole_source: NoiseSource,
}

/// What proceed_time_step() returns (the C++ return value and its three reference arguments).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RadiatedFlow {
    /// The sum of the three below.
    pub radiated_flow: f64,
    /// Flow through the mouth opening.
    pub mouth_flow_cm3_s: f64,
    /// Flow through the nostrils.
    pub nostril_flow_cm3_s: f64,
    /// Flow due to the vibration of the outer skin surface.
    pub skin_flow_cm3_s: f64,
}

const NUM_SECTIONS: usize = Tube::NUM_SECTIONS;
const NUM_BRANCH_CURRENTS: usize = TdsModel::NUM_BRANCH_CURRENTS;

// The same division (or root) for a short row of numbers at once, so that the compiler makes
// them two or four at a time: the divider is what a time step waits for most, and it takes two
// numbers in the time of one. Each quotient is the same as when it is computed alone.

/// The numbers of a row.
const ROW: usize = 8;
type Row = [f64; ROW];

#[inline(always)]
fn row(f: impl Fn(usize) -> f64) -> Row {
    let mut r = [0.0; ROW];
    for (j, x) in r.iter_mut().enumerate() {
        *x = f(j);
    }
    r
}

/// The plan of TdsModel::solve_equations_leaves_first() (Plint's own, not in the C++).
///
/// The network is a tree of tube sections, so its matrix can be factorized without the fill of
/// the C++'s envelope (313 numbers below the diagonal for 97 currents, most of them from the
/// side branches that come last in the numbering) and without its one long chain of divisions
/// and roots, each waiting for the one before. Here the matrix A = -matrix is factorized as
/// L D L' in rounds: each round eliminates currents that are coupled with at most two others and
/// not with each other (the ends of the branches first, then every second current of what is
/// left of a chain), so a round's eliminations do not wait for each other, and there are about
/// ten rounds. One division per current (the reciprocal of its pivot), no roots.
///
/// The solution is that of the same equations, exact up to rounding like Cholesky's, but
/// rounded in another order: NOT the same bits. factorization_matrix and solution_vector are
/// not written.
#[derive(Clone, Debug)]
struct LeavesFirst {
    /// The matrix elements below the diagonal that are not zero: (their place in `values`,
    /// row, column). The diagonal of current i is values[i].
    load: Vec<(u32, u8, u8)>,
    /// The currents in the order of their elimination.
    pivots: Vec<LeavesFirstPivot>,
    /// For each pivot, the currents it is still coupled with when it is eliminated: (the
    /// current, the place in `values` of its element in the pivot's column).
    neighbours: Vec<(u8, u32)>,
    /// For each pivot, the elements its elimination changes: (the place in `values`, and which
    /// two of the pivot's neighbours the element couples).
    updates: Vec<(u32, u8, u8)>,
    /// The working matrix: the diagonal, the elements below it, and those that fill in.
    values: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct LeavesFirstPivot {
    current: u8,
    first_neighbour: u32,
    num_neighbours: u8,
    first_update: u32,
    num_updates: u8,
}

impl LeavesFirst {
    /// The most currents a pivot may be coupled with.
    const MAX_NEIGHBOURS: usize = 8;

    /// The plan for the matrix with the given couplings (adjacent[i]: the currents that share a
    /// tube section with current i); None if a pivot would have more than MAX_NEIGHBOURS.
    fn new(adjacent: &[Vec<usize>]) -> Option<LeavesFirst> {
        use std::collections::{BTreeMap, BTreeSet};
        let n = adjacent.len();
        let mut adj: Vec<BTreeSet<usize>> =
            adjacent.iter().enumerate().map(|(i, a)| a.iter().copied().filter(|&j| j != i).collect()).collect();

        // The places of the elements: the diagonal first.
        let mut place: BTreeMap<(usize, usize), u32> = BTreeMap::new();
        let mut num_values = n as u32;
        let mut load = Vec::new();
        for i in 0..n {
            for &j in adj[i].iter().filter(|&&j| j < i) {
                place.insert((i, j), num_values);
                load.push((num_values, i as u8, j as u8));
                num_values += 1;
            }
        }
        let mut place_of = |a: usize, b: usize| -> u32 {
            let key = (a.max(b), a.min(b));
            if a == b {
                return a as u32;
            }
            *place.entry(key).or_insert_with(|| {
                num_values += 1;
                num_values - 1
            })
        };

        let mut left: BTreeSet<usize> = (0..n).collect();
        let mut pivots = Vec::with_capacity(n);
        let mut neighbours = Vec::new();
        let mut updates = Vec::new();

        while !left.is_empty() {
            // A round: currents coupled with at most two others (or else the least coupled
            // one), none coupled with another of the round.
            let least = left.iter().map(|&v| adj[v].len()).min().unwrap();
            let limit = least.max(2);
            let mut round: Vec<usize> = Vec::new();
            for &v in left.iter() {
                if (adj[v].len() <= limit) && round.iter().all(|u| !adj[v].contains(u)) {
                    round.push(v);
                    if least > 2 {
                        break;
                    }
                }
            }

            for &p in &round {
                let near: Vec<usize> = adj[p].iter().copied().collect();
                if near.len() > LeavesFirst::MAX_NEIGHBOURS {
                    return None;
                }
                let first_neighbour = neighbours.len() as u32;
                let first_update = updates.len() as u32;
                for &m in &near {
                    neighbours.push((m as u8, place_of(m, p)));
                }
                for (a, &m) in near.iter().enumerate() {
                    for (b, &k) in near.iter().enumerate().take(a + 1) {
                        updates.push((place_of(m, k), a as u8, b as u8));
                    }
                }
                if updates.len() - first_update as usize > u8::MAX as usize {
                    return None;
                }
                pivots.push(LeavesFirstPivot {
                    current: p as u8,
                    first_neighbour,
                    num_neighbours: near.len() as u8,
                    first_update,
                    num_updates: (updates.len() - first_update as usize) as u8,
                });

                // The pivot leaves; its neighbours are coupled with each other from now on.
                left.remove(&p);
                for &m in &near {
                    adj[m].remove(&p);
                    for &k in &near {
                        if k != m {
                            adj[m].insert(k);
                        }
                    }
                }
            }
        }

        Some(LeavesFirst { load, pivots, neighbours, updates, values: vec![0.0; num_values as usize] })
    }
}

/// The network components of a tube section that prepare_time_step() makes from its geometry
/// and walls alone, kept with what they were made from (Plint's own, not in the C++): half of
/// the sections (trachea, nose, sinuses, piriform fossa) are the same in every time step, and
/// the components are a dozen divisions and square roots a section. The same numbers: they are
/// taken from here only when every input has the same bits as when they were computed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SectionComponents {
    valid: bool,
    // What they were made from.
    area: f64,
    length: f64,
    volume: f64,
    mw: f64,
    bw: f64,
    kw: f64,
    time_step: f64,
    soft_walls: bool,
    // The components: L, C, R (both), alpha, the factors of the wall current and of its first
    // derivative in beta, Lw (in the term of its second derivative), and E.
    l: f64,
    c: f64,
    r: f64,
    alpha: f64,
    has_wall: bool,
    beta_current: f64,
    beta_rate: f64,
    lw: f64,
    e_valid: bool,
    e: f64,
}

pub struct TdsModel {
    pub flow_source_amp: f64,
    /// Where the periodic volume velocity source is (-1: none).
    pub flow_source_section: i32,
    pub pressure_source_amp: f64,
    /// Where the static pressure source is (-1: none).
    pub pressure_source_section: i32,

    /// The last noise source, at the mouth opening.
    pub lips_dipole_source: NoiseSource,

    pub tube_section: [TubeSection; NUM_SECTIONS],
    pub branch_current: [BranchCurrent; NUM_BRANCH_CURRENTS],

    // To solve the system of eqs. with Gauss-Seidel.
    pub num_filled_row_values: [i32; NUM_BRANCH_CURRENTS],
    pub filled_row_index: Box<[[i32; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS]; NUM_BRANCH_CURRENTS]>,

    // To solve the system of eqs. with the Cholesky factorization (symmetric envelope format).
    pub num_filled_row_values_symmetric_envelope: [i32; NUM_BRANCH_CURRENTS],
    pub filled_row_index_symmetric_envelope:
        Box<[[i32; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS]>,
    pub num_filled_column_values_symmetric_envelope: [i32; NUM_BRANCH_CURRENTS],
    pub filled_column_index_symmetric_envelope:
        Box<[[i32; TdsModel::MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS]>,

    pub do_network_initialization: bool,
    pub time_step: f64,
    /// Aspiration strength from -40 dB to 0 dB.
    pub aspiration_strength_db: f64,

    pub matrix: Box<[[f64; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS]>,
    pub factorization_matrix: Box<[[f64; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS]>,
    pub solution_vector: [f64; NUM_BRANCH_CURRENTS],
    pub flow_vector: [f64; NUM_BRANCH_CURRENTS],

    /// The iterations the SOR solver needed (for an external evaluation).
    pub sor_iterations: i32,

    pub glottal_tone_filter: IirFilter,
    pub transglottal_pressure_filter: IirFilter,
    pub glottal_bernoulli_factor: f64,

    pub transvelar_coupling_filter1: IirFilter,
    pub transvelar_coupling_filter2: IirFilter,

    pub constriction: [Constriction; TdsModel::MAX_CONSTRICTIONS],
    pub num_constrictions: i32,

    /// The constriction nearest to this tube section is written to the constriction buffer
    /// (for monitoring).
    pub constriction_monitor_tube_section: i32,
    pub constriction_buffer: Vec<Constriction>,

    pub options: Options,

    /// Internal counter of the sampling position.
    position: i32,
    /// Position of the teeth (from the glottis).
    teeth_position: f64,
    /// Elevation of the tongue tip side (TS3 of the vocal tract model).
    tongue_tip_side_elevation: f64,
    random_number_generator: Mt19937,
    /// See SectionComponents.
    section_components: [SectionComponents; NUM_SECTIONS],
    /// The plan of solve_equations_leaves_first(), made when it is first used.
    leaves_first: Option<Box<LeavesFirst>>,
}

impl Default for TdsModel {
    fn default() -> Self {
        TdsModel::new()
    }
}

impl TdsModel {
    // ************************************************************************
    // Constants.
    // ************************************************************************

    /// Two additional output currents each at the mouth and the nose opening.
    pub const NUM_BRANCH_CURRENTS: usize = Tube::NUM_SECTIONS + 4;

    /// Max. number of non-zero places per row in the matrix (for Gauss-Seidel).
    pub const MAX_CONCERNED_MATRIX_COLUMNS: usize = 16;
    pub const MAX_CONSTRICTIONS: usize = 4;
    /// For more than 1 s.
    pub const CONSTRICTION_BUFFER_SIZE: usize = 65536;
    pub const CONSTRICTION_BUFFER_SIZE_MASK: i32 = 65535;

    pub const NUM_NOISE_BUFFER_SAMPLES: usize = 8;
    pub const NOISE_BUFFER_MASK: i32 = 7;

    /// Max. number of non-zero places per row (column) in the matrix in the symmetric envelope
    /// structure (for the Cholesky factorization).
    pub const MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE: usize = 57;
    pub const MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE: usize = 10;

    /// Max. number of non-zero places per row (column) in the symmetric saved matrix.
    pub const MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC: usize = 3;
    pub const MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC: usize = 4;

    // For theta = 0.505, the TDS bandwidths are about the same as those of the FDS for
    // frequencies up to 5 kHz. Above 5 kHz, the TDS resonance peaks become lower than in the
    // FDS. For theta = 0.5, the TDS resonances are definitely too high above 4 kHz.
    pub const THETA: f64 = 0.505;
    pub const THETA1: f64 = 1.0 - TdsModel::THETA;

    /// 0.01 mm^2 seems to be a very good value.
    pub const MIN_AREA_CM2: f64 = 0.01E-2;
    /// Cutoff frequency of the low-pass filter for the flow that induces friction.
    pub const NOISE_CUTOFF_FREQ: f64 = 500.0;

    pub fn new() -> Self {
        let source = NoiseSource::default();
        let section = TubeSection {
            monopole_source: source,
            dipole_source: source,
            current_in: -1,
            current_out: [-1, -1],
            ..TubeSection::default()
        };
        let mut m = TdsModel {
            flow_source_amp: 0.0,
            flow_source_section: -1,
            pressure_source_amp: 0.0,
            pressure_source_section: -1,
            lips_dipole_source: source,
            tube_section: [section; NUM_SECTIONS],
            branch_current: [BranchCurrent::default(); NUM_BRANCH_CURRENTS],
            num_filled_row_values: [0; NUM_BRANCH_CURRENTS],
            filled_row_index: Box::new([[0; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS]; NUM_BRANCH_CURRENTS]),
            num_filled_row_values_symmetric_envelope: [0; NUM_BRANCH_CURRENTS],
            filled_row_index_symmetric_envelope: Box::new(
                [[0; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS],
            ),
            num_filled_column_values_symmetric_envelope: [0; NUM_BRANCH_CURRENTS],
            filled_column_index_symmetric_envelope: Box::new(
                [[0; TdsModel::MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS],
            ),
            do_network_initialization: true,
            time_step: 0.0,
            aspiration_strength_db: 0.0,
            matrix: Box::new([[0.0; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS]),
            factorization_matrix: Box::new([[0.0; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS]),
            solution_vector: [0.0; NUM_BRANCH_CURRENTS],
            flow_vector: [0.0; NUM_BRANCH_CURRENTS],
            sor_iterations: 0,
            glottal_tone_filter: IirFilter::new(),
            transglottal_pressure_filter: IirFilter::new(),
            glottal_bernoulli_factor: 0.0,
            transvelar_coupling_filter1: IirFilter::new(),
            transvelar_coupling_filter2: IirFilter::new(),
            constriction: [Constriction::default(); TdsModel::MAX_CONSTRICTIONS],
            num_constrictions: 0,
            constriction_monitor_tube_section: 0,
            constriction_buffer: vec![Constriction::default(); TdsModel::CONSTRICTION_BUFFER_SIZE],
            // Acoustic options.
            options: Options {
                turbulence_losses: true,
                soft_walls: true,
                generate_noise_sources: true,
                radiation_from_skin: true,
                piriform_fossa: true,
                inner_length_corrections: false,
                transvelar_coupling: false,
                solver_type: SolverType::CholeskyFactorization,
            },
            position: 0,
            teeth_position: 0.0,
            tongue_tip_side_elevation: 0.0,
            random_number_generator: Mt19937::default(),
            section_components: [SectionComponents::default(); NUM_SECTIONS],
            leaves_first: None,
        };

        let tube = Tube::new();
        m.set_tube(&tube, false);

        m.init_model();
        m.reset_motion();
        m
    }

    // ************************************************************************
    // Accessors for the private members (the C++ has getSampleIndex() only).
    // ************************************************************************

    pub fn get_sample_index(&self) -> i32 {
        self.position
    }

    pub fn teeth_position(&self) -> f64 {
        self.teeth_position
    }

    pub fn tongue_tip_side_elevation(&self) -> f64 {
        self.tongue_tip_side_elevation
    }

    pub fn random_number_generator(&self) -> &Mt19937 {
        &self.random_number_generator
    }

    // ************************************************************************

    pub fn init_model(&mut self) {
        self.leaves_first = None;
        self.sor_iterations = 0;
        self.time_step = 1.0 / SAMPLING_RATE as f64;

        // The network components of the static tube segments must be initialized once at the
        // beginning.
        self.do_network_initialization = true;

        // Tube section for a (static) pressure or volume velocity source.
        self.flow_source_section = -1;
        self.pressure_source_section = -1;

        // ****************************************************************
        // Assign the source and target sections for the branch currents.
        // ****************************************************************

        // Every tube section has one in-flowing current.
        for i in 0..NUM_SECTIONS {
            let bc = &mut self.branch_current[i];
            bc.source_section = i as i32 - 1;
            bc.target_section = i as i32;
        }

        // Branch currents with special source sections.
        self.branch_current[Tube::FIRST_TRACHEA_SECTION].source_section = -1;
        self.branch_current[Tube::FIRST_NOSE_SECTION].source_section = Tube::LAST_PHARYNX_SECTION as i32;
        self.branch_current[Tube::FIRST_FOSSA_SECTION].source_section =
            (Tube::FIRST_PHARYNX_SECTION + Tube::FOSSA_COUPLING_SECTION) as i32;

        for i in 0..Tube::NUM_SINUS_SECTIONS {
            self.branch_current[Tube::FIRST_SINUS_SECTION + i].source_section =
                (Tube::FIRST_NOSE_SECTION + Tube::SINUS_COUPLING_SECTION[i]) as i32;
        }

        // The two currents from the mouth opening and the two from the nostrils into free space.
        for (k, from) in [
            Tube::LAST_MOUTH_SECTION,
            Tube::LAST_MOUTH_SECTION,
            Tube::LAST_NOSE_SECTION,
            Tube::LAST_NOSE_SECTION,
        ]
        .into_iter()
        .enumerate()
        {
            let bc = &mut self.branch_current[NUM_SECTIONS + k];
            bc.source_section = from as i32;
            bc.target_section = -1;
        }

        // ****************************************************************
        // Assign each tube section the currents that flow into and out of the section.
        // ****************************************************************

        for ts in self.tube_section.iter_mut() {
            ts.current_in = -1;
            ts.current_out = [-1, -1];
        }

        for i in 0..NUM_BRANCH_CURRENTS {
            let bc = self.branch_current[i];

            // Where does it come from?
            if bc.source_section != -1 {
                let ts = &mut self.tube_section[bc.source_section as usize];
                if ts.current_out[0] == -1 {
                    ts.current_out[0] = i as i32;
                } else {
                    ts.current_out[1] = i as i32;
                }
            }

            // Where does it flow to?
            if bc.target_section != -1 {
                self.tube_section[bc.target_section as usize].current_in = i as i32;
            }
        }

        // ****************************************************************
        // Init the matrix and the help structures for the Cholesky factorization.
        // ****************************************************************

        self.num_filled_row_values_symmetric_envelope = [0; NUM_BRANCH_CURRENTS];
        *self.filled_row_index_symmetric_envelope =
            [[0; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS];
        self.num_filled_column_values_symmetric_envelope = [0; NUM_BRANCH_CURRENTS];
        *self.filled_column_index_symmetric_envelope =
            [[0; TdsModel::MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE]; NUM_BRANCH_CURRENTS];

        // Fill the whole matrix and the factorization matrix with zeros.
        *self.matrix = [[0.0; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS];
        *self.factorization_matrix = [[0.0; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS];

        // Set a 1 to all non-zero places in the matrix.
        for i in 0..NUM_BRANCH_CURRENTS {
            self.mark_non_zero_places(i);

            // Keep in mind the column elements with a number different from zero in one row in
            // the lower left triangular matrix and the column elements between the first non
            // zero in one row and the main diagonal (symmetric envelope format). The indices on
            // the main diagonal are not kept in mind explicitly.
            self.num_filled_row_values_symmetric_envelope[i] = 0;
            let mut between_non_zeros = 0;

            for j in 0..i {
                if (self.matrix[i][j] != 0.0) || between_non_zeros != 0 {
                    between_non_zeros = 1;
                    self.matrix[i][j] = 1.0; // for the calculation of the envelope column indices

                    let n = self.num_filled_row_values_symmetric_envelope[i];
                    if (n as usize) < TdsModel::MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE {
                        self.filled_row_index_symmetric_envelope[i][n as usize] = j as i32;
                        self.num_filled_row_values_symmetric_envelope[i] += 1;
                    } else {
                        println!(
                            "Error: Attention: The max. number of used rows and columns has been \
                             exceeded in prepareCholeskyFactorization()."
                        );
                    }
                }
            }
        }

        // Keep in mind the row elements with a number different from zero in one column in the
        // lower left triangular matrix (symmetric envelope format).
        for j in 0..NUM_BRANCH_CURRENTS {
            self.num_filled_column_values_symmetric_envelope[j] = 0;

            for i in (j + 1)..NUM_BRANCH_CURRENTS {
                if self.matrix[i][j] != 0.0 {
                    let n = self.num_filled_column_values_symmetric_envelope[j];
                    if (n as usize) < TdsModel::MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE {
                        self.filled_column_index_symmetric_envelope[j][n as usize] = i as i32;
                        self.num_filled_column_values_symmetric_envelope[j] += 1;
                    } else {
                        println!(
                            "Error: Attention: The max. number of used rows and columns has been \
                             exceeded in prepareCholeskyFactorization()."
                        );
                    }
                }
            }
        }

        // ****************************************************************
        // Init the matrix and the help structures for the Gauss-Seidel method.
        // ****************************************************************

        self.num_filled_row_values = [0; NUM_BRANCH_CURRENTS];
        *self.filled_row_index = [[0; TdsModel::MAX_CONCERNED_MATRIX_COLUMNS]; NUM_BRANCH_CURRENTS];

        *self.matrix = [[0.0; NUM_BRANCH_CURRENTS]; NUM_BRANCH_CURRENTS];

        for i in 0..NUM_BRANCH_CURRENTS {
            self.mark_non_zero_places(i);

            // Keep in mind the columns with a number different from zero. The indices on the
            // main diagonal are not kept in mind explicitly.
            self.num_filled_row_values[i] = 0;

            for j in 0..NUM_BRANCH_CURRENTS {
                if (self.matrix[i][j] != 0.0) && (i != j) {
                    let n = self.num_filled_row_values[i];
                    if (n as usize) < TdsModel::MAX_CONCERNED_MATRIX_COLUMNS {
                        self.filled_row_index[i][n as usize] = j as i32;
                        self.num_filled_row_values[i] += 1;
                    } else {
                        println!(
                            "Error: Attention: The max. number of used rows and columns has been \
                             exceeded in prepareGaussSeidel()."
                        );
                    }
                }
            }
        }
    }

    /// Sets a 1 in row `i` at the currents in and out of the source and target section of
    /// branch current `i` (a loop body that the C++ has twice in initModel()).
    fn mark_non_zero_places(&mut self, i: usize) {
        for section in [self.branch_current[i].source_section, self.branch_current[i].target_section] {
            if section != -1 {
                let ts = &self.tube_section[section as usize];
                for c in [ts.current_in, ts.current_out[0], ts.current_out[1]] {
                    if c != -1 {
                        self.matrix[i][c as usize] = 1.0;
                    }
                }
            }
        }
    }

    /// Sets all flows, pressures, etc. into the equilibrium state.
    pub fn reset_motion(&mut self) {
        // Reinitialize the random number generator with a constant seed so that the noise in
        // every synthesis is exactly the same.
        self.random_number_generator.seed(10);

        let silent = NoiseSource {
            target_amp_1khz: 0.0,
            current_amp_1khz: 0.0,
            is_first_order: false,
            cutoff_freq: 1.0,
            sample: 0.0,
            input_buffer: [0.0; TdsModel::NUM_NOISE_BUFFER_SAMPLES],
            output_buffer: [0.0; TdsModel::NUM_NOISE_BUFFER_SAMPLES],
        };

        // The tube sections.
        for ts in self.tube_section.iter_mut() {
            ts.pressure = 0.0;
            ts.pressure_rate = 0.0;
            ts.wall_current = 0.0;
            ts.wall_current_rate = 0.0;
            ts.wall_current_rate2 = 0.0;

            // Intermediate values.
            ts.l = 0.0;
            ts.c = 0.0;
            ts.r = [0.0, 0.0];
            ts.s = 0.0;
            ts.alpha = 0.0;
            ts.beta = 0.0;
            ts.d = 0.0;
            ts.e = 0.0;

            // Set the noise sources to 0.
            ts.monopole_source = silent;
            ts.dipole_source = silent;
        }

        // Extra dipole source at the lips.
        self.lips_dipole_source = silent;

        // The branch currents.
        for bc in self.branch_current.iter_mut() {
            bc.magnitude = 0.0;
            bc.magnitude_rate = 0.0;
            bc.noise_magnitude = 0.0;
        }

        self.flow_source_amp = 0.0;
        self.pressure_source_amp = 0.0;
        self.position = 0; // The internal position counter

        self.num_constrictions = 0;

        self.aspiration_strength_db = Tube::DEFAULT_ASPIRATION_STRENGTH_DB;

        self.do_network_initialization = true;

        self.glottal_bernoulli_factor = 0.0;

        // The volume velocity vector is 0.
        self.flow_vector = [0.0; NUM_BRANCH_CURRENTS];

        self.transglottal_pressure_filter.create_chebyshev(50.0 / SAMPLING_RATE as f64, false, 4);
        self.transglottal_pressure_filter.reset_buffers(0.0);

        // ****************************************************************
        // Reset the two filters H1(s) and H2(s) for transvelar coupling. They create a volume
        // velocity U_nose in the nasal cavity from the pressures P_below and P_above below and
        // above the velum. The coefficients were derived from a matched z-transform of the
        // analog circuit model of the velum according to Dang et al. (2016, JASA) for a sampling
        // rate of 44100 Hz: U_nose(s) = P_below(s)*H1(s) + P_above(s)*H2(s).
        // ****************************************************************

        const COUPLING_FILTER_ORDER: i32 = 4;

        // The high precision of the coefficients is strictly necessary. A precision of only 4
        // post decimal positions would make the filter "explode". For cgs units.
        const A1: [f64; 5] = [5.027640021717718e-007, -7.995535578908732e-007, 2.967895557191014e-007, 0.0, 0.0];
        const B1: [f64; 5] = [0.0, 3.986308869708467, -5.959669638387298, 3.960408461107104, -0.987047716233603];
        const A2: [f64; 5] = [
            6.589309727087047e-004,
            -0.001972281980771,
            0.001968000742164,
            -6.546497341015677e-004,
            0.0,
        ];
        const B2: [f64; 5] = [0.0, 3.986308869708467, -5.959669638387298, 3.960408461107104, -0.987047716233603];

        self.transvelar_coupling_filter1.set_coefficients(&A1, &B1, COUPLING_FILTER_ORDER);
        self.transvelar_coupling_filter2.set_coefficients(&A2, &B2, COUPLING_FILTER_ORDER);
        self.transvelar_coupling_filter1.reset_buffers(0.0);
        self.transvelar_coupling_filter2.reset_buffers(0.0);

        // The filter that turns the pressure just above the vocal folds into a volume velocity of
        // the outer larynx skin for the glottal tone (voice bar): the same as for the transvelar
        // coupling.
        self.glottal_tone_filter.set_coefficients(&A1, &B1, COUPLING_FILTER_ORDER);
        self.glottal_tone_filter.reset_buffers(0.0);

        // Reset the constriction data in the constriction buffer.
        for c in self.constriction_buffer.iter_mut() {
            reset_constriction(c);
        }
    }

    /// Saves the data in the constriction buffer to a text file.
    pub fn save_constriction_buffer(&self, file_name: &str) -> bool {
        if file_name.is_empty() {
            return false;
        }

        let Ok(file) = std::fs::File::create(file_name) else {
            println!("ERROR: Could not open {file_name} for writing.");
            return false;
        };
        let mut os = std::io::BufWriter::new(file);

        // The number of items to write.
        let mut n = self.position;
        if n > TdsModel::CONSTRICTION_BUFFER_SIZE as i32 {
            n = TdsModel::CONSTRICTION_BUFFER_SIZE as i32;
        }

        let mut text = String::from(
            "firstSection lastSection narrowestSection obstacleSection area_cm2 flow_m3_s velocity_cm_s f_c_Hz gain fullAmp articulator\n",
        );
        for i in 0..n {
            let c = &self.constriction_buffer[(i & TdsModel::CONSTRICTION_BUFFER_SIZE_MASK) as usize];
            let g = |x: f64| format_g(x, 6);
            text += &format!(
                "{} {} {} {} {} {} {} {} {} {} {} \n",
                c.first_section,
                c.last_section,
                c.narrowest_section,
                c.obstacle_section,
                g(c.area),
                g(c.flow),
                g(c.velocity),
                g(c.cutoff_freq),
                g(c.gain),
                g(c.full_amp),
                c.articulator as i32
            );
        }
        // C++: a failed write is not checked either.
        let _ = os.write_all(text.as_bytes()).and_then(|_| os.flush());

        println!("Constriction buffer file has been saved.");

        true
    }

    // ************************************************************************
    // These functions are called for each time step.
    // ************************************************************************

    /// Takes over the tube geometry. With `filtering` (a tube from a continuous sequence), the
    /// areas of the pharynx and mouth may not close or open too suddenly.
    pub fn set_tube(&mut self, tube: &Tube, filtering: bool) {
        for i in 0..NUM_SECTIONS {
            let source = tube.section(i);
            let target = &mut self.tube_section[i];

            // If the new tube comes from a continuous sequence (filtering = true) and the tube
            // section belongs to the pharyngeal or oral cavity (NOT the glottis sections!), oral
            // closures may not happen too suddenly. Otherwise, without the "smoothing", there is
            // a kind of chirp or ringing right after oral closures (as in /udu/), because the
            // front cavity is excited too strongly.
            if filtering && (Tube::FIRST_PHARYNX_SECTION..=Tube::LAST_MOUTH_SECTION).contains(&i) {
                let old_area_cm2 = target.area;
                let mut new_area_cm2 = source.area_cm2;

                // Nonlinear transformation of the areas, so that changes at smaller areas are
                // constrained more strongly.
                let old_value = old_area_cm2.sqrt().sqrt();
                let mut new_value = new_area_cm2.sqrt().sqrt();

                if new_area_cm2 < old_area_cm2 {
                    // A CLOSING gesture. The threshold depends on SAMPLING_RATE and is optimized
                    // for 44100 Hz: closures start to slow down when the areas become smaller
                    // than about 25 mm^2.
                    const THRESHOLD: f64 = -0.001;

                    if new_value - old_value < THRESHOLD {
                        new_value = old_value + THRESHOLD;
                        new_area_cm2 = new_value * new_value * new_value * new_value;
                    }
                } else {
                    // An OPENING gesture. Must be > 0.001 (as for the closure), because otherwise
                    // the burst gets too strong in /utu/, for example.
                    const THRESHOLD: f64 = 0.002;

                    if new_value - old_value > THRESHOLD {
                        new_value = old_value + THRESHOLD;
                        new_area_cm2 = new_value * new_value * new_value * new_value;
                    }
                }

                target.pos = source.pos_cm;
                target.area = new_area_cm2;
                target.length = source.length_cm;
                target.volume = source.length_cm * new_area_cm2;
            } else {
                target.pos = source.pos_cm;
                target.area = source.area_cm2;
                target.length = source.length_cm;
                target.volume = source.volume_cm3;
            }

            target.mw = source.wall_mass_cgs;
            target.bw = source.wall_resistance_cgs;
            target.kw = source.wall_stiffness_cgs;

            // Tube sections with a small area have a higher stiffness, and "closed" ones a very
            // high one. With the "normal" stiffness, the wall capacity may get charged (high tube
            // pressures) even during complete closures, which may cause artifacts.
            const CRITICAL_AREA_CM2: f64 = 1.0;
            if target.area < CRITICAL_AREA_CM2 {
                let mut a = target.area / CRITICAL_AREA_CM2;
                // Maximal stiffness increase is by a factor of 100.
                if a < 0.01 {
                    a = 0.01;
                }
                target.kw /= a;
            }

            target.articulator = source.articulator;
        }

        self.teeth_position = tube.teeth_position_cm;
        self.aspiration_strength_db = tube.aspiration_strength_db;
        self.tongue_tip_side_elevation = tube.tongue_tip_side_elevation;
    }

    /// Writes the tube geometry as the model has it into `tube`.
    pub fn get_tube(&self, tube: &mut Tube) {
        for i in 0..NUM_SECTIONS {
            let source = &self.tube_section[i];
            let target = tube.section_mut(i);

            target.pos_cm = source.pos;
            target.area_cm2 = source.area;
            target.length_cm = source.length;
            target.volume_cm3 = source.volume;

            target.wall_mass_cgs = source.mw;
            target.wall_resistance_cgs = source.bw;
            target.wall_stiffness_cgs = source.kw;

            target.articulator = source.articulator;
        }

        tube.teeth_position_cm = self.teeth_position;
        tube.aspiration_strength_db = self.aspiration_strength_db;
        tube.tongue_tip_side_elevation = self.tongue_tip_side_elevation;
    }

    /// Sets the flow source into the given tube section (-1 to disable it), in cm^3/s.
    pub fn set_flow_source(&mut self, flow_cm3_s: f64, section: i32) {
        self.flow_source_section = section;
        self.flow_source_amp = flow_cm3_s;
    }

    /// Sets the pressure source into the given tube section (-1 to disable it), in deci-Pascal
    /// (the C++ default section is Tube::FIRST_TRACHEA_SECTION).
    pub fn set_pressure_source(&mut self, pressure_dpa: f64, section: i32) {
        self.pressure_source_section = section;
        self.pressure_source_amp = pressure_dpa;
    }

    /// Calculates a new time step of the simulation. Returns the flows radiated from the mouth,
    /// the nostrils and the vocal tract walls, and their sum. With a non-empty `matrix_file_name`
    /// the SOR solver writes the system of equations to that file (C++ default: "").
    pub fn proceed_time_step(&mut self, matrix_file_name: &str) -> RadiatedFlow {
        // Calculation of resistors and other values.
        self.prepare_time_step();

        // Calculation of the matrix coefficients.
        self.calc_matrix();

        match self.options.solver_type {
            SolverType::CholeskyFactorization => self.solve_equations_cholesky(),
            SolverType::SorGaussSeidel => self.solve_equations_sor(matrix_file_name),
            SolverType::LeavesFirst => self.solve_equations_leaves_first(),
        }

        // Recalculate all currents, pressures and their derivatives.
        self.update_variables();

        // The radiated flow.
        let mut mouth_flow_cm3_s = 0.0;
        let ts = &self.tube_section[Tube::LAST_MOUTH_SECTION];
        if ts.current_out[0] != -1 {
            mouth_flow_cm3_s += self.branch_current[ts.current_out[0] as usize].magnitude;
        }
        if ts.current_out[1] != -1 {
            mouth_flow_cm3_s += self.branch_current[ts.current_out[1] as usize].magnitude;
        }

        let mut nostril_flow_cm3_s = 0.0;
        let ts = &self.tube_section[Tube::LAST_NOSE_SECTION];
        if ts.current_out[0] != -1 {
            nostril_flow_cm3_s += self.branch_current[ts.current_out[0] as usize].magnitude;
        }
        if ts.current_out[1] != -1 {
            nostril_flow_cm3_s += self.branch_current[ts.current_out[1] as usize].magnitude;
        }

        // The sound radiation from the skin near the glottis.
        let mut skin_flow_cm3_s = 0.0;
        if self.options.radiation_from_skin {
            let p = self.tube_section[Tube::FIRST_PHARYNX_SECTION].pressure;
            skin_flow_cm3_s = self.glottal_tone_filter.get_output_sample(p);
        }

        // On to the next sample. C++: an int that would overflow after 2^31 samples.
        self.position = self.position.wrapping_add(1);

        RadiatedFlow {
            radiated_flow: mouth_flow_cm3_s + nostril_flow_cm3_s + skin_flow_cm3_s,
            mouth_flow_cm3_s,
            nostril_flow_cm3_s,
            skin_flow_cm3_s,
        }
    }

    /// The flow into and out of the given section: (inflow, outflow).
    pub fn get_section_flow(&self, section_index: i32) -> (f64, f64) {
        (self.get_current_in(section_index), self.get_current_out(section_index))
    }

    /// The pressure in the given section (0 for an index out of range).
    pub fn get_section_pressure(&self, section_index: i32) -> f64 {
        if (section_index < 0) || (section_index >= NUM_SECTIONS as i32) {
            return 0.0;
        }
        self.tube_section[section_index as usize].pressure
    }

    // ************************************************************************
    // Private functions.
    // ************************************************************************

    /// Calculates the network components.
    fn prepare_time_step(&mut self) {
        let time_step = self.time_step;
        let soft_walls = self.options.soft_walls;
        const THETA: f64 = TdsModel::THETA;
        const THETA1: f64 = TdsModel::THETA1;
        const MIN_AREA_CM2: f64 = TdsModel::MIN_AREA_CM2;

        // The sections with walls (all but the glottis) and the usual shape (all but the sinuses)
        // whose components are not known: they are computed together after the loop.
        let mut together = [0usize; NUM_SECTIONS];
        let mut num_together = 0;

        // The values D and E and the components L, R, W, C of all tube sections.
        for i in 0..NUM_SECTIONS {
            let ts = &mut self.tube_section[i];
            if ts.area < MIN_AREA_CM2 {
                ts.area = MIN_AREA_CM2;
            }

            ts.s = 0.0; // No pressure source at the inlet of the section

            // The components of this geometry and these walls are known from a time step before.
            let known = &mut self.section_components[i];
            if known.valid
                && (known.area.to_bits() == ts.area.to_bits())
                && (known.length.to_bits() == ts.length.to_bits())
                && (known.volume.to_bits() == ts.volume.to_bits())
                && (known.mw.to_bits() == ts.mw.to_bits())
                && (known.bw.to_bits() == ts.bw.to_bits())
                && (known.kw.to_bits() == ts.kw.to_bits())
                && (known.time_step.to_bits() == time_step.to_bits())
                && (known.soft_walls == soft_walls)
            {
                ts.l = known.l;
                ts.c = known.c;
                ts.r = [known.r, known.r];
                ts.alpha = known.alpha;
                ts.beta = 0.0;
                if known.has_wall {
                    ts.beta = ts.alpha
                        * (ts.wall_current * known.beta_current
                            + ts.wall_current_rate * known.beta_rate
                            + ts.wall_current_rate2 * known.lw * (THETA1 / THETA));
                }
                continue;
            }

            let is_sinus = (Tube::FIRST_SINUS_SECTION..=Tube::LAST_SINUS_SECTION).contains(&i);

            if soft_walls && !is_sinus && (i != Tube::LOWER_GLOTTIS_SECTION) && (i != Tube::UPPER_GLOTTIS_SECTION) {
                together[num_together] = i;
                num_together += 1;
                continue;
            }

            let circ = 2.0 * (ts.area * M_PI).sqrt();

            // The components of the dynamic tube sections. The Helmholtz resonators are special.
            if is_sinus {
                ts.l = AMBIENT_DENSITY_CGS * (ts.length / ts.area);
                ts.c = ts.volume / (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS * SOUND_VELOCITY_CGS);
                ts.r[0] = (8.0 * AIR_VISCOSITY_CGS * M_PI * ts.length) / (ts.area * ts.area);
                ts.r[1] = ts.r[0];
            } else {
                // Normal tube segments. Assume a circular cross-section (half-axes a and b).
                let mut a = (ts.area / M_PI).sqrt();
                let mut b = a;

                // If the radius becomes smaller than a threshold, make the cross-section
                // elliptical with the threshold as the bigger half-axis. This strongly increases
                // the viscous resistance, esp. just before supraglottal or glottal closures, and
                // makes it roughly that of a rectangular slit.
                let min_radius_cm = 0.6; // corresponds to an area of 1.1 cm^2
                if a < min_radius_cm {
                    a = min_radius_cm;
                    b = ts.area / (M_PI * a);
                }

                ts.l = (AMBIENT_DENSITY_CGS * 0.5 * ts.length) / ts.area;
                ts.c = ts.volume / (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS * SOUND_VELOCITY_CGS);
                ts.r[0] = ((2.0 * AIR_VISCOSITY_CGS * ts.length) * (a * a + b * b)) / (M_PI * a * a * a * b * b * b);
                ts.r[1] = ts.r[0];
            }

            *known = SectionComponents {
                valid: true,
                area: ts.area,
                length: ts.length,
                volume: ts.volume,
                mw: ts.mw,
                bw: ts.bw,
                kw: ts.kw,
                time_step,
                soft_walls,
                l: ts.l,
                c: ts.c,
                r: ts.r[0],
                ..SectionComponents::default()
            };

            // The alpha and beta values for the wall vibration.
            ts.alpha = 0.0;
            ts.beta = 0.0;

            if soft_walls && (i != Tube::LOWER_GLOTTIS_SECTION) && (i != Tube::UPPER_GLOTTIS_SECTION) {
                // The area of the wall.
                let mut surface = if is_sinus {
                    4.0 * M_PI * ((3.0 * ts.volume) / (4.0 * M_PI)).powf(2.0 / 3.0) // a sphere
                } else {
                    circ * ts.length // a cylinder barrel
                };

                if surface < MIN_AREA_CM2 {
                    surface = MIN_AREA_CM2;
                }

                let rw = ts.bw / surface;
                let lw = ts.mw / surface;
                let cw = surface / ts.kw;

                // C++: the two sums are written out in alpha and in beta.
                let beta_current = lw / (time_step * time_step * THETA * THETA) + rw / (time_step * THETA);
                let beta_rate = lw * (THETA1 / THETA + 1.0) / (time_step * THETA) + rw * (THETA1 / THETA);

                ts.alpha = 1.0 / (beta_current + 1.0 / cw);
                ts.beta = ts.alpha
                    * (ts.wall_current * beta_current
                        + ts.wall_current_rate * beta_rate
                        + ts.wall_current_rate2 * lw * (THETA1 / THETA));

                known.has_wall = true;
                known.beta_current = beta_current;
                known.beta_rate = beta_rate;
                known.lw = lw;
            }
            known.alpha = ts.alpha;
        }

        if num_together > 0 {
            self.calc_components_together(&together[..num_together]);
        }

        self.do_network_initialization = false;

        // ****************************************************************
        // If a wide tube section follows a narrow one, the complete loss of the kinetic pressure
        // is assumed. From a wide to a narrow section, the Bernoulli equation is applied.
        // ****************************************************************

        if self.options.turbulence_losses {
            for i in 0..NUM_SECTIONS {
                if ((i > Tube::FIRST_PHARYNX_SECTION) && (i <= Tube::LAST_MOUTH_SECTION))
                    || ((i > Tube::FIRST_NOSE_SECTION) && (i <= Tube::LAST_NOSE_SECTION))
                {
                    let prev = &self.tube_section[i - 1];

                    // There must be a simple current from section i-1 to section i (no branching
                    // off), to avoid click artifacts from the coupling of the sinus piriformis
                    // and the nasal cavity.
                    if (prev.current_out[0] != -1) && (prev.current_out[1] == -1) {
                        let u = self.get_current_out((i - 1) as i32);

                        // Add a Bernoulli resistance when the flow is from a wide into a narrow
                        // section.
                        let (area, prev_area) = (self.tube_section[i].area, self.tube_section[i - 1].area);
                        if ((area < prev_area) && (u > 0.0)) || ((area > prev_area) && (u < 0.0)) {
                            let ts = &mut self.tube_section[i - 1];
                            ts.r[1] -= u * 0.5 * AMBIENT_DENSITY_CGS / (ts.area * ts.area);
                            let ts = &mut self.tube_section[i];
                            ts.r[0] += u * 0.5 * AMBIENT_DENSITY_CGS / (ts.area * ts.area);
                        }
                    }
                }
            }
        }

        // Possibly decouple the sinus piriformis: the entrance of the piriform fossae gets the
        // (very high) flow resistance of the smallest possible area.
        if !self.options.piriform_fossa {
            let ts = &mut self.tube_section[Tube::FIRST_FOSSA_SECTION];
            ts.r[0] = 8.0 * AIR_VISCOSITY_CGS * ts.length * M_PI / (MIN_AREA_CM2 * MIN_AREA_CM2);
        }

        // ****************************************************************
        // The nonlinear resistances at the glottis.
        // ****************************************************************

        // Entrance loss coefficient of the glottis: 1.0 corresponds to perfect Bernoulli flow.
        let k_ent = 1.0;

        let source_area = self.tube_section[Tube::LAST_TRACHEA_SECTION].area;
        let target_area = self.tube_section[Tube::LOWER_GLOTTIS_SECTION].area;
        let u = self.get_current_in(Tube::LOWER_GLOTTIS_SECTION as i32);

        if u > 0.0 {
            self.tube_section[Tube::LOWER_GLOTTIS_SECTION].r[0] += k_ent
                * 0.5
                * AMBIENT_DENSITY_CGS
                * u.abs()
                * (1.0 / (target_area * target_area) - 1.0 / (source_area * source_area));
        }

        // Transition between the glottal sections: Bernoulli flow, as long as A_upper <= A_lower.
        let source_area = self.tube_section[Tube::LOWER_GLOTTIS_SECTION].area;
        let target_area = self.tube_section[Tube::UPPER_GLOTTIS_SECTION].area;
        let u = self.get_current_out(Tube::LOWER_GLOTTIS_SECTION as i32);

        if (u > 0.0) && (target_area < source_area) {
            self.tube_section[Tube::LOWER_GLOTTIS_SECTION].r[1] += u.abs()
                * 0.5
                * AMBIENT_DENSITY_CGS
                * (1.0 / (target_area * target_area) - 1.0 / (source_area * source_area));
        }

        // At the glottal exit: total loss of kinetic pressure. Nothing to do here.

        // The position and strength of the noise sources.
        if self.options.generate_noise_sources {
            self.calc_noise_sources();
        }

        // The extra flow into the nasal cavity due to transvelar coupling, from the filtered
        // pressures below and above the velum.
        let mut transvelar_coupling_flow = 0.0;

        if self.options.transvelar_coupling {
            let p1 = self.tube_section[Tube::FIRST_MOUTH_SECTION + 2].pressure;
            let p2 = self.tube_section[Tube::FIRST_NOSE_SECTION + 2].pressure;

            transvelar_coupling_flow = self.transvelar_coupling_filter1.get_output_sample(p1)
                + self.transvelar_coupling_filter2.get_output_sample(p2);
        }

        // D and E of each tube section.
        for i in 0..NUM_SECTIONS {
            let ts = &mut self.tube_section[i];

            let mut source_amp = ts.monopole_source.sample;

            if i == Tube::FIRST_NOSE_SECTION + 2 {
                source_amp += transvelar_coupling_flow;
            }

            if i as i32 == self.flow_source_section {
                source_amp += self.flow_source_amp;
            }

            // C++: E is computed for every section in every time step.
            let known = &mut self.section_components[i];
            if !known.e_valid {
                known.e = time_step * THETA / (ts.c + ts.alpha);
                known.e_valid = true;
            }
            let d = known.e;
            ts.e = d;
            ts.d = ts.pressure + time_step * THETA1 * ts.pressure_rate - d * (ts.beta - source_amp);
        }
    }

    /// prepare_time_step()'s components of the given sections, which have soft walls and are no
    /// sinuses: the same operations for each section as there, done operation by operation for
    /// ROW sections at a time (see `row()`).
    fn calc_components_together(&mut self, sections: &[usize]) {
        const THETA: f64 = TdsModel::THETA;
        const THETA1: f64 = TdsModel::THETA1;
        const MIN_AREA_CM2: f64 = TdsModel::MIN_AREA_CM2;
        const MIN_RADIUS_CM: f64 = 0.6; // corresponds to an area of 1.1 cm^2
        let time_step = self.time_step;

        for sections in sections.chunks(ROW) {
            // The places of a last row that is not full hold a section of 1 cm (not used).
            let mut area = [1.0; ROW];
            let mut length = [1.0; ROW];
            let mut volume = [1.0; ROW];
            let mut mw = [1.0; ROW];
            let mut bw = [1.0; ROW];
            let mut kw = [1.0; ROW];
            for (j, &i) in sections.iter().enumerate() {
                let ts = &self.tube_section[i];
                area[j] = ts.area;
                length[j] = ts.length;
                volume[j] = ts.volume;
                mw[j] = ts.mw;
                bw[j] = ts.bw;
                kw[j] = ts.kw;
            }

            // let circ = 2.0 * (ts.area * M_PI).sqrt();
            let circ = row(|j| 2.0 * (area[j] * M_PI).sqrt());

            // Normal tube segments. Assume a circular cross-section (half-axes a and b):
            // let mut a = (ts.area / M_PI).sqrt();
            let radius = row(|j| (area[j] / M_PI).sqrt());

            // If the radius becomes smaller than a threshold, make the cross-section elliptical
            // with the threshold as the bigger half-axis: b = ts.area / (M_PI * a) with
            // a = min_radius_cm (computed for every section, used for the narrow ones).
            let narrow_b = row(|j| area[j] / (M_PI * MIN_RADIUS_CM));
            let a = row(|j| if radius[j] < MIN_RADIUS_CM { MIN_RADIUS_CM } else { radius[j] });
            let b = row(|j| if radius[j] < MIN_RADIUS_CM { narrow_b[j] } else { radius[j] });

            let l = row(|j| (AMBIENT_DENSITY_CGS * 0.5 * length[j]) / area[j]);
            let c = row(|j| volume[j] / (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS * SOUND_VELOCITY_CGS));
            let r = row(|j| {
                ((2.0 * AIR_VISCOSITY_CGS * length[j]) * (a[j] * a[j] + b[j] * b[j]))
                    / (M_PI * a[j] * a[j] * a[j] * b[j] * b[j] * b[j])
            });

            // The area of the wall (a cylinder barrel).
            let surface = row(|j| {
                let surface = circ[j] * length[j];
                if surface < MIN_AREA_CM2 {
                    MIN_AREA_CM2
                } else {
                    surface
                }
            });

            let rw = row(|j| bw[j] / surface[j]);
            let lw = row(|j| mw[j] / surface[j]);
            let cw = row(|j| surface[j] / kw[j]);

            let lw_part = row(|j| lw[j] / (time_step * time_step * THETA * THETA));
            let rw_part = row(|j| rw[j] / (time_step * THETA));
            let beta_current = row(|j| lw_part[j] + rw_part[j]);

            let lw_part = row(|j| lw[j] * (THETA1 / THETA + 1.0) / (time_step * THETA));
            let beta_rate = row(|j| lw_part[j] + rw[j] * (THETA1 / THETA));

            // ts.alpha = 1.0 / (beta_current + 1.0 / cw);
            let cw_part = row(|j| 1.0 / cw[j]);
            let alpha = row(|j| 1.0 / (beta_current[j] + cw_part[j]));

            // E (of the loop at the end of prepare_time_step()).
            let e = row(|j| time_step * THETA / (c[j] + alpha[j]));

            for (j, &i) in sections.iter().enumerate() {
                let ts = &mut self.tube_section[i];
                ts.l = l[j];
                ts.c = c[j];
                ts.r = [r[j], r[j]];
                ts.alpha = alpha[j];
                ts.beta = ts.alpha
                    * (ts.wall_current * beta_current[j]
                        + ts.wall_current_rate * beta_rate[j]
                        + ts.wall_current_rate2 * lw[j] * (THETA1 / THETA));

                self.section_components[i] = SectionComponents {
                    valid: true,
                    area: ts.area,
                    length: ts.length,
                    volume: ts.volume,
                    mw: ts.mw,
                    bw: ts.bw,
                    kw: ts.kw,
                    time_step,
                    soft_walls: true,
                    l: l[j],
                    c: c[j],
                    r: r[j],
                    alpha: alpha[j],
                    has_wall: true,
                    beta_current: beta_current[j],
                    beta_rate: beta_rate[j],
                    lw: lw[j],
                    e_valid: true,
                    e: e[j],
                };
            }
        }
    }

    /// The positions and amplitudes of the noise sources.
    fn calc_noise_sources(&mut self) {
        const MAX_CONSTRICTION_AREA: f64 = 1.0; // 1.0 cm^2
        const FIRST_PHARYNX: i32 = Tube::FIRST_PHARYNX_SECTION as i32;
        const FIRST_MOUTH: i32 = Tube::FIRST_MOUTH_SECTION as i32;
        const LAST_MOUTH: i32 = Tube::LAST_MOUTH_SECTION as i32;

        // Reset the target amplitude of all noise sources.
        for ts in self.tube_section.iter_mut() {
            ts.monopole_source.target_amp_1khz = 0.0;
            ts.dipole_source.target_amp_1khz = 0.0;
        }
        self.lips_dipole_source.target_amp_1khz = 0.0;

        // ****************************************************************
        // The noise source right above the glottis is always there.
        // ****************************************************************

        self.num_constrictions = 1;
        let mut cons = Constriction::default();
        reset_constriction(&mut cons);

        cons.first_section = Tube::LOWER_GLOTTIS_SECTION as i32;
        cons.last_section = Tube::UPPER_GLOTTIS_SECTION as i32;
        // Always take the upper glottis section as the "narrowest" section to avoid flipping of
        // the two sections all the time.
        cons.narrowest_section = Tube::UPPER_GLOTTIS_SECTION as i32;
        cons.obstacle_pos = 1.5; // 1.5 cm above the glottis.
        cons.articulator = Articulator::VocalFolds;
        self.constriction[0] = cons;

        // ****************************************************************
        // The most constricted parts made with the tongue.
        // ****************************************************************

        let mut min_tongue_area_for_teeth_source = 1000000.0; // Extremely high area.
        let mut min_tongue_area = 1000000.0;
        let mut min_tongue_section = -1;

        for i in FIRST_PHARYNX..=LAST_MOUTH {
            if (self.sec(i).articulator == Articulator::Tongue) && (self.sec(i).area < min_tongue_area) {
                min_tongue_area = self.sec(i).area;
                min_tongue_section = i;
            }
        }

        if min_tongue_area < MAX_CONSTRICTION_AREA {
            let k = self.num_constrictions as usize;
            self.num_constrictions += 1;

            let mut cons = Constriction::default();
            reset_constriction(&mut cons);

            cons.first_section = min_tongue_section;
            cons.last_section = min_tongue_section;
            cons.narrowest_section = min_tongue_section;
            cons.articulator = Articulator::Tongue;

            self.find_region(&mut cons, min_tongue_area, Articulator::Tongue, FIRST_PHARYNX, LAST_MOUTH);
            cons.last_section -= 1;

            self.place_tongue_obstacle(&mut cons, &mut min_tongue_area_for_teeth_source);
            self.constriction[k] = cons;
        }

        // ****************************************************************
        // Is there potentially a second constriction in the tongue region?
        // ****************************************************************

        if (self.num_constrictions > 0)
            && (self.constriction[(self.num_constrictions - 1) as usize].articulator == Articulator::Tongue)
        {
            let prev_cons = self.constriction[(self.num_constrictions - 1) as usize];
            min_tongue_area = 1000000.0;
            min_tongue_section = -1;

            for i in FIRST_PHARYNX..=LAST_MOUTH {
                if (self.sec(i).articulator == Articulator::Tongue)
                    && (self.sec(i).area < min_tongue_area)
                    && ((i < prev_cons.first_section) || (i > prev_cons.last_section))
                {
                    min_tongue_area = self.sec(i).area;
                    min_tongue_section = i;
                }
            }

            if min_tongue_area < MAX_CONSTRICTION_AREA {
                let k = self.num_constrictions as usize;
                self.num_constrictions += 1;

                let mut cons = Constriction::default();
                reset_constriction(&mut cons);

                cons.narrowest_section = min_tongue_section;
                cons.first_section = min_tongue_section;
                cons.last_section = min_tongue_section;
                cons.articulator = Articulator::Tongue;

                self.find_region(&mut cons, min_tongue_area, Articulator::Tongue, FIRST_PHARYNX, LAST_MOUTH);
                cons.last_section -= 1;

                if (cons.first_section > prev_cons.last_section + 1) || (cons.last_section < prev_cons.first_section - 1) {
                    self.place_tongue_obstacle(&mut cons, &mut min_tongue_area_for_teeth_source);
                } else {
                    // Remove this constriction again.
                    self.num_constrictions -= 1;
                }
                self.constriction[k] = cons;
            }
        }

        // ****************************************************************
        // The most constricted part in the region of the lower lip.
        // ****************************************************************

        let mut min_lip_area = 1000000.0; // Very big area.
        let mut min_lip_section = -1;

        for i in FIRST_MOUTH..=LAST_MOUTH {
            if (self.sec(i).articulator == Articulator::LowerLip) && (self.sec(i).area < min_lip_area) {
                min_lip_area = self.sec(i).area;
                min_lip_section = i;
            }
        }

        // The constriction area has to be smaller than a potential tongue constriction with a
        // source at the upper incisors.
        if (min_lip_area < MAX_CONSTRICTION_AREA) && (min_lip_area < min_tongue_area_for_teeth_source) {
            let k = self.num_constrictions as usize;
            self.num_constrictions += 1;

            let mut cons = Constriction::default();
            reset_constriction(&mut cons);

            cons.first_section = min_lip_section;
            cons.last_section = min_lip_section;
            cons.narrowest_section = min_lip_section;
            cons.articulator = Articulator::LowerLip;

            let max_area = self.find_region(&mut cons, min_lip_area, Articulator::LowerLip, FIRST_MOUTH, LAST_MOUTH);
            if self.sec(cons.last_section).area >= max_area {
                cons.last_section -= 1;
            }

            // Put the noise source in the middle of the constriction. This sounds better than a
            // source at the end of the constriction.
            cons.obstacle_pos =
                0.5 * (self.sec(cons.first_section).pos + self.sec(cons.last_section).pos + self.sec(cons.last_section).length);
            self.constriction[k] = cons;
        }

        // ****************************************************************
        // The parameters of the dipole noise source(s) of all individual constrictions. Always
        // two dipole sources: one at the upstream end of the tube section with the constriction,
        // and one at the downstream end, scaled by the distances of both tube ends to the
        // constriction location.
        // ****************************************************************

        for k in 0..self.num_constrictions as usize {
            let mut cons = self.constriction[k];

            // The cross-sectional area of the constriction.
            let ts = &self.tube_section[cons.narrowest_section as usize];
            cons.area = ts.area;

            if cons.area < TdsModel::MIN_AREA_CM2 {
                cons.area = TdsModel::MIN_AREA_CM2;
            }

            // C++: diameter_cm = sqrt(4.0 * cons->area / M_PI) is computed and not used.

            // The flow and particle velocity in the constriction.
            cons.flow = 0.0;

            if ts.current_out[0] != -1 {
                cons.flow += self.branch_current[ts.current_out[0] as usize].noise_magnitude;
            }
            if ts.current_out[1] != -1 {
                cons.flow += self.branch_current[ts.current_out[1] as usize].noise_magnitude;
            }

            // Noise sources only for outgoing flow. Otherwise we might get click artifacts.
            if cons.flow < 0.0 {
                cons.flow = 0.0;
            }

            cons.velocity = cons.flow / cons.area;

            // The cutoff frequency of the noise shaping filter and the gain, depending on the
            // place of articulation.
            cons.cutoff_freq = 1000.0; // Default value.
            cons.gain = 0.0;

            if cons.articulator == Articulator::LowerLip {
                // /f/ has a flat source spectrum (see Badin 1989).
                let gain_f = 2.0e-6;
                let cutoff_freq_f = 8000.0;

                // The burst of /p,b/ has essentially low-frequency noise.
                let gain_p = 0.5e-6;
                let cutoff_freq_p = 500.0;

                // Is the lower-lip constriction with the upper incisors (d=1) or rather with the
                // upper lip (d=0)?
                let mut area_at_teeth_cm2 = 1000000.0;
                for i in FIRST_MOUTH..=LAST_MOUTH {
                    if (self.teeth_position >= self.sec(i).pos) && (self.teeth_position <= self.sec(i).pos + self.sec(i).length) {
                        area_at_teeth_cm2 = self.sec(i).area;
                    }
                }

                const CRITICAL_CONSTRICTION_AREA_CM2: f64 = 0.15;
                let mut d = (-(area_at_teeth_cm2 - CRITICAL_CONSTRICTION_AREA_CM2) / 0.10).exp();

                if d > 1.0 {
                    d = 1.0;
                }

                cons.gain = d * gain_f + (1.0 - d) * gain_p;
                cons.cutoff_freq = d * cutoff_freq_f + (1.0 - d) * cutoff_freq_p;
            } else if cons.articulator == Articulator::VocalFolds {
                // The gain can vary by 40 dB for different degrees of aspiration.
                cons.gain = 1.0e-6 * 10.0f64.powf(self.aspiration_strength_db / 20.0);

                // According to Badin et al. (1994), the aspiration noise source spectrum is
                // essentially flat -> very high f_c.
                cons.cutoff_freq = 10000.0;
            } else {
                // The primary articulator is the TONGUE here.
                if (cons.obstacle_pos - self.teeth_position).abs() < 0.0001 {
                    // Fricatives and plosives with the constriction at the incisors:
                    // /s, sh, c, d, t/. Parameters of fricatives with high-frequency noise
                    // (f_c around 4-6 kHz).
                    let gain_fricatives = 1.0e-6;
                    let cutoff_freq_fricatives = 5000.0;

                    // The bursts of /d,t/ have a clearly lower cutoff frequency.
                    let gain_plosives = 0.8e-6;
                    let cutoff_freq_plosives = 1500.0;

                    // Interpolate between the settings for plosives and fricatives, depending
                    // on the elevation of the tongue tip sides.
                    let mut d = self.tongue_tip_side_elevation; // = 1 for fricatives

                    if d < 0.0 {
                        d = 0.0; // d < 0 means lateral passages.
                    }
                    if d > 1.0 {
                        d = 1.0;
                    }

                    cons.gain = d * gain_fricatives + (1.0 - d) * gain_plosives;
                    cons.cutoff_freq = d * cutoff_freq_fricatives + (1.0 - d) * cutoff_freq_plosives;

                    // No noise source for lateral passages: the source for /s,sh/ does not fit
                    // for laterals, even when the amplitude is strongly turned down.
                    if self.tongue_tip_side_elevation < 0.0 {
                        cons.gain = 0.0;
                    }
                } else {
                    // A wall source for /x, k/.
                    cons.gain = 0.4e-6;
                    cons.cutoff_freq = 800.0;
                }
            }

            // Smoothly reduce the gain to zero for areas between 0.5 cm^2 and 1.0 cm^2 to
            // prevent a click when the noise source is suddenly turned off at 1 cm^2.
            const TAPER_START_AREA: f64 = 0.5; // cm^2
            if cons.area >= TAPER_START_AREA {
                let d = (cons.area - TAPER_START_AREA) / (MAX_CONSTRICTION_AREA - TAPER_START_AREA);
                cons.gain *= 1.0 - d;
            }

            // Also reduce the gain linearly to zero when A_c becomes smaller than 0.15 cm^2. This
            // prevents noise artifacts during implosions (e.g. /t/ in /baUte/) and makes the
            // noise amplitude of fricatives more uniform, e.g. at the borders of /sh/ in /asha/.
            // It does not affect the release burst of plosives, because then A_c is normally
            // already >= 0.15 cm^2.
            if cons.area < 0.15 {
                let d = cons.area / 0.15;
                cons.gain *= d;
            }

            // The level (RMS value) of the noise source (Stevens' book).
            cons.full_amp = cons.gain * cons.velocity.abs() * cons.velocity * cons.velocity * cons.area.sqrt();

            // Safety check for the cutoff frequency.
            if cons.cutoff_freq > 10000.0 {
                cons.cutoff_freq = 10000.0;
            }
            if cons.cutoff_freq < 1.0 {
                cons.cutoff_freq = 1.0;
            }

            // **************************************************************
            // The tube section with the obstacle gets the noise source (split in two sources).
            // **************************************************************

            // An obstaclePos in front of the mouth is moved to the very lip end.
            let last = &self.tube_section[Tube::LAST_MOUTH_SECTION];
            if cons.obstacle_pos >= last.pos + last.length {
                cons.obstacle_pos = last.pos + 0.99 * last.length;
            }

            cons.obstacle_section = -1;

            let mut i = FIRST_PHARYNX;
            while (i <= LAST_MOUTH) && (cons.obstacle_section == -1) {
                if (self.sec(i).pos <= cons.obstacle_pos) && (self.sec(i).pos + self.sec(i).length >= cons.obstacle_pos) {
                    cons.obstacle_section = i;
                }
                i += 1;
            }

            if cons.obstacle_section != -1 {
                let os = cons.obstacle_section as usize;

                // Factors between 0 and 1 for the contributions of the two sources.
                let downstream_factor = (cons.obstacle_pos - self.tube_section[os].pos) / self.tube_section[os].length;
                let upstream_factor = 1.0 - downstream_factor;

                let upstream_source = &mut self.tube_section[os].dipole_source;
                upstream_source.target_amp_1khz = upstream_factor * cons.full_amp;
                upstream_source.is_first_order = false;
                upstream_source.cutoff_freq = cons.cutoff_freq;

                let downstream_source = if os < Tube::LAST_MOUTH_SECTION {
                    &mut self.tube_section[os + 1].dipole_source
                } else {
                    &mut self.lips_dipole_source
                };
                downstream_source.target_amp_1khz = downstream_factor * cons.full_amp;
                downstream_source.is_first_order = false;
                downstream_source.cutoff_freq = cons.cutoff_freq;
            }

            self.constriction[k] = cons;
        }

        // ****************************************************************
        // For monitoring or debugging: the constriction nearest to the
        // constrictionMonitorTubeSection goes into the constriction buffer (which can be saved to
        // a text file later).
        // ****************************************************************

        const TOLERANCE: i32 = 5;
        let mut nearest_constriction = -1;
        let mut min_distance = 1000000;

        for k in 0..self.num_constrictions {
            let cons = &self.constriction[k as usize];
            let middle_section = (cons.first_section + cons.last_section) / 2;
            let distance = (middle_section - self.constriction_monitor_tube_section).abs();
            if (distance < min_distance)
                && (self.constriction_monitor_tube_section >= cons.first_section - TOLERANCE)
                && (self.constriction_monitor_tube_section <= cons.last_section + TOLERANCE)
            {
                min_distance = distance;
                nearest_constriction = k;
            }
        }

        let at = (self.position & TdsModel::CONSTRICTION_BUFFER_SIZE_MASK) as usize;
        if nearest_constriction != -1 {
            self.constriction_buffer[at] = self.constriction[nearest_constriction as usize];
        } else {
            // Add an empty constriction to the buffer.
            let mut c = Constriction::default();
            reset_constriction(&mut c);
            self.constriction_buffer[at] = c;
        }

        // ****************************************************************
        // The new noise samples at the positions of the sources.
        // ****************************************************************

        const MIN_MONOPOLE_AMP: f64 = 0.001; // cm^3/s
        const MIN_DIPOLE_AMP: f64 = 0.001; // deci-Pascal

        let (position, time_step) = (self.position, self.time_step);
        let rng = &mut self.random_number_generator;
        for ts in &mut self.tube_section[Tube::FIRST_PHARYNX_SECTION..=Tube::LAST_MOUTH_SECTION] {
            calc_noise_sample(&mut ts.monopole_source, MIN_MONOPOLE_AMP, position, time_step, rng);
            calc_noise_sample(&mut ts.dipole_source, MIN_DIPOLE_AMP, position, time_step, rng);
        }
        calc_noise_sample(&mut self.lips_dipole_source, MIN_DIPOLE_AMP, position, time_step, rng);
    }

    fn sec(&self, i: i32) -> &TubeSection {
        &self.tube_section[i as usize]
    }

    /// Widens the constriction `cons` from its narrowest section to the region of `articulator`
    /// with areas below the returned limit, between the sections `first` and `last`. Both
    /// searches stop one section outside the region; the first section is moved back in here,
    /// the last one by the caller (a block that the C++ has three times in calcNoiseSources()).
    fn find_region(&self, cons: &mut Constriction, min_area: f64, articulator: Articulator, first: i32, last: i32) -> f64 {
        const MAX_DELTA_AREA: f64 = 0.2; // 0.2 cm^2
        let max_area = min_area + MAX_DELTA_AREA;

        while (self.sec(cons.first_section).area < max_area)
            && (self.sec(cons.first_section).articulator == articulator)
            && (cons.first_section > first)
        {
            cons.first_section -= 1;
        }

        while (self.sec(cons.last_section).area < max_area)
            && (self.sec(cons.last_section).articulator == articulator)
            && (cons.last_section < last)
        {
            cons.last_section += 1;
        }

        cons.first_section += 1;
        max_area
    }

    /// The obstacle of a tongue constriction: the teeth for /s, sh/; for /x, ch/ the middle of
    /// the section right downstream of the jet section, so that the 2 pressure sources at the
    /// ends of that section approximate the source distribution.
    fn place_tongue_obstacle(&self, cons: &mut Constriction, min_tongue_area_for_teeth_source: &mut f64) {
        const MAX_TEETH_DISTANCE: f64 = 2.0; // 2 cm
        let jet_pos = self.sec(cons.last_section).pos + self.sec(cons.last_section).length;

        if self.teeth_position - jet_pos < MAX_TEETH_DISTANCE {
            cons.obstacle_pos = self.teeth_position;
            *min_tongue_area_for_teeth_source = self.sec(cons.narrowest_section).area;
        } else {
            cons.obstacle_pos = self.sec(cons.last_section + 1).pos + 0.5 * self.sec(cons.last_section + 1).length;
        }
    }

    /// The junction inductance between two adjacent tube sections with the given areas after
    /// SONDHI (1983): a kind of "inner length correction" that affects the formant frequencies
    /// at abrupt changes of the area function.
    fn get_junction_inductance(mut a1_cm2: f64, mut a2_cm2: f64) -> f64 {
        // Safety checks.
        if a1_cm2 < TdsModel::MIN_AREA_CM2 {
            a1_cm2 = TdsModel::MIN_AREA_CM2;
        }
        if a2_cm2 < TdsModel::MIN_AREA_CM2 {
            a2_cm2 = TdsModel::MIN_AREA_CM2;
        }

        // Radii of the bigger (a) and the smaller (b) tube section.
        let (a, b) = if a1_cm2 > a2_cm2 {
            ((a1_cm2 / M_PI).sqrt(), (a2_cm2 / M_PI).sqrt())
        } else {
            ((a2_cm2 / M_PI).sqrt(), (a1_cm2 / M_PI).sqrt())
        };

        let h = 1.0 - b / a;
        8.0 * AMBIENT_DENSITY_CGS * h / (3.0 * M_PI * M_PI * b)
    }

    /// The coefficients of the matrix of the system of equations.
    fn calc_matrix(&mut self) {
        const THETA: f64 = TdsModel::THETA;
        const THETA1: f64 = TdsModel::THETA1;
        let time_step = self.time_step;

        // Clear the solution vector.
        self.solution_vector = [0.0; NUM_BRANCH_CURRENTS];

        // One row of the matrix for each branch current.
        for i in 0..NUM_BRANCH_CURRENTS {
            let bc = self.branch_current[i];
            let source_ts = (bc.source_section != -1).then(|| &self.tube_section[bc.source_section as usize]);
            let target_ts = (bc.target_section != -1).then(|| &self.tube_section[bc.target_section as usize]);

            let Some(target_ts) = target_ts else {
                // **********************************************************
                // The branch current flows into free space.
                // **********************************************************

                let Some(source_ts) = source_ts else {
                    // Both the source and the target section are invalid.
                    println!(
                        "Error in calcMatrix(): Both the source and target section of the branch \
                         current are invalid!"
                    );
                    return;
                };

                // There is no radiation impedance.
                if (source_ts.current_out[0] == -1) || (source_ts.current_out[1] == -1) {
                    println!("Error in calcMatrix(): There are no 2 parallel currents for the radiation impedance.");
                    return;
                }

                let resistance_current = source_ts.current_out[0] as usize;
                let inductivity_current = source_ts.current_out[1] as usize;

                let u_r = self.branch_current[resistance_current].magnitude;
                let u_l = self.branch_current[inductivity_current].magnitude;
                let u_r_rate = self.branch_current[resistance_current].magnitude_rate;
                let u_l_rate = self.branch_current[inductivity_current].magnitude_rate;

                let l_a = source_ts.l;
                let r_a = source_ts.r[1];
                let s = -self.lips_dipole_source.sample; // pressure source at the end of the section

                let radiation_area = source_ts.area;

                let (f, g, h);
                if i == resistance_current {
                    // The current through the radiation resistor.
                    let r_rad = (128.0 * AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS) / (9.0 * M_PI * M_PI * radiation_area);

                    f = l_a / (time_step * THETA) + r_a + r_rad;
                    g = l_a / (time_step * THETA) + r_a;
                    h = -(l_a / (time_step * THETA)) * (u_r + u_l) - (l_a * (THETA1 / THETA)) * (u_r_rate + u_l_rate) + s;
                } else if i == inductivity_current {
                    // The current through the radiation inductivity.
                    let l_rad = (8.0 * AMBIENT_DENSITY_CGS) / (3.0 * M_PI * (radiation_area * M_PI).sqrt());
                    let l_ab = l_a + l_rad;

                    f = l_a / (time_step * THETA) + r_a;
                    g = l_ab / (time_step * THETA) + r_a;
                    h = -(1.0 / (time_step * THETA)) * (l_a * u_r + l_ab * u_l)
                        - (THETA1 / THETA) * (l_a * u_r_rate + l_ab * u_l_rate)
                        + s;
                } else {
                    println!("Error in calcMatrix(): The branch current into the free field has not a valid type.");
                    return;
                }

                let row = &mut self.matrix[i];

                // Inflowing currents.
                if source_ts.current_in != -1 {
                    row[source_ts.current_in as usize] = source_ts.e;
                }

                // Branch currents through the inductivity and the resistance.
                row[resistance_current] = -source_ts.e - f;
                row[inductivity_current] = -source_ts.e - g;

                self.solution_vector[i] = h - source_ts.d;
                continue;
            };

            // **************************************************************
            // The target tube section is valid.
            // **************************************************************

            // Inductivities, resistances, ...
            let l_b = target_ts.l;
            let r_b = target_ts.r[0];

            let mut l_a = 0.0;
            let mut r_a = 0.0;
            if let Some(source_ts) = &source_ts {
                l_a = source_ts.l;
                r_a = source_ts.r[1];
            }

            let mut l_ab = l_a + l_b;
            let r_ab = r_a + r_b;

            // Is there a bifurcation between the sections A and B?
            let mut branching_off_current = -1;

            if let Some(source_ts) = &source_ts {
                if source_ts.current_out[0] == i as i32 {
                    branching_off_current = source_ts.current_out[1];
                } else {
                    branching_off_current = source_ts.current_out[0];
                }
            }

            // The strength of an additional pressure source between both sections.
            let mut s = target_ts.s;
            s -= target_ts.dipole_source.sample;

            if bc.target_section == self.pressure_source_section {
                s -= self.pressure_source_amp;
            }

            if branching_off_current != -1 {
                // **********************************************************
                // There is a parallel outflowing current (so a source section).
                // **********************************************************

                let source_ts = source_ts.as_ref().unwrap();
                let boc = branching_off_current as usize;

                let u_b = bc.magnitude;
                let u_b_rate = bc.magnitude_rate;
                let u_d = self.branch_current[boc].magnitude;
                let u_d_rate = self.branch_current[boc].magnitude_rate;

                let f = l_ab / (time_step * THETA) + r_ab;
                let g = l_a / (time_step * THETA) + r_a;
                let h = -(1.0 / (time_step * THETA)) * (l_ab * u_b + l_a * u_d)
                    - (THETA1 / THETA) * (l_ab * u_b_rate + l_a * u_d_rate)
                    + s;

                let row = &mut self.matrix[i];
                row[boc] = -source_ts.e - g; // the parallel current

                // Currents flowing into A.
                if source_ts.current_in != -1 {
                    row[source_ts.current_in as usize] = source_ts.e;
                }

                // This current.
                row[i] = -target_ts.e - source_ts.e - f;

                // Currents flowing out of B.
                if target_ts.current_out[0] != -1 {
                    row[target_ts.current_out[0] as usize] = target_ts.e;
                }
                if target_ts.current_out[1] != -1 {
                    row[target_ts.current_out[1] as usize] = target_ts.e;
                }

                self.solution_vector[i] = h + target_ts.d - source_ts.d;
            } else {
                // **********************************************************
                // A simple current from section A to B.
                // **********************************************************

                let u = bc.magnitude;
                let u_rate = bc.magnitude_rate;

                // The "inner tube length correction" of the junction between these two sections:
                // an additional inductivity (SONDHI, 1983).
                if self.options.inner_length_corrections
                    && (bc.source_section >= Tube::FIRST_PHARYNX_SECTION as i32)
                    && (bc.target_section <= Tube::LAST_MOUTH_SECTION as i32)
                {
                    l_ab += TdsModel::get_junction_inductance(
                        self.tube_section[bc.source_section as usize].area,
                        self.tube_section[bc.target_section as usize].area,
                    );
                }

                let g = l_ab / (time_step * THETA) + r_ab;
                let h = -u_rate * l_ab * (THETA1 / THETA) - (l_ab * u) / (time_step * THETA) + s;

                let row = &mut self.matrix[i];

                // Currents flowing into A.
                if let Some(source_ts) = &source_ts {
                    if source_ts.current_in != -1 {
                        row[source_ts.current_in as usize] = source_ts.e;
                    }
                }

                // This current.
                row[i] = -target_ts.e - g;
                if let Some(source_ts) = &source_ts {
                    row[i] -= source_ts.e;
                }

                // Currents flowing out of B.
                if target_ts.current_out[0] != -1 {
                    row[target_ts.current_out[0] as usize] = target_ts.e;
                }
                if target_ts.current_out[1] != -1 {
                    row[target_ts.current_out[1] as usize] = target_ts.e;
                }

                self.solution_vector[i] = h + target_ts.d;
                if let Some(source_ts) = &source_ts {
                    self.solution_vector[i] -= source_ts.d;
                }
            }
        }
    }

    /// Recalculates all currents, pressures and their temporal derivatives.
    fn update_variables(&mut self) {
        const THETA: f64 = TdsModel::THETA;
        const THETA1: f64 = TdsModel::THETA1;
        let time_step = self.time_step;

        // The new currents and their derivatives.
        let noise_filter_coeff = (-2.0 * M_PI * TdsModel::NOISE_CUTOFF_FREQ * time_step).exp();

        // The divisions of ROW currents, and below of ROW sections, at a time (see `row()`).
        let step = time_step * THETA;

        for (currents, flows) in self.branch_current.chunks_mut(ROW).zip(self.flow_vector.chunks(ROW)) {
            // (bc.magnitude - old_current) / (time_step * THETA) with bc.magnitude = flow
            let mut difference = [0.0; ROW];
            for ((d, bc), &flow) in difference.iter_mut().zip(currents.iter()).zip(flows) {
                *d = flow - bc.magnitude;
            }
            let quotient = row(|j| difference[j] / step);

            for ((bc, &flow), &q) in currents.iter_mut().zip(flows).zip(quotient.iter()) {
                bc.magnitude = flow;
                bc.magnitude_rate = q - (THETA1 / THETA) * bc.magnitude_rate;
                bc.noise_magnitude = (1.0 - noise_filter_coeff) * bc.magnitude + noise_filter_coeff * bc.noise_magnitude;
            }
        }

        // The new pressures and their derivatives.
        for first in (0..NUM_SECTIONS).step_by(ROW) {
            let n = ROW.min(NUM_SECTIONS - first);

            // ts.pressure = ts.d + ts.e * net_flow;
            // ts.pressure_rate = (ts.pressure - old_pressure) / (time_step * THETA) - ts.pressure_rate * (THETA1 / THETA);
            let mut pressure = [0.0; ROW];
            let mut difference = [0.0; ROW];
            for j in 0..n {
                let i = first + j;
                let net_flow = self.get_current_in(i as i32) - self.get_current_out(i as i32);
                let ts = &self.tube_section[i];
                pressure[j] = ts.d + ts.e * net_flow;
                difference[j] = pressure[j] - ts.pressure;
            }
            let quotient = row(|j| difference[j] / step);

            // The current "into the wall".
            // ts.wall_current = ts.pressure_rate * ts.alpha + ts.beta;
            // ts.wall_current_rate = (ts.wall_current - old_current) / (time_step * THETA) - old_current_rate * (THETA1 / THETA);
            let sections = &mut self.tube_section[first..first + n];
            let mut pressure_rate = [0.0; ROW];
            let mut wall_current = [0.0; ROW];
            for (j, ts) in sections.iter().enumerate() {
                pressure_rate[j] = quotient[j] - ts.pressure_rate * (THETA1 / THETA);
                wall_current[j] = pressure_rate[j] * ts.alpha + ts.beta;
                difference[j] = wall_current[j] - ts.wall_current;
            }
            let quotient = row(|j| difference[j] / step);

            // ts.wall_current_rate2 =
            //     (ts.wall_current_rate - old_current_rate) / (time_step * THETA) - ts.wall_current_rate2 * (THETA1 / THETA);
            let mut wall_current_rate = [0.0; ROW];
            for (j, ts) in sections.iter().enumerate() {
                wall_current_rate[j] = quotient[j] - ts.wall_current_rate * (THETA1 / THETA);
                difference[j] = wall_current_rate[j] - ts.wall_current_rate;
            }
            let quotient = row(|j| difference[j] / step);

            for (j, ts) in sections.iter_mut().enumerate() {
                ts.pressure = pressure[j];
                ts.pressure_rate = pressure_rate[j];
                ts.wall_current = wall_current[j];
                ts.wall_current_rate = wall_current_rate[j];
                ts.wall_current_rate2 = quotient[j] - ts.wall_current_rate2 * (THETA1 / THETA);
            }
        }
    }

    /// Solves the linear system of equations with the SOR method (Gauss-Seidel with
    /// over-relaxation). With a non-empty `matrix_file_name`, the matrix, the solution and the
    /// right-hand side are written to that text file.
    pub fn solve_equations_sor(&mut self, matrix_file_name: &str) {
        const MAX_ITERATIONS: i32 = 100; // 100 is the original
        const EPSILON: f64 = 0.1; // 0.01 = Original

        // OMEGA=1 is the Gauss-Seidel method; the optimum for 1 <= OMEGA <= 2 must be found
        // experimentally.
        const OMEGA: f64 = 1.25; // Relaxation parameter

        // All currents that flow into or out of a closed section are inactive and not
        // calculated.
        let mut is_active = [true; NUM_BRANCH_CURRENTS];

        for ts in self.tube_section.iter() {
            if ts.area <= 1.01 * TdsModel::MIN_AREA_CM2 {
                for c in [ts.current_in, ts.current_out[0], ts.current_out[1]] {
                    if c != -1 {
                        is_active[c as usize] = false;
                    }
                }
            }
        }

        // The initial solution vector.
        self.flow_vector = [0.0; NUM_BRANCH_CURRENTS];

        // Perform a couple of iterations.
        let mut iteration = 0;

        loop {
            // Run through all rows of the matrix. residualNorm is the magnitude of the residuum
            // squared.
            let mut residual_norm = 0.0;

            for i in (0..NUM_BRANCH_CURRENTS).rev() {
                // Shall this current be calculated at all?
                if is_active[i] {
                    // The row sum, starting with the element on the main diagonal.
                    let mut sum = self.matrix[i][i] * self.flow_vector[i];

                    for k in (0..self.num_filled_row_values[i] as usize).rev() {
                        let j = self.filled_row_index[i][k] as usize;
                        sum += self.flow_vector[j] * self.matrix[i][j];
                    }

                    let d = self.solution_vector[i] - sum; // the difference between shall- and is-result
                    residual_norm += d * d;
                    self.flow_vector[i] += OMEGA * d / self.matrix[i][i];
                }
            }

            iteration += 1;
            if !((iteration < MAX_ITERATIONS) && (residual_norm > EPSILON * EPSILON)) {
                break;
            }
        }

        // For an external evaluation only.
        self.sor_iterations = iteration;

        if !matrix_file_name.is_empty() {
            match std::fs::File::create(matrix_file_name) {
                Ok(file) => {
                    println!("Writing matrix to file {matrix_file_name}.");

                    // std::numeric_limits<double>::max_digits10 + 1
                    let g = |x: f64| format_g(x, 18);
                    let mut text = format!("Num. iterations: {iteration}\n");
                    text += &format!(
                        "Matrix ({NUM_BRANCH_CURRENTS} columns); vector of unknowns(1 column); constant terms(right - hand side, 1 column)\n"
                    );

                    for y in 0..NUM_BRANCH_CURRENTS {
                        for x in 0..NUM_BRANCH_CURRENTS {
                            text += &g(self.matrix[y][x]);
                            text += " ";
                        }
                        text += &g(self.flow_vector[y]);
                        text += " ";
                        text += &g(self.solution_vector[y]);
                        text += " \n";
                    }
                    let mut file = std::io::BufWriter::new(file);
                    // C++: a failed write is not checked either.
                    let _ = file.write_all(text.as_bytes()).and_then(|_| file.flush());
                }
                Err(_) => println!("Error: Failed to open matrix file {matrix_file_name} for writing!"),
            }
        }
    }

    /// Solves the linear system of equations with the Cholesky factorization (in the symmetric
    /// envelope of the matrix).
    ///
    /// The C++ loops, with every number computed by the same operations in the same order, but
    /// laid out for speed (this is a quarter of a synthesis):
    /// - A row of the envelope is the unbroken stretch of columns from its first one to the
    ///   diagonal (init_model() fills filled_row_index_symmetric_envelope so), so the sums run
    ///   over slices instead of index lists.
    /// - The forward substitution of row k is done right after the factorization of column k
    ///   (it needs row k and the rows before it, which are final by then), so the two chains of
    ///   divisions overlap in the processor.
    /// - In `fm[i][k] -= fm[i][j] * fm[k][j]`, the columns j before the first one of row i are
    ///   outside the envelope of row i: zeros that nothing writes. Subtracting 0 * fm[k][j]
    ///   leaves a number that is not zero as it is, so those terms are left out, unless
    ///   fm[i][k] is a zero (whose sign they can change) or a fm[k][j] is not finite (then
    ///   fm[k][k], which holds their squares, is NaN, and 0 * fm[k][j] is not 0).
    pub fn solve_equations_cholesky(&mut self) {
        const N: usize = NUM_BRANCH_CURRENTS;
        let fm = &mut *self.factorization_matrix;
        let matrix = &*self.matrix;
        let col_count = &self.num_filled_column_values_symmetric_envelope;
        let col_index = &*self.filled_column_index_symmetric_envelope;
        let sol = &mut self.solution_vector;
        let flow = &mut self.flow_vector;

        // The first column of each row in the envelope.
        let mut first = [0usize; N];
        for (k, f) in first.iter_mut().enumerate() {
            let n = self.num_filled_row_values_symmetric_envelope[k] as usize;
            debug_assert!(self.filled_row_index_symmetric_envelope[k][..n].iter().enumerate().all(|(m, &j)| j as usize == k - n + m));
            *f = k - n;
        }

        // Negate the whole matrix and the right-hand side vector.
        for i in 0..N {
            let f = first[i];
            // Row i without the main diagonal element, then the main diagonal element.
            for (x, &m) in fm[i][f..=i].iter_mut().zip(&matrix[i][f..=i]) {
                *x = -m;
            }
        }

        for x in sol.iter_mut() {
            *x = -*x;
        }

        // The Cholesky factorization, with the forward substitution.
        for k in 0..N {
            let f = first[k];
            let (upper, lower) = fm.split_at_mut(k + 1);
            let row_k = &mut upper[k];

            let mut d = row_k[k];
            for &x in &row_k[f..k] {
                d -= x * x;
            }

            if d < 0.0 {
                println!("Error: Cholesky factorization: Matrix is not positive definite!");
            }
            d = d.sqrt();
            row_k[k] = d;

            // Row k without the main diagonal element.
            let lk = &row_k[f..k];
            let all_finite = !d.is_nan();

            // Column k without the main diagonal element.
            for &i in &col_index[k][..col_count[k] as usize] {
                let i = i as usize;
                let row_i = &mut lower[i - k - 1];
                let mut x = row_i[k];
                // Row i starts at first[i]: before it there are zeros only.
                let skip = if all_finite && (x != 0.0) { first[i].saturating_sub(f).min(k - f) } else { 0 };
                for (&a, &b) in row_i[f + skip..k].iter().zip(&lk[skip..]) {
                    x -= a * b;
                }
                row_i[k] = x / d;
            }

            // Forward substitution.
            let mut x = sol[k];
            for (&a, &b) in lk.iter().zip(&sol[f..k]) {
                x -= a * b;
            }
            sol[k] = x / d;
        }

        // Backward substitution.
        for k in (0..N).rev() {
            let mut x = sol[k];
            for &i in &col_index[k][..col_count[k] as usize] {
                let i = i as usize;
                x -= fm[i][k] * flow[i];
            }
            sol[k] = x;
            flow[k] = x / fm[k][k];
        }
    }

    /// Solves the linear system of equations by eliminating the currents from the ends of the
    /// branches inwards (SolverType::LeavesFirst, Plint's own: see LeavesFirst). The flows are
    /// the solution of the same equations as with the Cholesky factorization, to its accuracy,
    /// but not to its last bits.
    pub fn solve_equations_leaves_first(&mut self) {
        const N: usize = NUM_BRANCH_CURRENTS;

        if self.leaves_first.is_none() {
            // The couplings, as init_model() marks them.
            let mut adjacent: Vec<Vec<usize>> = vec![Vec::new(); N];
            for (i, a) in adjacent.iter_mut().enumerate() {
                let bc = &self.branch_current[i];
                for section in [bc.source_section, bc.target_section] {
                    if section != -1 {
                        let ts = &self.tube_section[section as usize];
                        for c in [ts.current_in, ts.current_out[0], ts.current_out[1]] {
                            if (c != -1) && !a.contains(&(c as usize)) {
                                a.push(c as usize);
                            }
                        }
                    }
                }
            }
            self.leaves_first = LeavesFirst::new(&adjacent).map(Box::new);
        }
        let Some(plan) = self.leaves_first.as_deref_mut() else {
            // No plan for this network (it has none of ours): the C++'s way.
            self.solve_equations_cholesky();
            return;
        };

        // A = -matrix, b = -solution_vector.
        let matrix = &*self.matrix;
        let values = &mut plan.values[..];
        let mut rhs = [0.0; N];
        let mut reciprocal = [0.0; N];
        values[N..].fill(0.0);
        for i in 0..N {
            values[i] = -matrix[i][i];
            rhs[i] = -self.solution_vector[i];
        }
        for &(place, i, j) in &plan.load {
            values[place as usize] = -matrix[i as usize][j as usize];
        }

        // The elimination, with the forward substitution.
        for pivot in &plan.pivots {
            let p = pivot.current as usize;
            let near = &plan.neighbours[pivot.first_neighbour as usize..][..pivot.num_neighbours as usize];
            let updates = &plan.updates[pivot.first_update as usize..][..pivot.num_updates as usize];

            let r = 1.0 / values[p];
            reciprocal[p] = r;

            let mut column = [0.0; LeavesFirst::MAX_NEIGHBOURS];
            let mut factor = [0.0; LeavesFirst::MAX_NEIGHBOURS];
            for (k, &(_, place)) in near.iter().enumerate() {
                column[k] = values[place as usize];
                factor[k] = column[k] * r;
            }
            for &(place, a, b) in updates {
                values[place as usize] -= factor[a as usize] * column[b as usize];
            }
            let rhs_p = rhs[p];
            for (k, &(m, place)) in near.iter().enumerate() {
                values[place as usize] = factor[k];
                rhs[m as usize] -= factor[k] * rhs_p;
            }
        }

        // Backward substitution.
        let flow = &mut self.flow_vector;
        for pivot in plan.pivots.iter().rev() {
            let p = pivot.current as usize;
            let near = &plan.neighbours[pivot.first_neighbour as usize..][..pivot.num_neighbours as usize];
            let mut x = rhs[p] * reciprocal[p];
            for &(m, place) in near {
                x -= values[place as usize] * flow[m as usize];
            }
            flow[p] = x;
        }
    }

    /// The volume velocity into the given tube section.
    fn get_current_in(&self, section: i32) -> f64 {
        let mut flow = 0.0;
        if (section >= 0) && (section < NUM_SECTIONS as i32) {
            let ts = &self.tube_section[section as usize];
            if ts.current_in != -1 {
                flow += self.branch_current[ts.current_in as usize].magnitude;
            }
        }
        flow
    }

    /// The volume velocity out of the given tube section.
    fn get_current_out(&self, section: i32) -> f64 {
        let mut flow = 0.0;
        if (section >= 0) && (section < NUM_SECTIONS as i32) {
            let ts = &self.tube_section[section as usize];
            if ts.current_out[0] != -1 {
                flow += self.branch_current[ts.current_out[0] as usize].magnitude;
            }
            if ts.current_out[1] != -1 {
                flow += self.branch_current[ts.current_out[1] as usize].magnitude;
            }
        }
        flow
    }
}

/// Resets the member variables of a constriction.
fn reset_constriction(c: &mut Constriction) {
    c.first_section = -1;
    c.last_section = -1;
    c.narrowest_section = -1;
    c.obstacle_pos = 0.0;
    c.obstacle_section = -1;
    c.area = 0.0;
    c.flow = 0.0;
    c.velocity = 0.0;
    c.cutoff_freq = 0.0;
    c.gain = 0.0;
    c.full_amp = 0.0;
    c.articulator = Articulator::OtherArticulator;
}

/// A new noise sample of the noise source `s` with the amplitude threshold `amp_threshold`
/// (a member function in the C++; `position`, `time_step` and the generator are the model's).
fn calc_noise_sample(s: &mut NoiseSource, amp_threshold: f64, position: i32, time_step: f64, rng: &mut Mt19937) {
    // The noise amplitude may not increase too fast, but it may decrease instantaneously (a
    // nonlinear filter). This matters for the last milliseconds before the implosion of
    // plosives: when A_c is 15 mm^2, the target amplitude gets very high (as for fricatives),
    // but the rise towards it is delayed enough to prevent strong frication noise during the
    // implosion.
    // A source that is off (amplitude 0: new, reset, or turned off below) has clear buffers.
    let was_off = s.current_amp_1khz == 0.0;

    if s.target_amp_1khz > s.current_amp_1khz {
        // A first-order filter goes up to 63 % of the target value within the time constant.
        const TIME_CONSTANT_SAMPLES: f64 = 0.003 * SAMPLING_RATE as f64; // 3 ms
        let f = (-1.0 / TIME_CONSTANT_SAMPLES).exp();

        // Filter sqrt(amp) instead of amp, which delays even better.
        let sqrt_target_amp = s.target_amp_1khz.sqrt();
        let mut sqrt_current_amp = s.current_amp_1khz.sqrt();
        sqrt_current_amp = (1.0 - f) * sqrt_target_amp + f * sqrt_current_amp;
        s.current_amp_1khz = sqrt_current_amp * sqrt_current_amp;
    } else {
        s.current_amp_1khz = s.target_amp_1khz;
    }

    // Turn the source off, clear the sample buffers and return a sample value of zero.
    if s.current_amp_1khz < amp_threshold {
        s.current_amp_1khz = 0.0;
        // C++: the buffers are cleared in every time step that the source is off (most sources,
        // most of the time: 10 kB of zeros a sample).
        if was_off {
            debug_assert!(s.input_buffer.iter().chain(s.output_buffer.iter()).all(|&x| x.to_bits() == 0));
        } else {
            s.input_buffer = [0.0; TdsModel::NUM_NOISE_BUFFER_SAMPLES];
            s.output_buffer = [0.0; TdsModel::NUM_NOISE_BUFFER_SAMPLES];
        }
        s.sample = 0.0;
        return;
    }

    // The source is active: the coefficients of the shaping filter.
    let mut filter = IirFilter::new();

    if s.is_first_order {
        filter.create_single_pole_lowpass(s.cutoff_freq * time_step);
    } else {
        // Always a critically damped 2nd order low-pass filter.
        let q = 1.0 / 2.0f64.sqrt();
        filter.create_second_order_lowpass(s.cutoff_freq * time_step, q);
    }

    // The gain of the filter keeps the RMS of the radiated noise constant, independent of the
    // cutoff frequency: higher when f_c < 1 kHz and lower when f_c > 1 kHz (a kind of constant
    // gain-bandwidth product). The extra factor is due to the radiation characteristics.
    let mut filter_gain = s.current_amp_1khz;
    if s.cutoff_freq < 1.0 {
        s.cutoff_freq = 1.0;
    }
    let factor = 1000.0 / s.cutoff_freq;
    filter_gain *= factor * factor.sqrt();

    // A new random number into the input buffer, and the recursive filtering. The input sample
    // has the standard deviation 1/sqrt(12) and is limited to [-1.0, 1.0]. The distribution is
    // made anew for each sample, as in the C++, so its saved second number is dropped.
    let mut normal_distribution = NormalDistribution::new(0.0, 1.0 / 12.0f64.sqrt());
    let mut input_sample;
    loop {
        input_sample = normal_distribution.sample(rng);
        if !((input_sample < -1.0) || (input_sample > 1.0)) {
            break;
        }
    }

    let at = |k: i32| (k & TdsModel::NOISE_BUFFER_MASK) as usize;
    s.input_buffer[at(position)] = input_sample;
    let mut sum = filter.a[0] * input_sample;
    for k in 1..=filter.order {
        sum += filter.a[k as usize] * s.input_buffer[at(position.wrapping_sub(k))];
        sum += filter.b[k as usize] * s.output_buffer[at(position.wrapping_sub(k))];
    }
    s.output_buffer[at(position)] = sum;
    s.sample = sum * filter_gain; // the resulting magnitude
}

/// A double as `std::ostream << x` writes it with `precision` (the default float format, %g).
fn format_g(x: f64, precision: i32) -> String {
    let p = precision.max(1);
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{:.*e}", (p - 1) as usize, x);
    let (mantissa, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= p {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mantissa), sign, exp.abs())
    } else {
        strip(&format!("{:.*}", (p - 1 - exp) as usize, x))
    }
}
