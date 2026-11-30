//! Fitting vocal tract shapes to formants.
//!
//! A shape is the 19 parameters of VocalTractLab's vocal tract model. Its formants are those of
//! the tube's transfer function: TlModel::get_formants on the tube the vocal tract gives
//! (VocalTract::get_tube), with the glottis a little open (PHONATION_GLOTTIS_AREA_CM2, see there
//! for why). The cost of a shape is
//!
//! - the distance to the target formants in Bark (F1-F3 in full, F4 lightly), with a steep extra
//!   cost for a formant more than `tolerance` (relative) from its target,
//! - a pull toward a starting shape (the nearest JD3 vowel, or for a consonant its JD3 context),
//!   so the articulation stays plausible and the fit does not wander off along directions the
//!   formants do not see,
//! - penalties for what is physically odd: a tongue parameter the model has to move back inside
//!   the tract (the tongue through the palate or the floor of the mouth), a closure or a
//!   constriction narrower than the shape allows, lips that shut.
//!
//! The search is a CMA-ES (Hansen's (mu/mu_w, lambda) with rank-one and rank-mu updates) in the
//! free parameters scaled to their ranges, with restarts, from fixed seeds: the same inputs give
//! the same shapes, whatever the number of threads.

use crate::targets::Target;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use vtl::tl_model::{FormantInfo, TlModel};
use vtl::tube::{Articulator, Tube};
use vtl::vocal_tract::VocalTract;

pub const NUM_PARAMS: usize = VocalTract::NUM_PARAMS;
pub type Params = [f64; NUM_PARAMS];

/// The number of formants looked at (F1-F4).
pub const NUM_FORMANTS: usize = 4;

/// The tongue parameters that VocalTract::restrict_tongue_params() may move.
pub const TONGUE_PARAMS: [usize; 6] =
    [VocalTract::TCX, VocalTract::TCY, VocalTract::TTX, VocalTract::TTY, VocalTract::TBX, VocalTract::TBY];

/// The glottal opening (cm^2) of the tube whose formants are fitted. With the same closed glottis
/// the time-domain model and the transfer function agree (the peaks of its impulse response are
/// within 1.5% of the tube's F1-F3 and 2.1% of F4), but the sustained, voiced sound has higher
/// formants than the
/// closed-glottis tube, because the vibrating glottis is partly open and couples the trachea:
/// over JD3's 18 vowels F1 by 4.0% on average (up to 12% for open vowels), F2 by 1.8%, F3 by
/// 1.9% (LPC, examples/glottis_area.rs). A static opening, with the lung pressure at 8000 dPa
/// (so the mean flow, about 100 cm^3/s, and its losses are those of phonation), brings the tube
/// to the audio: at 0.025 cm^2 the mean difference is 1.8% for F1, 1.2% for F2 and F3 (2.3%, 1.3%,
/// 1.0% over those 18 and the 21 English vowels); from 0.04 cm^2 on, the subglottal resonances
/// show up as extra peaks that the formant search takes for formants. So the fit uses 0.025
/// cm^2: what the voice says is on target, not only its tube.
pub const PHONATION_GLOTTIS_AREA_CM2: f64 = 0.025;

/// The lung pressure (dPa) set before each formant search: get_formants() leaves it at 8000 dPa
/// (for its friction check) and the static pressure drops of the next search depend on it, so
/// every search starts from the same, the synthesis's 8000 dPa.
pub const LUNG_PRESSURE_DPA: f64 = 8000.0;

/// Hz to Bark (Traunmüller 1990, JASA 88, 97-100).
pub fn bark(f_hz: f64) -> f64 {
    26.81 * f_hz / (1960.0 + f_hz) - 0.53
}

/// What the tube of a shape gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Acoustics {
    /// The formants found (Hz), at most NUM_FORMANTS + 1; fewer when the tube has fewer peaks.
    pub formants: Vec<f64>,
    pub bandwidths: Vec<f64>,
    pub info: FormantInfo,
    /// The smallest area of the pharynx and mouth sections (cm^2), and where it is (the
    /// section's articulator and its distance from the glottis in cm).
    pub min_area_cm2: f64,
    pub min_area_articulator: Articulator,
    pub min_area_pos_cm: f64,
    /// The smallest area at the lips (the sections with the lower lip as articulator), cm^2;
    /// 1000 when there are none.
    pub lip_area_cm2: f64,
    /// The tube's length from the glottis to the lips (cm).
    pub length_cm: f64,
    /// How far the model moved each parameter to keep the tongue inside the tract,
    /// |x - limited_x| (cm; 0 for the parameters it does not move).
    pub correction_cm: Params,
    /// The parameters as the model used them: TRX and TRY calculated from the tongue body when
    /// the anatomy says so (JD3 does), the others as given.
    pub params_used: Params,
}

/// A vocal tract and a transmission line model to evaluate shapes with (one per thread).
#[derive(Clone)]
pub struct Evaluator {
    pub vocal_tract: VocalTract,
    tl: TlModel,
    pub evaluations: usize,
}

impl Evaluator {
    /// An evaluator for the anatomy (and shapes) of the given vocal tract.
    pub fn new(vocal_tract: &VocalTract) -> Self {
        Evaluator { vocal_tract: vocal_tract.clone(), tl: TlModel::new(), evaluations: 0 }
    }

    /// Sets the vocal tract to the shape and calculates it (also its tube sections).
    pub fn set_shape(&mut self, p: &Params) {
        self.vocal_tract.set_params(p);
        self.vocal_tract.calculate_all();
    }

    /// The tube of the vocal tract as it is now, with the given glottal opening.
    pub fn tube(&self, glottis_area_cm2: f64) -> Tube {
        let mut tube = Tube::new();
        self.vocal_tract.get_tube(&mut tube);
        tube.set_glottis_area(glottis_area_cm2);
        tube
    }

    /// The formants (and what else get_formants() says) of the vocal tract as it is now, with the
    /// given glottal opening.
    pub fn formants_at(&mut self, glottis_area_cm2: f64) -> (Vec<f64>, Vec<f64>, FormantInfo) {
        self.tl.tube = self.tube(glottis_area_cm2);
        self.tl.set_lung_pressure(LUNG_PRESSURE_DPA);
        let mut f = [0.0; 32];
        let mut bw = [0.0; 32];
        let info = self.tl.get_formants(&mut f, &mut bw, (NUM_FORMANTS + 1) as i32);
        let n = info.num_formants.max(0) as usize;
        (f[..n].to_vec(), bw[..n].to_vec(), info)
    }

    /// The acoustics of the shape (formants with the phonation glottis).
    pub fn evaluate(&mut self, p: &Params) -> Acoustics {
        self.evaluations += 1;
        self.set_shape(p);
        let vt = &self.vocal_tract;

        let mut min_area = f64::INFINITY;
        let mut min_art = Articulator::OtherArticulator;
        let mut min_pos = 0.0;
        let mut lip_area = 1000.0f64;
        let mut length = 0.0;
        for ts in vt.tube_section.iter() {
            if ts.area < min_area {
                min_area = ts.area;
                min_art = ts.articulator;
                min_pos = ts.pos + 0.5 * ts.length;
            }
            if ts.articulator == Articulator::LowerLip {
                lip_area = lip_area.min(ts.area);
            }
            length += ts.length;
        }

        let mut correction = [0.0; NUM_PARAMS];
        for k in TONGUE_PARAMS {
            correction[k] = (vt.param[k].x - vt.param[k].limited_x).abs();
        }
        let params_used: Params = std::array::from_fn(|k| vt.param[k].x);

        let (formants, bandwidths, info) = self.formants_at(PHONATION_GLOTTIS_AREA_CM2);

        Acoustics {
            formants,
            bandwidths,
            info,
            min_area_cm2: min_area,
            min_area_articulator: min_art,
            min_area_pos_cm: min_pos,
            lip_area_cm2: lip_area,
            length_cm: length,
            correction_cm: correction,
            params_used,
        }
    }
}

// ----------------------------------------------------------------------------
// The cost of a shape.
// ----------------------------------------------------------------------------

/// What a shape must be besides its formants.
#[derive(Clone, Debug, PartialEq)]
pub struct Constraints {
    /// The smallest cross-section allowed anywhere between glottis and lips (cm^2).
    pub min_area_cm2: f64,
    /// The smallest lip opening allowed (cm^2).
    pub min_lip_area_cm2: f64,
    /// The largest lip opening allowed (cm^2), for the consonants made with rounded lips.
    pub max_lip_area_cm2: Option<f64>,
}

/// One fit: a target, a starting shape (also the centre of the pull), which parameters may
/// move and how strongly each is pulled back.
#[derive(Clone, Debug)]
pub struct Problem {
    pub name: String,
    pub target: Target,
    pub start: Params,
    pub start_name: String,
    /// Per parameter, the weight of its pull toward `start`, in units of the parameter's range.
    pub prior_weight: Params,
    pub free: [bool; NUM_PARAMS],
    pub constraints: Constraints,
    /// The relative formant error (F1-F3) beyond which the steep extra cost starts; None: no
    /// such cost.
    pub tolerance: Option<f64>,
    /// The minimum and maximum of every parameter (from the vocal tract).
    pub lo: Params,
    pub hi: Params,
}

/// The parts of a cost.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CostParts {
    pub formants: f64,
    pub tolerance: f64,
    pub prior: f64,
    pub area: f64,
    pub lips: f64,
    pub closure: f64,
    pub correction: f64,
    pub total: f64,
}

/// The cost of a formant that is missing (the tube has fewer peaks than targets).
const MISSING_FORMANT_COST: f64 = 25.0;
/// The steepness of the extra cost beyond the tolerance.
const TOLERANCE_WEIGHT: f64 = 2000.0;
const AREA_WEIGHT: f64 = 100.0;
const CLOSURE_COST: f64 = 100.0;
/// Per cm^2 of tongue correction (the model moving a free tongue parameter back inside).
const CORRECTION_WEIGHT: f64 = 10.0;

impl Problem {
    /// The bounds of the parameters of the vocal tract.
    pub fn bounds(vt: &VocalTract) -> (Params, Params) {
        (std::array::from_fn(|k| vt.param[k].min), std::array::from_fn(|k| vt.param[k].max))
    }

    /// The indices of the free parameters.
    pub fn free_indices(&self) -> Vec<usize> {
        (0..NUM_PARAMS).filter(|&k| self.free[k]).collect()
    }

    /// A parameter in units of its range (0 at the minimum, 1 at the maximum).
    pub fn normalize(&self, k: usize, x: f64) -> f64 {
        (x - self.lo[k]) / (self.hi[k] - self.lo[k])
    }

    /// The shape for a point of the search space (the free parameters in units of their
    /// ranges, clipped to the ranges; the others from the start).
    pub fn to_params(&self, u: &[f64]) -> Params {
        let mut p = self.start;
        for (j, k) in self.free_indices().into_iter().enumerate() {
            let v = u[j].clamp(0.0, 1.0);
            p[k] = self.lo[k] + v * (self.hi[k] - self.lo[k]);
        }
        p
    }

    /// The point of the search space for a shape.
    pub fn to_search(&self, p: &Params) -> Vec<f64> {
        self.free_indices().into_iter().map(|k| self.normalize(k, p[k])).collect()
    }

    /// The cost of a shape, its parts and its acoustics.
    pub fn cost(&self, ev: &mut Evaluator, p: &Params) -> (f64, CostParts, Acoustics) {
        let a = ev.evaluate(p);
        let mut c = CostParts::default();
        let t = &self.target;

        for k in 0..NUM_FORMANTS {
            let w = t.weights[k];
            if w <= 0.0 {
                continue;
            }
            match a.formants.get(k) {
                Some(&f) => {
                    let d = bark(f) - bark(t.formants[k]);
                    c.formants += w * d * d;
                    if let Some(tol) = self.tolerance {
                        let rel = (f / t.formants[k] - 1.0).abs();
                        if k < 3 && rel > tol {
                            c.tolerance += TOLERANCE_WEIGHT * (rel - tol) * (rel - tol);
                        }
                    }
                }
                None => c.formants += w * MISSING_FORMANT_COST,
            }
        }

        for k in 0..NUM_PARAMS {
            if self.free[k] && self.prior_weight[k] > 0.0 {
                let d = self.normalize(k, p[k]) - self.normalize(k, self.start[k]);
                c.prior += self.prior_weight[k] * d * d;
            }
        }

        let cs = &self.constraints;
        if a.min_area_cm2 < cs.min_area_cm2 {
            let d = (cs.min_area_cm2 - a.min_area_cm2) / cs.min_area_cm2;
            c.area += AREA_WEIGHT * d * d;
        }
        if a.lip_area_cm2 < cs.min_lip_area_cm2 {
            let d = (cs.min_lip_area_cm2 - a.lip_area_cm2) / cs.min_lip_area_cm2;
            c.lips += AREA_WEIGHT * d * d;
        }
        if let Some(max) = cs.max_lip_area_cm2 {
            if a.lip_area_cm2 > max {
                let d = (a.lip_area_cm2 - max) / max;
                c.lips += AREA_WEIGHT * d * d;
            }
        }
        if a.info.is_closure {
            c.closure += CLOSURE_COST;
        }
        for k in TONGUE_PARAMS {
            if self.free[k] {
                c.correction += CORRECTION_WEIGHT * a.correction_cm[k] * a.correction_cm[k];
            }
        }

        c.total = c.formants + c.tolerance + c.prior + c.area + c.lips + c.closure + c.correction;
        (c.total, c, a)
    }
}

// ----------------------------------------------------------------------------
// Random numbers (xoshiro256**, seeded by splitmix64; normals by Box-Muller).
// ----------------------------------------------------------------------------

pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Rng { s: [next(), next(), next(), next()], spare: None }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let u1 = self.uniform();
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}

/// A seed from a text (FNV-1a), so a fit's seed follows from its name.
pub fn seed_of(text: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ----------------------------------------------------------------------------
// CMA-ES.
// ----------------------------------------------------------------------------

/// The eigenvalues and eigenvectors (columns of the returned matrix) of a symmetric matrix, by
/// cyclic Jacobi rotations.
pub fn symmetric_eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _sweep in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| m[i][j] * m[i][j]).sum();
        let scale: f64 = (0..n).map(|i| m[i][i] * m[i][i]).sum::<f64>().max(1e-300);
        if off <= 1e-24 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k][p];
                    let mkq = m[k][q];
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p][k];
                    let mqk = m[q][k];
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| m[i][i]).collect(), v)
}

#[derive(Clone, Copy, Debug)]
pub struct CmaOptions {
    /// The population size.
    pub lambda: usize,
    /// The initial step size (in units of the parameter ranges).
    pub sigma0: f64,
    pub max_generations: usize,
    /// Stop when the step size times the largest axis is below this.
    pub tol_x: f64,
    /// Stop when the best cost has not improved by 1e-6 for this many generations.
    pub stall_generations: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct FitResult {
    pub params: Params,
    pub cost: f64,
    pub evaluations: usize,
    pub generations: usize,
}

/// Minimises `f` over [0,1]^n from `x0` (points outside the box are evaluated at the nearest
/// point in it, plus a cost for the distance).
pub fn cmaes(x0: &[f64], opts: &CmaOptions, mut f: impl FnMut(&[f64]) -> f64) -> (Vec<f64>, f64, usize, usize) {
    let n = x0.len();
    let nf = n as f64;
    let lambda = opts.lambda.max(4);
    let mu = lambda / 2;
    let mut w: Vec<f64> = (0..mu).map(|i| ((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln()).collect();
    let wsum: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= wsum);
    let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f64>();

    let cc = (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf);
    let cs = (mueff + 2.0) / (nf + mueff + 5.0);
    let c1 = 2.0 / ((nf + 1.3) * (nf + 1.3) + mueff);
    let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0) * (nf + 2.0) + mueff));
    let damps = 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
    let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

    let mut rng = Rng::new(opts.seed);
    let mut m = x0.to_vec();
    let mut sigma = opts.sigma0;
    let mut pc = vec![0.0; n];
    let mut ps = vec![0.0; n];
    let mut c: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    let mut b = c.clone();
    let mut d = vec![1.0; n];

    let box_cost = |x: &[f64]| -> f64 { x.iter().map(|v| { let e = v - v.clamp(0.0, 1.0); 1e3 * e * e }).sum() };
    let clamp = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| v.clamp(0.0, 1.0)).collect() };

    let mut best_x = clamp(x0);
    let mut best_f = f(&best_x);
    let mut evals = 1;
    let mut last_improvement = 0;
    let mut generation = 0;

    while generation < opts.max_generations {
        generation += 1;
        // Sample.
        let mut pop: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let z: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
            let y: Vec<f64> = (0..n).map(|i| (0..n).map(|j| b[i][j] * d[j] * z[j]).sum()).collect();
            let x: Vec<f64> = (0..n).map(|i| m[i] + sigma * y[i]).collect();
            let xc = clamp(&x);
            let fx = f(&xc) + box_cost(&x);
            evals += 1;
            pop.push((fx, x, y));
        }
        pop.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if pop[0].0 < best_f - 1e-6 {
            last_improvement = generation;
        }
        if pop[0].0 < best_f {
            best_f = pop[0].0;
            best_x = clamp(&pop[0].1);
        }

        // Recombination.
        let m_old = m.clone();
        for i in 0..n {
            m[i] = (0..mu).map(|k| w[k] * pop[k].1[i]).sum();
        }
        let yw: Vec<f64> = (0..n).map(|i| (m[i] - m_old[i]) / sigma).collect();

        // C^(-1/2) yw = B D^-1 B^T yw.
        let bt_yw: Vec<f64> = (0..n).map(|j| (0..n).map(|i| b[i][j] * yw[i]).sum::<f64>() / d[j]).collect();
        let cinv_yw: Vec<f64> = (0..n).map(|i| (0..n).map(|j| b[i][j] * bt_yw[j]).sum()).collect();
        let k_s = (cs * (2.0 - cs) * mueff).sqrt();
        for i in 0..n {
            ps[i] = (1.0 - cs) * ps[i] + k_s * cinv_yw[i];
        }
        let ps_norm = ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        let hsig = ps_norm / (1.0 - (1.0 - cs).powi(2 * generation as i32)).sqrt() / chi_n < 1.4 + 2.0 / (nf + 1.0);
        let hs = if hsig { 1.0 } else { 0.0 };
        let k_c = (cc * (2.0 - cc) * mueff).sqrt();
        for i in 0..n {
            pc[i] = (1.0 - cc) * pc[i] + hs * k_c * yw[i];
        }

        // Covariance.
        for i in 0..n {
            for j in 0..n {
                let rank_mu: f64 = (0..mu).map(|k| w[k] * pop[k].2[i] * pop[k].2[j]).sum();
                c[i][j] = (1.0 - c1 - cmu) * c[i][j]
                    + c1 * (pc[i] * pc[j] + (1.0 - hs) * cc * (2.0 - cc) * c[i][j])
                    + cmu * rank_mu;
            }
        }
        sigma *= ((cs / damps) * (ps_norm / chi_n - 1.0)).exp();
        sigma = sigma.min(1.0);

        // Decomposition (every generation: n is small).
        for i in 0..n {
            for j in 0..i {
                let s = 0.5 * (c[i][j] + c[j][i]);
                c[i][j] = s;
                c[j][i] = s;
            }
        }
        let (ev, vecs) = symmetric_eigen(&c);
        d = ev.iter().map(|x| x.max(1e-20).sqrt()).collect();
        b = vecs;

        let max_d = d.iter().cloned().fold(0.0, f64::max);
        if sigma * max_d < opts.tol_x || generation - last_improvement > opts.stall_generations {
            break;
        }
    }
    (best_x, best_f, evals, generation)
}

/// Fits the problem with CMA-ES from its start (one run).
pub fn fit(problem: &Problem, ev: &mut Evaluator, opts: &CmaOptions) -> FitResult {
    let x0 = problem.to_search(&problem.start);
    let (x, cost, evaluations, generations) = cmaes(&x0, opts, |u| problem.cost(ev, &problem.to_params(u)).0);
    FitResult { params: problem.to_params(&x), cost, evaluations, generations }
}

/// Rounds a shape as a speaker file stores it (4 decimals).
pub fn round4(p: &Params) -> Params {
    p.map(|x| {
        let r = (x * 10000.0).round() / 10000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    })
}

/// The shape as it is stored: TRX and TRY as the model calculates them, everything rounded to
/// the 4 decimals of a speaker file (the rounded shape keeps the calculated TRX and TRY, which
/// the model calculates again anyway).
pub fn stored_shape(ev: &mut Evaluator, p: &Params) -> Params {
    let a = ev.evaluate(p);
    round4(&a.params_used)
}

/// Runs the jobs on `threads` threads, each with its own copy of the evaluator; the results
/// come back in the order of the jobs.
pub fn run_parallel<J: Sync, R: Send>(
    jobs: &[J],
    threads: usize,
    template: &Evaluator,
    work: impl Fn(&mut Evaluator, &J) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = jobs.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1).min(jobs.len().max(1)) {
            s.spawn(|| {
                let mut ev = template.clone();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= jobs.len() {
                        break;
                    }
                    let r = work(&mut ev, &jobs[i]);
                    *results[i].lock().unwrap() = Some(r);
                }
            });
        }
    });
    results.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmaes_finds_the_minimum_of_a_rotated_ellipsoid() {
        let opts = CmaOptions { lambda: 12, sigma0: 0.2, max_generations: 400, tol_x: 1e-9, stall_generations: 80, seed: 1 };
        let target = [0.3, 0.7, 0.55, 0.2, 0.9];
        let f = |x: &[f64]| {
            let mut s = 0.0;
            for i in 0..x.len() {
                let mut y = 0.0;
                for j in 0..=i {
                    y += x[j] - target[j];
                }
                s += (10f64).powi(i as i32) * y * y;
            }
            s
        };
        let (x, fx, _, _) = cmaes(&[0.5; 5], &opts, f);
        assert!(fx < 1e-12, "f = {fx}");
        for i in 0..5 {
            assert!((x[i] - target[i]).abs() < 1e-5);
        }
        // The same seed gives the same result.
        let (x2, _, _, _) = cmaes(&[0.5; 5], &opts, f);
        assert_eq!(x, x2);
    }

    #[test]
    fn jacobi_eigen() {
        let a = vec![vec![4.0, 1.0, 0.5], vec![1.0, 3.0, 0.2], vec![0.5, 0.2, 1.0]];
        let (e, v) = symmetric_eigen(&a);
        for k in 0..3 {
            for i in 0..3 {
                let av: f64 = (0..3).map(|j| a[i][j] * v[j][k]).sum();
                assert!((av - e[k] * v[i][k]).abs() < 1e-10);
            }
        }
    }
}
