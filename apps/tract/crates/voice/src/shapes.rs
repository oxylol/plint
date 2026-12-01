//! The shapes English needs beyond JD3's, and how each is fitted: its target, where it starts,
//! which parameters may move and how strongly each is pulled back.
//!
//! Vowels ("en-IY" ...) start from the nearest JD3 vowels (by their tube formants in Bark, among
//! the vowels with the same lip rounding) and are pulled toward the one they start from.
//!
//! Consonants are full vocal tract shapes in VocalTractLab's manner: one per context vowel
//! (a)/(i)/(u), which GesturalScore blends by the vowel's place between JD3's /a/, /i/ and /u/.
//! Each starts from JD3's context vowel (or from JD3's nearest consonant in that context) with the
//! consonant's own articulators set to a prototype; the context articulators (jaw, larynx height,
//! velum) are pulled toward the context, the consonant's own as lightly as a vowel's. Its target
//! weighs the formants that make the consonant (/ɹ/: F1 and F3; /w/: F1 and F2; /j/: F1; /l/:
//! F2) in full and the others lightly, so the variants keep the context's mark on the rest.
//!
//! The pulls are in units of how much each parameter varies over JD3's vowels (vowel_spread).

use crate::fit::{Constraints, Evaluator, Params, Problem, NUM_PARAMS};
use crate::targets::{espy_wilson_men, Fit, Target};
use vtl::vocal_tract::VocalTract as V;

/// The English vowel shapes (ARPAbet; 1/2 = start/end of a diphthong).
pub const VOWELS: [&str; 21] = [
    "IY", "IH", "EY1", "EY2", "EH", "AE", "AA", "AO", "OW1", "OW2", "UH", "UW", "AH", "AX", "ER", "AY1", "AY2", "AW1",
    "AW2", "OY1", "OY2",
];

/// The JD3 vowels the English ones may start from, and whether each is lip-rounded.
pub const JD3_VOWELS: [(&str, bool); 18] = [
    ("a", false),
    ("e", false),
    ("i", false),
    ("o", true),
    ("u", true),
    ("E:", false),
    ("2", true),
    ("y", true),
    ("I", false),
    ("E", false),
    ("O", true),
    ("U", true),
    ("9", true),
    ("Y", true),
    ("@", false),
    ("6", false),
    ("6_low", false),
    ("6_mid", true),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    Rounded,
    Unrounded,
    Either,
}

/// Lip rounding of the English vowels (for the choice of the JD3 vowel to start from).
pub fn rounding(vowel: &str) -> Rounding {
    match vowel {
        "OW1" | "OW2" | "UH" | "UW" | "AW2" | "OY1" => Rounding::Rounded,
        "AO" | "ER" => Rounding::Either,
        _ => Rounding::Unrounded,
    }
}

/// The new consonant shapes: (base name, phone, gesture type in GesturalScore).
pub const CONSONANTS: [(&str, &str, &str); 5] = [
    ("tt-postalveolar-approximant", "ɹ", "TongueTipGesture"),
    ("ll-labial-approximant", "w", "LipGesture"),
    ("tb-palatal-approximant", "j", "TongueBodyGesture"),
    ("tt-alveolar-lateral-clear", "l (onset)", "TongueTipGesture"),
    ("tt-alveolar-lateral-dark", "ɫ (coda)", "TongueTipGesture"),
];

pub const CONTEXTS: [&str; 3] = ["a", "i", "u"];

/// A shape to make: its name and the fits to try (the best one is kept).
#[derive(Clone, Debug)]
pub struct ShapeSpec {
    pub name: String,
    pub is_vowel: bool,
    pub problems: Vec<Problem>,
}

/// The parameters of a JD3 shape.
pub fn jd3(vt: &V, name: &str) -> Params {
    let k = vt.get_shape_index(name);
    assert!(k >= 0, "JD3 has no shape {name}");
    vt.shapes[k as usize].param
}

fn bounds(vt: &V) -> (Params, Params) {
    Problem::bounds(vt)
}

/// All parameters free except VO (the velum stays closed) and TRX/TRY (calculated by the model).
fn vowel_free() -> [bool; NUM_PARAMS] {
    let mut f = [true; NUM_PARAMS];
    f[V::VO] = false;
    f[V::TRX] = false;
    f[V::TRY] = false;
    f
}

/// How far each parameter varies over JD3's vowels (the standard deviation over the 18, at
/// least 5% of the parameter's range): the unit of the pull toward the starting shape, so that a
/// parameter the vowels hardly move (the jaw's protrusion) is as costly to move by its spread as
/// one they move a lot (the tongue body).
pub fn vowel_spread(vt: &V) -> Params {
    let shapes: Vec<Params> = JD3_VOWELS.iter().map(|(n, _)| jd3(vt, n)).collect();
    let n = shapes.len() as f64;
    std::array::from_fn(|k| {
        let mean = shapes.iter().map(|p| p[k]).sum::<f64>() / n;
        let var = shapes.iter().map(|p| (p[k] - mean) * (p[k] - mean)).sum::<f64>() / n;
        var.sqrt().max(0.05 * (vt.param[k].max - vt.param[k].min))
    })
}

/// Per-parameter weights on the range-scaled distance (what Problem uses) for a pull of `w` per
/// squared vowel spread.
fn spread_weights(vt: &V, w: &Params) -> Params {
    let s = vowel_spread(vt);
    std::array::from_fn(|k| {
        let range = vt.param[k].max - vt.param[k].min;
        w[k] * (range / s[k]) * (range / s[k])
    })
}

/// The pull of a vowel toward its starting JD3 vowel, per squared spread.
const VOWEL_PRIOR: f64 = 0.01;
/// /ɝ/ needs to go further from any JD3 vowel than the others (its F3).
const ER_PRIOR: f64 = 0.005;

const VOWEL_CONSTRAINTS: Constraints = Constraints { min_area_cm2: 0.2, min_lip_area_cm2: 0.2, max_lip_area_cm2: None };

/// The tolerance (relative, F1-F3) beyond which a vowel fit pays steeply: the check asks for 5%.
pub const VOWEL_TOLERANCE: f64 = 0.04;

/// The specs of the English vowels for the average man (speaker/tract.speaker).
pub fn vowel_specs(vt: &V) -> Vec<ShapeSpec> {
    vowel_specs_for(vt, Fit::Men)
}

/// The specs of the English vowels: each with the two nearest JD3 vowels of its rounding as
/// starts. `vt` is the tube the shapes are fitted with (its length scale that of the fit).
pub fn vowel_specs_for(vt: &V, fit: Fit) -> Vec<ShapeSpec> {
    let mut ev = Evaluator::new(vt);
    let jd3_formants: Vec<(&str, bool, Vec<f64>)> =
        JD3_VOWELS.iter().map(|&(n, r)| (n, r, ev.evaluate(&jd3(vt, n)).formants)).collect();
    let (lo, hi) = bounds(vt);

    VOWELS
        .iter()
        .map(|&v| {
            let target = fit.vowel(v);
            let mut candidates: Vec<(f64, &str)> = jd3_formants
                .iter()
                .filter(|(_, r, _)| match rounding(v) {
                    Rounding::Rounded => *r,
                    Rounding::Unrounded => !*r,
                    Rounding::Either => true,
                })
                .map(|(n, _, f)| (formant_distance(&target, f), *n))
                .collect();
            candidates.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let prior = if v == "ER" { ER_PRIOR } else { VOWEL_PRIOR };
            // /ɝ/ keeps its lips from spreading (LP >= 0): American /ɝ/ is made with the lips
            // neutral to rounded, and the fit would otherwise trade them for the tongue.
            let mut lo = lo;
            if v == "ER" {
                lo[V::LP] = 0.0;
            }
            let problems = candidates
                .iter()
                .take(2)
                .map(|&(_, n)| Problem {
                    name: format!("en-{v}"),
                    target: target.clone(),
                    start: jd3(vt, n),
                    start_name: n.to_string(),
                    prior_weight: spread_weights(vt, &[prior; NUM_PARAMS]),
                    free: vowel_free(),
                    constraints: VOWEL_CONSTRAINTS.clone(),
                    tolerance: Some(VOWEL_TOLERANCE),
                    lo,
                    hi,
                })
                .collect();
            ShapeSpec { name: format!("en-{v}"), is_vowel: true, problems }
        })
        .collect()
}

/// The distance in Bark (squared, weighted, F1-F3) between a target and a list of formants.
pub fn formant_distance(t: &Target, f: &[f64]) -> f64 {
    (0..3)
        .map(|k| match f.get(k) {
            Some(&x) => t.weights[k] * (crate::fit::bark(x) - crate::fit::bark(t.formants[k])).powi(2),
            None => 25.0,
        })
        .sum()
}

/// Pulls (per squared vowel spread): the consonant's own articulators as a vowel's, the context
/// ones (jaw, larynx, velum, and what the consonant does not use) more.
const OWN_PRIOR: f64 = 0.02;
const CONTEXT_PRIOR: f64 = 0.1;

/// The target, the starts and the parameters of one consonant in one context.
fn consonant_problems(vt: &V, base: &str, ctx: &str) -> Vec<Problem> {
    let (lo, hi) = bounds(vt);
    let vowel = jd3(vt, ctx);
    let mut free = vowel_free();
    let mut prior = [CONTEXT_PRIOR; NUM_PARAMS];
    let own = |prior: &mut Params, ks: &[usize]| {
        for &k in ks {
            prior[k] = OWN_PRIOR;
        }
    };
    let ew = espy_wilson_men;
    let target = |f: [f64; 4], weights: [f64; 4], what: &str| Target {
        formants: f,
        weights,
        source: format!("Espy-Wilson 1992, Table VI, {what} (2 men, 2 women), scaled to men"),
    };
    let problem = |start: Params, start_name: String, target: Target, free: [bool; NUM_PARAMS], prior: Params, c: Constraints| {
        Problem {
            name: format!("{base}({ctx})"),
            target,
            start,
            start_name,
            prior_weight: spread_weights(vt, &prior),
            free,
            constraints: c,
            tolerance: None,
            lo,
            hi,
        }
    };

    match base {
        // American /ɹ/: a low F3. Two starts: the tongue tip raised and drawn back behind the
        // alveolar ridge (as for JD3's postalveolar closure, but open), and a bunched tongue
        // (the tip down, the body raised toward the soft palate); both with rounded lips.
        "tt-postalveolar-approximant" => {
            own(&mut prior, &[V::TCX, V::TCY, V::TTX, V::TTY, V::TBX, V::TBY, V::TS1, V::TS2, V::TS3, V::LP, V::LD, V::HX, V::HY]);
            let t = target(ew("prevocalic", "r"), [1.0, 0.2, 1.0, 0.0], "prevocalic /r/");
            let c = Constraints { min_area_cm2: 0.15, min_lip_area_cm2: 0.15, max_lip_area_cm2: Some(1.0) };
            let clo = jd3(vt, &format!("tt-postalveolar-closure({ctx})"));
            let mut tip = vowel;
            for k in [V::TCX, V::TCY, V::TTX, V::TBX, V::TBY] {
                tip[k] = clo[k];
            }
            tip[V::TTY] = clo[V::TTY] - 0.5;
            tip[V::TS3] = 0.0;
            tip[V::LP] = vowel[V::LP].max(0.4);
            tip[V::LD] = vowel[V::LD].min(0.5);
            let vel = jd3(vt, &format!("tb-velar-closure({ctx})"));
            let mut bunched = vowel;
            bunched[V::TCX] = vel[V::TCX];
            bunched[V::TCY] = vel[V::TCY] - 0.4;
            bunched[V::TBX] = vel[V::TBX];
            bunched[V::TBY] = vel[V::TBY];
            bunched[V::LP] = vowel[V::LP].max(0.4);
            bunched[V::LD] = vowel[V::LD].min(0.5);
            let mut v = vec![
                problem(tip, format!("{ctx} + tongue tip of tt-postalveolar-closure({ctx}), open"), t.clone(), free, prior, c.clone()),
                problem(bunched, format!("{ctx} + tongue body of tb-velar-closure({ctx}), open"), t, free, prior, c),
            ];
            // The lips stay rounded (LP >= 0.2).
            for p in v.iter_mut() {
                p.lo[V::LP] = 0.2;
            }
            v
        }
        // /w/: the tongue of JD3's /u/ and tightly rounded lips, the rest from the context.
        "ll-labial-approximant" => {
            own(&mut prior, &[V::LP, V::LD, V::TCX, V::TCY, V::TBX, V::TBY, V::TTX, V::TTY, V::HX, V::HY]);
            let t = target(ew("prevocalic", "w"), [1.0, 1.0, 0.2, 0.0], "prevocalic /w/");
            let c = Constraints { min_area_cm2: 0.1, min_lip_area_cm2: 0.1, max_lip_area_cm2: Some(0.25) };
            let u = jd3(vt, "u");
            let mut s = vowel;
            for k in [V::TCX, V::TCY, V::TTX, V::TTY, V::TBX, V::TBY, V::TS1, V::TS2, V::TS3, V::LP] {
                s[k] = u[k];
            }
            s[V::LD] = 0.2;
            let mut p = problem(s, format!("{ctx} + tongue and lips of u"), t, free, prior, c);
            // The lips protruded and close together.
            p.lo[V::LP] = 0.5;
            p.hi[V::LD] = 0.6;
            vec![p]
        }
        // /j/: JD3's palatal fricative in the context (which is /i/-like), a little more open.
        "tb-palatal-approximant" => {
            own(&mut prior, &[V::TCX, V::TCY, V::TBX, V::TBY, V::TTX, V::TTY, V::TS1, V::TS2, V::TS3]);
            let t = target(ew("prevocalic", "j"), [1.0, 0.2, 0.2, 0.0], "prevocalic /j/");
            let c = Constraints { min_area_cm2: 0.12, min_lip_area_cm2: 0.15, max_lip_area_cm2: None };
            let s = jd3(vt, &format!("tb-palatal-fricative({ctx})"));
            vec![problem(s, format!("tb-palatal-fricative({ctx})"), t, free, prior, c)]
        }
        // /l/: the tongue tip contact of JD3's lateral kept as it is (TTX, TTY, TS3), the tongue
        // body free to go back and up (velarised); onset /l/ to the prevocalic target, the dark
        // coda /l/ to the postvocalic one.
        "tt-alveolar-lateral-clear" | "tt-alveolar-lateral-dark" => {
            own(&mut prior, &[V::TCX, V::TCY, V::TBX, V::TBY, V::TS1, V::TS2, V::HX, V::HY]);
            for k in [V::TTX, V::TTY, V::TS3] {
                free[k] = false;
            }
            let t = if base.ends_with("clear") {
                target(ew("prevocalic", "l"), [0.3, 1.0, 0.2, 0.0], "prevocalic /l/")
            } else {
                target(ew("postvocalic", "l"), [0.3, 1.0, 0.2, 0.0], "postvocalic /l/")
            };
            let c = Constraints { min_area_cm2: 0.12, min_lip_area_cm2: 0.15, max_lip_area_cm2: None };
            let s = jd3(vt, &format!("tt-alveolar-lateral({ctx})"));
            vec![problem(s, format!("tt-alveolar-lateral({ctx})"), t, free, prior, c)]
        }
        _ => panic!("no consonant {base}"),
    }
}

/// The specs of the new consonants, (a), (i), (u) of each (the men's: the Ultron speaker file
/// takes these shapes as they are).
pub fn consonant_specs(vt: &V) -> Vec<ShapeSpec> {
    let mut specs = Vec::new();
    for (base, _, _) in CONSONANTS {
        for ctx in CONTEXTS {
            specs.push(ShapeSpec {
                name: format!("{base}({ctx})"),
                is_vowel: false,
                problems: consonant_problems(vt, base, ctx),
            });
        }
    }
    specs
}

/// Every new shape's spec for the average man, vowels first.
pub fn all_specs(vt: &V) -> Vec<ShapeSpec> {
    all_specs_for(vt, Fit::Men)
}

/// The specs of the shapes a fit makes, vowels first: all of them for the men; for Ultron the
/// vowels, with the tube `vt` as long as the character's. Ultron's consonants are the men's
/// shapes as they are (speaker/tract.speaker's): they are built on JD3's own /a i u/, not on
/// the English vowels, and are spoken through the longer throat as before.
pub fn all_specs_for(vt: &V, fit: Fit) -> Vec<ShapeSpec> {
    let mut s = vowel_specs_for(vt, fit);
    if fit == Fit::Men {
        s.extend(consonant_specs(vt));
    }
    s
}

/// The names of every new shape in the order of a speaker file: the vowels, then the consonants'
/// three variants.
pub fn new_shape_names() -> Vec<String> {
    let mut names: Vec<String> = VOWELS.iter().map(|v| format!("en-{v}")).collect();
    for (base, _, _) in CONSONANTS {
        for c in CONTEXTS {
            names.push(format!("{base}({c})"));
        }
    }
    names
}
