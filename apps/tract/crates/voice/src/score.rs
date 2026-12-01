//! The English gestural score: timed phones (`crates/english` symbols, as prosody times them)
//! to a VocalTractLab `GesturalScore` with all its tiers.
//!
//! Modelled on VTL's own `GesturalScore::create_from_segment_sequence` (German SAMPA), whose
//! timing rules are kept where they are not about German, with the English phones of SHAPES.md:
//!
//! - **Vowels** (VTL): a gesture on the vowel tier from the end of the previous vowel gesture to
//!   20 ms before the vowel's end, so the tract moves to the next vowel through the consonants
//!   before it. Diphthongs are two gestures, the first ending `lag` after the diphthong's start
//!   (VTL: 0 ms up to 130 ms, then up to 70 ms more); a sung diphthong holds its first vowel and
//!   glides at the end of the note. ER and AXR are one vowel (en-ER); the syllabic EN and EL
//!   put en-AX on the vowel tier. The tier ends with en-AX (VTL: schwa).
//! - **Fricatives** (VTL): the oral gesture from 72 ms (voiced 77 ms) before the segment to
//!   47 ms before its end, and here at least 80 ms long (English DH and V of 35-50 ms did not
//!   reach their constriction); the glottal gesture (voiceless-fricative, voiced-fricative) the
//!   segment's length, 57 ms early, 30 ms longer before a voiceless stop. A voiceless fricative
//!   before a pause keeps its glottis open to the end.
//! - **Stops** (VTL): a closing gesture whose closure starts at the segment's start and ends a
//!   voice onset time (VOT) before its end, found by searching the gesture's boundaries
//!   ([`add_closing_gesture`], VTL's search done by bisection). English: aspiration only where
//!   `english` marks it (P_h T_h K_h: VTL's VOTs 47/50/70 ms and its glottal gesture to 40 ms
//!   before the end); unaspirated P T K (after /s/, unstressed onsets, codas) a short VOT and a
//!   glottal gesture that ends at the release, so the voice comes back at once; B D G
//!   voiced-plosive (VTL's VOTs), and no final devoicing: a final voiced stop keeps the
//!   voiced-plosive glottis. Homorganic nasal and lateral release as VTL. T and D are
//!   postalveolar next to SH ZH CH JH and before R.
//!   Not VTL's (LISTEN.md, the consonant round): **the voice bar**. B D G (JH) after anything
//!   but a pause close with the glottal shape [`VOICED_CLOSURE`], the voice as it is without its
//!   chink, from 40 ms before the closure to 70 ms before the release: with the chink (0.1 cm²
//!   in VTL's "voiced-plosive" and in Ultron's voice) the mouth is at the lung pressure 5 ms
//!   after the closure and the folds stop; without it the walls take the pulses up and the
//!   voice goes on through the closure. Switches that are off, each for a fault that was
//!   measured: a burst above 2 kHz for T and D (`t_burst_s`), no release before another stop
//!   (`stop_overlap_s`), the aspirated stops' timing and breath (`aspiration_in_vowel`,
//!   `aspirated_glottal_s`, `aspiration_db`).
//! - **Affricates**: split as VTL does (the stop CH 33%, JH 40%), but the postalveolar fricative
//!   follows the closing gesture at once and holds to 30 ms before the end (with VTL's fricative
//!   timing nothing of it was left after a short English closure), one glottal opening for CH.
//! - **Nasals** (VTL): the closure the segment's length and a velic opening gesture searched by
//!   `add_velic_opening_gesture`, with VTL's neighbour rules. EN is a syllabic N.
//! - **Approximants** (new classes, no closure): R (tt-postalveolar-approximant), W
//!   (ll-labial-approximant), Y (tb-palatal-approximant), L (clear, onset), LX and EL (dark,
//!   coda and syllabic): one gesture on their tier, shifted early as VTL shifts its lateral, from
//!   85 ms before the start (VTL 65) to 55 ms before the end. R also puts en-ER on the vowel tier:
//!   a consonant that overlaps another controls only its own articulator, so the bunched tongue
//!   of /ɹ/ was averaged away in clusters (F3 stayed near 2100 Hz in "breeze"; LISTEN.md).
//! - **The flap** DX: a short tongue tip closing gesture (closure about 20 ms, VTL's shortest)
//!   in the middle of the segment, voiced throughout (modal).
//! - **The glottal stop** Q (VTL "?"): the "stop" glottal shape, 60 ms early. Before EN (button)
//!   the tongue tip closes with it.
//! - **HH** (VTL "h"): the "h" glottal shape, 60 ms early; the tract is the next vowel's.
//! - **After a pause** (VTL's first segment): a consonant is in place before the voice starts
//!   (from the start of the score, or 80 ms before it), not closed while the voice already runs.
//! - **Lung pressure** (VTL): per breath group (phones without a pause), 0 until 20 ms (a stop
//!   first: 50 ms) before the first phone, then the speaking pressure, falling from 60 ms before
//!   the end of the last phone (VTL: 120 ms, which took the voice off phrase-final phones) back
//!   to 0. The render scales it with the loudness track.
//! - **F0**: one flat gesture; the render replaces F0 frame by frame with prosody's track.
//! - **Glottal shape**: modal throughout, the consonants' gestures put over it.
//!
//! The order is VTL's: pressure, glottis, vowels, fricatives (and here the approximants, /h/
//! and the glottal stop), then the stops, nasals and the flap, whose closure search sees the
//! rest of the score. Times are in seconds from the start of the score. Every setting is in
//! [`ScoreOptions`] (the defaults are the ones LISTEN.md ends with).

use english::{Position, Stress, Sym};
use vtl::gestural_score::{GesturalScore, Gesture, GestureType, DEFAULT_TIME_CONSTANT_S, MIN_GESTURE_DURATION_MS};

use GestureType::*;

const MIN_DUR_S: f64 = MIN_GESTURE_DURATION_MS as f64 * 0.001;
const TAU: f64 = DEFAULT_TIME_CONSTANT_S;

/// A phone placed in the score.
#[derive(Clone, Debug, PartialEq)]
pub struct ScorePhone {
    pub sym: Sym,
    pub stress: Stress,
    pub position: Position,
    /// Index of its word (phones of one word share it).
    pub word: usize,
    pub sung: bool,
    pub begin_s: f64,
    pub end_s: f64,
}

/// The settings of the score. The defaults are VTL's where VTL has one.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreOptions {
    /// Lung pressure while speaking, dPa (VTL: 8000).
    pub lung_pressure_dpa: f64,
    /// The pressure starts to fall this long before the end of a breath group's last phone
    /// (VTL: 120 ms).
    pub final_fall_s: f64,
    /// A gap between phones at least this long is a pause (the pressure falls and rises).
    pub pause_s: f64,
    /// Vowel gestures end this long before the vowel (VTL: 20 ms).
    pub vowel_lead_s: f64,
    /// Approximant gestures: from `approx_lead_s + approx_extra_s` before the segment's start
    /// to `approx_lead_s` before its end (VTL's lateral: 55 and 10 ms).
    pub approx_lead_s: f64,
    pub approx_extra_s: f64,
    /// Speech diphthongs: the first gesture ends after `max(VTL's lag, share * duration)`.
    pub diphthong_first_share: f64,
    /// Sung diphthongs: the glide takes the last `sung_glide_s` of the vowel.
    pub sung_glide_s: f64,
    /// Voice onset times of the aspirated stops P_h, T_h, K_h (Klatt 1975: 47, 65, 70 ms;
    /// VTL's German p t k: 47, 50, 70).
    pub vot_aspirated_s: [f64; 3],
    /// Unaspirated voiceless stops before a vowel (after /s/: Klatt's 12, 23, 30 ms).
    pub vot_unaspirated_s: [f64; 3],
    /// Voiced stops B D G (VTL: 11, 17, 27 ms).
    pub vot_voiced_s: [f64; 3],
    /// An unaspirated stop's glottal gesture ends this long after the release (aspirated: VTL's
    /// 40 ms before the end of the segment).
    pub unaspirated_glottal_s: f64,
    /// The flap's closure, s.
    pub flap_closure_s: f64,
    /// A voiceless fricative before a pause keeps the glottis open this long after the end.
    pub final_fricative_open_s: f64,
    /// A consonant after a pause is in place this long before its segment, so the voice starts
    /// on it, not on an open tract (VTL starts the first segment's gestures at t = 0). 0 is off.
    pub pause_onset_s: f64,
    /// Voiced stops: a small velic leak (VO, cm²) during the closure keeps air flowing, so the
    /// voice goes on into the closure (a voice bar). 0 is off.
    pub voiced_leak_vo: f64,
    /// How fast the lips (LP LD), the tongue tip (TTX TTY TBX TBY TS3) and the tongue body (TCX
    /// TCY TS2) move, as JD3's velocity factors (the time constants are divided by them; JD3: 1).
    pub lip_speed: f64,
    pub tip_speed: f64,
    pub body_speed: f64,
    /// Affricates: the fricative gesture follows the closing gesture at once and lasts to
    /// `affricate_fric_lead_s` before the end, with one glottal opening for CH (VTL's split
    /// with the fricative's usual timing leaves no fricative gesture after a short closure).
    pub affricate_release: bool,
    pub affricate_fric_lead_s: f64,
    /// A fricative's oral gesture is at least this long (its start moved earlier), so a short
    /// fricative (DH, V: 35-50 ms) still reaches its constriction. 0 is off (VTL).
    pub fric_min_s: f64,
    /// R's gesture on the tongue body tier instead of the tongue tip's: a consonant controls
    /// only its own articulator when it overlaps another, and /ɹ/ is made with the tongue body
    /// (bunched) as much as with the tip, so on the tip tier it is lost in clusters (br, tr).
    pub r_on_body: bool,
    /// The time constant of the approximants' gestures (VTL's default 12 ms).
    pub approx_tau_s: f64,
    /// R puts en-ER on the vowel tier as well as its consonant gesture.
    pub r_vowel: bool,
    /// LX (dark /l/ in a coda) puts en-UH on the vowel tier.
    pub dark_l_vowel: bool,
    /// Aspirated stops release at the end of their segment and aspirate into the next (Klatt's
    /// timing) instead of releasing a VOT before it (VTL's).
    pub aspiration_in_vowel: bool,
    /// Voiced stops B D G JH: the glottis of their closure is the shape [`VOICED_CLOSURE`]
    /// (made here from VTL's "voiced-plosive") instead of "voiced-plosive" itself, whose chink
    /// of 0.1 cm² lets the mouth fill to the lung pressure within 5 ms of the closure, so the
    /// folds stop and the closure is silent. Without the chink only the pulses fill the mouth
    /// and the walls take them up: the voice goes on through the closure (a voice bar).
    pub voice_bar: bool,
    /// The chink (CA, cm²) of that shape. Below 0 is a virtual target, as VTL's "stop" shape
    /// has one: the chink is shut sooner and stays shut longer after the gesture.
    pub voice_bar_ca: f64,
    /// The folds' rest displacement at the vocal processes (XB, and XT as much above it as in
    /// "voiced-plosive"), cm; NaN keeps VTL's 0.0102.
    pub voice_bar_xb: f64,
    /// The gesture starts this long before the closure after a voiced sound (the glottal
    /// parameters move slowly: half way after about 50 ms) ...
    pub voice_bar_lead_s: f64,
    /// ... and ends this long after the release.
    pub voice_bar_hold_s: f64,
    /// The shape is made from "modal" (the voice as the character has it: only the chink
    /// changes) instead of from VTL's "voiced-plosive" (JD3's folds: for Ultron a louder and
    /// brighter voice in and right after every /b d g/).
    pub voice_bar_modal: bool,
    /// Also in a stop that follows a pause (voiced all through its closure, 80 ms and more).
    pub voice_bar_after_pause: bool,
    /// A vowel after a pause starts with the folds together (the glottal shape "stop" until
    /// `vowel_attack_release_s` before the vowel, the lung pressure up `vowel_attack_pressure_s`
    /// before it): a hard attack, as English has it at the start of a phrase. Without it the
    /// vowel fades in on a breath while the pressure rises ("A dog" was heard "The dog").
    pub vowel_attack: bool,
    pub vowel_attack_release_s: f64,
    pub vowel_attack_pressure_s: f64,
    /// R's en-ER on the vowel tier ends this long before the end of the R (the next vowel's
    /// gesture starts there).
    pub r_vowel_lead_s: f64,
    /// L after another tongue tip consonant (D, T, N, S, Z ...: "said lip", "slip") puts en-UH
    /// on the vowel tier up to `l_vowel_end_s` after the start of the L. Two gestures of one
    /// tier cannot overlap, so the L's own gesture starts only when the consonant before it
    /// lets go, and its drawn-back tongue body (F2 near 1000 Hz) came 60 ms late: F2 stayed
    /// above 1300 Hz. The back vowel under the consonant before brings the body there in time.
    pub l_vowel: bool,
    pub l_vowel_end_s: f64,
    /// An approximant on the tongue tip tier (L, R) after another consonant of that tier ends
    /// its gesture this long before its segment's end, not `approx_lead_s`: its gesture cannot
    /// start before the other's ends, so with the usual early end only 50 ms of it are left
    /// ("said lip": the L's shape was never reached). Negative: `approx_lead_s` as everywhere.
    pub approx_lead_after_tip_s: f64,
    /// R after a vowel and not before one (the coda: "car", "dark", "short") starts this much
    /// earlier still, its gesture and its en-ER on the vowel tier (the vowel before it gives
    /// way that much sooner, but keeps at least half of its length): American English colours
    /// the vowel before a coda /ɹ/ from its middle on, and with the onset's timing F3 was only
    /// down to 1850-2000 Hz when the R ended.
    pub r_coda_extra_s: f64,
    /// ... and its gesture ends this long before its segment's end, not `approx_lead_s` (which
    /// lets an onset's vowel start in time; in a coda nothing waits for it, and in "dark" the
    /// R's gesture ended as its segment began). Negative: `approx_lead_s`.
    pub r_coda_lead_s: f64,
    /// The strength of the breath noise at the glottis (AS, dB) while an aspirated stop's
    /// glottis is open: the shape [`ASPIRATED`], made here from VTL's "voiceless-plosive". 0 dB
    /// is the model's maximum, "aspiration for voiceless plosives" in VTL's own words, but
    /// every glottal shape of JD3 has -10: German /p t k/. Against the clone's "pot", Tract's
    /// aspiration was 25 dB too weak above 2 kHz. NaN: "voiceless-plosive" as it is.
    pub aspiration_db: f64,
    /// The same for /h/ (the shape [`ASPIRATE`] from VTL's "h"). NaN: "h" as it is.
    pub h_db: f64,
    /// T and D let go through the alveolar fricative's shape: a fricative gesture this long
    /// right after the closing gesture. VTL's noise source at the teeth is a plosive's (below
    /// 1.5 kHz) or a fricative's (to 5 kHz) by how far the tongue's sides are raised (TS3: 0 in
    /// the closure's shape, 1 in the fricative's), so the burst of its /t/ is dull: nothing
    /// above 2 kHz at the release, where an English /t/ has most of its burst ("tip" was heard
    /// "beep"). 0 is off. Before a vowel, a pause or an approximant of the same word, and not for the flap
    /// or the affricates.
    pub t_burst_s: f64,
    /// It starts this long before the release (the tongue lags its gestures), not before the
    /// closing gesture has ended.
    pub t_burst_before_s: f64,
    /// ... for T_h, T and D each (0 or 1).
    pub t_burst_for: [f64; 3],
    /// The onset /l/ is JD3's own lateral (German: the tongue body forward, F2 1450-1900 Hz)
    /// instead of the fitted clear one (F2 1000 Hz in every context).
    pub l_jd3: bool,
    /// A breath group that ends in a fricative: the lung pressure falls this long before its
    /// end, not `final_fall_s` (a fricative's noise goes with the third power of the flow, so
    /// under a falling pressure a short final /z/ or /s/, a plural, was hardly there).
    /// Negative: `final_fall_s`.
    pub final_fall_fric_s: f64,
    /// A fricative before a pause is held this much longer than its segment (its gesture, its
    /// glottis and the lung pressure), into the pause: the plural /z/ after a nasal or a stop
    /// of the same articulator has 60 ms, and its gesture cannot start before the other's ends,
    /// so the constriction was there for 30 ms under a falling pressure ("lemons": "lemon").
    pub final_fric_hold_s: f64,
    /// A voiced fricative before a pause opens its glottis as a voiceless one from this share
    /// of its segment on (English devoices a final /z/); 1 or more: voiced to the end.
    pub final_fric_devoice_at: f64,
    /// An aspirated stop's glottal gesture ends this long after the release. VTL's ends 40 ms
    /// before the end of the segment, which for its German segments is well after the release;
    /// with English durations it is 7 to 30 ms after it, the folds are back together 25 ms
    /// after the release and the voice starts there: the voice onset time of a /b/. NaN: VTL's.
    pub aspirated_glottal_s: f64,
    /// A stop before another stop or a nasal made elsewhere in the mouth ("said pat", "big
    /// dogs", "kept") keeps its closure until this long after its segment, when the next
    /// closure is made: it is not released into the open, as English does not. VTL's builder
    /// (German) releases it a VOT before its end, which puts a small burst of the first stop
    /// before the second ("said pat" was heard "said that"). Negative: VTL's.
    pub stop_overlap_s: f64,
}

/// The glottal shape of an aspirated stop (see [`ScoreOptions::aspiration_db`]).
pub const ASPIRATED: &str = "aspirated-plosive";
/// The glottal shape of /h/ (see [`ScoreOptions::h_db`]).
pub const ASPIRATE: &str = "aspirate";

/// The glottal shape of a voiced stop's closure (see [`ScoreOptions::voice_bar`]).
pub const VOICED_CLOSURE: &str = "voiced-closure";

impl Default for ScoreOptions {
    fn default() -> Self {
        ScoreOptions {
            lung_pressure_dpa: 8000.0,
            final_fall_s: 0.060,
            pause_s: 0.080,
            vowel_lead_s: 0.020,
            approx_lead_s: 0.055,
            approx_extra_s: 0.030,
            diphthong_first_share: 0.0,
            sung_glide_s: 0.150,
            vot_aspirated_s: [0.047, 0.050, 0.070],
            vot_unaspirated_s: [0.012, 0.023, 0.030],
            vot_voiced_s: [0.011, 0.017, 0.027],
            unaspirated_glottal_s: 0.0,
            flap_closure_s: 0.020,
            final_fricative_open_s: 0.050,
            pause_onset_s: 0.080,
            voiced_leak_vo: 0.0,
            lip_speed: 1.0,
            tip_speed: 1.0,
            body_speed: 1.0,
            affricate_release: true,
            affricate_fric_lead_s: 0.030,
            fric_min_s: 0.080,
            r_on_body: false,
            approx_tau_s: TAU,
            r_vowel: true,
            dark_l_vowel: false,
            aspiration_in_vowel: false,
            voice_bar: true,
            voice_bar_ca: -0.25,
            voice_bar_xb: f64::NAN,
            voice_bar_lead_s: 0.040,
            voice_bar_hold_s: -0.070,
            voice_bar_modal: true,
            voice_bar_after_pause: false,
            vowel_attack: false,
            vowel_attack_release_s: 0.060,
            vowel_attack_pressure_s: 0.050,
            r_vowel_lead_s: 0.020,
            l_vowel: false,
            l_vowel_end_s: 0.0,
            approx_lead_after_tip_s: -1.0,
            r_coda_extra_s: 0.0,
            r_coda_lead_s: -1.0,
            aspiration_db: f64::NAN,
            h_db: f64::NAN,
            t_burst_s: 0.0,
            t_burst_before_s: 0.030,
            t_burst_for: [1.0, 1.0, 1.0],
            l_jd3: false,
            final_fall_fric_s: -1.0,
            final_fric_hold_s: 0.0,
            final_fric_devoice_at: 1.0,
            aspirated_glottal_s: f64::NAN,
            stop_overlap_s: -1.0,
        }
    }
}

impl ScoreOptions {
    /// Sets a setting by its field name (for experiments): `final_fall_s=0.1`,
    /// `vot_aspirated_s=0.047,0.055,0.07`.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let nums: Vec<f64> = value
            .split(',')
            .map(|v| v.trim().parse::<f64>().map_err(|_| format!("{key}: {value} is not a number")))
            .collect::<Result<_, _>>()?;
        let one = || if nums.len() == 1 { Ok(nums[0]) } else { Err(format!("{key} takes one number")) };
        let three = || {
            if nums.len() == 3 {
                Ok([nums[0], nums[1], nums[2]])
            } else {
                Err(format!("{key} takes three numbers (labial, alveolar, velar)"))
            }
        };
        match key {
            "lung_pressure_dpa" => self.lung_pressure_dpa = one()?,
            "final_fall_s" => self.final_fall_s = one()?,
            "pause_s" => self.pause_s = one()?,
            "vowel_lead_s" => self.vowel_lead_s = one()?,
            "approx_lead_s" => self.approx_lead_s = one()?,
            "approx_extra_s" => self.approx_extra_s = one()?,
            "diphthong_first_share" => self.diphthong_first_share = one()?,
            "sung_glide_s" => self.sung_glide_s = one()?,
            "vot_aspirated_s" => self.vot_aspirated_s = three()?,
            "vot_unaspirated_s" => self.vot_unaspirated_s = three()?,
            "vot_voiced_s" => self.vot_voiced_s = three()?,
            "unaspirated_glottal_s" => self.unaspirated_glottal_s = one()?,
            "flap_closure_s" => self.flap_closure_s = one()?,
            "final_fricative_open_s" => self.final_fricative_open_s = one()?,
            "pause_onset_s" => self.pause_onset_s = one()?,
            "voiced_leak_vo" => self.voiced_leak_vo = one()?,
            "lip_speed" => self.lip_speed = one()?,
            "tip_speed" => self.tip_speed = one()?,
            "body_speed" => self.body_speed = one()?,
            "affricate_release" => self.affricate_release = one()? != 0.0,
            "affricate_fric_lead_s" => self.affricate_fric_lead_s = one()?,
            "fric_min_s" => self.fric_min_s = one()?,
            "r_on_body" => self.r_on_body = one()? != 0.0,
            "approx_tau_s" => self.approx_tau_s = one()?,
            "r_vowel" => self.r_vowel = one()? != 0.0,
            "dark_l_vowel" => self.dark_l_vowel = one()? != 0.0,
            "aspiration_in_vowel" => self.aspiration_in_vowel = one()? != 0.0,
            "voice_bar" => self.voice_bar = one()? != 0.0,
            "voice_bar_ca" => self.voice_bar_ca = one()?,
            "voice_bar_xb" => self.voice_bar_xb = one()?,
            "voice_bar_lead_s" => self.voice_bar_lead_s = one()?,
            "voice_bar_hold_s" => self.voice_bar_hold_s = one()?,
            "voice_bar_modal" => self.voice_bar_modal = one()? != 0.0,
            "voice_bar_after_pause" => self.voice_bar_after_pause = one()? != 0.0,
            "vowel_attack" => self.vowel_attack = one()? != 0.0,
            "vowel_attack_release_s" => self.vowel_attack_release_s = one()?,
            "vowel_attack_pressure_s" => self.vowel_attack_pressure_s = one()?,
            "r_vowel_lead_s" => self.r_vowel_lead_s = one()?,
            "l_vowel" => self.l_vowel = one()? != 0.0,
            "l_vowel_end_s" => self.l_vowel_end_s = one()?,
            "approx_lead_after_tip_s" => self.approx_lead_after_tip_s = one()?,
            "r_coda_extra_s" => self.r_coda_extra_s = one()?,
            "r_coda_lead_s" => self.r_coda_lead_s = one()?,
            "aspiration_db" => self.aspiration_db = one()?,
            "h_db" => self.h_db = one()?,
            "t_burst_s" => self.t_burst_s = one()?,
            "t_burst_before_s" => self.t_burst_before_s = one()?,
            "t_burst_for" => self.t_burst_for = three()?,
            "l_jd3" => self.l_jd3 = one()? != 0.0,
            "final_fall_fric_s" => self.final_fall_fric_s = one()?,
            "final_fric_hold_s" => self.final_fric_hold_s = one()?,
            "final_fric_devoice_at" => self.final_fric_devoice_at = one()?,
            "aspirated_glottal_s" => self.aspirated_glottal_s = one()?,
            "stop_overlap_s" => self.stop_overlap_s = one()?,
            _ => return Err(format!("no score setting {key}")),
        }
        Ok(())
    }
}

/// Sets the articulators' velocity factors of the vocal tract (both directions) from the
/// options; the score's curves (calc_curves) use them, the closure searches included.
pub fn apply_speeds(vt: &mut vtl::vocal_tract::VocalTract, opts: &ScoreOptions) {
    use vtl::vocal_tract::VocalTract as V;
    let groups: [(&[usize], f64); 3] = [
        (&[V::LP, V::LD], opts.lip_speed),
        (&[V::TTX, V::TTY, V::TBX, V::TBY, V::TS3], opts.tip_speed),
        (&[V::TCX, V::TCY, V::TS2], opts.body_speed),
    ];
    for (params, speed) in groups {
        for &k in params {
            vt.anatomy.positive_velocity_factor[k] = speed;
            vt.anatomy.negative_velocity_factor[k] = speed;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    /// P_h T_h K_h.
    Aspirated,
    /// Voiceless, unaspirated.
    Plain,
    Voiced,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Vowel(&'static str),
    Diphthong(&'static str, &'static str),
    /// `place`: 0 labial, 1 alveolar, 2 velar (for the VOT tables).
    Stop { tier: GestureType, closure: &'static str, release: Release, place: usize },
    Fricative { tier: GestureType, shape: &'static str, voiced: bool },
    Aspirate,
    Nasal { tier: GestureType, closure: &'static str },
    Approximant { tier: GestureType, shape: &'static str },
    Flap,
    GlottalStop,
}

#[derive(Clone, Debug)]
struct Seg {
    class: Class,
    /// The phone it comes from (an affricate gives two segments of one symbol).
    sym: Sym,
    /// The first (stop) part of an affricate.
    affricate_stop: bool,
    /// The second (fricative) part of an affricate.
    affricate_fric: bool,
    syllabic: bool,
    begin: f64,
    end: f64,
    sung: bool,
    /// Index of its word.
    word: usize,
    /// A pause (or the start of the score) right before it / right after it.
    after_pause: bool,
    before_pause: bool,
}

impl Seg {
    fn dur(&self) -> f64 {
        self.end - self.begin
    }
    fn is_vowel_like(&self) -> bool {
        matches!(self.class, Class::Vowel(_) | Class::Diphthong(..)) || self.syllabic
    }
    /// VTL's is_plosive: the stops and the glottal stop.
    fn is_plosive(&self) -> bool {
        matches!(self.class, Class::Stop { .. } | Class::GlottalStop)
    }
    /// VTL's is_fricative: the fricatives and /h/.
    fn is_fricative(&self) -> bool {
        matches!(self.class, Class::Fricative { .. } | Class::Aspirate)
    }
    fn is_voiced_fricative(&self) -> bool {
        matches!(self.class, Class::Fricative { voiced: true, .. })
    }
    fn is_voiceless_stop(&self) -> bool {
        matches!(self.class, Class::Stop { release: Release::Aspirated | Release::Plain, .. })
    }
    fn is_lateral(&self) -> bool {
        matches!(self.sym, Sym::L | Sym::LX | Sym::EL)
    }
    /// A consonant whose gesture is on the tongue tip tier.
    fn on_tongue_tip(&self) -> bool {
        match self.class {
            Class::Stop { tier, .. } | Class::Fricative { tier, .. } | Class::Nasal { tier, .. } | Class::Approximant { tier, .. } => {
                tier == TongueTipGesture
            }
            Class::Flap => true,
            _ => false,
        }
    }
}

/// The vowel shape(s) of a vowel symbol.
fn vowel_class(sym: Sym) -> Option<Class> {
    use Sym::*;
    Some(match sym {
        IY => Class::Vowel("en-IY"),
        IH => Class::Vowel("en-IH"),
        EH => Class::Vowel("en-EH"),
        AE => Class::Vowel("en-AE"),
        AA => Class::Vowel("en-AA"),
        AO => Class::Vowel("en-AO"),
        UH => Class::Vowel("en-UH"),
        UW => Class::Vowel("en-UW"),
        AH => Class::Vowel("en-AH"),
        AX => Class::Vowel("en-AX"),
        ER | AXR => Class::Vowel("en-ER"),
        EY => Class::Diphthong("en-EY1", "en-EY2"),
        OW => Class::Diphthong("en-OW1", "en-OW2"),
        AY => Class::Diphthong("en-AY1", "en-AY2"),
        AW => Class::Diphthong("en-AW1", "en-AW2"),
        OY => Class::Diphthong("en-OY1", "en-OY2"),
        _ => return None,
    })
}

const ALVEOLAR_CLOSURE: &str = "tt-alveolar-closure";
const POSTALVEOLAR_CLOSURE: &str = "tt-postalveolar-closure";
const POSTALVEOLAR_FRICATIVE: &str = "tt-postalveolar-fricative";

/// The segments of the phones: classes, affricates split, pauses marked.
fn segments(phones: &[ScorePhone], opts: &ScoreOptions) -> Vec<Seg> {
    use Sym::*;
    // T, D, N, DX next to a postalveolar (up to three phones away in a consonant cluster, as
    // VTL), and T, D before R: postalveolar.
    let n = phones.len();
    let mut post = vec![false; n];
    let is_post = |s: Sym| matches!(s, SH | ZH | CH | JH);
    let alveolar = |s: Sym| matches!(s, T | Tasp | D | N | DX | S | Z);
    for i in 0..n {
        if is_post(phones[i].sym) {
            for k in 1..=3 {
                if i >= k && alveolar(phones[i - k].sym) && contiguous(phones, i - k, i) {
                    post[i - k] = true;
                } else {
                    break;
                }
            }
            for k in 1..=3 {
                if i + k < n && alveolar(phones[i + k].sym) && contiguous(phones, i, i + k) {
                    post[i + k] = true;
                } else {
                    break;
                }
            }
        }
        if phones[i].sym == R && i > 0 && matches!(phones[i - 1].sym, T | Tasp | D) && contiguous(phones, i - 1, i) {
            post[i - 1] = true;
        }
    }

    let mut segs: Vec<Seg> = Vec::with_capacity(n + 4);
    for (i, p) in phones.iter().enumerate() {
        let after_pause = i == 0 || p.begin_s - phones[i - 1].end_s >= opts.pause_s;
        let before_pause = i + 1 == n || phones[i + 1].begin_s - p.end_s >= opts.pause_s;
        let mk = |class: Class, begin: f64, end: f64| Seg {
            class,
            sym: p.sym,
            affricate_stop: false,
            affricate_fric: false,
            syllabic: matches!(p.sym, EL | EN),
            begin,
            end,
            sung: p.sung,
            word: p.word,
            after_pause,
            before_pause,
        };
        let alv = if post[i] { POSTALVEOLAR_CLOSURE } else { ALVEOLAR_CLOSURE };
        let stop = |tier, closure, release, place| Class::Stop { tier, closure, release, place };
        let fric = |tier, shape, voiced| Class::Fricative { tier, shape, voiced };
        let (b, e) = (p.begin_s, p.end_s);
        if let Some(c) = vowel_class(p.sym) {
            segs.push(mk(c, b, e));
            continue;
        }
        match p.sym {
            CH | JH => {
                // VTL: the stop's share of the affricate, from Peter Birkholz's recordings.
                let (ratio, release, voiced) =
                    if p.sym == CH { (0.33, Release::Plain, false) } else { (0.40, Release::Voiced, true) };
                let m = b + ratio * (e - b);
                let mut s = mk(stop(TongueTipGesture, POSTALVEOLAR_CLOSURE, release, 1), b, m);
                s.affricate_stop = true;
                s.before_pause = false;
                segs.push(s);
                let mut f = mk(fric(TongueTipGesture, POSTALVEOLAR_FRICATIVE, voiced), m, e);
                f.after_pause = false;
                f.affricate_fric = opts.affricate_release;
                segs.push(f);
            }
            _ => {
                let class = match p.sym {
                    P => stop(LipGesture, "ll-labial-closure", Release::Plain, 0),
                    Pasp => stop(LipGesture, "ll-labial-closure", Release::Aspirated, 0),
                    B => stop(LipGesture, "ll-labial-closure", Release::Voiced, 0),
                    T => stop(TongueTipGesture, alv, Release::Plain, 1),
                    Tasp => stop(TongueTipGesture, alv, Release::Aspirated, 1),
                    D => stop(TongueTipGesture, alv, Release::Voiced, 1),
                    K => stop(TongueBodyGesture, "tb-velar-closure", Release::Plain, 2),
                    Kasp => stop(TongueBodyGesture, "tb-velar-closure", Release::Aspirated, 2),
                    G => stop(TongueBodyGesture, "tb-velar-closure", Release::Voiced, 2),
                    F => fric(LipGesture, "ll-dental-fricative", false),
                    V => fric(LipGesture, "ll-dental-fricative", true),
                    TH => fric(TongueTipGesture, "tt-dental-fricative", false),
                    DH => fric(TongueTipGesture, "tt-dental-fricative", true),
                    S => fric(TongueTipGesture, "tt-alveolar-fricative", false),
                    Z => fric(TongueTipGesture, "tt-alveolar-fricative", true),
                    SH => fric(TongueTipGesture, POSTALVEOLAR_FRICATIVE, false),
                    ZH => fric(TongueTipGesture, POSTALVEOLAR_FRICATIVE, true),
                    HH => Class::Aspirate,
                    M => Class::Nasal { tier: LipGesture, closure: "ll-labial-closure" },
                    N | EN => Class::Nasal { tier: TongueTipGesture, closure: alv },
                    NG => Class::Nasal { tier: TongueBodyGesture, closure: "tb-velar-closure" },
                    L => Class::Approximant {
                        tier: TongueTipGesture,
                        shape: if opts.l_jd3 { "tt-alveolar-lateral" } else { "tt-alveolar-lateral-clear" },
                    },
                    LX | EL => Class::Approximant { tier: TongueTipGesture, shape: "tt-alveolar-lateral-dark" },
                    R => Class::Approximant {
                        tier: if opts.r_on_body { TongueBodyGesture } else { TongueTipGesture },
                        shape: "tt-postalveolar-approximant",
                    },
                    W => Class::Approximant { tier: LipGesture, shape: "ll-labial-approximant" },
                    Y => Class::Approximant { tier: TongueBodyGesture, shape: "tb-palatal-approximant" },
                    DX => Class::Flap,
                    Q => Class::GlottalStop,
                    _ => unreachable!("{:?} is a vowel", p.sym),
                };
                segs.push(mk(class, b, e));
            }
        }
    }
    segs
}

/// Segment i is an R in a coda: right after a vowel, and not before one.
fn coda_r(segs: &[Seg], i: usize) -> bool {
    let Some(s) = segs.get(i) else {
        return false;
    };
    s.sym == Sym::R
        && matches!(s.class, Class::Approximant { .. })
        && i > 0
        && !s.after_pause
        && matches!(segs[i - 1].class, Class::Vowel(_) | Class::Diphthong(..))
        && !(!s.before_pause && segs.get(i + 1).is_some_and(|n| n.is_vowel_like()))
}

/// Phones i < j follow each other without a pause between.
fn contiguous(phones: &[ScorePhone], i: usize, j: usize) -> bool {
    (i..j).all(|k| phones[k + 1].begin_s - phones[k].end_s < 0.001)
}

fn gesture(duration_s: f64, d_val: f64, s_val: &str, tau_s: f64) -> Gesture {
    Gesture { duration_s, d_val, slope: 0.0, s_val: s_val.to_string(), tau_s, neutral: false }
}

/// Makes the glottal shape [`VOICED_CLOSURE`] in the score's glottis model (a copy, the
/// render's own): VTL's "voiced-plosive" with the chink and the rest displacement of the
/// options. False when the model has no such shape or parameters (not the geometric glottis).
fn make_voiced_closure_shape(score: &mut GesturalScore, opts: &ScoreOptions) -> bool {
    let base = score.glottis.base_mut();
    let index = |name: &str| base.control_param.iter().position(|p| p.name == name);
    let (Some(ca), Some(xb), Some(xt)) = (index("CA"), index("XB"), index("XT")) else {
        return false;
    };
    let from = if opts.voice_bar_modal { "modal" } else { "voiced-plosive" };
    let Some(mut shape) = base.get_shape(from).cloned() else {
        return false;
    };
    shape.name = VOICED_CLOSURE.to_string();
    shape.control_param[ca] = opts.voice_bar_ca.clamp(base.control_param[ca].min, base.control_param[ca].max);
    if opts.voice_bar_xb.is_finite() {
        let above = shape.control_param[xt] - shape.control_param[xb];
        shape.control_param[xb] = opts.voice_bar_xb.clamp(base.control_param[xb].min, base.control_param[xb].max);
        shape.control_param[xt] = (opts.voice_bar_xb + above).clamp(base.control_param[xt].min, base.control_param[xt].max);
    }
    match base.get_shape_mut(VOICED_CLOSURE) {
        Some(old) => *old = shape,
        None => base.shape.push(shape),
    }
    true
}

/// Makes a glottal shape `name` in the score's glottis model: the shape `from` with the breath
/// noise `as_db`. False when the model has no such shape or parameter.
fn make_noisy_shape(score: &mut GesturalScore, name: &str, from: &str, as_db: f64) -> bool {
    let base = score.glottis.base_mut();
    let Some(k) = base.control_param.iter().position(|p| p.name == "AS") else {
        return false;
    };
    let Some(mut shape) = base.get_shape(from).cloned() else {
        return false;
    };
    shape.name = name.to_string();
    shape.control_param[k] = as_db.clamp(base.control_param[k].min, base.control_param[k].max);
    match base.get_shape_mut(name) {
        Some(old) => *old = shape,
        None => base.shape.push(shape),
    }
    true
}

/// Puts a gesture from begin_s to end_s (begin clamped at 0) into a tier.
fn put(score: &mut GesturalScore, tier: GestureType, name: &str, begin_s: f64, end_s: f64) {
    let begin_s = begin_s.max(0.0);
    if end_s - begin_s < MIN_DUR_S {
        return;
    }
    let mut g = gesture(end_s - begin_s, 0.0, name, TAU);
    score.gestures[tier as usize].put_gesture(&mut g, begin_s);
}

/// Builds the score for the phones (sorted, not overlapping), `duration_s` long (at least to
/// the end of the last phone). The score's earlier gestures are removed.
pub fn build(score: &mut GesturalScore, phones: &[ScorePhone], duration_s: f64, opts: &ScoreOptions) {
    for s in score.gestures.iter_mut() {
        s.clear();
    }
    let duration_s = phones.last().map(|p| p.end_s).unwrap_or(0.0).max(duration_s);
    // F0: a flat placeholder (100 Hz); the render replaces it.
    let f0_st = GesturalScore::get_f0_st(100.0);
    score.gestures[F0Gesture as usize].append_gesture(&gesture(duration_s, f0_st, "", 0.030));
    if phones.is_empty() {
        score.gestures[PressureGesture as usize].append_gesture(&gesture(duration_s, 0.0, "", TAU));
        score.gestures[GlottalShapeGesture as usize].append_gesture(&gesture(duration_s, 0.0, "modal", TAU));
        score.gestures[VowelGesture as usize].append_gesture(&gesture(duration_s, 0.0, "en-AX", TAU));
        return;
    }
    let segs = segments(phones, opts);
    let mut opts = opts.clone();
    opts.voice_bar = opts.voice_bar && make_voiced_closure_shape(score, &opts);
    if !(opts.aspiration_db.is_finite() && make_noisy_shape(score, ASPIRATED, "voiceless-plosive", opts.aspiration_db)) {
        opts.aspiration_db = f64::NAN;
    }
    if !(opts.h_db.is_finite() && make_noisy_shape(score, ASPIRATE, "h", opts.h_db)) {
        opts.h_db = f64::NAN;
    }
    let opts = &opts;
    pressure(score, &segs, duration_s, opts);
    score.gestures[GlottalShapeGesture as usize].append_gesture(&gesture(duration_s, 0.0, "modal", TAU));
    vowels(score, &segs, duration_s, opts);
    continuants(score, &segs, opts);
    closures(score, &segs, opts);
}

/// The lung pressure: a rise before each breath group and a fall at its end.
fn pressure(score: &mut GesturalScore, segs: &[Seg], duration_s: f64, opts: &ScoreOptions) {
    let tier = &mut score.gestures[PressureGesture as usize];
    let mut i = 0;
    while i < segs.len() {
        let mut j = i;
        while !segs[j].before_pause {
            j += 1;
        }
        let first = &segs[i];
        let last = &segs[j];
        let lead_s = if first.is_plosive() {
            0.050
        } else if opts.vowel_attack && first.is_vowel_like() {
            opts.vowel_attack_pressure_s
        } else {
            0.020
        };
        let rise_s = (first.begin - lead_s).max(MIN_DUR_S);
        let fall_s = last.end
            - match last.class {
                Class::Stop { place: 1, release: Release::Aspirated | Release::Plain, .. } => 0.070_f64.min(opts.final_fall_s),
                Class::Stop { place: 0 | 2, release: Release::Aspirated | Release::Plain, .. } => 0.090_f64.min(opts.final_fall_s),
                Class::Fricative { .. } if opts.final_fall_fric_s >= 0.0 => opts.final_fall_fric_s - opts.final_fric_hold_s,
                Class::Fricative { .. } => opts.final_fall_s - opts.final_fric_hold_s,
                _ => opts.final_fall_s,
            };
        let now = tier.get_duration_s();
        if rise_s - now > MIN_DUR_S {
            tier.append_gesture(&gesture(rise_s - now, 0.0, "", TAU));
        }
        let now = tier.get_duration_s();
        if fall_s - now > MIN_DUR_S {
            // VTL: the speaking pressure with a time constant of only 5 ms.
            tier.append_gesture(&gesture(fall_s - now, opts.lung_pressure_dpa, "", 0.005));
        }
        i = j + 1;
    }
    let now = tier.get_duration_s();
    // Back to 0 (VTL: a 170 ms gesture), and silence to the end.
    tier.append_gesture(&gesture((duration_s - now).max(0.170), 0.0, "", TAU));
}

/// The vowel tier.
fn vowels(score: &mut GesturalScore, segs: &[Seg], duration_s: f64, opts: &ScoreOptions) {
    let tier = &mut score.gestures[VowelGesture as usize];
    let append = |tier: &mut vtl::gestural_score::GestureSequence, end_s: f64, name: &str| {
        let d = end_s - tier.get_duration_s();
        if d > MIN_DUR_S {
            tier.append_gesture(&gesture(d, 0.0, name, TAU));
        }
    };
    for (i, s) in segs.iter().enumerate() {
        let mut end = s.end - opts.vowel_lead_s;
        if coda_r(segs, i + 1) && !s.sung {
            end = (end - opts.r_coda_extra_s).max(s.begin + 0.5 * s.dur());
        }
        let after_tip = i > 0 && !s.after_pause && segs[i - 1].on_tongue_tip();
        match s.class {
            Class::Vowel(v) => append(tier, end, v),
            Class::Diphthong(a, b) => {
                let d = s.dur();
                let first_end = if s.sung && d > 2.0 * opts.sung_glide_s {
                    s.end - opts.sung_glide_s
                } else {
                    // VTL: for diphthongs longer than 130 ms the second gesture starts up to
                    // 70 ms later.
                    let lag = (d - 0.130).clamp(0.0, 0.070);
                    s.begin + lag.max(opts.diphthong_first_share * d)
                };
                append(tier, first_end, a);
                append(tier, end, b);
            }
            _ if s.syllabic => append(tier, end, "en-AX"),
            // /ɹ/ also on the vowel tier (en-ER), so the tract stays r-coloured between the
            // overlapping consonants and the next vowel, as VTL's German "6" does.
            Class::Approximant { .. } if s.sym == Sym::R && opts.r_vowel => {
                append(tier, s.end - opts.r_vowel_lead_s, "en-ER")
            }
            Class::Approximant { .. } if s.sym == Sym::L && opts.l_vowel && after_tip => {
                append(tier, s.begin + opts.l_vowel_end_s, "en-UH")
            }
            // Dark /l/ in a coda: a back vowel (en-UH) on the vowel tier, the same way.
            Class::Approximant { .. } if s.sym == Sym::LX && opts.dark_l_vowel => append(tier, end, "en-UH"),
            _ => {}
        }
    }
    append(tier, duration_s, "en-AX");
}

/// When a consonant after a pause must already be in place: the start of the score for the
/// first segment (VTL starts its gestures at t = 0, where the curves begin on their first
/// target), `pause_onset_s` before the segment after a pause inside the score.
fn pause_onset(s: &Seg, i: usize, opts: &ScoreOptions) -> Option<f64> {
    if opts.pause_onset_s <= 0.0 || !s.after_pause {
        None
    } else if i == 0 {
        Some(0.0)
    } else {
        Some(s.begin - opts.pause_onset_s)
    }
}

/// Fricatives, /h/, the glottal stop and the approximants: gestures at fixed offsets.
fn continuants(score: &mut GesturalScore, segs: &[Seg], opts: &ScoreOptions) {
    for (i, s) in segs.iter().enumerate() {
        let next = segs.get(i + 1).filter(|_| !s.before_pause);
        match s.class {
            Class::Fricative { .. } if s.affricate_fric => {} // with its stop, in closures()
            Class::Fricative { tier, shape, voiced } => {
                // VTL: this delay was tuned so that the glottal abduction is the same at the
                // segment's start and end.
                const DELTA_S: f64 = 0.057;
                let mut oral_begin = s.begin - DELTA_S - if voiced { 0.020 } else { 0.015 };
                let hold = if s.before_pause { opts.final_fric_hold_s } else { 0.0 };
                let oral_end = s.end - DELTA_S + 0.010 + hold;
                oral_begin = oral_begin.min(oral_end - opts.fric_min_s);
                let mut glottal_begin = s.begin - DELTA_S;
                if let Some(t) = pause_onset(s, i, opts) {
                    // VTL: the first segment's gestures start at t = 0.
                    oral_begin = oral_begin.min(t - 0.020);
                    glottal_begin = glottal_begin.min(t - 0.020);
                }
                put(score, tier, shape, oral_begin, oral_end);
                let mut glottal_end = s.end - DELTA_S + hold;
                if !voiced && next.is_some_and(|n| n.is_voiceless_stop()) {
                    glottal_end += 0.030;
                }
                if !voiced && s.before_pause {
                    glottal_end = s.end + opts.final_fricative_open_s + hold;
                }
                let name = if voiced { "voiced-fricative" } else { "voiceless-fricative" };
                if voiced && s.before_pause && opts.final_fric_devoice_at < 1.0 {
                    // Voiced first, then the glottis of a voiceless one to past the end.
                    let m = s.begin + opts.final_fric_devoice_at.max(0.0) * s.dur() - DELTA_S;
                    put(score, GlottalShapeGesture, name, glottal_begin, m);
                    put(score, GlottalShapeGesture, "voiceless-fricative", m.max(glottal_begin), s.end + opts.final_fricative_open_s + hold);
                } else {
                    put(score, GlottalShapeGesture, name, glottal_begin, glottal_end);
                }
            }
            Class::Aspirate | Class::GlottalStop => {
                let name = match s.class {
                    Class::Aspirate if opts.h_db.is_finite() => ASPIRATE,
                    Class::Aspirate => "h",
                    _ => "stop",
                };
                let mut b = s.begin - 0.060;
                if let Some(t) = pause_onset(s, i, opts) {
                    b = b.min(t - 0.020);
                }
                put(score, GlottalShapeGesture, name, b, s.end - 0.060);
            }
            Class::Vowel(_) | Class::Diphthong(..) if opts.vowel_attack && s.after_pause && !s.sung => {
                // The folds are together from the pause on and part for the vowel.
                let b = if i == 0 { 0.0 } else { s.begin - opts.pause_onset_s.max(0.080) - 0.020 };
                put(score, GlottalShapeGesture, "stop", b, s.begin - opts.vowel_attack_release_s);
            }
            Class::Approximant { tier, shape } => {
                let mut b = s.begin - opts.approx_lead_s - opts.approx_extra_s;
                if coda_r(segs, i) && !segs[i - 1].sung {
                    b = (b - opts.r_coda_extra_s).max(segs[i - 1].begin + 0.5 * segs[i - 1].dur() - opts.approx_lead_s - opts.approx_extra_s);
                }
                if let Some(t) = pause_onset(s, i, opts) {
                    b = b.min(t - 0.020);
                }
                let after_tip = tier == TongueTipGesture && i > 0 && !s.after_pause && segs[i - 1].on_tongue_tip();
                let lead = if after_tip && opts.approx_lead_after_tip_s >= 0.0 {
                    opts.approx_lead_after_tip_s
                } else if opts.r_coda_lead_s >= 0.0 && coda_r(segs, i) {
                    opts.r_coda_lead_s
                } else {
                    opts.approx_lead_s
                };
                let e = s.end - lead;
                let b = b.max(0.0);
                if e - b >= MIN_DUR_S {
                    let mut g = gesture(e - b, 0.0, shape, opts.approx_tau_s);
                    score.gestures[tier as usize].put_gesture(&mut g, b);
                }
            }
            _ => {}
        }
    }
}

/// Stops, nasals and the flap: closing gestures searched so that the closure is where the
/// segment says (VTL's add_closing_gesture), with their glottal and velic gestures.
fn closures(score: &mut GesturalScore, segs: &[Seg], opts: &ScoreOptions) {
    let mut prev_oral: Option<&'static str> = None;
    for (i, s) in segs.iter().enumerate() {
        let prev = (i > 0 && !s.after_pause).then(|| &segs[i - 1]);
        let next = segs.get(i + 1).filter(|_| !s.before_pause);
        let mut oral: Option<&'static str> = None;
        match s.class {
            Class::Stop { tier, closure, release, place } => {
                oral = Some(closure);
                let next_fric = next.is_some_and(|n| n.is_fricative());
                let next_vowel = next.is_some_and(|n| n.is_vowel_like() || matches!(n.class, Class::Approximant { .. }));
                let vot = match release {
                    Release::Aspirated => {
                        if next_fric {
                            [0.010, 0.015, 0.020][place]
                        } else {
                            opts.vot_aspirated_s[place]
                        }
                    }
                    Release::Plain => {
                        if next_fric || s.affricate_stop {
                            [0.010, 0.015, 0.020][place]
                        } else if next_vowel {
                            opts.vot_unaspirated_s[place]
                        } else {
                            [0.010, 0.012, 0.015][place]
                        }
                    }
                    Release::Voiced => opts.vot_voiced_s[place],
                };
                let mut closure_begin = s.begin;
                // Klatt's durations (crates/english) put an aspirated stop's aspiration in the
                // vowel after it (rule 11 lengthens that vowel by 25 ms), VTL's builder puts it in
                // the stop: with Klatt's timing the closure is the stop's segment and the VOT runs
                // into the next one.
                // (Not in a song: there the vowel starts on the beat, and the aspiration stays before it.)
                let aspiration_after = release == Release::Aspirated && opts.aspiration_in_vowel && !next_fric && !s.sung;
                let mut closure_end = if aspiration_after { s.end } else { s.end - vot };
                // Before a stop or nasal of another place: no release until that closure is made.
                let unreleased = opts.stop_overlap_s >= 0.0
                    && !s.affricate_stop
                    && next.is_some_and(|n| match n.class {
                        Class::Stop { closure: c, .. } | Class::Nasal { closure: c, .. } => {
                            c != closure && !(c.starts_with("tt-") && closure.starts_with("tt-"))
                        }
                        _ => false,
                    });
                if unreleased {
                    closure_end = s.end + opts.stop_overlap_s;
                }
                // VTL: the closure at least half the segment and 20 ms.
                let d = s.dur();
                if closure_end - closure_begin < 0.5 * d {
                    closure_end = closure_begin + 0.5 * d;
                }
                if closure_end - closure_begin < 0.020 {
                    closure_end = closure_begin + 0.020;
                }
                if prev.is_some_and(|p| p.class == Class::GlottalStop) {
                    closure_begin = prev.unwrap().begin;
                }
                if let Some(t) = pause_onset(s, i, opts) {
                    // VTL: the first segment's closure and glottal gesture start at t = 0.
                    closure_begin = t.max(0.0);
                }
                // (Not after a pause: an English /b d g/ that starts a phrase has no voice before its
                // release, and with 100 ms of it "Glue" was heard "Bow".)
                let voice_bar = release == Release::Voiced && opts.voice_bar && (opts.voice_bar_after_pause || !s.after_pause);
                let mut glottal_begin = closure_begin - 0.010;
                if voice_bar {
                    // After a voiced sound the chink shuts while that sound is still on; after a
                    // voiceless one its own glottal gesture comes first.
                    let after_voiced = prev.is_some_and(|p| {
                        !(p.is_fricative() && !p.is_voiced_fricative()) && !p.is_voiceless_stop() && p.class != Class::GlottalStop
                    });
                    if after_voiced {
                        glottal_begin = closure_begin - opts.voice_bar_lead_s;
                    }
                }
                let mut glottal_end = match release {
                    // VTL: the glottis closes from 40 ms before the end (the VOT less 40 ms after
                    // the release).
                    Release::Aspirated if opts.aspirated_glottal_s.is_finite() && !next_fric => {
                        closure_end + opts.aspirated_glottal_s
                    }
                    Release::Aspirated if aspiration_after => closure_end + vot - 0.040,
                    Release::Voiced if voice_bar => closure_end + opts.voice_bar_hold_s,
                    Release::Aspirated | Release::Voiced => s.end - 0.040,
                    Release::Plain => closure_end + opts.unaspirated_glottal_s,
                };
                if next.is_some_and(|n| n.is_voiced_fricative()) && !voice_bar {
                    glottal_end -= 0.020;
                }
                // Homorganic nasal or lateral release: at the end of the stop (VTL).
                let homorganic = next.is_some_and(|n| match n.class {
                    Class::Nasal { closure: c, .. } => c == closure || (place == 1 && c.starts_with("tt-")),
                    _ => place == 1 && n.is_lateral(),
                });
                if homorganic {
                    closure_end = s.end;
                    glottal_end = if voice_bar { s.end + opts.voice_bar_hold_s } else { s.end - 0.080 };
                } else if place != 1 && next.is_some_and(|n| n.is_lateral()) && !voice_bar {
                    glottal_end = s.end - 0.055;
                }
                let connect = prev_oral == Some(closure);
                add_closing_gesture(score, tier, closure, closure_begin, closure_end, connect);
                // VTL: a voiceless stop before a pause keeps the glottis open 100 ms longer
                // for the release burst.
                if s.before_pause && release != Release::Voiced {
                    glottal_end += 0.100;
                }
                if glottal_end - glottal_begin < MIN_DUR_S {
                    glottal_end = glottal_begin + MIN_DUR_S;
                }
                let name = match release {
                    Release::Voiced if voice_bar => VOICED_CLOSURE,
                    Release::Voiced => "voiced-plosive",
                    Release::Aspirated if opts.aspiration_db.is_finite() => ASPIRATED,
                    _ => "voiceless-plosive",
                };
                let fric_part = next.filter(|n| s.affricate_stop && n.affricate_fric);
                // The closing gesture just put: the last of its name that starts before the
                // closure (it may end before the closure starts, as the tongue lags).
                let closing_end = {
                    let seq = &score.gestures[tier as usize];
                    let mut closing_end = closure_end - 0.040;
                    let mut t = 0.0;
                    for k in 0..seq.num_gestures() {
                        let g = seq.get_gesture(k).unwrap();
                        if !g.neutral && g.s_val == closure && t <= closure_begin + 1e-9 {
                            closing_end = t + g.duration_s;
                        }
                        t += g.duration_s;
                    }
                    closing_end
                };
                let burst_for = opts.t_burst_for[match release {
                    Release::Aspirated => 0,
                    Release::Plain => 1,
                    Release::Voiced => 2,
                }];
                // Before a vowel or a pause, and before /r w j/ of its own word ("trip", "dry"): with
                // the next word's it made a cluster of them ("said rip" was heard "said drip").
                let burst_before = next.is_none_or(|n| n.is_vowel_like() || (matches!(n.class, Class::Approximant { .. }) && n.word == s.word));
                if place == 1 && opts.t_burst_s > 0.0 && burst_for != 0.0 && !s.affricate_stop && !homorganic && burst_before {
                    let shape = if closure == POSTALVEOLAR_CLOSURE { POSTALVEOLAR_FRICATIVE } else { "tt-alveolar-fricative" };
                    let b = closing_end.max(closure_end - opts.t_burst_before_s);
                    put(score, tier, shape, b, b + opts.t_burst_s);
                }
                if let (Some(f), Class::Fricative { tier: ft, shape, voiced }) = (fric_part, fric_part.map(|f| f.class).unwrap_or(Class::Flap)) {
                    // The fricative right after the release: from the end of the closing gesture
                    // to shortly before the affricate's end, at least 40 ms.
                    let fric_end = (f.end - opts.affricate_fric_lead_s).max(closing_end + 0.040);
                    put(score, ft, shape, closing_end, fric_end);
                    if voiced {
                        let e = if voice_bar { glottal_end } else { s.end - 0.040 };
                        put(score, GlottalShapeGesture, name, glottal_begin, e);
                        put(score, GlottalShapeGesture, "voiced-fricative", e, f.end - 0.040);
                    } else {
                        let mut e = f.end - opts.affricate_fric_lead_s;
                        if f.before_pause {
                            e = f.end + opts.final_fricative_open_s;
                        }
                        put(score, GlottalShapeGesture, "voiceless-fricative", glottal_begin, e);
                    }
                } else {
                    put(score, GlottalShapeGesture, name, glottal_begin, glottal_end);
                }
                if release == Release::Voiced && opts.voiced_leak_vo > 0.0 && !s.after_pause {
                    // The velum lags its gesture as the other articulators do (about 50 ms):
                    // open from the closure on, shut again by the release.
                    let b = (closure_begin - 0.040).max(0.0);
                    let e = closure_end - 0.050;
                    if e - b > 0.010 {
                        let mut g = gesture(e - b, opts.voiced_leak_vo, "", TAU);
                        score.gestures[VelicGesture as usize].put_gesture(&mut g, b);
                    }
                }
            }
            Class::Nasal { tier, closure } => {
                oral = Some(closure);
                let mut closure_begin = s.begin;
                let closure_end = s.end;
                if prev.is_some_and(|p| p.class == Class::GlottalStop) {
                    closure_begin = prev.unwrap().begin;
                }
                if let Some(t) = pause_onset(s, i, opts) {
                    closure_begin = t.max(0.0);
                }
                let mut velic_begin = s.begin - 0.030;
                let mut velic_end = s.end + 0.030;
                if prev.is_some_and(|p| p.is_plosive()) {
                    velic_begin = s.begin - 0.020;
                }
                if next.is_some_and(|n| n.is_plosive()) {
                    velic_end = s.end;
                }
                if prev.is_some_and(|p| p.is_fricative()) {
                    velic_begin = s.begin - 0.005;
                }
                if next.is_some_and(|n| n.is_fricative()) {
                    velic_end = s.end + 0.005;
                }
                if prev.is_some_and(|p| p.is_lateral()) {
                    velic_begin = s.begin - 0.035;
                }
                if next.is_some_and(|n| n.is_lateral()) {
                    velic_end = s.end + 0.005;
                }
                let connect = prev_oral == Some(closure);
                add_closing_gesture(score, tier, closure, closure_begin, closure_end, connect);
                score.add_velic_opening_gesture(velic_begin, velic_end);
            }
            Class::Flap => {
                let mid = 0.5 * (s.begin + s.end);
                let c = opts.flap_closure_s;
                add_closing_gesture(score, TongueTipGesture, ALVEOLAR_CLOSURE, mid - 0.5 * c, mid + 0.5 * c, false);
            }
            _ => {}
        }
        prev_oral = oral;
    }
}

/// The smallest k in 1..=k_max with `closed(k)` (for a predicate that is false up to some k and
/// true from there on), by doubling and then bisecting: the k VTL's step-by-step scan finds, in
/// about 2 log2(k) checks instead of k. None when even k_max is not closed.
fn first_closed(k_max: i32, mut closed: impl FnMut(i32) -> bool) -> Option<i32> {
    if k_max < 1 {
        return None;
    }
    let mut lo = 0; // not closed (or not tested: k = 0 is the start)
    let mut hi = 1;
    loop {
        if closed(hi) {
            break;
        }
        lo = hi;
        if hi == k_max {
            return None;
        }
        hi = (hi * 2).min(k_max);
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if closed(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// VTL's `GesturalScore::add_closing_gesture`, copied here (crates/vtl stays the faithful port):
/// puts a closing gesture into the score so that the closure starts at closure_begin_s and ends
/// at closure_end_s, found by trying gesture boundaries on the score's 2.5 ms grid with
/// `has_vocal_tact_closure` (which computes the curves and the vocal tract each time, about
/// 5 ms). Changed: the two long scans (the gesture's start moved left until the closure starts in
/// time, its end moved right until the closure lasts long enough) double and bisect over the same
/// grid instead of stepping through it. An earlier start or a later end only closes more, so the
/// gesture is the one VTL finds, with a third of the checks. The rest is VTL's, limits included.
pub fn add_closing_gesture(
    score: &mut GesturalScore,
    gesture_type: GestureType,
    gesture_name: &str,
    closure_begin_s: f64,
    mut closure_end_s: f64,
    connect_to_prev_gesture: bool,
) {
    if std::env::var_os("TRACT_VTL_CLOSURE").is_some() {
        // VTL's own search, for comparison.
        score.add_closing_gesture(gesture_type, gesture_name, closure_begin_s, closure_end_s, connect_to_prev_gesture);
        return;
    }
    let step = 1.0 / vtl::gestural_score::CURVE_SAMPLING_RATE as f64;
    const MAX_GESTURE_DURATION_S: f64 = 0.4;

    if closure_end_s < closure_begin_s + 0.020 {
        closure_end_s = closure_begin_s + 0.020;
    }
    let mut gesture_begin_s = closure_begin_s - 0.010;
    let mut gesture_end_s = closure_begin_s;

    if connect_to_prev_gesture {
        let sequence = &score.gestures[gesture_type as usize];
        let mut prev_valid: i32 = -1;
        for i in 0..sequence.num_gestures() {
            if !sequence.get_gesture(i).unwrap().neutral && sequence.get_gesture_end_s(i) < closure_begin_s {
                prev_valid = i;
            }
        }
        if prev_valid != -1 {
            gesture_begin_s = sequence.get_gesture_end_s(prev_valid);
        }
    }

    let mut has_closure = false;
    if gesture_begin_s <= 0.0 {
        gesture_begin_s = 0.0;
        has_closure = true;
    }

    if !connect_to_prev_gesture && !has_closure {
        // VTL: step left while gesture_begin >= 10 ms and the gesture is at most 400 ms; the
        // step that crosses either limit is still tried, and is an error.
        let start = gesture_begin_s;
        let k_ok = |k: i32| {
            let b = start - k as f64 * step;
            b >= 0.010 && gesture_end_s - b <= MAX_GESTURE_DURATION_S
        };
        let mut k_max = 0;
        while k_ok(k_max + 1) {
            k_max += 1;
        }
        match first_closed(k_max, |k| {
            score.has_vocal_tact_closure(gesture_type, gesture_name, start - k as f64 * step, gesture_end_s, closure_begin_s)
        }) {
            Some(k) => gesture_begin_s = start - k as f64 * step,
            None => {
                let b = start - (k_max + 1) as f64 * step;
                gesture_begin_s = if gesture_end_s - b > MAX_GESTURE_DURATION_S { closure_begin_s - 0.010 } else { b };
            }
        }
    }

    has_closure = score.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_end_s);

    if has_closure {
        // Closed at the intended end already: move the end left until it opens there (VTL's
        // scan; this case is short).
        let mut has_onset_closure = true;
        let mut has_offset_closure = true;
        let mut too_short = false;
        while has_onset_closure && has_offset_closure && !too_short {
            gesture_end_s -= step;
            has_onset_closure =
                score.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_begin_s);
            has_offset_closure =
                score.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_end_s);
            if gesture_end_s - gesture_begin_s < 0.010 {
                too_short = true;
            }
        }
        if !has_onset_closure || too_short {
            gesture_end_s += step;
        }
    } else {
        let start = gesture_end_s;
        let mut k_max = 0;
        while start + (k_max + 1) as f64 * step - gesture_begin_s <= MAX_GESTURE_DURATION_S {
            k_max += 1;
        }
        match first_closed(k_max, |k| {
            score.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, start + k as f64 * step, closure_end_s)
        }) {
            Some(k) => gesture_end_s = start + k as f64 * step,
            None => gesture_end_s = gesture_begin_s + 0.010,
        }
    }

    put(score, gesture_type, gesture_name, gesture_begin_s, gesture_end_s);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ph(sym: Sym, b: f64, e: f64) -> ScorePhone {
        ScorePhone { sym, stress: Stress::Primary, position: Position::Onset, word: 0, sung: false, begin_s: b, end_s: e }
    }

    #[test]
    fn affricates_split_and_alveolars_turn_postalveolar() {
        let p = [ph(Sym::T, 0.1, 0.15), ph(Sym::R, 0.15, 0.2), ph(Sym::IY, 0.2, 0.4), ph(Sym::CH, 0.4, 0.5)];
        let s = segments(&p, &ScoreOptions::default());
        assert_eq!(s.len(), 5);
        assert!(matches!(s[0].class, Class::Stop { closure: POSTALVEOLAR_CLOSURE, .. }));
        assert!(s[3].affricate_stop);
        assert!((s[3].end - 0.433).abs() < 1e-9);
        assert!(matches!(s[4].class, Class::Fricative { shape: POSTALVEOLAR_FRICATIVE, voiced: false, .. }));
        assert!(s[0].after_pause && s[4].before_pause && !s[3].before_pause);
    }
}
