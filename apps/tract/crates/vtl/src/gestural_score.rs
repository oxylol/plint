// Port of GesturalScore.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! The gestural score: eight tiers of gestures (vowels, lips, tongue tip, tongue body, velum,
//! glottal shape, F0, lung pressure), the target sequences and the parameter curves they give
//! (every 2.5 ms) for the vocal tract and the glottis, the .ges files, and the score created
//! from a segment sequence (phones and durations).
//!
//! As in the C++, the score uses a vocal tract and a glottis it does not own (`vocal_tract`,
//! `glottis`, borrowed for the score's life). C++ out-parameters are return values where they are
//! only outputs.

use crate::constants::SAMPLING_RATE;
use crate::glottis::{self, Glottis};
use crate::sampa;
use crate::segment_sequence::{printf_f, printf_fixed, Segment, SegmentSequence};
use crate::signal::double_to_int;
use crate::tube::{Articulator, Tube};
use crate::tube_sequence::TubeSequence;
use crate::vocal_tract::VocalTract;
use crate::xml::{c_atof, xml_parse_file, xml_print_errors, XmlError, XmlException, XmlNode};

pub const MIN_GESTURE_DURATION_MS: i32 = 1;
pub const MAX_GESTURE_DURATION_MS: i32 = 3600000;

const TARGET_VELIC_OPENING: f64 = 0.5;

/// The part of the string before the first NUL (what "%s" prints of c_str()).
fn until_nul(s: &str) -> &str {
    match s.find('\0') {
        Some(k) => &s[..k],
        None => s,
    }
}

// ****************************************************************************
// ****************************************************************************

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gesture {
    pub duration_s: f64,
    pub d_val: f64,
    pub slope: f64,
    pub s_val: String,
    pub tau_s: f64,
    pub neutral: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Target {
    pub duration: f64,
    pub value: f64,
    pub slope: f64,
    pub tau_s: f64,
}

// ****************************************************************************
/// A sequence of gestures of the same type.
// ****************************************************************************

#[derive(Clone, Debug, PartialEq)]
pub struct GestureSequence {
    // Properties of the gestures in this sequence.
    pub name: String,
    pub abbr: String,
    pub unit: String,
    pub min_value: f64,
    pub max_value: f64,
    pub min_slope: f64,
    pub max_slope: f64,
    pub min_tau_s: f64,
    pub max_tau_s: f64,
    pub nominal_values: bool,

    gesture: Vec<Gesture>,
}

impl Default for GestureSequence {
    fn default() -> Self {
        GestureSequence::new()
    }
}

impl GestureSequence {
    pub fn new() -> Self {
        GestureSequence {
            name: String::new(),
            abbr: String::new(),
            unit: String::new(),
            min_value: 0.0,
            max_value: 1.0,
            min_slope: 0.0,
            max_slope: 0.0,
            min_tau_s: 0.0,
            max_tau_s: 0.0,
            nominal_values: false,
            gesture: Vec::new(),
        }
    }

    /// Sets the common properties for the gestures in this sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        &mut self,
        name: &str,
        abbr: &str,
        unit: &str,
        min_value: f64,
        max_value: f64,
        min_slope: f64,
        max_slope: f64,
        min_tau_s: f64,
        max_tau_s: f64,
        nominal_values: bool,
    ) {
        self.name = name.to_string();
        self.abbr = abbr.to_string();
        self.unit = unit.to_string();
        self.min_value = min_value;
        self.max_value = max_value;
        self.min_slope = min_slope;
        self.max_slope = max_slope;
        self.min_tau_s = min_tau_s;
        self.max_tau_s = max_tau_s;
        self.nominal_values = nominal_values;
    }

    pub fn clear(&mut self) {
        self.gesture.clear();
    }

    pub fn num_gestures(&self) -> i32 {
        self.gesture.len() as i32
    }

    /// The gesture with the given index, or None if the index is out of range.
    pub fn get_gesture(&self, index: i32) -> Option<&Gesture> {
        if self.is_valid_index(index) {
            Some(&self.gesture[index as usize])
        } else {
            None
        }
    }

    pub fn get_gesture_mut(&mut self, index: i32) -> Option<&mut Gesture> {
        if self.is_valid_index(index) {
            Some(&mut self.gesture[index as usize])
        } else {
            None
        }
    }

    pub fn is_valid_index(&self, index: i32) -> bool {
        (index >= 0) && (index < self.gesture.len() as i32)
    }

    /// The start time of the gesture with the given index, or 0 if the index is out of range.
    pub fn get_gesture_begin_s(&self, index: i32) -> f64 {
        let mut t_s = 0.0;
        if self.is_valid_index(index) {
            for i in 0..index as usize {
                t_s += self.gesture[i].duration_s;
            }
        }
        t_s
    }

    /// The end time of the gesture with the given index, or 0 if the index is out of range.
    pub fn get_gesture_end_s(&self, index: i32) -> f64 {
        let mut t_s = 0.0;
        if self.is_valid_index(index) {
            for i in 0..=index as usize {
                t_s += self.gesture[i].duration_s;
            }
        }
        t_s
    }

    /// The index of the gesture at the position pos_s, or -1 if there is none.
    pub fn get_index_at(&self, pos_s: f64) -> i32 {
        let mut k = -1;
        let mut start_s = 0.0;
        let mut i = 0;
        while (i < self.gesture.len()) && (k == -1) {
            if (pos_s >= start_s) && (pos_s < start_s + self.gesture[i].duration_s) {
                k = i as i32;
            }
            start_s += self.gesture[i].duration_s;
            i += 1;
        }
        k
    }

    /// The duration of this sequence.
    pub fn get_duration_s(&self) -> f64 {
        let mut duration_s = 0.0;
        for g in &self.gesture {
            duration_s += g.duration_s;
        }
        duration_s
    }

    /// Adds (a copy of) the given gesture to the end of the sequence.
    pub fn append_gesture(&mut self, g: &Gesture) {
        self.gesture.push(g.clone());
    }

    /// Inserts (a copy of) the gesture g at the position index (that of an existing gesture).
    pub fn insert_gesture(&mut self, g: &Gesture, index: i32) {
        if !self.is_valid_index(index) {
            return;
        }
        self.gesture.insert(index as usize, g.clone());
    }

    /// Deletes the gesture at the position index.
    pub fn delete_gesture(&mut self, index: i32) {
        if !self.is_valid_index(index) {
            return;
        }
        self.gesture.remove(index as usize);
    }

    /// Puts the gesture g at the position start_pos_s. Underlying gestures are overwritten or
    /// skipped accordingly. As in the C++, the duration of g itself may be changed.
    pub fn put_gesture(&mut self, g: &mut Gesture, start_pos_s: f64) {
        let min_gesture_duration_s: f64 = MIN_GESTURE_DURATION_MS as f64 / 1000.0;

        // Range check.
        if g.duration_s < min_gesture_duration_s {
            g.duration_s = min_gesture_duration_s;
        }

        // End position of the new gesture.
        let end_pos_s = start_pos_s + g.duration_s;

        let mut left_gesture_index: i32 = -1;
        let mut right_gesture_index: i32 = -1;
        let mut left_gesture_start_s = 0.0;
        let mut right_gesture_start_s = 0.0;
        let mut pos_s = 0.0;

        for i in 0..self.gesture.len() {
            if (start_pos_s >= pos_s) && (start_pos_s <= pos_s + self.gesture[i].duration_s) {
                left_gesture_index = i as i32;
                left_gesture_start_s = pos_s;
            }

            if (end_pos_s >= pos_s) && (end_pos_s <= pos_s + self.gesture[i].duration_s) {
                right_gesture_index = i as i32;
                right_gesture_start_s = pos_s;
            }

            pos_s += self.gesture[i].duration_s;
        }

        let total_duration_s = pos_s;

        if (left_gesture_index == -1) && (right_gesture_index == -1) {
            // The start of the new gesture is after the last existing gesture.
            let empty_duration_s = start_pos_s - total_duration_s;
            if empty_duration_s > min_gesture_duration_s {
                let empty_gesture = Gesture {
                    duration_s: empty_duration_s,
                    d_val: 0.0,
                    slope: 0.0,
                    s_val: String::new(),
                    neutral: true,
                    tau_s: DEFAULT_TIME_CONSTANT_S,
                };
                self.append_gesture(&empty_gesture);
            }

            // Now append the intended new gesture.
            self.append_gesture(g);
        } else if left_gesture_index != -1 {
            // The new gesture overlaps at least partly with existing gestures.
            let left = left_gesture_index as usize;
            let mut new_gestures: Vec<Gesture> = Vec::new();

            // Copy all gestures of the original sequence up to leftGestureIndex-1.
            for i in 0..left {
                new_gestures.push(self.gesture[i].clone());
            }

            // Append the beginning of the original gesture leftGestureIndex.
            let mut gesture_part = self.gesture[left].clone();
            gesture_part.duration_s = start_pos_s - left_gesture_start_s;

            if gesture_part.duration_s >= min_gesture_duration_s {
                new_gestures.push(gesture_part);
            } else {
                // Add the little duration of the deleted gesture part to the duration of the
                // new gesture.
                g.duration_s += gesture_part.duration_s;
            }

            // Append the new gesture.
            new_gestures.push(g.clone());

            if right_gesture_index != -1 {
                let right = right_gesture_index as usize;
                // Append the remaining part of the rightGestureIndex.
                let mut gesture_part = self.gesture[right].clone();
                gesture_part.duration_s = right_gesture_start_s + self.gesture[right].duration_s - end_pos_s;
                if gesture_part.duration_s < min_gesture_duration_s {
                    gesture_part.duration_s = min_gesture_duration_s;
                }
                new_gestures.push(gesture_part);

                // Append all original gestures from rightGestureIndex+1 on.
                for i in right + 1..self.gesture.len() {
                    new_gestures.push(self.gesture[i].clone());
                }
            }

            // Substitute the original gesture sequence with the new sequence.
            self.gesture = new_gestures;
        }
    }

    /// Writes the data of this gesture sequence as XML.
    pub fn write_to_xml(&self, os: &mut String, indent: i32) -> bool {
        // The start-tag of this element.
        os.push_str(&" ".repeat(indent.max(0) as usize));
        os.push_str(&format!(
            "<gesture_sequence type=\"{}\" unit=\"{}\">\n",
            until_nul(&self.abbr),
            until_nul(&self.unit)
        ));

        // One individual element for each gesture.
        let indent = indent + 2;

        for g in &self.gesture {
            let value = if self.nominal_values { g.s_val.clone() } else { printf_f(g.d_val) };

            // C++: sprintf into char st[1024]; a longer line (a very long name) overflows it.
            os.push_str(&" ".repeat(indent.max(0) as usize));
            os.push_str(&format!(
                "<gesture value=\"{}\" slope=\"{}\" duration_s=\"{}\" time_constant_s=\"{}\" neutral=\"{}\" />\n",
                until_nul(&value),
                printf_f(g.slope),
                printf_f(g.duration_s),
                printf_f(g.tau_s),
                g.neutral as i32
            ));
        }

        let indent = indent - 2;

        // End-tag of the sequence element.
        os.push_str(&" ".repeat(indent.max(0) as usize));
        os.push_str("</gesture_sequence>\n");

        true
    }

    /// Reads the data for this gesture sequence from the given XML tree. A missing or bad
    /// attribute is an error (the C++ throws), with the gestures read so far in the sequence.
    pub fn read_from_xml(&mut self, node: &XmlNode, all_values_in_range: &mut bool) -> Result<bool, XmlException> {
        let num_childs = node.num_child_elements("gesture");
        let mut g = Gesture::default();

        // Clear all existing gestures in this sequence.
        self.clear();
        // Assume the best:
        *all_values_in_range = true;

        let min_duration_s = MIN_GESTURE_DURATION_MS as f64 / 1000.0;
        let max_duration_s = MAX_GESTURE_DURATION_MS as f64 / 1000.0;

        // Run through all gestures in the sequence.
        for i in 0..num_childs {
            let gesture_node = node.get_child_element("gesture", i).unwrap();

            // Extract the gesture properties.
            let value = gesture_node.get_attribute_string("value")?;
            if self.nominal_values {
                g.s_val = value;
                g.d_val = 0.0;
            } else {
                g.s_val = String::new();
                g.d_val = c_atof(&value);

                // Check the value range.
                if g.d_val < self.min_value {
                    g.d_val = self.min_value;
                    println!("Gesture value was too low and has been corrected.");
                    *all_values_in_range = false;
                }
                if g.d_val > self.max_value {
                    g.d_val = self.max_value;
                    println!("Gesture value was too high and has been corrected.");
                    *all_values_in_range = false;
                }
            }

            g.slope = gesture_node.get_attribute_double("slope")?;
            g.duration_s = gesture_node.get_attribute_double("duration_s")?;
            g.tau_s = gesture_node.get_attribute_double("time_constant_s")?;

            // Check the ranges.

            if g.slope < self.min_slope {
                g.slope = self.min_slope;
                println!("Gesture slope was too low and has been corrected.");
                *all_values_in_range = false;
            }
            if g.slope > self.max_slope {
                g.slope = self.max_slope;
                println!("Gesture slope was too high and has been corrected.");
                *all_values_in_range = false;
            }

            if g.duration_s < min_duration_s {
                g.duration_s = min_duration_s;
                println!("Gesture duration was too low and has been corrected.");
                *all_values_in_range = false;
            }
            if g.duration_s > max_duration_s {
                g.duration_s = max_duration_s;
                println!("Gesture duration was too high and has been corrected.");
                *all_values_in_range = false;
            }

            if g.tau_s < self.min_tau_s {
                g.tau_s = self.min_tau_s;
                println!("Gesture time constant was too low and has been corrected.");
                *all_values_in_range = false;
            }
            if g.tau_s > self.max_tau_s {
                g.tau_s = self.max_tau_s;
                println!("Gesture time constant was too high and has been corrected.");
                *all_values_in_range = false;
            }

            g.neutral = gesture_node.get_attribute_int("neutral")? > 0;

            self.append_gesture(&g);
        }

        Ok(true)
    }

    pub fn init_gesture_params(&self, g: &mut Gesture) {
        g.duration_s = 0.1;
        g.s_val = String::new();
        g.slope = 0.0;
        if self.nominal_values {
            g.d_val = 0.0;
        } else {
            g.d_val = 0.5 * (self.min_value + self.max_value);
        }

        g.neutral = false;
        g.tau_s = DEFAULT_TIME_CONSTANT_S;
    }

    pub fn limit_gesture_params(&self, g: &mut Gesture) {
        if g.duration_s < 0.001 * MIN_GESTURE_DURATION_MS as f64 {
            g.duration_s = 0.001 * MIN_GESTURE_DURATION_MS as f64;
        }

        if g.duration_s > 0.001 * MAX_GESTURE_DURATION_MS as f64 {
            g.duration_s = 0.001 * MAX_GESTURE_DURATION_MS as f64;
        }

        if g.d_val < self.min_value {
            g.d_val = self.min_value;
        }

        if g.d_val > self.max_value {
            g.d_val = self.max_value;
        }

        if g.slope < self.min_slope {
            g.slope = self.min_slope;
        }

        if g.slope > self.max_slope {
            g.slope = self.max_slope;
        }

        if g.tau_s < self.min_tau_s {
            g.tau_s = self.min_tau_s;
        }

        if g.tau_s > self.max_tau_s {
            g.tau_s = self.max_tau_s;
        }
    }
}

// ****************************************************************************
// ****************************************************************************

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum GestureType {
    VowelGesture = 0,
    LipGesture = 1,
    TongueTipGesture = 2,
    TongueBodyGesture = 3,
    VelicGesture = 4,
    GlottalShapeGesture = 5,
    F0Gesture = 6,
    PressureGesture = 7,
}

pub const NUM_GESTURE_TYPES: usize = 8;

impl GestureType {
    pub const ALL: [GestureType; NUM_GESTURE_TYPES] = [
        GestureType::VowelGesture,
        GestureType::LipGesture,
        GestureType::TongueTipGesture,
        GestureType::TongueBodyGesture,
        GestureType::VelicGesture,
        GestureType::GlottalShapeGesture,
        GestureType::F0Gesture,
        GestureType::PressureGesture,
    ];
}

use GestureType::*;

const VOWEL: usize = VowelGesture as usize;
const LIP: usize = LipGesture as usize;
const TONGUE_TIP: usize = TongueTipGesture as usize;
const TONGUE_BODY: usize = TongueBodyGesture as usize;
const VELIC: usize = VelicGesture as usize;
const GLOTTAL_SHAPE: usize = GlottalShapeGesture as usize;
const F0: usize = F0Gesture as usize;
const PRESSURE: usize = PressureGesture as usize;

const NUM_PARAMS: usize = VocalTract::NUM_PARAMS;

/// A gesture with the given duration, value and name, not neutral and without a slope.
fn gesture(duration_s: f64, d_val: f64, s_val: &str, tau_s: f64) -> Gesture {
    Gesture { duration_s, d_val, neutral: false, slope: 0.0, s_val: s_val.to_string(), tau_s }
}

pub struct GesturalScore<'a> {
    pub gestures: [GestureSequence; NUM_GESTURE_TYPES],
    pub tract_param_targets: [Vec<Target>; NUM_PARAMS],
    pub glottis_param_targets: [Vec<Target>; glottis::MAX_CONTROL_PARAMS],
    pub tract_param_curve: [Vec<f64>; NUM_PARAMS],
    pub glottis_param_curve: [Vec<f64>; glottis::MAX_CONTROL_PARAMS],

    // The models are not administrated by the score.
    pub vocal_tract: &'a mut VocalTract,
    pub glottis: &'a mut dyn Glottis,

    pos: i32,
    left_tube: Box<Tube>,
    right_tube: Box<Tube>,
    left_tube_index: i32,
    // C++: inputSignal and tauSignal (resized, never used) are left out; the static Tube of
    // hasVocalTactClosure() is this one (its pharynx-mouth part is written before each use).
    closure_tube: Box<Tube>,
    /// For calc_curves(): from where on each curve holds one value only (the neutral value it
    /// was cleared with), and that value's bits. The curves are 60 s long and a score seldom is:
    /// calc_curves() clears and converts the part that can hold anything else, not all of it.
    tract_curve_tail: [Option<(usize, u64)>; NUM_PARAMS],
    glottis_curve_tail: [Option<(usize, u64)>; glottis::MAX_CONTROL_PARAMS],
}

/// Reference frequency for the conversion between Hz and st.
pub const REFERENCE_FREQUENCY: f64 = 1.0;
pub const DEFAULT_TIME_CONSTANT_S: f64 = 0.012;
/// 400 Hz = 2.5 ms point spacing.
pub const CURVE_SAMPLING_RATE: i32 = 400;
pub const MAX_CURVE_SAMPLES: usize = (CURVE_SAMPLING_RATE * 60) as usize;
pub const MAX_PARAM_TARGETS: usize = 512;

impl<'a> GesturalScore<'a> {
    pub const REFERENCE_FREQUENCY: f64 = REFERENCE_FREQUENCY;
    pub const DEFAULT_TIME_CONSTANT_S: f64 = DEFAULT_TIME_CONSTANT_S;
    pub const CURVE_SAMPLING_RATE: i32 = CURVE_SAMPLING_RATE;
    pub const MAX_CURVE_SAMPLES: usize = MAX_CURVE_SAMPLES;
    pub const MAX_PARAM_TARGETS: usize = MAX_PARAM_TARGETS;

    /// Constructor: the gesture sequences and the test score (the curves are not calculated).
    pub fn new(vocal_tract: &'a mut VocalTract, glottis: &'a mut dyn Glottis) -> Self {
        // The capacity for the maximum number of samples (the C++ resizes the vectors).
        let curve = || vec![0.0; MAX_CURVE_SAMPLES];
        let targets = || vec![Target::default(); MAX_PARAM_TARGETS];

        let mut gs = GesturalScore {
            gestures: std::array::from_fn(|_| GestureSequence::new()),
            tract_param_targets: std::array::from_fn(|_| targets()),
            glottis_param_targets: std::array::from_fn(|_| targets()),
            tract_param_curve: std::array::from_fn(|_| curve()),
            glottis_param_curve: std::array::from_fn(|_| curve()),
            vocal_tract,
            glottis,
            pos: 0,
            left_tube: Box::new(Tube::new()),
            right_tube: Box::new(Tube::new()),
            left_tube_index: -1,
            closure_tube: Box::new(Tube::new()),
            tract_curve_tail: [None; NUM_PARAMS],
            glottis_curve_tail: [None; glottis::MAX_CONTROL_PARAMS],
        };

        // Init the gesture sequences.
        let g = &mut gs.gestures;
        g[VOWEL].init("Vowel gestures", "vowel-gestures", "", 0.0, 0.0, 0.0, 0.0, 0.005, 0.04, true);
        g[LIP].init("Lip gestures", "lip-gestures", "", 0.0, 0.0, 0.0, 0.0, 0.005, 0.04, true);
        g[TONGUE_TIP].init("Tongue tip g.", "tongue-tip-gestures", "", 0.0, 0.0, 0.0, 0.0, 0.005, 0.04, true);
        g[TONGUE_BODY].init("Tongue body g.", "tongue-body-gestures", "", 0.0, 0.0, 0.0, 0.0, 0.005, 0.04, true);
        // The min and max values MUST correspond to the VO parameter in the vocal tract model!
        g[VELIC].init("Velic gestures", "velic-gestures", "", -0.1, 1.0, 0.0, 0.0, 0.01, 0.04, false);
        g[GLOTTAL_SHAPE].init("Glottal shape g.", "glottal-shape-gestures", "", 0.0, 0.0, 0.0, 0.0, 0.01, 0.04, true);
        g[F0].init("F0 gestures", "f0-gestures", "st", 48.0, 108.0, -80.0, 80.0, 0.005, 0.04, false);
        // The min and max values should correspond to the pressure parameter in the glottis models!
        g[PRESSURE].init("Lung pressure g.", "lung-pressure-gestures", "dPa", 0.0, 16000.0, 0.0, 0.0, 0.005, 0.04, false);

        gs.init_test_score();
        gs
    }

    /// Clears the gestural score.
    pub fn clear(&mut self) {
        self.pos = 0;
        self.left_tube_index = -1;

        for s in self.gestures.iter_mut() {
            s.clear();
        }

        self.calc_curves();
    }

    /// Creates a test gestural score.
    pub fn init_test_score(&mut self) {
        // Delete all potential previous gestures.
        for s in self.gestures.iter_mut() {
            s.clear();
        }

        let t = DEFAULT_TIME_CONSTANT_S;

        // One vowel gesture
        self.gestures[VOWEL].append_gesture(&gesture(0.6, 0.0, "a", t));

        // F0-gestures
        self.gestures[F0].append_gesture(&gesture(0.01, 80.0, "", 0.03));
        self.gestures[F0].append_gesture(&gesture(0.3, 83.0, "", 0.03));
        self.gestures[F0].append_gesture(&gesture(0.3, 78.0, "", 0.03));

        // Lung pressure gestures
        self.gestures[PRESSURE].append_gesture(&gesture(0.01, 0.0, "", 0.005));
        self.gestures[PRESSURE].append_gesture(&gesture(0.5, 8000.0, "", 0.005));
        self.gestures[PRESSURE].append_gesture(&gesture(0.1, 0.0, "", 0.005));

        // Glottal shape gesture
        self.gestures[GLOTTAL_SHAPE].append_gesture(&gesture(0.6, 0.0, "modal", t));
    }

    /// Creates the gestural score from the given segment sequence (phones and their durations).
    /// The F0 gestures are kept.
    pub fn create_from_segment_sequence(&mut self, orig_segment_sequence: &SegmentSequence, enable_console_output: bool) {
        const MIN_GESTURE_DURATION_S: f64 = MIN_GESTURE_DURATION_MS as f64 * 0.001;
        let tau = DEFAULT_TIME_CONSTANT_S;

        if enable_console_output {
            println!("Creating a gestural score from {} segments.", orig_segment_sequence.num_segments());
        }

        // Delete all potential previous gestures (but NOT the F0 gestures, as they are not
        // affected by the segment sequence).
        for k in [VOWEL, LIP, TONGUE_TIP, TONGUE_BODY, VELIC, GLOTTAL_SHAPE, PRESSURE] {
            self.gestures[k].clear();
        }

        // ****************************************************************
        // Pre-process the segment sequence so that it is plain SAMPA:
        // * Unify all kinds of pause labels to the empty string.
        // * Split affricatives into the plosive and the fricative.
        // ****************************************************************

        let mut segment_sequence = SegmentSequence::new();

        for i in 0..orig_segment_sequence.num_segments() {
            let orig_segment = orig_segment_sequence.get_segment(i).unwrap();
            let n = &orig_segment.value[Segment::NAME_INDEX];
            let d = orig_segment.duration_s;

            if sampa::is_phoneme(n) {
                // Split affricates into a plosive and a fricative.
                if (n == "pf") || (n == "ts") || (n == "tS") || (n == "dZ") {
                    // The duration ratio of the plosive has been determined from audio
                    // recordings of Peter Birkholz.
                    let plosive_ratio = match n.as_str() {
                        "pf" => 0.4,
                        "ts" => 0.33,
                        "tS" => 0.33,
                        _ => 0.4, // "dZ"
                    };

                    segment_sequence.append_named_segment(&n[0..1], plosive_ratio * d);
                    segment_sequence.append_named_segment(&n[1..2], (1.0 - plosive_ratio) * d);
                } else {
                    segment_sequence.append_named_segment(n, d);
                }
            } else {
                // Everything that is not a valid SAMPA phoneme is appended as a pause.
                segment_sequence.append_named_segment("", d);
            }
        }

        let num_segments = segment_sequence.num_segments();
        let name = |i: i32| -> String {
            match segment_sequence.get_segment(i) {
                Some(s) => s.value[Segment::NAME_INDEX].clone(),
                None => String::new(),
            }
        };

        // ****************************************************************
        // Determine for the alveolars /d,t,n,l/ whether they should be realized as
        // *post*alveolar consonants. This is always the case when they are next to /S,Z/ in
        // the same consonant cluster.
        // ****************************************************************

        let mut is_postalveolar = vec![false; num_segments as usize];

        for i in 0..num_segments {
            let n = name(i);

            // The i-th phone is a postalveolar fricative.
            if (n == "S") || (n == "Z") {
                is_postalveolar[i as usize] = true;

                // Look at maximal 3 phones back.
                if (i - 1 >= 0) && sampa::is_alveolar(&name(i - 1)) {
                    is_postalveolar[(i - 1) as usize] = true;

                    if (i - 2 >= 0) && sampa::is_alveolar(&name(i - 2)) {
                        is_postalveolar[(i - 2) as usize] = true;

                        if (i - 3 >= 0) && sampa::is_alveolar(&name(i - 3)) {
                            is_postalveolar[(i - 3) as usize] = true;
                        }
                    }
                }

                // Look at maximal 3 phones ahead.
                if (i + 1 < num_segments) && sampa::is_alveolar(&name(i + 1)) {
                    is_postalveolar[(i + 1) as usize] = true;

                    if (i + 2 < num_segments) && sampa::is_alveolar(&name(i + 2)) {
                        is_postalveolar[(i + 2) as usize] = true;

                        if (i + 3 < num_segments) && sampa::is_alveolar(&name(i + 3)) {
                            is_postalveolar[(i + 3) as usize] = true;
                        }
                    }
                }
            }
        }

        // ****************************************************************
        // Run through all segments and find the beginning and the end of the valid (non-pause)
        // segments, respectively.
        // ****************************************************************

        let mut first_valid_segment_begin_s = 1000000.0;
        let mut last_valid_segment_end_s = 0.0;
        let mut first_valid_segment_name = String::new();
        let mut last_valid_segment_name = String::new();
        let mut first_valid_segment_index = 0;
        let mut last_valid_segment_index = 0;

        for i in 0..num_segments {
            let n = name(i);
            let segment_begin_s = segment_sequence.get_segment_begin_s(i);
            let segment_end_s = segment_sequence.get_segment_end_s(i);

            // Skip empty segments (pauses).
            if n.is_empty() {
                continue;
            }

            // All other segments are valid phonemes.
            if segment_begin_s < first_valid_segment_begin_s {
                first_valid_segment_begin_s = segment_begin_s;
                first_valid_segment_name = n.clone();
                first_valid_segment_index = i;
            }
            if segment_end_s > last_valid_segment_end_s {
                last_valid_segment_end_s = segment_end_s;
                last_valid_segment_name = n.clone();
                last_valid_segment_index = i;
            }
        }

        if last_valid_segment_end_s < MIN_GESTURE_DURATION_S {
            return;
        }

        // ****************************************************************
        // Create the basic lung gesture from the beginning of the first valid segment to the
        // end of the last valid segment.
        // ****************************************************************

        let mut duration_s = first_valid_segment_begin_s;

        // If the first valid segment is a plosive, start the raise of subglottal pressure 50 ms
        // before the segment beginning. For all other segments, start 20 ms before the
        // beginning of the first segment.
        if sampa::is_plosive(&first_valid_segment_name) {
            duration_s -= 0.050;
        } else {
            duration_s -= 0.020;
        }

        if duration_s < MIN_GESTURE_DURATION_S {
            duration_s = MIN_GESTURE_DURATION_S;
        }

        // Zero pressure gesture at the beginning.
        self.gestures[PRESSURE].append_gesture(&gesture(duration_s, 0.0, "", tau));

        // If the final segment is a plosive, the lung pressure should start to drop 70 ms before
        // the end of the segment in order to get a good audible plosive release burst. For all
        // other sounds, the lung pressure should start to drop already 120 ms before the end of
        // the last segment, so that it is close to zero at the end of the last segment.
        let mut lung_gesture_end_s = last_valid_segment_end_s - 0.120;

        if (last_valid_segment_name == "p") || (last_valid_segment_name == "k") {
            lung_gesture_end_s = last_valid_segment_end_s - 0.090;
        } else if last_valid_segment_name == "t" {
            lung_gesture_end_s = last_valid_segment_end_s - 0.070;
        }

        let duration_s = lung_gesture_end_s - self.gestures[PRESSURE].get_duration_s();
        if duration_s > MIN_GESTURE_DURATION_S {
            // The 800 Pa gesture (only 5 ms time constant).
            self.gestures[PRESSURE].append_gesture(&gesture(duration_s, 8000.0, "", 0.005));
        }

        // Pressure goes back to zero (170 ms).
        self.gestures[PRESSURE].append_gesture(&gesture(0.17, 0.0, "", tau));

        // ****************************************************************
        // Create a gesture for modal phonation up to the end of the last valid segment. Other
        // glottal gestures for consonants may later overwrite the modal gesture locally.
        // ****************************************************************

        self.gestures[GLOTTAL_SHAPE].append_gesture(&gesture(last_valid_segment_end_s, 0.0, "modal", tau));

        // ****************************************************************
        // Run through all segments and create the VOWEL gestures.
        // ****************************************************************

        let mut vowel_name = String::new(); // Name of the vowel gesture
        let mut diphthong_name: [String; 2] = Default::default(); // Names of the start and end gestures

        for i in 0..num_segments {
            let segment_name = name(i);
            let segment_begin_s = segment_sequence.get_segment_begin_s(i);
            let segment_end_s = segment_sequence.get_segment_end_s(i);

            if !sampa::is_vowel(&segment_name) && !sampa::is_diphthong(&segment_name) {
                continue;
            }

            let mut is_vowel = false;
            let mut is_diphthong = false;
            let mut diphthong = |a: &str, b: &str| {
                is_diphthong = true;
                diphthong_name[0] = a.to_string();
                diphthong_name[1] = b.to_string();
            };

            // Primary diphthongs must be searched for first.
            match segment_name.as_str() {
                "aI" => diphthong("a", "e"),
                "aU" => diphthong("a", "o"),
                "OY" => diphthong("O", "e"),
                _ => {}
            }

            // Secondary diphthongs are searched for next. The end vowels (one of two Tiefschwas)
            // are selected according to our study on secundary diphtongues (submitted to Journal
            // of Phonetics, 2020).
            match segment_name.as_str() {
                "i:6" | "i6" => diphthong("i", "6_mid"),
                "I6" => diphthong("I", "6_mid"),
                "y:6" | "y6" => diphthong("y", "6_mid"),
                "Y6" => diphthong("Y", "6_mid"),
                "e:6" | "e6" => diphthong("e", "6_low"),
                "E6" => diphthong("E", "6_low"),
                "E:6" => diphthong("E:", "6_low"),
                "2:6" | "26" => diphthong("2", "6_low"),
                "96" => diphthong("9", "6_low"),
                "a:6" => diphthong("a", "6_low"),
                "a6" => diphthong("a", "6_low"),
                "u:6" | "u6" => diphthong("u", "6_mid"),
                "U6" => diphthong("U", "6_mid"),
                "o:6" | "o6" => diphthong("o", "6_low"),
                "O6" => diphthong("O", "6_low"),
                _ => {}
            }

            // Now we search for all other vowels.
            let vowel = match segment_name.as_str() {
                "a:" | "a" => Some("a"),
                "e:" | "e" => Some("e"),
                "i:" | "i" => Some("i"),
                "I" => Some("I"),
                "o:" | "o" => Some("o"),
                "O" => Some("O"),
                "u:" | "u" => Some("u"),
                "U" => Some("U"),
                "E:" => Some("E:"),
                "E" => Some("E"),
                "2:" | "2" => Some("2"),
                "9" => Some("9"),
                "y:" | "y" => Some("y"),
                "Y" => Some("Y"),
                "@" => Some("@"),
                "6" => Some("6_low"),
                _ => None,
            };
            if let Some(v) = vowel {
                is_vowel = true;
                vowel_name = v.to_string();
            }

            if is_vowel {
                // Append a vowel gesture to the vowel tier.
                let tier_duration_s = self.gestures[VOWEL].get_duration_s();
                let gesture_end_s = segment_end_s - 0.020;
                let gesture_duration_s = gesture_end_s - tier_duration_s;
                if gesture_duration_s > MIN_GESTURE_DURATION_S {
                    self.gestures[VOWEL].append_gesture(&gesture(gesture_duration_s, 0.0, &vowel_name, tau));
                }
            } else if is_diphthong {
                // Append two diphthong gestures to the vowel tier.
                let tier_duration_s = self.gestures[VOWEL].get_duration_s();

                // The start of the 2nd vowel gesture seems to depend on the duration of the
                // diphthong. For short diphthongs (< 130 ms), the 2nd vowel gesture starts right
                // at the beginning of the diphthong. For longer diphthongs, the 2nd vowel gesture
                // should start up to 70 ms later (for both primary and secondary diphthongs).
                // These values were determined subjectively so far!
                const SHORT_DIPHTHONG_DURATION_S: f64 = 0.130; // 130 ms
                const MAX_LAG_S: f64 = 0.070; // 70 ms
                let mut lag_s = 0.0;

                let segment_duration_s = segment_end_s - segment_begin_s;
                if segment_duration_s > SHORT_DIPHTHONG_DURATION_S {
                    lag_s = segment_duration_s - SHORT_DIPHTHONG_DURATION_S;
                    if lag_s > MAX_LAG_S {
                        lag_s = MAX_LAG_S;
                    }
                }

                let first_gesture_end_s = segment_begin_s + lag_s;
                let second_gesture_end_s = segment_end_s - 0.020;

                // Add the first diphthong gesture.
                let gesture_duration_s = first_gesture_end_s - tier_duration_s;
                if gesture_duration_s > MIN_GESTURE_DURATION_S {
                    self.gestures[VOWEL].append_gesture(&gesture(gesture_duration_s, 0.0, &diphthong_name[0], tau));
                }

                // Add the second diphthong gesture.
                let tier_duration_s = self.gestures[VOWEL].get_duration_s();
                let gesture_duration_s = second_gesture_end_s - tier_duration_s;
                if gesture_duration_s > MIN_GESTURE_DURATION_S {
                    self.gestures[VOWEL].append_gesture(&gesture(gesture_duration_s, 0.0, &diphthong_name[1], tau));
                }
            }
        }

        // Add a final vowel schwa gesture that fills the gap until the end of the segment
        // sequence.
        let tier_duration_s = self.gestures[VOWEL].get_duration_s();
        let segment_sequence_duration_s = segment_sequence.get_duration_s();
        let gesture_duration_s = segment_sequence_duration_s - tier_duration_s;

        if gesture_duration_s > MIN_GESTURE_DURATION_S {
            self.gestures[VOWEL].append_gesture(&gesture(gesture_duration_s, 0.0, "@", tau));
        }

        // ****************************************************************
        // Run through all segments and create the FRICATIVE gestures.
        // ****************************************************************

        for i in 0..num_segments {
            let segment_name = name(i);
            let segment_begin_s = segment_sequence.get_segment_begin_s(i);
            let segment_end_s = segment_sequence.get_segment_end_s(i);

            // Search for all FRICATIVES.
            let fricative = match segment_name.as_str() {
                "f" => Some((LIP, "ll-dental-fricative", "voiceless-fricative")),
                "v" => Some((LIP, "ll-dental-fricative", "voiced-fricative")),
                "T" => Some((TONGUE_TIP, "tt-dental-fricative", "voiceless-fricative")),
                "D" => Some((TONGUE_TIP, "tt-dental-fricative", "voiced-fricative")),
                "s" => Some((TONGUE_TIP, "tt-alveolar-fricative", "voiceless-fricative")),
                "z" => Some((TONGUE_TIP, "tt-alveolar-fricative", "voiced-fricative")),
                "S" => Some((TONGUE_TIP, "tt-postalveolar-fricative", "voiceless-fricative")),
                "Z" => Some((TONGUE_TIP, "tt-postalveolar-fricative", "voiced-fricative")),
                "C" => Some((TONGUE_BODY, "tb-palatal-fricative", "voiceless-fricative")),
                // Take modal phonation here, otherwise the noise gets too strong!
                "j" => Some((TONGUE_BODY, "tb-palatal-fricative", "modal")),
                "x" => Some((TONGUE_BODY, "tb-uvular-fricative", "voiceless-fricative")),
                "r" | "R" => Some((TONGUE_BODY, "tb-uvular-fricative", "voiced-fricative")),
                _ => None,
            };

            // Add the gestures for the fricative.
            if let Some((gesture_type, oral_gesture_name, glottal_gesture_name)) = fricative {
                // This delay was precisely tuned so that the degree of glottal abduction is the
                // same at the segment beginning and end.
                const DELTA_S: f64 = 0.057;

                // Add the oral closing gesture. Default values for the voiceless fricatives:
                let mut oral_gesture_begin_s = segment_begin_s - DELTA_S - 0.015;
                let oral_gesture_end_s = segment_end_s - DELTA_S + 0.010;

                // Is it a voiced fricative?
                if sampa::is_voiced(&segment_name) {
                    oral_gesture_begin_s = segment_begin_s - DELTA_S - 0.020;
                }

                // If this fricative is the very first segment, start the oral gesture at the very
                // beginning.
                if i == first_valid_segment_index {
                    oral_gesture_begin_s = 0.0;
                }

                let mut g = gesture(oral_gesture_end_s - oral_gesture_begin_s, 0.0, oral_gesture_name, tau);
                self.gestures[gesture_type].put_gesture(&mut g, oral_gesture_begin_s);

                // Add the corresponding glottal gesture. It must have the same length as the
                // segment, so that a cluster of fricatives has a continuously open glottis. But it
                // starts earlier than the segment, so that the glottal opening is the same at the
                // beginning and end of the segment.
                let mut glottal_gesture_begin_s = segment_begin_s - DELTA_S;
                let mut glottal_gesture_end_s = segment_end_s - DELTA_S;

                // If this fricative is the very first segment, start the glottal gesture at the
                // very beginning.
                if i == first_valid_segment_index {
                    glottal_gesture_begin_s = 0.0;
                }

                // If the current segment is a VOICELESS fricative and the next segment is a
                // VOICELESS plosive, extend the glottal gesture by 30 ms (empirical value).
                let next_segment_name = name(i + 1);

                if !sampa::is_voiced(&segment_name)
                    && ((next_segment_name == "p") || (next_segment_name == "t") || (next_segment_name == "k"))
                {
                    glottal_gesture_end_s += 0.030;
                }

                if glottal_gesture_end_s >= glottal_gesture_begin_s + MIN_GESTURE_DURATION_S {
                    let mut g =
                        gesture(glottal_gesture_end_s - glottal_gesture_begin_s, 0.0, glottal_gesture_name, tau);
                    self.gestures[GLOTTAL_SHAPE].put_gesture(&mut g, glottal_gesture_begin_s);
                }
            }
        }

        // ****************************************************************
        // Run through all segments and create the PLOSIVES, NASALS, the LATERAL, the GLOTTAL
        // STOP, and the GLOTTAL FRICATIVE. It is important to create the gestures with a precise
        // oral closure after the fricatives and the vowels.
        // ****************************************************************

        let mut prev_oral_gesture_name = String::new();

        for i in 0..num_segments {
            let segment_name = name(i);
            let segment_begin_s = segment_sequence.get_segment_begin_s(i);
            let segment_end_s = segment_sequence.get_segment_end_s(i);

            let prev_segment_name = name(i - 1);
            let next_segment_name = name(i + 1);

            let mut is_plosive = false;
            let mut is_nasal = false;
            let mut oral_gesture_name = String::new();
            let mut glottal_gesture_name = String::new();
            let mut voice_onset_time_s = 0.0;
            let mut gesture_type = LipGesture;

            // Search for all PLOSIVES. The voice onset times were taken from Klatt (1975):
            // "Voice onset time, frication, and aspiration ..."
            let next_is_fricative = sampa::is_fricative(&next_segment_name);
            let alveolar = |post: bool| if post { "tt-postalveolar-closure" } else { "tt-alveolar-closure" };
            let post = is_postalveolar[i as usize]; // there is a /S,Z/ in the neighborhood

            match segment_name.as_str() {
                "p" => {
                    is_plosive = true;
                    gesture_type = LipGesture;
                    oral_gesture_name = "ll-labial-closure".to_string();
                    glottal_gesture_name = "voiceless-plosive".to_string();
                    voice_onset_time_s = if next_is_fricative { 0.010 } else { 0.047 };
                }
                "b" => {
                    is_plosive = true;
                    gesture_type = LipGesture;
                    oral_gesture_name = "ll-labial-closure".to_string();
                    glottal_gesture_name = "voiced-plosive".to_string();
                    voice_onset_time_s = 0.011;
                }
                "t" => {
                    is_plosive = true;
                    gesture_type = TongueTipGesture;
                    oral_gesture_name = alveolar(post).to_string();
                    glottal_gesture_name = "voiceless-plosive".to_string();
                    voice_onset_time_s = if next_is_fricative { 0.015 } else { 0.050 };
                }
                "d" => {
                    is_plosive = true;
                    gesture_type = TongueTipGesture;
                    oral_gesture_name = alveolar(post).to_string();
                    glottal_gesture_name = "voiced-plosive".to_string();
                    voice_onset_time_s = 0.017;
                }
                "k" => {
                    is_plosive = true;
                    gesture_type = TongueBodyGesture;
                    oral_gesture_name = "tb-velar-closure".to_string();
                    glottal_gesture_name = "voiceless-plosive".to_string();
                    voice_onset_time_s = if next_is_fricative { 0.020 } else { 0.070 };
                }
                "g" => {
                    is_plosive = true;
                    gesture_type = TongueBodyGesture;
                    oral_gesture_name = "tb-velar-closure".to_string();
                    glottal_gesture_name = "voiced-plosive".to_string();
                    voice_onset_time_s = 0.027;
                }
                // Check the nasals.
                "m" => {
                    is_nasal = true;
                    gesture_type = LipGesture;
                    oral_gesture_name = "ll-labial-closure".to_string();
                }
                "n" => {
                    is_nasal = true;
                    gesture_type = TongueTipGesture;
                    oral_gesture_name = alveolar(post).to_string();
                }
                "N" => {
                    is_nasal = true;
                    gesture_type = TongueBodyGesture;
                    oral_gesture_name = "tb-velar-closure".to_string();
                }
                _ => {}
            }

            if is_plosive {
                // Add the gestures for the PLOSIVE. Beginning and end of the closure:
                let mut closure_begin_s = segment_begin_s;
                let mut closure_end_s = segment_end_s - voice_onset_time_s;

                if i == first_valid_segment_index {
                    // If this plosive is the first valid segment, start the oral gesture at t = 0.
                    closure_begin_s = 0.0;
                } else {
                    // If this plosive is NOT the very first segment, make sure that the closure
                    // duration is not be shorter than half the segment duration and not shorter
                    // than 20 ms.
                    const MIN_CLOSURE_DURATION_S: f64 = 0.020;
                    let segment_dur_s = segment_end_s - segment_begin_s;

                    if closure_end_s - closure_begin_s < 0.5 * segment_dur_s {
                        closure_end_s = closure_begin_s + 0.5 * segment_dur_s;
                    }

                    if closure_end_s - closure_begin_s < MIN_CLOSURE_DURATION_S {
                        closure_end_s = closure_begin_s + MIN_CLOSURE_DURATION_S;
                    }
                }

                // Beginning and end of the glottal gesture:
                let mut glottal_gesture_begin_s = closure_begin_s - 0.010; // 10 ms before the implosion
                let mut glottal_gesture_end_s = segment_end_s - 0.040;

                // If this plosive is the first valid segment, let the glottal gesture start at
                // t = 0.
                if i == first_valid_segment_index {
                    glottal_gesture_begin_s = 0.0;
                }

                // Shorten the glottal gesture if the next segment is a voiced fricative.
                if sampa::is_fricative(&next_segment_name) && sampa::is_voiced(&next_segment_name) {
                    glottal_gesture_end_s -= 0.020;
                }

                // In the case that the plosive is followed by a nasal or lateral with the same
                // place of articulation, the release is right at the end of the plosive segment.
                let s = segment_name.as_str();
                let nx = next_segment_name.as_str();
                if (((s == "p") || (s == "b")) && (nx == "m"))
                    || (((s == "t") || (s == "d")) && ((nx == "n") || (nx == "l")))
                    || (((s == "k") || (s == "g")) && (nx == "N"))
                {
                    closure_end_s = segment_end_s;
                    // Make the glottal gesture much shorter.
                    glottal_gesture_end_s = segment_end_s - 0.080;
                }

                // If the current segment is /p,b,k,g/ and the next segment is /l/ (different
                // place of articulation), shorten the glottal gesture by 15 ms.
                if (nx == "l") && ((s == "k") || (s == "g") || (s == "p") || (s == "b")) {
                    glottal_gesture_end_s = segment_end_s - 0.055;
                }

                // Add the oral closing gesture.
                let connect_to_prev_gesture = oral_gesture_name == prev_oral_gesture_name;
                self.add_closing_gesture(
                    gesture_type,
                    &oral_gesture_name,
                    closure_begin_s,
                    closure_end_s,
                    connect_to_prev_gesture,
                );

                // Add the corresponding glottal gesture (the velic port needs to be closed).

                // If this (voiceless) plosive is the last segment extend the glottal gesture by
                // 100 ms for a good release burst.
                if (i == last_valid_segment_index) && !sampa::is_voiced(&segment_name) {
                    glottal_gesture_end_s += 0.100;
                }

                if glottal_gesture_end_s - glottal_gesture_begin_s < MIN_GESTURE_DURATION_S {
                    glottal_gesture_end_s = glottal_gesture_begin_s + MIN_GESTURE_DURATION_S;
                }

                let mut g =
                    gesture(glottal_gesture_end_s - glottal_gesture_begin_s, 0.0, &glottal_gesture_name, tau);
                self.gestures[GLOTTAL_SHAPE].put_gesture(&mut g, glottal_gesture_begin_s);
            } else if is_nasal {
                // Add the gestures for the NASAL.
                let closure_begin_s = segment_begin_s;
                let closure_end_s = segment_end_s;

                // Default for vowels.
                let mut velic_opening_begin_s = segment_begin_s - 0.030;
                let mut velic_opening_end_s = segment_end_s + 0.030;

                // Some special cases when plosives or fricatives are the neighbouring segments.
                if sampa::is_plosive(&prev_segment_name) {
                    velic_opening_begin_s = segment_begin_s - 0.020;
                }
                if sampa::is_plosive(&next_segment_name) {
                    velic_opening_end_s = segment_end_s;
                }

                if sampa::is_fricative(&prev_segment_name) {
                    velic_opening_begin_s = segment_begin_s - 0.005;
                }
                if sampa::is_fricative(&next_segment_name) {
                    velic_opening_end_s = segment_end_s + 0.005;
                }

                if prev_segment_name == "l" {
                    velic_opening_begin_s = segment_begin_s - 0.035;
                }
                if next_segment_name == "l" {
                    velic_opening_end_s = segment_end_s + 0.005;
                }

                // Add the oral closing gesture.
                let connect_to_prev_gesture = oral_gesture_name == prev_oral_gesture_name;
                self.add_closing_gesture(
                    gesture_type,
                    &oral_gesture_name,
                    closure_begin_s,
                    closure_end_s,
                    connect_to_prev_gesture,
                );

                // Add the velic opening gesture.
                self.add_velic_opening_gesture(velic_opening_begin_s, velic_opening_end_s);
            }

            // Create the gestures for /h/, the glottal stop, and the lateral.

            if segment_name == "h" {
                let gesture_begin_s = segment_begin_s - 0.060;
                let gesture_end_s = segment_end_s - 0.060;

                let mut g = gesture(gesture_end_s - gesture_begin_s, 0.0, "h", tau);
                self.gestures[GLOTTAL_SHAPE].put_gesture(&mut g, gesture_begin_s);
            }

            if segment_name == "?" {
                let mut gesture_begin_s = segment_begin_s - 0.060;
                let gesture_end_s = segment_end_s - 0.060;

                // If this is the first valid segment, start the stop gesture at t = 0.
                if i == first_valid_segment_index {
                    gesture_begin_s = 0.0;
                }

                let mut g = gesture(gesture_end_s - gesture_begin_s, 0.0, "stop", tau);
                self.gestures[GLOTTAL_SHAPE].put_gesture(&mut g, gesture_begin_s);
            }

            if segment_name == "l" {
                // Make the gesture a little longer than the segment and shift the gesture
                // towards the left.
                let gesture_begin_s = segment_begin_s - 0.055 - 0.010;
                let gesture_end_s = segment_end_s - 0.055;

                let lateral = if post { "tt-postalveolar-lateral" } else { "tt-alveolar-lateral" };
                let mut g = gesture(gesture_end_s - gesture_begin_s, 0.0, lateral, tau);
                self.gestures[TONGUE_TIP].put_gesture(&mut g, gesture_begin_s);
            }

            // Keep in mind the last oral gesture name.
            prev_oral_gesture_name = oral_gesture_name;
        }
    }

    /// Puts a new closing gesture into the score and adjusts its boundaries such that the actual
    /// closure starts and ends at the given times. When connect_to_prev_gesture = true, the
    /// beginning of the new gesture is set to the end of the last non-neutral gesture.
    pub fn add_closing_gesture(
        &mut self,
        gesture_type: GestureType,
        gesture_name: &str,
        closure_begin_s: f64,
        mut closure_end_s: f64,
        connect_to_prev_gesture: bool,
    ) {
        let time_step_s: f64 = 1.0 / CURVE_SAMPLING_RATE as f64;
        const MAX_GESTURE_DURATION_S: f64 = 0.4;

        // Range check: The closure duration must be at least 20 ms.
        if closure_end_s < closure_begin_s + 0.020 {
            closure_end_s = closure_begin_s + 0.020;
        }

        // Initial guesses for the gesture begin and end.
        let mut gesture_begin_s = closure_begin_s - 0.010;
        let mut gesture_end_s = closure_begin_s;

        if connect_to_prev_gesture {
            // Make the start of the new gesture to the end of the last previous non-neutral
            // gesture (the type of gesture may differ).
            let sequence = &self.gestures[gesture_type as usize];
            let num_gestures = sequence.num_gestures();
            let mut prev_valid_gesture_index = -1;

            for i in 0..num_gestures {
                if !sequence.get_gesture(i).unwrap().neutral && (sequence.get_gesture_end_s(i) < closure_begin_s) {
                    prev_valid_gesture_index = i;
                }
            }

            if prev_valid_gesture_index != -1 {
                gesture_begin_s = sequence.get_gesture_end_s(prev_valid_gesture_index);
            }
        }

        let mut has_closure = false;
        let mut has_error = false;

        // The gesture must not begin at t < 0.
        if gesture_begin_s <= 0.0 {
            gesture_begin_s = 0.0;
            has_closure = true;
        }

        // If connectToPrevGesture == false, move the beginning of the gesture in small steps
        // towards the left until a closure is produced at the intended closure beginning.
        while !connect_to_prev_gesture && !has_closure && !has_error {
            // Move the begin of the closing gesture a small step to the left.
            gesture_begin_s -= time_step_s;

            has_closure =
                self.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_begin_s);

            if (gesture_begin_s < 0.010) || (gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S) {
                if gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S {
                    // Take the initial time for the gesture begin.
                    gesture_begin_s = closure_begin_s - 0.010;
                }
                has_error = true;
            }
        }

        // If the vocal tract is closed at the intended end of the closure, move the end of the
        // gesture left in small steps, until the closure disappears. Otherwise, move the end of
        // the gesture right in small steps, until the closure appears.

        has_closure =
            self.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_end_s);

        if has_closure {
            // Currently, the vocal tract is closed at the intended beginning of the closure. We
            // want it to stay like that.
            let mut has_onset_closure = true;
            // At the moment, the vocal tract is closed at the intended end of the closure. We
            // want it to open by moving the gesture boundary.
            let mut has_offset_closure = true;
            let mut gesture_too_short = false;

            while has_onset_closure && has_offset_closure && !gesture_too_short {
                // Move the end of the gesture a small step to the left.
                gesture_end_s -= time_step_s;

                has_onset_closure = self.has_vocal_tact_closure(
                    gesture_type,
                    gesture_name,
                    gesture_begin_s,
                    gesture_end_s,
                    closure_begin_s,
                );

                has_offset_closure =
                    self.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_end_s);

                if gesture_end_s - gesture_begin_s < 0.010 {
                    gesture_too_short = true;
                }
            }

            // If the gesture ending was moved too far towards the left (so that the vocal tract
            // re-opened at the intended implosion time) of if the gesture has become too short,
            // undo the last step left.
            if !has_onset_closure || gesture_too_short {
                gesture_end_s += time_step_s;
            }
        } else {
            has_error = false;
            while !has_closure && !has_error {
                // Move the end of the gesture a small step to the right.
                gesture_end_s += time_step_s;

                has_closure =
                    self.has_vocal_tact_closure(gesture_type, gesture_name, gesture_begin_s, gesture_end_s, closure_end_s);

                if gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S {
                    gesture_end_s = gesture_begin_s + 0.010;
                    has_error = true;
                }
            }
        }

        // Put the new gesture into the tier.
        let mut g = gesture(gesture_end_s - gesture_begin_s, 0.0, gesture_name, DEFAULT_TIME_CONSTANT_S);
        self.gestures[gesture_type as usize].put_gesture(&mut g, gesture_begin_s);
    }

    /// True if there is an oral closure with the primary articulator of the gesture type (lips,
    /// tongue tip, or tongue back) at test_time_s, when the given oral gesture is put into the
    /// score. The tier is restored afterwards (the curves and the vocal tract are not).
    pub fn has_vocal_tact_closure(
        &mut self,
        gesture_type: GestureType,
        gesture_name: &str,
        gesture_begin_s: f64,
        gesture_end_s: f64,
        test_time_s: f64,
    ) -> bool {
        let mut tract_params = [0.0; NUM_PARAMS];
        let mut glottis_params = [0.0; glottis::MAX_CONTROL_PARAMS];
        let mut has_closure = false;
        let t = gesture_type as usize;

        // Store the old state of the gesture tier.
        let stored_gestures = self.gestures[t].clone();

        // Put the gesture into the tier.
        let mut g = gesture(gesture_end_s - gesture_begin_s, 0.0, gesture_name, DEFAULT_TIME_CONSTANT_S);
        self.gestures[t].put_gesture(&mut g, gesture_begin_s);

        // Calculate the parameter curves and get the vocal tract tube state at the time of the
        // intended closure.
        self.calc_curves();
        self.get_params(test_time_s, Some(&mut tract_params), Some(&mut glottis_params));

        self.vocal_tract.set_params(&tract_params);
        self.vocal_tract.calculate_all();
        self.vocal_tract.get_tube(&mut self.closure_tube);
        let tube = &self.closure_tube;

        // Determine the position of the tongue tip (most anterior point).
        let mut tongue_tip_pos_cm = 0.0;
        for ts in tube.pharynx_mouth_section.iter() {
            if ts.articulator == Articulator::Tongue {
                tongue_tip_pos_cm = ts.pos_cm + ts.length_cm;
            }
        }

        // Check whether the tube has a closure formed with the primary articulator given by the
        // gesture type.

        // The distance from the tongue tip where the region of the tongue back starts.
        const TONGUE_TIP_REGION_CM: f64 = 2.2;

        for ts in tube.pharynx_mouth_section.iter() {
            if ts.area_cm2 < 2.0 * Tube::MIN_AREA_CM2 {
                // Position in the middle of the closed tube section.
                let pos_cm = ts.pos_cm + 0.5 * ts.length_cm;

                if (gesture_type == LipGesture) && (ts.articulator == Articulator::LowerLip) {
                    has_closure = true;
                }

                if (gesture_type == TongueTipGesture)
                    && (ts.articulator == Articulator::Tongue)
                    && (pos_cm > tongue_tip_pos_cm - TONGUE_TIP_REGION_CM)
                {
                    has_closure = true;
                }

                if (gesture_type == TongueBodyGesture)
                    && (ts.articulator == Articulator::Tongue)
                    && (pos_cm < tongue_tip_pos_cm - TONGUE_TIP_REGION_CM)
                {
                    has_closure = true;
                }
            }
        }

        // Restore the old state of the gesture tier.
        self.gestures[t] = stored_gestures;

        has_closure
    }

    /// Adds a velic opening gesture such that the opening starts at opening_begin_s and ends at
    /// opening_end_s.
    pub fn add_velic_opening_gesture(&mut self, opening_begin_s: f64, mut opening_end_s: f64) {
        let time_step_s: f64 = 1.0 / CURVE_SAMPLING_RATE as f64;
        const MAX_GESTURE_DURATION_S: f64 = 0.4;

        // Range check: The velic opening duration must be at least 20 ms.
        if opening_end_s < opening_begin_s + 0.020 {
            opening_end_s = opening_begin_s + 0.020;
        }

        // Conservative initialization for the beginning and end of the gesture. For a target VO
        // of 100%, this initialization gives exactly the right gesture boundaries (for tau =
        // 12 ms). For smaller values of the target VO, the gesture length will be expanded to
        // both sides below. If the context vowel is slightly nasalized, the initialized
        // boundaries are not shifted anymore, because the velic port is already open at the
        // intended beginning and end of the opening.
        let mut gesture_begin_s = opening_begin_s - 0.030;
        let mut gesture_end_s = opening_end_s - 0.090;

        // Range check: The gesture must not begin at t < 0.
        if gesture_begin_s <= 0.0 {
            gesture_begin_s = 0.0;
        }

        // Range check: The gesture end must be AFTER the beginning.
        if gesture_end_s < gesture_begin_s + 0.001 {
            gesture_end_s = gesture_begin_s + 0.001;
        }

        // Move the beginning of the gesture in small steps towards the left until an opening is
        // produced at the intended opening beginning.
        let mut has_error = false;

        let mut has_opening = self.has_velic_opening(gesture_begin_s, gesture_end_s, opening_begin_s);

        while !has_opening && !has_error {
            // Move the beginning of the closing gesture to the left.
            gesture_begin_s -= time_step_s;

            has_opening = self.has_velic_opening(gesture_begin_s, gesture_end_s, opening_begin_s);

            if (gesture_begin_s < 0.010) || (gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S) {
                if gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S {
                    // Take the initial time for the gesture begin.
                    gesture_begin_s = opening_begin_s - 0.030;
                }
                has_error = true;
            }
        }

        // If the velic port is closed at the intended end of the opening, move the end of the
        // gesture rightwards in small steps, until the opening just happens.
        has_opening = self.has_velic_opening(gesture_begin_s, gesture_end_s, opening_end_s);
        has_error = false;

        while !has_opening && !has_error {
            // Move the end of the gesture to the right.
            gesture_end_s += time_step_s;
            has_opening = self.has_velic_opening(gesture_begin_s, gesture_end_s, opening_end_s);

            if gesture_end_s - gesture_begin_s > MAX_GESTURE_DURATION_S {
                gesture_end_s = gesture_begin_s + 0.010;
                has_error = true;
            }
        }

        // Put the new gesture into the tier.
        let mut g = gesture(
            gesture_end_s - gesture_begin_s,
            TARGET_VELIC_OPENING,
            "",
            DEFAULT_TIME_CONSTANT_S,
        );
        self.gestures[VELIC].put_gesture(&mut g, gesture_begin_s);
    }

    /// True if the velic port is open at test_time_s, when a velic gesture from gesture_begin_s
    /// to gesture_end_s is put into the tier of velic gestures. The tier is restored afterwards
    /// (the curves are not).
    pub fn has_velic_opening(&mut self, gesture_begin_s: f64, gesture_end_s: f64, test_time_s: f64) -> bool {
        const VELIC_OPENING_THRESHOLD: f64 = 0.01; // Minimally open port (1% of maximum value).

        let mut tract_params = [0.0; NUM_PARAMS];
        let mut glottis_params = [0.0; glottis::MAX_CONTROL_PARAMS];

        // Store the old state of the velic gesture tier.
        let stored_gestures = self.gestures[VELIC].clone();

        // Put the gesture into the tier.
        let mut g = gesture(
            gesture_end_s - gesture_begin_s,
            TARGET_VELIC_OPENING,
            "",
            DEFAULT_TIME_CONSTANT_S,
        );
        self.gestures[VELIC].put_gesture(&mut g, gesture_begin_s);

        // Calculate the parameter curves, the vocal tract parameters, and test the parameter VO.
        self.calc_curves();
        self.get_params(test_time_s, Some(&mut tract_params), Some(&mut glottis_params));

        let has_opening = tract_params[VocalTract::VO] >= VELIC_OPENING_THRESHOLD;

        // Restore the old state of the gesture tier.
        self.gestures[VELIC] = stored_gestures;

        has_opening
    }

    /// Loads the gestural score from an XML file: Ok(false) if the file cannot be parsed, and
    /// an error for a missing or bad attribute (where the C++ throws; the gestures read so far
    /// are kept). all_values_in_range tells whether values had to be corrected.
    pub fn load_gestures_xml(&mut self, file_name: &str, all_values_in_range: &mut bool) -> Result<bool, XmlException> {
        // Assume here that all gesture values are in their valid ranges.
        *all_values_in_range = true;

        // Load and parse the XML data.
        let mut xml_errors: Vec<XmlError> = Vec::new();
        let Some(root_node) = xml_parse_file(file_name, "gestural_score", Some(&mut xml_errors)) else {
            xml_print_errors(&xml_errors);
            return Ok(false);
        };

        // Read the individual gesture sequences.
        let n = root_node.num_child_elements("gesture_sequence");
        let mut these_values_in_range = true;

        for i in 0..n {
            let node = root_node.get_child_element("gesture_sequence", i).unwrap();
            let st = node.get_attribute_string("type")?;

            for k in 0..NUM_GESTURE_TYPES {
                if self.gestures[k].abbr == st {
                    self.gestures[k].read_from_xml(node, &mut these_values_in_range)?;
                    if !these_values_in_range {
                        *all_values_in_range = false;
                        println!("Gesture values out of range for gesture type {}.", k);
                    }
                }
            }
        }

        // Reset the synthesis after loading the score!
        self.reset_sequence();

        Ok(true)
    }

    /// The gestural score as the XML text saveGesturesXml() writes.
    pub fn gestures_xml(&self) -> String {
        let mut os = String::new();
        os.push_str("<gestural_score>\n");
        for s in &self.gestures {
            s.write_to_xml(&mut os, 2);
        }
        os.push_str("</gestural_score>\n");
        os
    }

    /// Saves the gestural score in XML format.
    pub fn save_gestures_xml(&self, file_name: &str) -> bool {
        let Ok(mut f) = std::fs::File::create(file_name) else {
            println!("Error: The file {} could not be opened!", file_name);
            return false;
        };
        use std::io::Write;
        let _ = f.write_all(self.gestures_xml().as_bytes());
        true
    }

    /// Calculates the target sequences and the parameter curves from the gesture sequences.
    /// MUST be called after any change to the score.
    pub fn calc_curves(&mut self) {
        // Convert the gestures into target sequences.
        self.calc_tract_param_targets();
        self.calc_glottis_param_targets();

        // The last sample calc_param_curve() writes (the same computation as there), and the
        // first one after it.
        let score_duration_s = self.get_score_duration_s();
        let mut final_point_index = double_to_int((score_duration_s + 0.010) * CURVE_SAMPLING_RATE as f64);
        if final_point_index >= MAX_CURVE_SAMPLES as i32 {
            final_point_index = MAX_CURVE_SAMPLES as i32 - 1;
        }
        let written = (final_point_index + 1).max(0) as usize;

        // Clear all curves with neutral values. (C++: every sample of every curve. Here: the
        // samples that may hold another value; the rest was cleared with this value before, and
        // nothing has written there since. The curves are public, but are written here and in
        // get_f0_statistic() only, both within the score's duration.)
        let clear = |curve: &mut [f64], tail: &mut Option<(usize, u64)>, value: f64, tail_value: f64| -> usize {
            // (Also what calc_param_curve() may write below: for F0 these samples are converted.)
            let cleared = match *tail {
                Some((from, bits)) if bits == tail_value.to_bits() => from.max(written).min(curve.len()),
                _ => curve.len(),
            };
            curve[..cleared].fill(value);
            *tail = Some((written.min(curve.len()), tail_value.to_bits()));
            cleared
        };

        for i in 0..NUM_PARAMS {
            let neutral = self.vocal_tract.param[i].neutral;
            clear(&mut self.tract_param_curve[i], &mut self.tract_curve_tail[i], neutral, neutral);
        }

        let num_glottis_params = self.glottis.base().control_param.len();
        // The samples of the F0 curve that are not known to hold the neutral value in Hz.
        let mut f0_cleared = MAX_CURVE_SAMPLES;
        for i in 0..num_glottis_params {
            let mut neutral = self.glottis.base().control_param[i].neutral;
            let mut tail_value = neutral;
            // For F0, initialize the neutral value in st. They will be converted back into Hz
            // below after filtering the st-targets.
            if i == glottis::FREQUENCY {
                neutral = Self::get_f0_st(neutral);
                tail_value = Self::get_f0_hz(neutral);
            }
            let cleared = clear(&mut self.glottis_param_curve[i], &mut self.glottis_curve_tail[i], neutral, tail_value);
            if i == glottis::FREQUENCY {
                f0_cleared = cleared;
            }
        }

        // Convert the targets into time signals.
        for i in 0..NUM_PARAMS {
            calc_param_curve(&mut self.tract_param_targets[i], &mut self.tract_param_curve[i], score_duration_s);
        }

        for i in 0..num_glottis_params {
            calc_param_curve(&mut self.glottis_param_targets[i], &mut self.glottis_param_curve[i], score_duration_s);
        }

        // The targets and their slopes for F0 are expressed in semitones, but we want the final
        // parameter curve to be in Hz. So, transform the values here. (C++: every sample. Here:
        // those that were cleared or written above; the rest holds the neutral value in Hz.)
        let curve = &mut self.glottis_param_curve[glottis::FREQUENCY];
        let n = f0_cleared.min(curve.len());
        for x in curve[..n].iter_mut() {
            *x = Self::get_f0_hz(*x);
        }
    }

    /// The values of the parameter curves for the vocal tract (NUM_PARAMS) and the glottis (its
    /// control parameters) at pos_s, interpolated between adjacent curve points.
    pub fn get_params(&self, pos_s: f64, vocal_tract_params: Option<&mut [f64]>, glottis_params: Option<&mut [f64]>) {
        let sampling_period_s: f64 = 1.0 / CURVE_SAMPLING_RATE as f64;
        let mut index = double_to_int(pos_s * CURVE_SAMPLING_RATE as f64);
        // numSamples should be equal for all parameter curves!
        let num_samples = self.tract_param_curve[0].len() as i32;
        let mut s = (pos_s - index as f64 * sampling_period_s) / sampling_period_s;
        let mut s1 = 1.0 - s;

        // For safety!
        if index < 0 {
            index = 0;
        }

        if index > MAX_CURVE_SAMPLES as i32 - 2 {
            index = MAX_CURVE_SAMPLES as i32 - 2;
            s = 0.0;
            s1 = 1.0;
        }

        if index >= num_samples - 1 {
            index = num_samples - 2;
            s = 1.0;
            s1 = 0.0;
        }

        let index = index as usize;

        if let Some(p) = vocal_tract_params {
            for i in 0..NUM_PARAMS {
                p[i] = s1 * self.tract_param_curve[i][index] + s * self.tract_param_curve[i][index + 1];
            }
        }

        if let Some(p) = glottis_params {
            let num_glottis_params = self.glottis.base().control_param.len();
            for i in 0..num_glottis_params {
                p[i] = s1 * self.glottis_param_curve[i][index] + s * self.glottis_param_curve[i][index + 1];
            }
        }
    }

    /// The duration of the gestural score in seconds: that of the longest gesture sequence.
    pub fn get_score_duration_s(&self) -> f64 {
        let mut duration_s = 0.0;
        for s in &self.gestures {
            let sequence_dur_s = s.get_duration_s();
            if sequence_dur_s > duration_s {
                duration_s = sequence_dur_s;
            }
        }
        duration_s
    }

    // ************************************************************************
    // Manipulation functions.
    // ************************************************************************

    /// Moves the whole F0 curve up or down by the given offset in semitones.
    pub fn change_f0_offset(&mut self, delta_f0_st: f64) {
        println!("Changing F0 offset by {} st.", printf_fixed(delta_f0_st, 2));

        let sequence = &mut self.gestures[F0];
        let (min_value, max_value) = (sequence.min_value, sequence.max_value);

        for g in sequence.gesture.iter_mut() {
            g.d_val += delta_f0_st;

            if g.d_val < min_value {
                g.d_val = min_value;
                println!("F0 target value has been limited to {}.", printf_fixed(min_value, 4));
            }

            if g.d_val > max_value {
                g.d_val = max_value;
                println!("F0 target value has been limited to {}.", printf_fixed(max_value, 4));
            }
        }

        // Important:
        self.calc_curves();
    }

    /// Limits the slopes of the F0 gestures (for changeF0Range() and changeF0TargetSlope()).
    fn limit_f0_slope(g: &mut Gesture, min_slope: f64, max_slope: f64) {
        if g.slope < min_slope {
            g.slope = min_slope;
            println!("F0 slope has been limited to {}.", printf_fixed(min_slope, 4));
        }

        if g.slope > max_slope {
            g.slope = max_slope;
            println!("F0 slope has been limited to {}.", printf_fixed(max_slope, 4));
        }
    }

    /// Corrects the change in the mean F0 since old_f0_mean_st (for changeF0Range() and
    /// changeF0TargetSlope()).
    fn correct_f0_mean(&mut self, old_f0_mean_st: f64) {
        // Get the new F0 statistics.
        let (new_f0_mean_st, _, _, _) = self.get_f0_statistic();

        // Correct the induced change in the mean F0.
        let f0_mean_diff_st = new_f0_mean_st - old_f0_mean_st;
        println!(
            "The mean F0 was changed by {} st and will hence be corrected by {} st.",
            printf_fixed(f0_mean_diff_st, 2),
            printf_fixed(-f0_mean_diff_st, 2)
        );

        self.change_f0_offset(-f0_mean_diff_st);

        // Important:
        self.calc_curves();
    }

    /// Changes the range of the F0 targets by the given factor. Afterwards the whole contour is
    /// moved up or down such that the average F0 in semitones is the same as before.
    pub fn change_f0_range(&mut self, factor: f64) {
        // Get the current (old) F0 statistics.
        let (old_f0_mean_st, _, _, _) = self.get_f0_statistic();

        // Scale all F0 target values and slopes up by the given factor.
        println!("Scaling F0 range by the factor {}.", printf_fixed(factor, 2));

        let sequence = &mut self.gestures[F0];
        let (min_slope, max_slope) = (sequence.min_slope, sequence.max_slope);

        for g in sequence.gesture.iter_mut() {
            g.d_val *= factor;
            g.slope *= factor;

            // Don't check the boundaries of the F0 values, because they may temporarily exceed
            // the boundaries, because the whole F0 contour is shifted (corrected) further below!
            Self::limit_f0_slope(g, min_slope, max_slope);
        }

        self.correct_f0_mean(old_f0_mean_st);
    }

    /// Changes the slope of all F0 gestures by the given delta value.
    pub fn change_f0_target_slope(&mut self, delta_slope_st_s: f64) {
        // Get the current (old) F0 statistics.
        let (old_f0_mean_st, _, _, _) = self.get_f0_statistic();

        // Changing all F0 target slopes by adding the given number of semitones.
        println!("Changing all F0 target slopes by adding {} semitones.", printf_fixed(delta_slope_st_s, 2));

        let sequence = &mut self.gestures[F0];
        let (min_slope, max_slope) = (sequence.min_slope, sequence.max_slope);

        for g in sequence.gesture.iter_mut() {
            g.slope += delta_slope_st_s;

            // Don't check the boundaries of the F0 values, because they may temporarily exceed
            // the boundaries, because the whole F0 contour is shifted (corrected) further below!
            Self::limit_f0_slope(g, min_slope, max_slope);
        }

        self.correct_f0_mean(old_f0_mean_st);
    }

    /// Substitutes all glottal shape gestures with the name old_shape_name by new_shape_name,
    /// e.g. all breathy phonation gestures by modal phonation gestures.
    pub fn substitute_glottal_shapes(&mut self, old_shape_name: &str, new_shape_name: &str) {
        println!("Substituting glottal shape '{}' by '{}'.", until_nul(old_shape_name), until_nul(new_shape_name));

        for g in self.gestures[GLOTTAL_SHAPE].gesture.iter_mut() {
            if g.s_val == old_shape_name {
                g.s_val = new_shape_name.to_string();
            }
        }

        // Important:
        self.calc_curves();
    }

    /// Scales the subglottal pressure by the given factor.
    pub fn change_subglottal_pressure(&mut self, factor: f64) {
        println!("Changing subglottal pressure by the factor {}.", printf_fixed(factor, 2));

        let sequence = &mut self.gestures[PRESSURE];
        let (min_value, max_value) = (sequence.min_value, sequence.max_value);

        for g in sequence.gesture.iter_mut() {
            g.d_val *= factor;

            if g.d_val < min_value {
                g.d_val = min_value;
                println!("Pressure has been limited to {} dPa.", double_to_int(min_value));
            }

            if g.d_val > max_value {
                g.d_val = max_value;
                println!("Pressure has been limited to {} dPa.", double_to_int(max_value));
            }
        }

        // Important:
        self.calc_curves();
    }

    /// The F0 mean and standard deviation of the model F0 curve: (f0Mean_st, f0Sd_st,
    /// f0Mean_Hz, f0Sd_Hz).
    pub fn get_f0_statistic(&mut self) -> (f64, f64, f64, f64) {
        self.calc_curves();

        // After calcCurves(), the values in glottisParamCurve[Glottis::FREQUENCY][i] are in Hz!
        // C++: a score longer than 60 s reads beyond the end of the curve; here that panics.
        let num_samples =
            double_to_int(self.get_score_duration_s() * CURVE_SAMPLING_RATE as f64) - 1;

        if num_samples < 1 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let n = num_samples as usize;

        let curve = &mut self.glottis_param_curve[glottis::FREQUENCY];

        let mut f0_mean_hz = 0.0;
        let mut f0_sd_hz = 0.0;
        for i in 0..n {
            f0_mean_hz += curve[i];
        }

        f0_mean_hz /= num_samples as f64;

        for i in 0..n {
            let d = curve[i] - f0_mean_hz;
            f0_sd_hz += d * d;
        }
        f0_sd_hz /= num_samples as f64;
        f0_sd_hz = f0_sd_hz.sqrt();

        // Transform the F0 values to semitones and then calculate mean and standard deviation.
        for i in 0..n {
            curve[i] = Self::get_f0_st(curve[i]);
        }

        let mut f0_mean_st = 0.0;
        let mut f0_sd_st = 0.0;
        for i in 0..n {
            f0_mean_st += curve[i];
        }

        f0_mean_st /= num_samples as f64;

        for i in 0..n {
            let d = curve[i] - f0_mean_st;
            f0_sd_st += d * d;
        }
        f0_sd_st /= num_samples as f64;
        f0_sd_st = f0_sd_st.sqrt();

        // Important: Calculate the F0 samples in Hz again!
        self.calc_curves();

        (f0_mean_st, f0_sd_st, f0_mean_hz, f0_sd_hz)
    }

    /// Scales the length of all gestures with the given factor, such that the utterance is
    /// spoken slower or faster. The slopes of F0 gestures are also changed accordingly.
    pub fn change_duration(&mut self, mut factor: f64) {
        if factor > 4.0 {
            factor = 4.0;
            println!("Factor for change of gestural score duration has been limited to 4.0.");
        }

        if factor < 0.25 {
            factor = 0.25;
            println!("Factor for change of gestural score duration has been limited to 0.25.");
        }

        println!("Changing gestural score duration by the factor {}.", printf_fixed(factor, 2));

        for (i, sequence) in self.gestures.iter_mut().enumerate() {
            let (min_slope, max_slope) = (sequence.min_slope, sequence.max_slope);

            for g in sequence.gesture.iter_mut() {
                g.duration_s *= factor;

                if i == F0 {
                    g.slope /= factor;

                    if g.slope < min_slope {
                        g.slope = min_slope;
                        println!("F0 target slope has been limited to {}.", printf_fixed(min_slope, 4));
                    }

                    if g.slope > max_slope {
                        g.slope = max_slope;
                        println!("F0 target slope has been limited to {}.", printf_fixed(max_slope, 4));
                    }
                }
            }
        }

        self.calc_curves();
    }

    /// Changes the time constant of all gestures by the given factor.
    pub fn change_time_constants(&mut self, factor: f64) {
        println!("Changing all time constants in the gestural score by the factor {}.", printf_fixed(factor, 2));

        for sequence in self.gestures.iter_mut() {
            let (min_tau_s, max_tau_s) = (sequence.min_tau_s, sequence.max_tau_s);

            for g in sequence.gesture.iter_mut() {
                g.tau_s *= factor;

                if g.tau_s < min_tau_s {
                    g.tau_s = min_tau_s;
                    println!("Time constant has been limited to {}.", printf_fixed(min_tau_s, 4));
                }

                if g.tau_s > max_tau_s {
                    g.tau_s = max_tau_s;
                    println!("Time constant has been limited to {}.", printf_fixed(max_tau_s, 4));
                }
            }
        }

        self.calc_curves();
    }

    // ************************************************************************
    // The vowel subspace and the context-dependent consonants.
    // ************************************************************************

    /// The pseudo-inverse of the matrix M with m.len() rows and two columns, into inv_m (two
    /// rows of m.len(), row-major: invM[y*numRows + x]).
    pub fn get_pseudo_inverse_nx2(m: &[[f64; 2]], inv_m: &mut [f64]) {
        let num_rows = m.len();

        // Calculate M^T * M (which is a 2x2 matrix).
        let mut a = [[0.0f64; 2]; 2];
        for x in 0..2 {
            for y in 0..2 {
                let mut sum = 0.0;
                for k in 0..num_rows {
                    sum += m[k][y] * m[k][x];
                }
                a[x][y] = sum;
            }
        }

        // Invert A to obtain B.
        const EPSILON: f64 = 0.000000001;

        let mut det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if det.abs() < EPSILON {
            det = EPSILON;
        }
        let b = [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]];

        // Calculate B * M^T to obtain the pseudo-inverse of M.
        for x in 0..num_rows {
            for y in 0..2 {
                inv_m[y * num_rows + x] = b[y][0] * m[x][0] + b[y][1] * m[x][1];
            }
        }
    }

    /// Maps the given vocal tract shape into the subspace spanned by the three corner vowels
    /// /a/, /i/, and /u/: (alphaTongue, betaTongue, alphaLips, betaLips). The tongue shape and
    /// the lip shape are mapped individually so that lip rounding is independent from tongue
    /// position: x = x_a + alpha*(x_i - x_a) + beta*(x_u - x_a), by the pseudo-inverse of the
    /// coefficient matrix. All zero if one of the three shapes is missing.
    pub fn map_to_vowel_subspace(vt: &VocalTract, vocal_tract_params: &[f64]) -> (f64, f64, f64, f64) {
        // Get the indices of the vocal tract shapes for the vowels /i/, /a/, and /u/.
        let shape_index_a = vt.get_shape_index("a");
        let shape_index_i = vt.get_shape_index("i");
        let shape_index_u = vt.get_shape_index("u");

        // Return if one of the shapes was not found.
        if (shape_index_a == -1) || (shape_index_i == -1) || (shape_index_u == -1) {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let sa = &vt.shapes[shape_index_a as usize].param;
        let si = &vt.shapes[shape_index_i as usize].param;
        let su = &vt.shapes[shape_index_u as usize].param;

        // Map the TONGUE SHAPE of the given shape to the subspace defined by the shapes for /a/,
        // /i/, and /u/: the list of vocal tract parameters to map the tongue shape.
        const NUM_TONGUE_PARAMS: usize = 17;
        const TONGUE_PARAM_INDEX: [usize; NUM_TONGUE_PARAMS] = [
            VocalTract::HX,
            VocalTract::HY,
            VocalTract::JX,
            VocalTract::JA,
            VocalTract::VS,
            VocalTract::VO,
            VocalTract::TCX,
            VocalTract::TCY,
            VocalTract::TTX,
            VocalTract::TTY,
            VocalTract::TBX,
            VocalTract::TBY,
            VocalTract::TRX,
            VocalTract::TRY,
            VocalTract::TS1,
            VocalTract::TS2,
            VocalTract::TS3,
        ];

        // Calculate matrix and solution vector for the first LSE.
        let mut m = [[0.0f64; 2]; NUM_TONGUE_PARAMS]; // Mapping matrix
        let mut v = [0.0f64; NUM_TONGUE_PARAMS]; // Solution vector

        for i in 0..NUM_TONGUE_PARAMS {
            let p = TONGUE_PARAM_INDEX[i];
            // Matrix column for the vector x_i - x_a.
            m[i][0] = si[p] - sa[p];
            // Matrix column for the vector x_u - x_a.
            m[i][1] = su[p] - sa[p];
            // Solution vector = x_given - x_a
            v[i] = vocal_tract_params[p] - sa[p];
        }

        // The overdetermined system of equations is now M*(alpha beta)^T = b. To get the best
        // estimate of alpha, beta in the least square sense, calculate (alpha beta)^T = inv(M)*b.
        let mut inv_m = [0.0f64; 2 * NUM_TONGUE_PARAMS];
        Self::get_pseudo_inverse_nx2(&m, &mut inv_m);

        let mut alpha_tongue = 0.0;
        let mut beta_tongue = 0.0;
        for i in 0..NUM_TONGUE_PARAMS {
            alpha_tongue += inv_m[i] * v[i];
            beta_tongue += inv_m[NUM_TONGUE_PARAMS + i] * v[i];
        }

        // Map the LIP SHAPE of the given shape to the subspace defined by the shapes for /a/,
        // /i/, and /u/. Let the coefficient matrix be (a b; c d) and the solution vector (x y).
        let a = si[VocalTract::LP] - sa[VocalTract::LP];
        let b = su[VocalTract::LP] - sa[VocalTract::LP];
        let c = si[VocalTract::LD] - sa[VocalTract::LD];
        let d = su[VocalTract::LD] - sa[VocalTract::LD];

        let x = vocal_tract_params[VocalTract::LP] - sa[VocalTract::LP];
        let y = vocal_tract_params[VocalTract::LD] - sa[VocalTract::LD];

        const EPSILON: f64 = 0.000000001;
        let mut det = a * d - b * c;
        if det.abs() < EPSILON {
            det = EPSILON;
        }

        let alpha_lips = (x * d - b * y) / det;
        let beta_lips = (a * y - x * c) / det;

        (alpha_tongue, beta_tongue, alpha_lips, beta_lips)
    }

    /// Limits the coordinates (alpha, beta) of a vowel on the a-i-u-subspace into the region
    /// that is defined by the lines between /a/, /i/, and /u/: 0 <= alpha <= 1; 0 <= beta <= 1;
    /// alpha + beta <= 1.
    pub fn limit_vowel_subspace_coord(
        alpha_tongue: &mut f64,
        beta_tongue: &mut f64,
        alpha_lips: &mut f64,
        beta_lips: &mut f64,
    ) {
        for (alpha, beta) in [(alpha_tongue, beta_tongue), (alpha_lips, beta_lips)] {
            if *alpha < 0.0 {
                *alpha = 0.0;
            }
            if *alpha > 1.0 {
                *alpha = 1.0;
            }
            if *beta < 0.0 {
                *beta = 0.0;
            }
            if *beta > 1.0 {
                *beta = 1.0;
            }
            if *alpha + *beta > 1.0 {
                let d = *alpha + *beta - 1.0;
                *alpha -= 0.5 * d;
                *beta -= 0.5 * d;
            }
        }
    }

    /// Interpolates the consonantal vocal tract shape with the given name (e.g.
    /// "tt-alveolar-closure") between its three prototypes in the context of the vowels /a/,
    /// /i/, and /u/: x = x_a + alpha*(x_i - x_a) + beta*(x_u - x_a), the tongue and the lips
    /// with their own alpha and beta. Without the three prototypes, the neutral vocal tract and
    /// false.
    pub fn get_context_dependent_consonant(
        vt: &VocalTract,
        name: &str,
        alpha_tongue: f64,
        beta_tongue: f64,
        alpha_lips: f64,
        beta_lips: f64,
        consonant_params: &mut [f64],
    ) -> bool {
        // C++: the name is a const char*, so it ends at a NUL.
        let n = until_nul(name);
        let consonant_index_a = vt.get_shape_index(&format!("{}(a)", n));
        let consonant_index_i = vt.get_shape_index(&format!("{}(i)", n));
        let consonant_index_u = vt.get_shape_index(&format!("{}(u)", n));

        if (consonant_index_a == -1) || (consonant_index_i == -1) || (consonant_index_u == -1) {
            // Set the neutral vocal tract.
            for i in 0..NUM_PARAMS {
                consonant_params[i] = vt.param[i].neutral;
            }
            return false;
        }

        let ca = &vt.shapes[consonant_index_a as usize].param;
        let ci = &vt.shapes[consonant_index_i as usize].param;
        let cu = &vt.shapes[consonant_index_u as usize].param;

        for i in 0..NUM_PARAMS {
            consonant_params[i] = ca[i] + alpha_tongue * (ci[i] - ca[i]) + beta_tongue * (cu[i] - ca[i]);
        }

        // The two lip parameters are interpolated independently with alphaLips and betaLips.
        for i in [VocalTract::LP, VocalTract::LD] {
            consonant_params[i] = ca[i] + alpha_lips * (ci[i] - ca[i]) + beta_lips * (cu[i] - ca[i]);
        }

        true
    }

    /// getContextDependentConsonant(vt, consonantName, contextVowelName, consonantParams): the
    /// vocal tract parameters of the consonant (e.g. "tt-alveolar-closure") coarticulated in the
    /// context of the vowel (schwa, or the neutral tract, if there is no such vowel).
    pub fn get_context_dependent_consonant_for_vowel(
        vt: &VocalTract,
        consonant_name: &str,
        context_vowel_name: &str,
        consonant_params: &mut [f64],
    ) -> bool {
        // Obtain the vocal tract parameters of the context vowel.
        let mut context_vowel_params = [0.0f64; NUM_PARAMS];

        let mut shape_index = vt.get_shape_index(until_nul(context_vowel_name));

        // Try to get the index of Schwa.
        if shape_index == -1 {
            shape_index = vt.get_shape_index("@");
        }

        if shape_index == -1 {
            for k in 0..NUM_PARAMS {
                context_vowel_params[k] = vt.param[k].neutral;
            }
        } else {
            context_vowel_params.copy_from_slice(&vt.shapes[shape_index as usize].param);
        }

        // Get the coordinates of the context vowel in the 2D-vowel subspace.
        let (mut alpha_tongue, mut beta_tongue, mut alpha_lips, mut beta_lips) =
            Self::map_to_vowel_subspace(vt, &context_vowel_params);
        Self::limit_vowel_subspace_coord(&mut alpha_tongue, &mut beta_tongue, &mut alpha_lips, &mut beta_lips);

        // Get the context-dependent consonant parameters.
        Self::get_context_dependent_consonant(
            vt,
            consonant_name,
            alpha_tongue,
            beta_tongue,
            alpha_lips,
            beta_lips,
            consonant_params,
        )
    }

    /// The cross-sectional area of the constriction in the vocal tract for the given vocal
    /// tract parameters, in the region of the area function that is typical for the given
    /// (consonantal) gesture type: LipGesture, TongueTipGesture or TongueBodyGesture (1000000
    /// for the others). The vocal tract is calculated for the parameters.
    pub fn get_constriction_area_cm2(vt: &mut VocalTract, vocal_tract_params: &[f64], gesture_type: GestureType) -> f64 {
        // Calculate the vocal tract shape for the given parameters.
        for i in 0..NUM_PARAMS {
            vt.param[i].x = vocal_tract_params[i];
        }
        vt.calculate_all();

        // Determine the minimal cross-sectional area depending on the gesture type.
        let mut constriction_area_cm2 = 1000000.0; // Very big value by default.
        let n = VocalTract::NUM_TUBE_SECTIONS as usize;

        if gesture_type == LipGesture {
            for ts in vt.tube_section.iter() {
                if (ts.articulator == Articulator::LowerLip) && (ts.area < constriction_area_cm2) {
                    constriction_area_cm2 = ts.area;
                }
            }
        } else {
            // We look for a constriction formed with the tongue body or tongue tip. Determine
            // the first section of the "tongue tip part". Therefore, find the last tongue
            // section first.
            let mut last_tongue_section = 0;
            for i in 1..n {
                if vt.tube_section[i].articulator == Articulator::Tongue {
                    last_tongue_section = i;
                }
            }

            let mut first_tongue_tip_section = last_tongue_section;
            let mut summed_length_cm = vt.tube_section[first_tongue_tip_section].length;

            // Count so many previous sections to the tongue tip that the tongue tip is at least
            // 2 cm long.
            while (first_tongue_tip_section > 0) && (summed_length_cm < 2.0) {
                first_tongue_tip_section -= 1;
                summed_length_cm += vt.tube_section[first_tongue_tip_section].length;
            }

            // Determine the minimum area in the respective regions.
            if gesture_type == TongueTipGesture {
                for ts in vt.tube_section[first_tongue_tip_section..n].iter() {
                    if (ts.articulator == Articulator::Tongue) && (ts.area < constriction_area_cm2) {
                        constriction_area_cm2 = ts.area;
                    }
                }
            } else if gesture_type == TongueBodyGesture {
                for ts in vt.tube_section[..first_tongue_tip_section].iter() {
                    if (ts.articulator == Articulator::Tongue) && (ts.area < constriction_area_cm2) {
                        constriction_area_cm2 = ts.area;
                    }
                }
            }
        }

        constriction_area_cm2
    }

    /// The F0 given by freq_hz in semitones relative to REFERENCE_FREQUENCY.
    pub fn get_f0_st(mut freq_hz: f64) -> f64 {
        if freq_hz < 1.0 {
            freq_hz = 1.0;
        }
        12.0 * (freq_hz / REFERENCE_FREQUENCY).ln() / 2.0f64.ln()
    }

    /// A frequency in semitones in Hz.
    pub fn get_f0_hz(freq_st: f64) -> f64 {
        // pow(2, x): black_box keeps LLVM from turning it into exp2(x).
        REFERENCE_FREQUENCY * std::hint::black_box(2.0f64).powf(freq_st / 12.0)
    }

    // ************************************************************************
    // The target sequences and the parameter curves.
    // ************************************************************************

    fn calc_tract_param_targets(&mut self) {
        const MAX_SLICES: usize = 1024;
        const NUM_TRACT_GESTURE_TYPES: usize = 5;

        // slice[k][i]: the C++ array of MAX_SLICES slices; slice[num_slices] is written, also
        // when it is the last one, which is then not counted.
        let mut slice: Vec<[Gesture; NUM_TRACT_GESTURE_TYPES]> = Vec::new();
        let mut pos_s = 0.0;
        let mut index = [0i32; NUM_TRACT_GESTURE_TYPES];
        let mut gesture_pos_s = [0.0f64; NUM_TRACT_GESTURE_TYPES];
        let mut num_slices = 0usize;
        let mut g = Gesture::default();
        let sequence = &self.gestures;

        // Split the gestures in smaller pieces. Each boundary between two gestures in the
        // original score is introduced in all other gesture rows.
        while (0..NUM_TRACT_GESTURE_TYPES).any(|i| index[i] < sequence[i].num_gestures()) {
            // Find the next nearest border from position pos_s.
            let mut k: i32 = -1;
            let mut nearest_pos_s = 1000000.0;

            for i in 0..NUM_TRACT_GESTURE_TYPES {
                if index[i] < sequence[i].num_gestures() {
                    let d = sequence[i].gesture[index[i] as usize].duration_s;
                    if gesture_pos_s[i] + d < nearest_pos_s {
                        nearest_pos_s = gesture_pos_s[i] + d;
                        k = i as i32;
                    }
                }
            }

            // C++: without a border before 1000000 s (a NaN duration, or more than that in a
            // tier), the loop never ends. Here it stops.
            if k == -1 {
                break;
            }

            // Add gesture slices from pos_s to the end of the found gesture.
            if nearest_pos_s > pos_s {
                let slice_duration_s = nearest_pos_s - pos_s;
                let mut row: [Gesture; NUM_TRACT_GESTURE_TYPES] = Default::default();
                for i in 0..NUM_TRACT_GESTURE_TYPES {
                    if index[i] < sequence[i].num_gestures() {
                        g = sequence[i].gesture[index[i] as usize].clone();
                    } else {
                        // Create a neutral gesture.
                        g.d_val = sequence[i].min_value;
                        g.tau_s = sequence[i].min_tau_s;
                        g.neutral = true;
                        g.s_val.clear();
                    }
                    g.duration_s = slice_duration_s;
                    row[i] = g.clone();
                }
                if slice.len() == num_slices {
                    slice.push(row);
                } else {
                    slice[num_slices] = row;
                }

                // Prevent excessive array index.
                if num_slices < MAX_SLICES - 1 {
                    num_slices += 1;
                }
            }

            let k = k as usize;
            pos_s = nearest_pos_s;
            gesture_pos_s[k] = nearest_pos_s;
            index[k] += 1;
        }

        // Make that neutral consonantal gestures get the value/name of the last previous
        // non-neutral gesture.
        for i in 1..=3 {
            for k in 1..num_slices {
                if slice[k][i].s_val.is_empty() || slice[k][i].neutral {
                    slice[k][i].s_val = slice[k - 1][i].s_val.clone();
                    // Make all consonant gestures without a name/value neutral!
                    slice[k][i].neutral = true;
                }
            }
        }

        // Calculate the vocal tract parameter targets for each slice.
        const NUM_CONSONANT_TYPES: usize = 3;
        let mut target_value = [0.0f64; NUM_PARAMS];
        let mut target_tau = [0.0f64; NUM_PARAMS];
        let mut consonant_param = [[0.0f64; NUM_PARAMS]; NUM_CONSONANT_TYPES];
        let vt: &VocalTract = &*self.vocal_tract;

        // Clear all targets.
        for t in self.tract_param_targets.iter_mut() {
            t.clear();
        }

        for s in slice.iter().take(num_slices) {
            // Set the target values to the vowel gesture shape.
            let mut shape_index = vt.get_shape_index(&s[VOWEL].s_val);
            let vowel_tau = s[VOWEL].tau_s;

            // Try to get the index of Schwa.
            if shape_index == -1 {
                shape_index = vt.get_shape_index("@");
            }

            if shape_index == -1 {
                for k in 0..NUM_PARAMS {
                    target_value[k] = vt.param[k].neutral;
                    target_tau[k] = vowel_tau;
                }
            } else {
                for k in 0..NUM_PARAMS {
                    target_value[k] = vt.shapes[shape_index as usize].param[k];
                    target_tau[k] = vowel_tau;
                }
            }

            // Get the coordinates of the vowel shape in the 2D-vowel subspace.
            let (mut alpha_tongue, mut beta_tongue, mut alpha_lips, mut beta_lips) =
                Self::map_to_vowel_subspace(vt, &target_value);
            Self::limit_vowel_subspace_coord(&mut alpha_tongue, &mut beta_tongue, &mut alpha_lips, &mut beta_lips);

            // Modify the target values and taus by consonantal gestures.
            let consonant = [&s[LIP], &s[TONGUE_TIP], &s[TONGUE_BODY]];
            let mut consonant_exists = [false; NUM_CONSONANT_TYPES];

            let mut num_active_consonants = 0;
            let mut consonant_tau_sum = 0.0;
            let mut consonant_param_sum = [0.0f64; NUM_PARAMS];

            for k in 0..NUM_CONSONANT_TYPES {
                if !consonant[k].neutral {
                    consonant_exists[k] = Self::get_context_dependent_consonant(
                        vt,
                        &consonant[k].s_val,
                        alpha_tongue,
                        beta_tongue,
                        alpha_lips,
                        beta_lips,
                        &mut consonant_param[k],
                    );

                    // Consonant is not neutral and exists.
                    if consonant_exists[k] {
                        num_active_consonants += 1;
                        consonant_tau_sum += consonant[k].tau_s;
                        for m in 0..NUM_PARAMS {
                            consonant_param_sum[m] += consonant_param[k][m];
                        }
                    }
                }
            }

            // Modify the target values and taus of the vowel when at least one consonant is
            // active.
            if num_active_consonants > 0 {
                for m in 0..NUM_PARAMS {
                    target_value[m] = consonant_param_sum[m] / num_active_consonants as f64;
                    target_tau[m] = consonant_tau_sum / num_active_consonants as f64;
                }

                // Each consonant has FULL CONTROL of its primary articulator.

                // Labial consonant:
                if consonant_exists[0] {
                    target_value[VocalTract::LP] = consonant_param[0][VocalTract::LP];
                    target_value[VocalTract::LD] = consonant_param[0][VocalTract::LD];
                }

                // Tongue tip consonant:
                if consonant_exists[1] {
                    target_value[VocalTract::TTX] = consonant_param[1][VocalTract::TTX];
                    target_value[VocalTract::TTY] = consonant_param[1][VocalTract::TTY];
                    target_value[VocalTract::TS3] = consonant_param[1][VocalTract::TS3];
                }

                // Tongue body consonant:
                if consonant_exists[2] {
                    target_value[VocalTract::TCX] = consonant_param[2][VocalTract::TCX];
                    target_value[VocalTract::TCY] = consonant_param[2][VocalTract::TCY];
                    target_value[VocalTract::TS2] = consonant_param[2][VocalTract::TS2];
                }
            }

            // Overwrite the velum targets by the velum gestures.
            if !s[VELIC].neutral {
                target_value[VocalTract::VO] = s[VELIC].d_val;
                target_tau[VocalTract::VO] = s[VELIC].tau_s;
            }

            // Add the same targets to the different target sequences (VT parameter targets have
            // no slopes).
            for k in 0..NUM_PARAMS {
                self.tract_param_targets[k].push(Target {
                    duration: s[VOWEL].duration_s,
                    value: target_value[k],
                    tau_s: target_tau[k],
                    slope: 0.0,
                });
            }
        }

        // Apply the intrinsic, direction-dependent velocities of the parameters (articulators)
        // to the time constants of the targets.
        const EPSILON: f64 = 0.001;

        for k in 0..NUM_PARAMS {
            let targets = &mut self.tract_param_targets[k];

            for i in 1..targets.len() {
                // Depending on whether the parameter value increases or decreases, a different
                // velocity factor is applied.
                let mut velocity_factor = if targets[i].value > targets[i - 1].value {
                    vt.anatomy.positive_velocity_factor[k]
                } else {
                    vt.anatomy.negative_velocity_factor[k]
                };

                if velocity_factor.abs() < EPSILON {
                    velocity_factor = EPSILON;
                }

                // For an INCREASE of the velocity, REDUCE the time constant.
                targets[i].tau_s /= velocity_factor;
            }
        }
    }

    fn calc_glottis_param_targets(&mut self) {
        let base = self.glottis.base();
        let num_glottis_params = base.control_param.len();

        // Clear all targets.
        for t in self.glottis_param_targets.iter_mut().take(num_glottis_params) {
            t.clear();
        }

        // Convert the glottal shape gestures into targets.
        const FIRST_SHAPE_PARAM: usize = 2; // "0" is F0 and "1" is lung pressure.

        for g in &self.gestures[GLOTTAL_SHAPE].gesture {
            let shape = base.get_shape(&g.s_val);
            for k in FIRST_SHAPE_PARAM..num_glottis_params {
                let value = match shape {
                    Some(shape) => shape.control_param[k],
                    None => base.control_param[k].neutral,
                };
                self.glottis_param_targets[k].push(Target { duration: g.duration_s, tau_s: g.tau_s, value, slope: 0.0 });
            }
        }

        // Convert the F0 gestures into targets.
        for g in &self.gestures[F0].gesture {
            self.glottis_param_targets[glottis::FREQUENCY].push(Target {
                duration: g.duration_s,
                tau_s: g.tau_s,
                value: g.d_val,
                slope: g.slope,
            });
        }

        // Convert the lung pressure gestures into targets.
        for g in &self.gestures[PRESSURE].gesture {
            self.glottis_param_targets[glottis::PRESSURE].push(Target {
                duration: g.duration_s,
                tau_s: g.tau_s,
                value: g.d_val,
                slope: g.slope,
            });
        }
    }
}

/// Calculates the filter response analytically and then samples this curve to obtain the
/// paramCurve[] samples using a 5th-order system. (A member function in the C++; it reads the
/// score duration, which is passed here.)
fn calc_param_curve(param_targets: &mut [Target], param_curve: &mut [f64], score_duration_s: f64) {
    const EPSILON: f64 = 0.000000001;

    if param_targets.is_empty() {
        return;
    }

    let num_targets = param_targets.len();
    let mut target_index = 0;
    let mut target_pos_s = 0.0;

    // The last sample to consider.
    let mut final_point_index =
        double_to_int((score_duration_s + 0.010) * CURVE_SAMPLING_RATE as f64);
    if final_point_index >= MAX_CURVE_SAMPLES as i32 {
        final_point_index = MAX_CURVE_SAMPLES as i32 - 1;
    }

    let mut target = param_targets[target_index];
    if target.tau_s.abs() < EPSILON {
        target.tau_s = EPSILON;
        param_targets[target_index].tau_s = EPSILON;
    }
    let mut a = -1.0 / target.tau_s;
    let mut a2 = a * a;
    let mut a3 = a2 * a;
    let mut a4 = a3 * a;

    // Coefficients for the initial target are all zero -> we follow the target exactly.
    let mut c0 = 0.0;
    let mut c1 = 0.0;
    let mut c2 = 0.0;
    let mut c3 = 0.0;
    let mut c4 = 0.0;

    let mut i = 0;
    while i <= final_point_index {
        let t_s = i as f64 / CURVE_SAMPLING_RATE as f64;

        while (t_s > target_pos_s + target.duration) && (target_index < num_targets - 1) {
            // Calculate y(t) and its derivatives at the end of the prev. target.
            let t = target.duration;
            let t2 = t * t;
            let t3 = t2 * t;
            let t4 = t3 * t;
            let e = (a * t).exp();

            // It's important to consider the slope for f1!
            let f0 = e * (c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4) + (target.value + target.duration * target.slope);
            let f1 = e
                * ((c0 * a + c1)
                    + (c1 * a + 2.0 * c2) * t
                    + (c2 * a + 3.0 * c3) * t2
                    + (c3 * a + 4.0 * c4) * t3
                    + (c4 * a) * t4)
                + target.slope;
            let f2 = e
                * ((c0 * a2 + 2.0 * c1 * a + 2.0 * c2)
                    + (c1 * a2 + 4.0 * c2 * a + 6.0 * c3) * t
                    + (c2 * a2 + 6.0 * c3 * a + 12.0 * c4) * t2
                    + (c3 * a2 + 8.0 * c4 * a) * t3
                    + (c4 * a2) * t4);
            let f3 = e
                * ((c0 * a3 + 3.0 * c1 * a2 + 6.0 * c2 * a + 6.0 * c3)
                    + (c1 * a3 + 6.0 * c2 * a2 + 18.0 * c3 * a + 24.0 * c4) * t
                    + (c2 * a3 + 9.0 * c3 * a2 + 36.0 * c4 * a) * t2
                    + (c3 * a3 + 12.0 * c4 * a2) * t3
                    + (c4 * a3) * t4);
            let f4 = e
                * ((c0 * a4 + 4.0 * c1 * a3 + 12.0 * c2 * a2 + 24.0 * c3 * a + 24.0 * c4)
                    + (c1 * a4 + 8.0 * c2 * a3 + 36.0 * c3 * a2 + 96.0 * c4 * a) * t
                    + (c2 * a4 + 12.0 * c3 * a3 + 72.0 * c4 * a2) * t2
                    + (c3 * a4 + 16.0 * c4 * a3) * t3
                    + (c4 * a4) * t4);

            // Go to the next target.
            target_pos_s += target.duration;
            target_index += 1;
            target = param_targets[target_index];

            // Calc. the coefficients for the next target based on the derivatives at the end of
            // the previous target.
            if target.tau_s.abs() < EPSILON {
                target.tau_s = EPSILON;
                param_targets[target_index].tau_s = EPSILON;
            }
            a = -1.0 / target.tau_s;
            a2 = a * a;
            a3 = a2 * a;
            a4 = a3 * a;

            c0 = f0 - target.value;
            c1 = f1 - c0 * a - target.slope; // Slope must be considered here!
            c2 = (f2 - c0 * a2 - c1 * a * 2.0) / 2.0;
            c3 = (f3 - c0 * a3 - c1 * a2 * 3.0 - c2 * a * 6.0) / 6.0;
            c4 = (f4 - c0 * a4 - c1 * a3 * 4.0 - c2 * a2 * 12.0 - c3 * a * 24.0) / 24.0;
        }

        // Calculate the actual curve value here.
        let t = t_s - target_pos_s; // Time relative to the beginning of the target.
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;

        param_curve[i as usize] =
            (a * t).exp() * (c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4) + (target.value + t * target.slope);
        i += 1;
    }
}

// ****************************************************************************
// The interface TubeSequence.
// ****************************************************************************

impl<'a> TubeSequence for GesturalScore<'a> {
    /// The complete tube geometry for the current position.
    fn get_tube(&mut self, tube: &mut Tube) {
        let pos_s = self.pos as f64 / SAMPLING_RATE as f64;

        // Get a new tube shape from the vocal tract model every 2.5 ms.
        let curve_sampling_period: f64 = 1.0 / CURVE_SAMPLING_RATE as f64;

        let mut needed_left_index = double_to_int(pos_s * CURVE_SAMPLING_RATE as f64);
        if needed_left_index > MAX_CURVE_SAMPLES as i32 - 2 {
            needed_left_index = MAX_CURVE_SAMPLES as i32 - 2;
        }

        let ratio = (pos_s - needed_left_index as f64 * curve_sampling_period) / curve_sampling_period;

        // The actual tube is interpolated between the "left tube" and the "right tube". Make sure
        // that both these tubes have the correct shape.
        if self.left_tube_index != needed_left_index {
            let right = (needed_left_index + 1) as usize;
            if (self.left_tube_index != -1) && (needed_left_index == self.left_tube_index + 1) {
                // Exchange the tubes -> make the old right tube the new left tube.
                std::mem::swap(&mut self.left_tube, &mut self.right_tube);

                // Get the new shape for the right tube.
                for i in 0..NUM_PARAMS {
                    self.vocal_tract.param[i].x = self.tract_param_curve[i][right];
                }
                self.vocal_tract.calculate_all();
                self.vocal_tract.get_tube(&mut self.right_tube);
            } else {
                let left = needed_left_index as usize;
                // Get the left tube.
                for i in 0..NUM_PARAMS {
                    self.vocal_tract.param[i].x = self.tract_param_curve[i][left];
                }
                self.vocal_tract.calculate_all();
                self.vocal_tract.get_tube(&mut self.left_tube);

                // Get the right tube.
                for i in 0..NUM_PARAMS {
                    self.vocal_tract.param[i].x = self.tract_param_curve[i][right];
                }
                self.vocal_tract.calculate_all();
                self.vocal_tract.get_tube(&mut self.right_tube);
            }
            self.left_tube_index = needed_left_index;
        }

        // Interpolate the tube.
        tube.interpolate(&self.left_tube, &self.right_tube, ratio);

        // Get the current glottis params and calculate the glottis geometry.
        let mut length_cm = [0.0f64; Tube::NUM_GLOTTIS_SECTIONS];
        let mut area_cm2 = [0.0f64; Tube::NUM_GLOTTIS_SECTIONS];
        let mut glottis_params = [0.0f64; 128];

        self.get_params(pos_s, None, Some(&mut glottis_params));

        let num_glottis_params = self.glottis.base().control_param.len();
        for i in 0..num_glottis_params {
            self.glottis.base_mut().control_param[i].x = glottis_params[i];
        }
        self.glottis.calc_geometry();
        self.glottis.get_tube_data(&mut length_cm, &mut area_cm2);

        tube.set_glottis_geometry(&length_cm, &area_cm2);
        tube.set_aspiration_strength(self.glottis.get_aspiration_strength_db());
    }

    /// This synthesis mode has only a pressure source.
    fn get_flow_source(&mut self, flow_cm3_s: &mut f64, section: &mut i32) {
        *flow_cm3_s = 0.0;
        *section = -1;
    }

    fn get_pressure_source(&mut self, pressure_dpa: &mut f64, section: &mut i32) {
        *section = Tube::FIRST_TRACHEA_SECTION as i32;
        *pressure_dpa = self.glottis.base().control_param[glottis::PRESSURE].x;
    }

    fn reset_sequence(&mut self) {
        GesturalScore::reset_sequence(self);
    }

    fn inc_pos(&mut self, pressure_dpa: &[f64]) {
        GesturalScore::inc_pos(self, pressure_dpa);
    }

    fn get_duration_pt(&mut self) -> i32 {
        GesturalScore::get_duration_pt(self)
    }

    fn get_pos_pt(&mut self) -> i32 {
        GesturalScore::get_pos_pt(self)
    }
}

// The TubeSequence functions that need neither the trait nor a mutable score, so that the
// score's users need not import the trait for them.
impl<'a> GesturalScore<'a> {
    /// Resets the state of the tube sequence: position 0, the curves calculated, the glottis
    /// motion reset.
    pub fn reset_sequence(&mut self) {
        self.pos = 0;
        self.left_tube_index = -1;
        self.calc_curves();
        self.glottis.reset_motion();
    }

    /// Increments the time by one sample (the glottis with the four pressures: subglottal,
    /// lower glottis, upper glottis, supraglottal).
    pub fn inc_pos(&mut self, pressure_dpa: &[f64]) {
        let p: &[f64; 4] = pressure_dpa[..4].try_into().unwrap();
        self.glottis.inc_time(1.0 / SAMPLING_RATE as f64, p);
        self.pos += 1;
    }

    /// The duration of the gestural score in sample points, i.e. the duration of the longest
    /// gesture sequence.
    pub fn get_duration_pt(&self) -> i32 {
        let mut max_dur_s = 0.0;
        for s in &self.gestures {
            let dur_s = s.get_duration_s();
            if dur_s > max_dur_s {
                max_dur_s = dur_s;
            }
        }
        double_to_int(max_dur_s * SAMPLING_RATE as f64)
    }

    pub fn get_pos_pt(&self) -> i32 {
        self.pos
    }
}
