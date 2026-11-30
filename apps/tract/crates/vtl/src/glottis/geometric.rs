// Port of GeometricGlottis.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! A kinematic/geometric glottis model similar to that by Titze, but extended and improved by
//! Birkholz.

use super::{restrict_params, Glottis, GlottisBase, ParamRow};
use crate::constants::{M_PI, SAMPLING_RATE};
use crate::iir::IirFilter;
use crate::signal::double_to_int;
use crate::xml::{XmlException, XmlNode};
use std::any::Any;

#[derive(Clone, Debug)]
pub struct GeometricGlottis {
    pub base: GlottisBase,

    // The C++'s private state.
    pub phase: f64,
    /// absolute time
    pub time_s: f64,
    pub supraglottal_pressure_dpa: f64,
    pub supraglottal_pressure_filter: IirFilter,
}

const CONTROL_PARAMS: [ParamRow; GeometricGlottis::NUM_CONTROL_PARAMS] = [
    ("F0", "Fundamental frequency", "Hz", 1.0, "Hz", 40.0, 600.0, 120.0, 0.0),
    ("PR", "Lung pressure", "dPa", 1.0, "dPa", 0.0, 20000.0, 8000.0, 0.0),
    ("XB", "Lower displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.01, 0.0),
    ("XT", "Upper displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.02, 0.0),
    ("CA", "Chink area", "cm^2", 100.0, "mm^2", -0.25, 0.25, 0.05, 0.0),
    ("PL", "Phase lag", "rad", 57.296, "deg", 0.0, 3.1415, 1.22, 0.0),
    ("RA", "Relative amplitude", "", 1.0, "", -1.0, 1.0, 1.0, 1.0),
    ("DP", "Double pulsing", "", 1.0, "", 0.0, 1.0, 0.05, 0.0),
    ("PS", "Pulse skewness", "", 1.0, "", -0.5, 0.5, 0.0, 0.0),
    ("FL", "Flutter", "%", 1.0, "%", 0.0, 100.0, 25.0, 25.0),
    ("AS", "Aspiration strength", "dB", 1.0, "dB", -40.0, 0.0, -10.0, -10.0),
];

const STATIC_PARAMS: [ParamRow; GeometricGlottis::NUM_STATIC_PARAMS] = [
    ("RT", "Rest thickness", "cm", 10.0, "mm", 0.3, 1.0, 0.45, 0.0),
    ("RL", "Rest length", "cm", 10.0, "mm", 0.5, 2.0, 1.6, 0.0),
    ("RF0", "Rest f0", "Hz", 1.0, "Hz", 50.0, 400.0, 120.0, 120.0),
    ("CL", "Chink length", "cm", 10.0, "mm", 0.1, 0.5, 0.4, 0.0),
];

const DERIVED_PARAMS: [ParamRow; GeometricGlottis::NUM_DERIVED_PARAMS] = [
    ("L", "Length", "cm", 10.0, "mm", 0.0, 3.0, 0.0, 0.0),
    ("T", "Thickness", "cm", 10.0, "mm", 0.0, 2.0, 0.0, 0.0),
    ("VA", "Vibration amplitude", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("LCX", "Lower cord x", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("UCX", "Upper cord x", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("LGA", "Lower glottal area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("UGA", "Upper glottal area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("CW", "Chink width", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
];

impl GeometricGlottis {
    // ControlParamIndex. Frequency and lung pressure always must be the first two parameters.
    pub const FREQUENCY: usize = 0;
    pub const PRESSURE: usize = 1;
    pub const LOWER_END_X: usize = 2;
    pub const UPPER_END_X: usize = 3;
    pub const CHINK_AREA: usize = 4;
    pub const PHASE_LAG: usize = 5;
    pub const RELATIVE_AMPLITUDE: usize = 6;
    pub const DOUBLE_PULSING: usize = 7;
    pub const PULSE_SKEWNESS: usize = 8;
    pub const FLUTTER: usize = 9;
    pub const ASPIRATION_STRENGTH: usize = 10;
    pub const NUM_CONTROL_PARAMS: usize = 11;

    // StaticParamIndex
    pub const REST_THICKNESS: usize = 0;
    pub const REST_LENGTH: usize = 1;
    pub const REST_F0: usize = 2;
    pub const CHINK_LENGTH: usize = 3;
    pub const NUM_STATIC_PARAMS: usize = 4;

    // DerivedParamIndex
    pub const LENGTH: usize = 0;
    pub const THICKNESS: usize = 1;
    pub const AMPLITUDE: usize = 2;
    pub const LOWER_CORD_X: usize = 3;
    pub const UPPER_CORD_X: usize = 4;
    pub const LOWER_AREA: usize = 5;
    pub const UPPER_AREA: usize = 6;
    pub const CHINK_WIDTH: usize = 7;
    pub const NUM_DERIVED_PARAMS: usize = 8;

    /// The model with its default parameters and one shape "default", at rest.
    pub fn new() -> Self {
        let mut g = GeometricGlottis {
            base: GlottisBase::from_tables(&CONTROL_PARAMS, &STATIC_PARAMS, &DERIVED_PARAMS),
            phase: 0.0,
            time_s: 0.0,
            supraglottal_pressure_dpa: 0.0,
            supraglottal_pressure_filter: IirFilter::new(),
        };

        // Stop the motion and calculate the geometry.
        g.reset_motion();
        g.calc_geometry();

        // Declare the current state as saved.
        g.base.clear_unsaved_changes();
        g
    }

    /// GeometricGlottis(XmlNode&): the default model, then read_from_xml (its false ignored).
    pub fn from_xml(xml: &XmlNode) -> Result<Self, XmlException> {
        let mut g = GeometricGlottis::new();
        g.read_from_xml(xml)?;
        Ok(g)
    }
}

impl Default for GeometricGlottis {
    fn default() -> Self {
        Self::new()
    }
}

impl Glottis for GeometricGlottis {
    fn base(&self) -> &GlottisBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut GlottisBase {
        &mut self.base
    }

    fn clone_box(&self) -> Box<dyn Glottis> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn get_name(&self) -> &'static str {
        "Geometric glottis"
    }

    fn reset_motion(&mut self) {
        self.supraglottal_pressure_filter.create_chebyshev(25.0 / SAMPLING_RATE as f64, false, 4);
        self.supraglottal_pressure_filter.reset_buffers(0.0);

        self.time_s = 0.0;
        self.phase = 0.0;
        self.supraglottal_pressure_dpa = 0.0;
    }

    fn calc_geometry(&mut self) {
        // Limit the range of the parameter values
        restrict_params(&mut self.base.control_param);
        restrict_params(&mut self.base.static_param);

        let cp = &self.base.control_param;
        let sp = &self.base.static_param;

        // The current length, thickness and swinging amplitude. The length is based on a
        // sqrt-relation with f0 after Titze (1989): "A four-parameter model of the glottis ..."
        let length = sp[Self::REST_LENGTH].x * (cp[Self::FREQUENCY].x / sp[Self::REST_F0].x).sqrt();
        let thickness = (sp[Self::REST_THICKNESS].x * sp[Self::REST_LENGTH].x) / length;

        // Skew the pulses by warping the phase, i.e., the argument of the sin()-function.
        let skewness = cp[Self::PULSE_SKEWNESS].x;

        // The phases of the lower and upper vocal fold edges modulo 4*pi, i.e., modulo 2
        // periods. Result: 0 <= phase <= 4*pi
        let mut orig_phase = [0.0f64; 2];
        orig_phase[0] = self.phase;
        // Important: Add 4*pi (= 2 periods) to definitely stay positive.
        orig_phase[1] = self.phase + 4.0 * M_PI - cp[Self::PHASE_LAG].x;

        for p in orig_phase.iter_mut() {
            let n = double_to_int(*p / (4.0 * M_PI));
            *p -= n as f64 * 4.0 * M_PI;
        }

        // alpha (= phase) and beta (= warped phase) are the supporting points of the piecewise
        // linear warping function.
        const NUM_SUPPORT_POINTS: usize = 6;
        const EPSILON: f64 = 0.000000001;
        let alpha: [f64; NUM_SUPPORT_POINTS] = [
            0.0,
            (1.0 + skewness) * M_PI / 2.0,
            M_PI + (1.0 - skewness) * M_PI / 2.0,
            2.0 * M_PI + (1.0 + skewness) * M_PI / 2.0,
            3.0 * M_PI + (1.0 - skewness) * M_PI / 2.0,
            4.0 * M_PI,
        ];
        let beta: [f64; NUM_SUPPORT_POINTS] = [0.0, 0.5 * M_PI, 1.5 * M_PI, 2.5 * M_PI, 3.5 * M_PI, 4.0 * M_PI];

        let mut warped_phase = orig_phase;

        for k in 0..2 {
            // Lower and upper vocal fold edge
            for i in 0..NUM_SUPPORT_POINTS - 1 {
                if (orig_phase[k] >= alpha[i]) && (orig_phase[k] <= alpha[i + 1]) {
                    let mut denominator = alpha[i + 1] - alpha[i];
                    if denominator.abs() < EPSILON {
                        denominator = EPSILON;
                    }
                    warped_phase[k] = beta[i] + (beta[i + 1] - beta[i]) * (orig_phase[k] - alpha[i]) / denominator;
                    break;
                }
            }
        }

        // The amplitude of vibration, after Titze (1989): "On the relation between subglottal
        // pressure and fundamental frequency in phonation", but simplified, and extended by the
        // factor RELATIVE_AMPLITUDE (0 .. 1).
        let mut trans_pressure = cp[Self::PRESSURE].x - self.supraglottal_pressure_dpa;
        if trans_pressure < 0.0 {
            // Must always be >= 0 !!
            trans_pressure = 0.0;
        }

        // When the glottis length equals the rest length, the amplitude varies with the sqrt of
        // the subglottal pressure and should be 0.1 cm at 8000 dPa.
        let mut amplitude = 0.0011 * trans_pressure.sqrt();

        // The amplitude decreases when the vocal folds are elongated and vice versa (probably
        // underestimated a bit; see Titze, 1989).
        amplitude *= sp[Self::REST_LENGTH].x / length;

        // The "relative amplitude" simulates a decrease in amplitude due to stiffening or an
        // increase in friction. It can have a virtual target and is skipped at zero here.
        let mut rel_amp = cp[Self::RELATIVE_AMPLITUDE].x;
        if rel_amp < 0.0 {
            rel_amp = 0.0;
        }
        amplitude *= rel_amp;

        // In the case of diplophonic double pulsing, reduce the amplitude of every 2nd pulse,
        // according to Klatt and Klatt (1990).
        let double_pulsing = cp[Self::DOUBLE_PULSING].x;
        let mut displacement = [0.0f64; 2];

        for i in 0..2 {
            if (warped_phase[i] <= 1.5 * M_PI) || (warped_phase[i] >= 3.5 * M_PI) {
                displacement[i] = amplitude * warped_phase[i].sin();
            } else {
                // Potentially reduced elongation of every 2nd pulse.
                displacement[i] = -amplitude + amplitude * (warped_phase[i].sin() + 1.0) * (1.0 - 0.5 * double_pulsing);
            }
        }

        // Glottal area at the upper and lower edge.

        // Area of the chink between the arytenoids. The negative values are only for virtual
        // targets, so constrain the values to >= 0 here.
        let mut chink_area = cp[Self::CHINK_AREA].x;
        if chink_area < 0.0 {
            chink_area = 0.0;
        }

        const NUM_SAMPLES: i32 = 32;
        let delta_length = length / (NUM_SAMPLES - 1) as f64;
        // Displacement at the vocal processes
        let end_x = [cp[Self::LOWER_END_X].x, cp[Self::UPPER_END_X].x];
        let mut area = [0.0f64; 2];

        for i in 0..2 {
            let mut prev_x = 0.0;
            area[i] = chink_area;

            for k in 1..=NUM_SAMPLES {
                let t = k as f64 / NUM_SAMPLES as f64; // 0 <= t <= 1
                let mut x = end_x[i] * t + displacement[i] * (t * M_PI).sin();
                if x < 0.0 {
                    x = 0.0;
                }
                area[i] += delta_length * (prev_x + x);
                prev_x = x;
            }
        }

        // Set the derived values.
        let mut chink_length = sp[Self::CHINK_LENGTH].x;
        if chink_length < 0.000001 {
            chink_length = 0.000001;
        }

        let dp = &mut self.base.derived_param;
        dp[Self::LENGTH].x = length;
        dp[Self::THICKNESS].x = thickness;
        dp[Self::AMPLITUDE].x = amplitude;
        dp[Self::LOWER_CORD_X].x = displacement[0];
        dp[Self::UPPER_CORD_X].x = displacement[1];
        dp[Self::LOWER_AREA].x = area[0];
        dp[Self::UPPER_AREA].x = area[1];
        dp[Self::CHINK_WIDTH].x = chink_area / chink_length;
    }

    fn inc_time(&mut self, time_increment_s: f64, pressure_dpa: &[f64; 4]) {
        // C++: the subglottal, lower and upper glottis pressures are read and not used.

        // Low-pass filter the pressure right above the glottis for the calculation of the vocal
        // fold's vibration amplitude.
        let mut supraglottal_pressure_dpa = self.supraglottal_pressure_filter.get_output_sample(pressure_dpa[3]);

        let mut f0 = self.base.control_param[Self::FREQUENCY].x;

        // Restrict and set the supraglottal pressure
        if supraglottal_pressure_dpa > 40000.0 {
            supraglottal_pressure_dpa = 40000.0;
        }
        if supraglottal_pressure_dpa < -40000.0 {
            supraglottal_pressure_dpa = -40000.0;
        }
        self.supraglottal_pressure_dpa = supraglottal_pressure_dpa;

        // Add jitter ("flutter") according to Klatt and Klatt (1990)
        let flutter_percent = self.base.control_param[Self::FLUTTER].x;
        let time_s = self.time_s;

        f0 += (flutter_percent / 50.0)
            * (f0 / 100.0)
            * ((2.0 * M_PI * 12.7 * time_s).sin() + (2.0 * M_PI * 7.1 * time_s).sin() + (2.0 * M_PI * 4.7 * time_s).sin());

        self.phase += f0 * time_increment_s * 2.0 * M_PI;
        self.time_s += time_increment_s;
    }

    fn get_tube_data(&self, length_cm: &mut [f64], area_cm2: &mut [f64]) {
        let dp = &self.base.derived_param;
        length_cm[0] = dp[Self::THICKNESS].x * 0.5;
        length_cm[1] = dp[Self::THICKNESS].x * 0.5;
        area_cm2[0] = dp[Self::LOWER_AREA].x;
        area_cm2[1] = dp[Self::UPPER_AREA].x;
    }

    fn get_aperture_param_index(&self) -> i32 {
        Self::UPPER_END_X as i32
    }

    fn get_aspiration_strength_db(&self) -> f64 {
        self.base.control_param[Self::ASPIRATION_STRENGTH].x
    }
}
