// Port of TwoMassModel.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! The classical two-mass model (Ishizaka and Flanagan, 1972) with a few extensions.

use super::{Glottis, GlottisBase, ParamRow};
use crate::constants::{M_PI, SAMPLING_RATE};
use crate::iir::IirFilter;
use crate::xml::{XmlException, XmlNode};
use std::any::Any;

const BUFFER_LENGTH: usize = 4;
const BUFFER_MASK: i32 = 3;

#[derive(Clone, Debug)]
pub struct TwoMassModel {
    pub base: GlottisBase,

    // The C++'s private state.
    /// The relative displacement of the lower [0] and upper [1] mass at the last samples,
    /// indexed with the sample position & BUFFER_MASK.
    pub relative_displacement_buffer: [[f64; BUFFER_LENGTH]; 2],
    /// C++: created in resetMotion and never used.
    pub supraglottal_pressure_filter: IirFilter,
    /// Absolute position in samples.
    pub pos: i32,
}

const CONTROL_PARAMS: [ParamRow; TwoMassModel::NUM_CONTROL_PARAMS] = [
    ("F0", "Fundamental frequency", "Hz", 1.0, "Hz", 40.0, 600.0, 120.0, 0.0),
    ("PR", "Lung pressure", "dPa", 1.0, "dPa", 0.0, 20000.0, 8000.0, 0.0),
    ("XB", "Lower rest displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.01, 0.0),
    ("XT", "Upper rest displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.01, 0.0),
    ("EAA", "Extra arytenoid area", "cm^2", 100.0, "mm^2", -0.25, 0.25, 0.0, 0.0),
    ("DF", "Damping factor", "", 1.0, "", 0.3, 3.0, 1.0, 0.0),
];

const STATIC_PARAMS: [ParamRow; TwoMassModel::NUM_STATIC_PARAMS] = [
    ("COL", "Cord length", "cm", 10.0, "mm", 0.5, 2.0, 1.3, 0.0),
    ("LRT", "Lower rest thickness", "cm", 10.0, "mm", 0.1, 0.5, 0.25, 0.0),
    ("URT", "Upper rest thickness", "cm", 10.0, "mm", 0.01, 0.2, 0.05, 0.0),
    ("LRM", "Lower rest mass", "g", 1.0, "g", 0.01, 0.2, 0.125, 0.0),
    ("URM", "Upper rest mass", "g", 1.0, "g", 0.01, 0.2, 0.025, 0.0),
    ("LDR", "Lower damping ratio", "", 1.0, "", 0.0, 3.0, 0.1, 0.0),
    ("UDR", "Upper damping ratio", "", 1.0, "", 0.0, 3.0, 0.6, 0.0),
    ("LSK", "Lower spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 80000.0, 0.0),
    ("USK", "Upper spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 8000.0, 0.0),
    ("LSE", "Lower spring eta", "1/cm^2", 1.0, "1/cm^2", 0.0, 1000.0, 100.0, 0.0),
    ("USE", "Upper spring eta", "1/cm^2", 1.0, "1/cm^2", 0.0, 1000.0, 100.0, 0.0),
    ("LCK", "Lower contact spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 240000.0, 0.0),
    ("UCK", "Upper contact spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 24000.0, 0.0),
    ("LCE", "Lower contact spring eta", "1/cm^2", 1.0, "1/cm^2", 0.0, 1000.0, 500.0, 0.0),
    ("UCE", "Upper contact spring eta", "1/cm^2", 1.0, "1/cm^2", 0.0, 1000.0, 500.0, 0.0),
    ("CSK", "Coupling spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 25000.0, 0.0),
    ("CRW", "Critical width", "cm", 10.0, "mm", 0.0, 0.2, 0.0, 0.0),
    ("NF0", "Natural F0", "Hz", 1.0, "Hz", 20.0, 500.0, 158.0, 0.0),
    ("dF0", "Derivative d(F0)/dQ", "Hz", 1.0, "Hz", 20.0, 500.0, 100.0, 0.0),
    ("CL", "Chink length", "cm", 10.0, "mm", 0.0, 0.5, 0.2, 0.0),
];

const DERIVED_PARAMS: [ParamRow; TwoMassModel::NUM_DERIVED_PARAMS] = [
    ("LRD", "Lower relative displacement", "cm", 10.0, "mm", -0.3, 0.3, 0.0, 0.0),
    ("URD", "Upper relative displacement", "cm", 10.0, "mm", -0.3, 0.3, 0.0, 0.0),
    ("LAD", "Lower absolute displacement", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("UAD", "Upper absolute displacement", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("COL", "Cord length", "cm", 10.0, "mm", 0.0, 3.0, 0.0, 0.0),
    ("LT", "Lower thickness", "cm", 10.0, "mm", 0.0, 2.0, 0.0, 0.0),
    ("UT", "Upper thickness", "cm", 10.0, "mm", 0.0, 2.0, 0.0, 0.0),
    ("LA", "Lower area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("UA", "Upper area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("CW", "Chink width", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("TQ", "Tension Q", "", 1.0, "", 0.0, 6.0, 0.0, 0.0),
];

impl TwoMassModel {
    // ControlParamIndex. Frequency and lung pressure always must be the first two parameters.
    pub const FREQUENCY: usize = 0;
    pub const PRESSURE: usize = 1;
    pub const REST_DISP_1: usize = 2;
    pub const REST_DISP_2: usize = 3;
    pub const ARY_AREA: usize = 4;
    /// Damping term similar to Sondhi and Schroeter (1987)
    pub const DAMPING_FACTOR: usize = 5;
    pub const NUM_CONTROL_PARAMS: usize = 6;

    // StaticParamIndex
    pub const REST_LENGTH: usize = 0;
    pub const REST_THICKNESS_1: usize = 1;
    pub const REST_THICKNESS_2: usize = 2;
    pub const MASS_1: usize = 3;
    pub const MASS_2: usize = 4;
    pub const DAMPING_RATIO_1: usize = 5;
    pub const DAMPING_RATIO_2: usize = 6;
    pub const SPRING_K_1: usize = 7;
    pub const SPRING_K_2: usize = 8;
    pub const SPRING_ETA_1: usize = 9;
    pub const SPRING_ETA_2: usize = 10;
    pub const CONTACT_SPRING_K_1: usize = 11;
    pub const CONTACT_SPRING_K_2: usize = 12;
    pub const CONTACT_SPRING_ETA_1: usize = 13;
    pub const CONTACT_SPRING_ETA_2: usize = 14;
    pub const COUPLING_SPRING_K: usize = 15;
    /// According to Pelorson (1996): width at which the folds are in mechanical contact (>= 0)
    pub const CRITICAL_WIDTH: usize = 16;
    /// The "natural F0" is the F0, when the tension parameter Q = 1
    pub const NATURAL_F0: usize = 17;
    pub const F0_DIV_Q: usize = 18;
    pub const CHINK_LENGTH: usize = 19;
    pub const NUM_STATIC_PARAMS: usize = 20;

    // DerivedParamIndex
    pub const RELATIVE_DISP_1: usize = 0;
    pub const RELATIVE_DISP_2: usize = 1;
    pub const ABSOLUTE_DISP_1: usize = 2;
    pub const ABSOLUTE_DISP_2: usize = 3;
    pub const CURRENT_LENGTH: usize = 4;
    pub const CURRENT_THICKNESS_1: usize = 5;
    pub const CURRENT_THICKNESS_2: usize = 6;
    pub const CURRENT_AREA_1: usize = 7;
    pub const CURRENT_AREA_2: usize = 8;
    pub const CHINK_WIDTH: usize = 9;
    /// The tension parameter Q
    pub const CURRENT_TENSION: usize = 10;
    pub const NUM_DERIVED_PARAMS: usize = 11;

    /// The model with its default parameters and one shape "default", at rest.
    pub fn new() -> Self {
        let mut g = TwoMassModel {
            base: GlottisBase::from_tables(&CONTROL_PARAMS, &STATIC_PARAMS, &DERIVED_PARAMS),
            relative_displacement_buffer: [[0.0; BUFFER_LENGTH]; 2],
            supraglottal_pressure_filter: IirFilter::new(),
            pos: 0,
        };

        // Stop the motion and calculate the geometry.
        g.reset_motion();
        g.calc_geometry();

        // Declare the current state as saved.
        g.base.clear_unsaved_changes();
        g
    }

    /// TwoMassModel(XmlNode&): the default model, then read_from_xml (its false ignored).
    pub fn from_xml(xml: &XmlNode) -> Result<Self, XmlException> {
        let mut g = TwoMassModel::new();
        g.read_from_xml(xml)?;
        Ok(g)
    }

    /// The tension parameter Q for the given fundamental frequency.
    pub fn get_tension_parameter(&self, f0: f64) -> f64 {
        let sp = &self.base.static_param;
        let mut f0_div_q = sp[Self::F0_DIV_Q].x;

        // Avoid division by zero.
        if f0_div_q < 0.000001 {
            f0_div_q = 0.000001;
        }

        let mut q = 1.0 + (f0 - sp[Self::NATURAL_F0].x) / f0_div_q;
        if q < 0.05 {
            q = 0.05;
        }

        q
    }

    /// The length of the vocal cords and the thickness of the lower and the upper mass for the
    /// given tension parameter Q.
    pub fn get_length_and_thickness(&self, q: f64, length_cm: &mut f64, thickness: &mut [f64; 2]) {
        let sp = &self.base.static_param;
        let factor = q.sqrt();
        *length_cm = sp[Self::REST_LENGTH].x * factor;
        thickness[0] = sp[Self::REST_THICKNESS_1].x / factor;
        thickness[1] = sp[Self::REST_THICKNESS_2].x / factor;
    }

    fn buffer(&self, i: usize, pos: i32) -> f64 {
        self.relative_displacement_buffer[i][(pos & BUFFER_MASK) as usize]
    }
}

impl Default for TwoMassModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Glottis for TwoMassModel {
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
        "Two-mass model"
    }

    fn reset_motion(&mut self) {
        self.relative_displacement_buffer = [[0.0; BUFFER_LENGTH]; 2];
        self.pos = 0;

        self.supraglottal_pressure_filter.create_chebyshev(25.0 / SAMPLING_RATE as f64, false, 4);
        self.supraglottal_pressure_filter.reset_buffers(0.0);
    }

    fn inc_time(&mut self, time_increment_s: f64, pressure_dpa: &[f64; 4]) {
        let mut f0 = self.base.control_param[Self::FREQUENCY].x;
        let time_s = self.pos as f64 * time_increment_s;

        // Add jitter ("flutter") according to Klatt and Klatt (1990). This flutter pattern has
        // been confirmed by measurements of Birkholz!
        f0 += 0.25
            * (f0 / 100.0)
            * ((2.0 * M_PI * 12.7 * time_s).sin() + (2.0 * M_PI * 7.1 * time_s).sin() + (2.0 * M_PI * 4.7 * time_s).sin());

        let q = self.get_tension_parameter(f0);

        let subglottal_pressure_dpa = pressure_dpa[0];
        let lower_edge_pressure_dpa = pressure_dpa[1];
        let upper_edge_pressure_dpa = pressure_dpa[2];
        let supraglottal_pressure_dpa = pressure_dpa[3];

        let sp = &self.base.static_param;
        let cp = &self.base.control_param;

        // criticalWidth is the width of the glottis at which the folds are supposed to be in
        // mechanical contact. It is zero in the original model, but greater than zero in
        // Pelorson (1996).
        let critical_width = sp[Self::CRITICAL_WIDTH].x;
        let critical_x = 0.5 * critical_width;

        // Displacement of the masses.
        let rel_x = [self.buffer(0, self.pos), self.buffer(1, self.pos)];
        let rest_x = [cp[Self::REST_DISP_1].x, cp[Self::REST_DISP_2].x];
        let abs_x = [rest_x[0] + rel_x[0], rest_x[1] + rel_x[1]];
        let min_rel_x = [critical_x - rest_x[0], critical_x - rest_x[1]];
        let pos_1 = self.pos.wrapping_sub(1);
        let prev_rel_x = [self.buffer(0, pos_1), self.buffer(1, pos_1)];

        // Length, thickness, and mass of the two masses.
        let mut cord_length = 0.0;
        let mut thickness = [0.0f64; 2];
        self.get_length_and_thickness(q, &mut cord_length, &mut thickness);

        let mass = [sp[Self::MASS_1].x / q, sp[Self::MASS_2].x / q];

        // Spring coefficients.
        let spring_k = [sp[Self::SPRING_K_1].x * q, sp[Self::SPRING_K_2].x * q];
        let spring_eta = [sp[Self::SPRING_ETA_1].x, sp[Self::SPRING_ETA_2].x];
        let mut contact_spring_k = [sp[Self::CONTACT_SPRING_K_1].x * q, sp[Self::CONTACT_SPRING_K_2].x * q];
        let mut contact_spring_eta = [sp[Self::CONTACT_SPRING_ETA_1].x, sp[Self::CONTACT_SPRING_ETA_2].x];

        let kc = sp[Self::COUPLING_SPRING_K].x * q * q;

        // Damping resistance of the two masses.
        let damping_factor = cp[Self::DAMPING_FACTOR].x;
        let mut damping_ratio = [sp[Self::DAMPING_RATIO_1].x, sp[Self::DAMPING_RATIO_2].x];

        for i in 0..2 {
            if abs_x[i] <= critical_x {
                // Add a damping ratio value of 1.0 ("add critical damping")
                damping_ratio[i] += 1.0;
            }
        }

        // Include the squared damping factor similar to Sondhi and Schroeter (1987).
        let r = [
            2.0 * damping_ratio[0] * (mass[0] * spring_k[0]).sqrt() * damping_factor * damping_factor,
            2.0 * damping_ratio[1] * (mass[1] * spring_k[1]).sqrt() * damping_factor * damping_factor,
        ];

        // Driving forces for the two masses.
        // C++: the slits are compared with criticalWidth here, but with criticalX = criticalWidth/2
        // for the damping and the contact springs.
        let force = if (abs_x[0] > critical_width) && (abs_x[1] > critical_width) {
            // Upper and lower slit open
            [
                lower_edge_pressure_dpa * cord_length * thickness[0],
                upper_edge_pressure_dpa * cord_length * thickness[1],
            ]
        } else if (abs_x[0] <= critical_width) && (abs_x[1] > critical_width) {
            // Lower slit closed, upper slit open
            [
                subglottal_pressure_dpa * cord_length * thickness[0],
                upper_edge_pressure_dpa * cord_length * thickness[1],
            ]
        } else if (abs_x[0] > critical_width) && (abs_x[1] <= critical_width) {
            // Lower slit open, upper slit closed
            [
                lower_edge_pressure_dpa * cord_length * thickness[0],
                lower_edge_pressure_dpa * cord_length * thickness[1],
            ]
        } else {
            // Lower and upper slit closed
            [
                subglottal_pressure_dpa * cord_length * thickness[0],
                supraglottal_pressure_dpa * cord_length * thickness[1],
            ]
        };

        // The new positions. The nonlinear restoring forces are based on the existing samples.
        let mut nonlinear_restoring_force = [0.0f64; 2];

        for i in 0..2 {
            // Switch off the contact spring forces?
            if rel_x[i] > min_rel_x[i] {
                contact_spring_k[i] = 0.0;
                contact_spring_eta[i] = 0.0;
            }

            let delta_x = rel_x[i] - min_rel_x[i];
            nonlinear_restoring_force[i] = spring_k[i] * spring_eta[i] * rel_x[i] * rel_x[i] * rel_x[i]
                + contact_spring_k[i] * contact_spring_eta[i] * delta_x * delta_x * delta_x;
        }

        let t = time_increment_s;

        let a = mass[0] + r[0] * t + t * t * (spring_k[0] + contact_spring_k[0]) + kc * t * t;
        let b = -kc * t * t;
        let c = -kc * t * t;
        let d = mass[1] + r[1] * t + t * t * (spring_k[1] + contact_spring_k[1]) + kc * t * t;
        let e = force[0] * t * t + 2.0 * mass[0] * rel_x[0] - mass[0] * prev_rel_x[0] + r[0] * t * rel_x[0]
            + t * t * contact_spring_k[0] * min_rel_x[0]
            - nonlinear_restoring_force[0] * t * t;
        let f = force[1] * t * t + 2.0 * mass[1] * rel_x[1] - mass[1] * prev_rel_x[1] + r[1] * t * rel_x[1]
            + t * t * contact_spring_k[1] * min_rel_x[1]
            - nonlinear_restoring_force[1] * t * t;

        let mut det = a * d - b * c;
        const EPSILON: f64 = 0.000000001;
        if det.abs() < EPSILON {
            det = EPSILON;
        }

        let new_x = [(e * d - b * f) / det, (a * f - e * c) / det];

        let next = (self.pos.wrapping_add(1) & BUFFER_MASK) as usize;
        self.relative_displacement_buffer[0][next] = new_x[0];
        self.relative_displacement_buffer[1][next] = new_x[1];

        // Increment the current position.
        // C++: an int that overflows (undefined) after 2^31 samples; it wraps here.
        self.pos = self.pos.wrapping_add(1);
    }

    fn calc_geometry(&mut self) {
        let cp = &self.base.control_param;
        let sp = &self.base.static_param;

        // Displacement values.
        let rest_x = [cp[Self::REST_DISP_1].x, cp[Self::REST_DISP_2].x];
        let rel_x = [self.buffer(0, self.pos), self.buffer(1, self.pos)];
        let mut abs_x = [0.0f64; 2];

        for i in 0..2 {
            abs_x[i] = rest_x[i] + rel_x[i];
            if abs_x[i] < 0.0 {
                abs_x[i] = 0.0;
            }
        }

        // Area of the chink between the arytenoids.
        let mut passive_chink_width = 2.0 * cp[Self::REST_DISP_2].x;
        if passive_chink_width < 0.0 {
            passive_chink_width = 0.0;
        }
        let mut chink_area = passive_chink_width * sp[Self::CHINK_LENGTH].x + cp[Self::ARY_AREA].x;
        if chink_area < 0.0 {
            chink_area = 0.0;
        }

        let q = self.get_tension_parameter(cp[Self::FREQUENCY].x);
        let mut cord_length = 0.0;
        let mut thickness = [0.0f64; 2];
        self.get_length_and_thickness(q, &mut cord_length, &mut thickness);

        let area = [2.0 * cord_length * abs_x[0] + chink_area, 2.0 * cord_length * abs_x[1] + chink_area];

        // Set the derived values.
        let mut chink_length = sp[Self::CHINK_LENGTH].x;
        if chink_length < 0.000001 {
            chink_length = 0.000001;
        }

        let dp = &mut self.base.derived_param;
        dp[Self::RELATIVE_DISP_1].x = rel_x[0];
        dp[Self::RELATIVE_DISP_2].x = rel_x[1];
        dp[Self::ABSOLUTE_DISP_1].x = abs_x[0];
        dp[Self::ABSOLUTE_DISP_2].x = abs_x[1];
        dp[Self::CURRENT_LENGTH].x = cord_length;
        dp[Self::CURRENT_THICKNESS_1].x = thickness[0];
        dp[Self::CURRENT_THICKNESS_2].x = thickness[1];
        dp[Self::CURRENT_AREA_1].x = area[0];
        dp[Self::CURRENT_AREA_2].x = area[1];
        dp[Self::CHINK_WIDTH].x = chink_area / chink_length;
        dp[Self::CURRENT_TENSION].x = q;
    }

    fn get_tube_data(&self, length_cm: &mut [f64], area_cm2: &mut [f64]) {
        let dp = &self.base.derived_param;
        length_cm[0] = dp[Self::CURRENT_THICKNESS_1].x;
        length_cm[1] = dp[Self::CURRENT_THICKNESS_2].x;

        area_cm2[0] = dp[Self::CURRENT_AREA_1].x;
        area_cm2[1] = dp[Self::CURRENT_AREA_2].x;
    }

    fn get_aperture_param_index(&self) -> i32 {
        Self::REST_DISP_2 as i32
    }
}
