// Port of TriangularGlottis.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! The triangular-glottis two-mass model (Birkholz's invention): two masses whose glottis is
//! triangular when the vocal processes are apart and parallel when they are pressed together.

use super::{Glottis, GlottisBase, ParamRow};
use crate::constants::{M_PI, SAMPLING_RATE};
use crate::iir::IirFilter;
use crate::xml::{XmlException, XmlNode};
use std::any::Any;

const BUFFER_LENGTH: usize = 4;
const BUFFER_MASK: i32 = 3;

#[derive(Clone, Debug)]
pub struct TriangularGlottis {
    pub base: GlottisBase,

    // The C++'s private state.
    /// The relative displacement of the lower [0] and upper [1] mass at the last samples,
    /// indexed with the sample position & BUFFER_MASK.
    pub relative_displacement_buffer: [[f64; BUFFER_LENGTH]; 2],
    /// C++: created in resetMotion and never used (its use in incTime is commented out).
    pub supraglottal_pressure_filter: IirFilter,
    /// Absolute position in samples.
    pub pos: i32,
}

const CONTROL_PARAMS: [ParamRow; TriangularGlottis::NUM_CONTROL_PARAMS] = [
    ("F0", "Fundamental frequency", "Hz", 1.0, "Hz", 40.0, 600.0, 120.0, 0.0),
    ("PR", "Lung pressure", "dPa", 1.0, "dPa", 0.0, 20000.0, 8000.0, 0.0),
    ("XB", "Lower rest displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.01, 0.0),
    ("XT", "Upper rest displacement", "cm", 10.0, "mm", -0.05, 0.3, 0.01, 0.0),
    ("AA", "Arytenoid area", "cm^2", 100.0, "mm^2", -0.1, 0.5, 0.0, 0.0),
    ("AS", "Aspiration strength", "dB", 1.0, "dB", -40.0, 0.0, -40.0, -40.0),
];

const STATIC_PARAMS: [ParamRow; TriangularGlottis::NUM_STATIC_PARAMS] = [
    ("COL", "Cord length", "cm", 10.0, "mm", 0.5, 2.0, 1.3, 0.0),
    ("LRT", "Lower rest thickness", "cm", 10.0, "mm", 0.1, 0.5, 0.24, 0.0),
    ("URT", "Upper rest thickness", "cm", 10.0, "mm", 0.01, 0.2, 0.06, 0.0),
    ("LRM", "Lower rest mass", "g", 1.0, "g", 0.01, 0.2, 0.12, 0.0),
    ("URM", "Upper rest mass", "g", 1.0, "g", 0.01, 0.2, 0.03, 0.0),
    ("LDR", "Lower damping ratio", "", 1.0, "", 0.0, 3.0, 0.1, 0.0),
    ("UDR", "Upper damping ratio", "", 1.0, "", 0.0, 3.0, 0.6, 0.0),
    ("LSK", "Lower spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 80000.0, 0.0),
    ("USK", "Upper spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 8000.0, 0.0),
    ("LCK", "Lower contact spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 500000.0, 240000.0, 0.0),
    ("UCK", "Upper contact spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 500000.0, 24000.0, 0.0),
    ("CSK", "Coupling spring k", "dyne/cm", 0.001, "kdyne/cm", 0.0, 400000.0, 25000.0, 0.0),
    ("IL", "Inlet length", "cm", 10.0, "mm", 0.0, 1.0, 0.05, 0.0),
    ("OL", "Outlet length", "cm", 10.0, "mm", 0.0, 0.5, 0.01, 0.0),
    ("NF0", "Natural f0", "Hz", 1.0, "Hz", 20.0, 500.0, 129.0, 0.0),
    ("dF0", "Derivative d(F0)/dQ", "Hz", 1.0, "Hz", 20.0, 500.0, 125.51, 0.0),
];

const DERIVED_PARAMS: [ParamRow; TriangularGlottis::NUM_DERIVED_PARAMS] = [
    ("LRD", "Lower relative displacement", "cm", 10.0, "mm", -0.3, 0.3, 0.0, 0.0),
    ("URD", "Upper relative displacement", "cm", 10.0, "mm", -0.3, 0.3, 0.0, 0.0),
    ("LAD", "Lower absolute displacement", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("UAD", "Upper absolute displacement", "cm", 10.0, "mm", 0.0, 1.0, 0.0, 0.0),
    ("COL", "Cord length", "cm", 10.0, "mm", 0.0, 3.0, 0.0, 0.0),
    ("LT", "Lower thickness", "cm", 10.0, "mm", 0.0, 2.0, 0.0, 0.0),
    ("UT", "Upper thickness", "cm", 10.0, "mm", 0.0, 2.0, 0.0, 0.0),
    ("LA", "Lower area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("UA", "Upper area", "cm^2", 100.0, "mm^2", 0.0, 4.0, 0.0, 0.0),
    ("TQ", "Tension Q", "", 1.0, "", 0.0, 6.0, 0.0, 0.0),
    ("CA", "Contact area", "cm^2", 100.0, "mm^2", 0.0, 2.0, 0.0, 0.0),
];

impl TriangularGlottis {
    // ControlParamIndex. Frequency and lung pressure always must be the first two parameters.
    pub const FREQUENCY: usize = 0;
    pub const PRESSURE: usize = 1;
    // Rest displacement of the vocal processes from the midline
    pub const REST_DISP_1: usize = 2;
    pub const REST_DISP_2: usize = 3;
    pub const ARY_AREA: usize = 4;
    pub const ASPIRATION_STRENGTH: usize = 5;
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
    pub const CONTACT_SPRING_K_1: usize = 9;
    pub const CONTACT_SPRING_K_2: usize = 10;
    pub const COUPLING_SPRING_K: usize = 11;
    pub const INLET_LENGTH: usize = 12;
    pub const OUTLET_LENGTH: usize = 13;
    /// The "natural F0" is the F0, when the tension parameter Q = 1
    pub const NATURAL_F0: usize = 14;
    pub const F0_DIV_Q: usize = 15;
    pub const NUM_STATIC_PARAMS: usize = 16;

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
    /// The tension parameter Q
    pub const CURRENT_TENSION: usize = 9;
    pub const CONTACT_AREA: usize = 10;
    pub const NUM_DERIVED_PARAMS: usize = 11;

    /// The model with its default parameters and one shape "default", at rest.
    pub fn new() -> Self {
        let mut g = TriangularGlottis {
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

    /// TriangularGlottis(XmlNode&): the default model, then read_from_xml (its false ignored).
    pub fn from_xml(xml: &XmlNode) -> Result<Self, XmlException> {
        let mut g = TriangularGlottis::new();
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

    /// Some measures of the triangular glottis for the lower [0] and upper [1] mass: the open
    /// length, the length in contact, the mean width of the open part and the mean position
    /// of the contact along the cords.
    pub fn get_open_close_dimensions(
        &self,
        open_length: &mut [f64; 2],
        contact_length: &mut [f64; 2],
        mean_open_width: &mut [f64; 2],
        mean_contact_z: &mut [f64; 2],
    ) {
        let cp = &self.base.control_param;
        let q = self.get_tension_parameter(cp[Self::FREQUENCY].x);
        let mut cord_length = 0.0;
        let mut thickness = [0.0f64; 2];

        // Get the current length and thickness of the masses.
        self.get_length_and_thickness(q, &mut cord_length, &mut thickness);

        // Absolute displacements at the frontal and dorsal ends.
        let mut rest_x = [cp[Self::REST_DISP_1].x, cp[Self::REST_DISP_2].x];
        let rel_x = [self.buffer(0, self.pos), self.buffer(1, self.pos)];
        let back_x = [rest_x[0] + rel_x[0], rest_x[1] + rel_x[1]];
        let mut front_x = [0.0f64; 2];

        // When the vocal folds are pressed together, they are assumed to be parallel, and
        // otherwise triangular.
        for i in 0..2 {
            front_x[i] = if rest_x[i] < 0.0 { back_x[i] } else { rel_x[i] };
        }

        for i in 0..2 {
            // Default is a completely closed glottis
            open_length[i] = 0.0;
            mean_open_width[i] = 0.0;
            contact_length[i] = cord_length;
            mean_contact_z[i] = 0.5 * cord_length;

            if (back_x[i] > 0.0) && (front_x[i] > 0.0) {
                // Left and right edge don't touch.
                open_length[i] = cord_length;
                mean_open_width[i] = back_x[i] + front_x[i];
                contact_length[i] = 0.0;
                mean_contact_z[i] = 0.0;
            } else if (back_x[i] <= 0.0) && (front_x[i] <= 0.0) {
                // Glottis completely closed.
                open_length[i] = 0.0;
                mean_open_width[i] = 0.0;
                contact_length[i] = cord_length;
                mean_contact_z[i] = 0.5 * cord_length;
            } else {
                const EPSILON: f64 = 0.000000001;
                if rest_x[i].abs() < EPSILON {
                    rest_x[i] = EPSILON;
                }
                let z_apex = cord_length * (1.0 + rel_x[i] / rest_x[i]);
                if (z_apex >= 0.0) && (z_apex <= cord_length) {
                    if back_x[i] > 0.0 {
                        // Glottis partly opened at the back
                        open_length[i] = z_apex;
                        mean_open_width[i] = back_x[i];
                        contact_length[i] = cord_length - z_apex;
                        mean_contact_z[i] = 0.5 * (z_apex + cord_length);
                    } else {
                        // Glottis partly opened at the front
                        open_length[i] = cord_length - z_apex;
                        mean_open_width[i] = front_x[i];
                        contact_length[i] = z_apex;
                        mean_contact_z[i] = 0.5 * z_apex;
                    }
                }
            }
        }
    }

    /// The contact area between the left and right vocal fold.
    pub fn get_contact_area(&self, back_x: &[f64; 2], front_x: &[f64; 2], length: f64, thickness: f64) -> f64 {
        const EPSILON: f64 = 0.000000001;
        const NUM_SLICES: i32 = 32;
        let dy = thickness / NUM_SLICES as f64;
        let mut area = 0.0;

        // Run through several thin slices in vertical direction.
        for i in 0..NUM_SLICES {
            let t = i as f64 / NUM_SLICES as f64;
            let mut x0 = (1.0 - t) * back_x[1] + t * back_x[0];
            let mut x1 = (1.0 - t) * front_x[1] + t * front_x[0];

            // Let x0 be the smaller of x0 and x1
            if x0 >= x1 {
                std::mem::swap(&mut x0, &mut x1);
            }

            let mut d_a = 0.0;
            if (x0 <= 0.0) && (x1 <= 0.0) {
                d_a = length * dy;
            } else if (x0 <= 0.0) && (x1 > 0.0) {
                let mut denom = x1 - x0;
                if denom < EPSILON {
                    denom = EPSILON;
                }
                let temp = -x0 * length / denom;
                d_a = temp * dy;
            }

            area += d_a;
        }

        area
    }

    fn buffer(&self, i: usize, pos: i32) -> f64 {
        self.relative_displacement_buffer[i][(pos & BUFFER_MASK) as usize]
    }
}

impl Default for TriangularGlottis {
    fn default() -> Self {
        Self::new()
    }
}

impl Glottis for TriangularGlottis {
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
        "Triangular glottis"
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
        // C++: the low-pass filtered supraglottal pressure is commented out.
        let supraglottal_pressure_dpa = pressure_dpa[3];

        let sp = &self.base.static_param;
        let cp = &self.base.control_param;

        // Displacement of the masses.
        // C++: also computes backX = restX + relX, which is not used.
        let rel_x = [self.buffer(0, self.pos), self.buffer(1, self.pos)];
        let rest_x = [cp[Self::REST_DISP_1].x, cp[Self::REST_DISP_2].x];
        let pos_1 = self.pos.wrapping_sub(1);
        let prev_rel_x = [self.buffer(0, pos_1), self.buffer(1, pos_1)];

        // Length, thickness, and mass of the two masses and open-close dimensions.
        let mut cord_length = 0.0;
        let mut thickness = [0.0f64; 2];
        let mut open_length = [0.0f64; 2];
        let mut contact_length = [0.0f64; 2];
        let mut mean_open_width = [0.0f64; 2];
        let mut mean_contact_z = [0.0f64; 2];

        self.get_length_and_thickness(q, &mut cord_length, &mut thickness);
        self.get_open_close_dimensions(&mut open_length, &mut contact_length, &mut mean_open_width, &mut mean_contact_z);

        let mass = [sp[Self::MASS_1].x / q, sp[Self::MASS_2].x / q];

        // Spring coefficients. alpha is the proportion of the glottis that is in contact
        // (0 <= alpha <= 1).
        let alpha = [contact_length[0] / cord_length, contact_length[1] / cord_length];

        let spring_k = [sp[Self::SPRING_K_1].x * q, sp[Self::SPRING_K_2].x * q];
        let contact_spring_k = [sp[Self::CONTACT_SPRING_K_1].x * q, sp[Self::CONTACT_SPRING_K_2].x * q];

        // In VTL 2.1 and in the two-mass model by Ishizaka and Flanagan (1972), the coupling
        // spring constant varied with Q^2. That prevents a reliable oscillation at high
        // frequencies (> 400 Hz); a constant coupling spring allows oscillation up to 600 Hz and
        // possibly higher.
        let kc = sp[Self::COUPLING_SPRING_K].x; // *Q*Q;

        // Damping resistance of the two masses. Add a damping ratio value of 1.0 ("add critical
        // damping"), when the glottis is fully closed (alpha = 1).
        let damping_ratio = [sp[Self::DAMPING_RATIO_1].x + alpha[0] * 1.0, sp[Self::DAMPING_RATIO_2].x + alpha[1] * 1.0];

        let r = [
            2.0 * damping_ratio[0] * (mass[0] * spring_k[0]).sqrt(),
            2.0 * damping_ratio[1] * (mass[1] * spring_k[1]).sqrt(),
        ];

        // Driving forces for the two masses: the pressures acting on the faces of the masses...
        let mut force = [
            lower_edge_pressure_dpa * open_length[0] * thickness[0],
            upper_edge_pressure_dpa * open_length[1] * thickness[1],
        ];

        // ... and the pressures at the inlet and outlet regions. One 0.5 because of torque
        // balance, the other 0.5 because of mean value.
        let inlet_length = sp[Self::INLET_LENGTH].x;
        let outlet_length = sp[Self::OUTLET_LENGTH].x;
        force[0] += 0.5 * 0.5 * (subglottal_pressure_dpa + lower_edge_pressure_dpa) * inlet_length * cord_length;
        force[1] += 0.5 * 0.5 * (supraglottal_pressure_dpa + upper_edge_pressure_dpa) * outlet_length * cord_length;

        // restXStar[] is the lateral rest position at the mid-point of the closed vocal fold
        // section.
        let mut rest_x_star = [0.0f64; 2];
        for i in 0..2 {
            if rest_x[i] >= 0.0 {
                // When the vocal folds are apart, the glottis is assumed to be triangular.
                rest_x_star[i] = rest_x[i] * (1.0 - mean_contact_z[i] / cord_length);
            } else {
                // When the vocal folds are pressed together, they are assumed to be parallel.
                rest_x_star[i] = rest_x[i];
            }
        }

        // The new positions.
        let t = time_increment_s;

        let a = mass[0] + r[0] * t + t * t * (spring_k[0] + contact_spring_k[0] * alpha[0]) + kc * t * t;
        let b = -kc * t * t;
        let c = -kc * t * t;
        let d = mass[1] + r[1] * t + t * t * (spring_k[1] + contact_spring_k[1] * alpha[1]) + kc * t * t;

        let e = force[0] * t * t + 2.0 * mass[0] * rel_x[0] - mass[0] * prev_rel_x[0] + r[0] * t * rel_x[0]
            - t * t * contact_spring_k[0] * alpha[0] * rest_x_star[0];

        let f = force[1] * t * t + 2.0 * mass[1] * rel_x[1] - mass[1] * prev_rel_x[1] + r[1] * t * rel_x[1]
            - t * t * contact_spring_k[1] * alpha[1] * rest_x_star[1];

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

        // Displacement values.
        let rel_x = [self.buffer(0, self.pos), self.buffer(1, self.pos)];
        let back_x = [cp[Self::REST_DISP_1].x + rel_x[0], cp[Self::REST_DISP_2].x + rel_x[1]];

        // Area of the chink between the arytenoids.
        let mut chink_area = cp[Self::ARY_AREA].x;
        if chink_area < 0.0 {
            chink_area = 0.0;
        }

        let q = self.get_tension_parameter(cp[Self::FREQUENCY].x);
        let mut cord_length = 0.0;
        let mut thickness = [0.0f64; 2];
        let mut open_length = [0.0f64; 2];
        let mut contact_length = [0.0f64; 2];
        let mut mean_open_width = [0.0f64; 2];
        let mut mean_contact_z = [0.0f64; 2];

        self.get_length_and_thickness(q, &mut cord_length, &mut thickness);
        self.get_open_close_dimensions(&mut open_length, &mut contact_length, &mut mean_open_width, &mut mean_contact_z);
        let area = [
            open_length[0] * mean_open_width[0] + chink_area,
            open_length[1] * mean_open_width[1] + chink_area,
        ];

        // C++: relX is passed as the front displacement, also where getOpenCloseDimensions takes
        // backX (a rest displacement < 0, folds pressed together and parallel).
        let contact_area = self.get_contact_area(&back_x, &rel_x, cord_length, thickness[0] + thickness[1]);

        // Set the derived values.
        let dp = &mut self.base.derived_param;
        dp[Self::RELATIVE_DISP_1].x = rel_x[0];
        dp[Self::RELATIVE_DISP_2].x = rel_x[1];
        dp[Self::ABSOLUTE_DISP_1].x = back_x[0];
        dp[Self::ABSOLUTE_DISP_2].x = back_x[1];
        dp[Self::CURRENT_LENGTH].x = cord_length;
        dp[Self::CURRENT_THICKNESS_1].x = thickness[0];
        dp[Self::CURRENT_THICKNESS_2].x = thickness[1];
        dp[Self::CURRENT_AREA_1].x = area[0];
        dp[Self::CURRENT_AREA_2].x = area[1];
        dp[Self::CURRENT_TENSION].x = q;
        dp[Self::CONTACT_AREA].x = contact_area;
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

    fn get_aspiration_strength_db(&self) -> f64 {
        self.base.control_param[Self::ASPIRATION_STRENGTH].x
    }
}
