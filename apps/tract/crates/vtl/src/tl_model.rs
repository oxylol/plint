// Port of TlModel.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// The simulation of vocal tract acoustics in the frequency domain on the basis of the
// transmission line analogy with lumped elements.
//
// Section indices are i32, as in the C++ (getPressureSourceTF takes -1, and an index outside
// every branch is allowed); Tube's own indices are usize. The C++ keeps
// matrixProduct[NUM_SECTIONS][MAX_NUM_FREQ]; here it is one vector in the order [freq][section],
// which keeps the sections of one frequency together (the same numbers, read faster). The
// private functions of the C++ are public here so that the tests can reach them.

use crate::constants::*;
use crate::dsp::{complex_ifft, generate_negative_frequencies};
use crate::matrix2x2::Matrix2x2;
use crate::signal::{ComplexSignal, ComplexValue, Signal};
use crate::tube::{Section, Tube};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RadiationType {
    NoRadiation = 0,
    PistonInSphereRadiation = 1,
    PistonInWallRadiation = 2,
    ParallelRadiation = 3,
    NumRadiationOptions = 4,
}

impl RadiationType {
    /// The radiation type with the given C++ enum value (None outside the enum). In the C++ any
    /// int can be cast to RadiationType; every value that is not one of the three radiations
    /// computes as NoRadiation.
    pub fn from_i32(i: i32) -> Option<RadiationType> {
        match i {
            0 => Some(RadiationType::NoRadiation),
            1 => Some(RadiationType::PistonInSphereRadiation),
            2 => Some(RadiationType::PistonInWallRadiation),
            3 => Some(RadiationType::ParallelRadiation),
            4 => Some(RadiationType::NumRadiationOptions),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpectrumType {
    InputImpedance,
    OutputImpedance,
    FlowSourceTf,
    PressureSourceTf,
    Radiation,
}

/// Options for the acoustic simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    pub radiation: RadiationType,
    pub boundary_layer: bool,
    pub heat_conduction: bool,
    pub soft_walls: bool,
    pub hagen_resistance: bool,
    pub inner_length_corrections: bool,
    pub lumped_elements: bool,
    pub paranasal_sinuses: bool,
    pub piriform_fossa: bool,
    pub static_pressure_drops: bool,
}

/// What getFormants returns besides the formant frequencies and bandwidths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FormantInfo {
    /// The actual number of extracted formants.
    pub num_formants: i32,
    /// Does the spectrum show signs of a critical constriction?
    pub friction_noise: bool,
    /// Has the vocal tract a closure?
    pub is_closure: bool,
    /// Is the velo-pharyngeal port open?
    pub is_nasal: bool,
}

// Tube's section indices as the C++ ints.
const NUM_SECTIONS: usize = Tube::NUM_SECTIONS;
const FIRST_TRACHEA_SECTION: i32 = Tube::FIRST_TRACHEA_SECTION as i32;
const LAST_TRACHEA_SECTION: i32 = Tube::LAST_TRACHEA_SECTION as i32;
const LOWER_GLOTTIS_SECTION: usize = Tube::LOWER_GLOTTIS_SECTION;
const UPPER_GLOTTIS_SECTION: usize = Tube::UPPER_GLOTTIS_SECTION;
const FIRST_PHARYNX_SECTION: i32 = Tube::FIRST_PHARYNX_SECTION as i32;
const LAST_PHARYNX_SECTION: i32 = Tube::LAST_PHARYNX_SECTION as i32;
const FIRST_MOUTH_SECTION: i32 = Tube::FIRST_MOUTH_SECTION as i32;
const LAST_MOUTH_SECTION: i32 = Tube::LAST_MOUTH_SECTION as i32;
const FIRST_NOSE_SECTION: i32 = Tube::FIRST_NOSE_SECTION as i32;
const LAST_NOSE_SECTION: i32 = Tube::LAST_NOSE_SECTION as i32;
const FIRST_FOSSA_SECTION: i32 = Tube::FIRST_FOSSA_SECTION as i32;
const LAST_FOSSA_SECTION: i32 = Tube::LAST_FOSSA_SECTION as i32;
const FIRST_SINUS_SECTION: i32 = Tube::FIRST_SINUS_SECTION as i32;
const LAST_SINUS_SECTION: i32 = Tube::LAST_SINUS_SECTION as i32;
const FOSSA_COUPLING_SECTION: i32 = Tube::FOSSA_COUPLING_SECTION as i32;

// The factors of the lumped elements (static initializers in the C++).
fn rs_factor() -> f64 {
    (AMBIENT_DENSITY_CGS * AIR_VISCOSITY_CGS * 0.5).sqrt()
}
const LS_FACTOR: f64 = AMBIENT_DENSITY_CGS;
const CP_FACTOR: f64 = 1.0 / (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS * SOUND_VELOCITY_CGS);
fn gp_factor() -> f64 {
    ((ADIABATIC_CONSTANT - 1.0) * ((0.5 * HEAT_CONDUCTION_CGS) / (SPECIFIC_HEAT_CGS * AMBIENT_DENSITY_CGS)).sqrt())
        / (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS * SOUND_VELOCITY_CGS)
}

fn unit_matrix() -> Matrix2x2 {
    let mut m = Matrix2x2::default();
    m.unit_matrix();
    m
}

fn cv(re: f64) -> ComplexValue {
    ComplexValue::new(re, 0.0)
}

/// Vocal tract acoustics in the frequency domain (transmission line analogy, lumped elements).
#[derive(Clone, Debug)]
pub struct TlModel {
    pub options: Options,
    pub tube: Tube,

    // Options and tube geometry used in the previous calculation.
    prev_options: Options,
    prev_tube: Tube,

    /// The product of the tube section matrices within a branch, [freq][section].
    matrix_product: Vec<Matrix2x2>,

    /// Must the calculations be reset, because some parameter has changed?
    reset_calculations: bool,
    /// Current frequency resolution.
    f0: f64,
    num_freq: i32,
    /// Currently set lung pressure in dPa.
    lung_pressure_dpa: f64,

    // C++: discreteOmega is not initialized by the constructor (it is read uninitialized when
    // a spectrum has fewer than two frequencies, see get_spectrum); here it starts at 0.
    discrete_omega: Vec<f64>,
    mouth_radiation_impedance: Vec<ComplexValue>,
    nose_radiation_impedance: Vec<ComplexValue>,
    lung_termination_impedance: Vec<ComplexValue>,
    radiation_characteristic: Vec<ComplexValue>,
    fossa_input_impedance_array: Vec<ComplexValue>,
}

impl Default for TlModel {
    fn default() -> Self {
        TlModel::new()
    }
}

impl TlModel {
    /// Maximal number of sampling points in the spectrum.
    pub const MAX_NUM_FREQ: i32 = 4096;
    pub const MIN_AREA_CM2: f64 = 0.01e-2; // = 0.01 mm^2
    pub const MIN_FREQ_RAD: f64 = 0.0001;

    /// Constructor.
    pub fn new() -> Self {
        // Initial options.
        let options = Options {
            radiation: RadiationType::ParallelRadiation,
            boundary_layer: true,
            heat_conduction: false,
            soft_walls: true,
            hagen_resistance: false,
            lumped_elements: true,
            inner_length_corrections: false,
            paranasal_sinuses: true,
            piriform_fossa: true,
            static_pressure_drops: true,
        };
        let tube = Tube::new();
        let f0 = 20.0;
        let n = TlModel::MAX_NUM_FREQ as usize;
        let zero = ComplexValue::new(0.0, 0.0);

        TlModel {
            options,
            prev_options: options,
            prev_tube: tube.clone(),
            tube,
            // Init the matrices.
            matrix_product: vec![unit_matrix(); NUM_SECTIONS * n],
            reset_calculations: true,
            f0,
            num_freq: (8000.0 / f0) as i32,
            lung_pressure_dpa: 0.0,
            discrete_omega: vec![0.0; n],
            mouth_radiation_impedance: vec![zero; n],
            nose_radiation_impedance: vec![zero; n],
            lung_termination_impedance: vec![zero; n],
            radiation_characteristic: vec![zero; n],
            fossa_input_impedance_array: vec![zero; n],
        }
    }

    fn mp(&self, section: i32, freq_index: i32) -> Matrix2x2 {
        self.matrix_product[freq_index as usize * NUM_SECTIONS + section as usize]
    }

    fn set_mp(&mut self, section: i32, freq_index: i32, m: Matrix2x2) {
        self.matrix_product[freq_index as usize * NUM_SECTIONS + section as usize] = m;
    }

    fn sec(&self, section: i32) -> &Section {
        self.tube.section(section as usize)
    }

    /// A window with the form of a half cosine-cycle between 0 and Pi/2.
    pub fn get_impulse_response_window(&self, window: &mut Signal, length: i32) {
        window.reset(length);

        for i in 0..length {
            window.x[i as usize] = 0.5 - 0.5 * (M_PI + (M_PI * i as f64) / (length - 1) as f64).cos();
        }
    }

    /// The impulse response of the vocal tract with the length N = 2^length_exponent.
    pub fn get_impulse_response(&mut self, impulse_response: &mut Signal, length_exponent: i32) {
        let signal_length = 1 << length_exponent;

        let mut flow_source_tf = ComplexSignal::new(signal_length);
        let mut radiation_spectrum = ComplexSignal::new(signal_length);
        let mut window = Signal::new(signal_length);

        impulse_response.reset(signal_length);

        self.get_spectrum(SpectrumType::FlowSourceTf, &mut flow_source_tf, signal_length, FIRST_PHARYNX_SECTION);
        self.get_spectrum(SpectrumType::Radiation, &mut radiation_spectrum, signal_length, 0);

        flow_source_tf *= &radiation_spectrum;
        complex_ifft(&mut flow_source_tf, length_exponent, true);
        self.get_impulse_response_window(&mut window, signal_length);

        for i in 0..signal_length as usize {
            impulse_response.x[i] = flow_source_tf.re[i] * window.x[i];
        }
    }

    /// Calculates a spectrum of the given type with `spectrum_length` sampling points (including
    /// the negative frequencies). `section` is the section index the type of spectrum asks for.
    pub fn get_spectrum(
        &mut self,
        type_: SpectrumType,
        spectrum: &mut ComplexSignal,
        spectrum_length: i32,
        section: i32,
    ) {
        let mut tl_cutoff_freq = 22050.0;

        if self.options.lumped_elements {
            // For the cutoff frequency, we *cannot* take the frequency
            // SYNTHETIC_SPEECH_BANDWIDTH_HZ (=12000), because the calculations with *lumped*
            // network elements start to generate very noisy spectra from about 11300 Hz on.
            tl_cutoff_freq = 10000.0;
        }

        let new_f0 = SAMPLING_RATE as f64 / spectrum_length as f64;
        let mut new_num_freq = (tl_cutoff_freq / new_f0) as i32;

        if new_num_freq > TlModel::MAX_NUM_FREQ {
            new_num_freq = TlModel::MAX_NUM_FREQ;
        }
        if new_num_freq >= spectrum_length / 2 {
            new_num_freq = spectrum_length / 2 - 1;
        }

        if (new_f0 != self.f0) || (new_num_freq != self.num_freq) {
            self.reset_calculations = true;
        }

        self.f0 = new_f0;
        self.num_freq = new_num_freq;

        // Did any of the options change?
        let (o, p) = (&self.options, &self.prev_options);
        if (o.boundary_layer != p.boundary_layer)
            || (o.hagen_resistance != p.hagen_resistance)
            || (o.heat_conduction != p.heat_conduction)
            || (o.inner_length_corrections != p.inner_length_corrections)
            || (o.paranasal_sinuses != p.paranasal_sinuses)
            || (o.piriform_fossa != p.piriform_fossa)
            || (o.lumped_elements != p.lumped_elements)
            || (o.radiation != p.radiation)
            || (o.soft_walls != p.soft_walls)
            || (o.static_pressure_drops != p.static_pressure_drops)
        {
            self.reset_calculations = true;
        }

        // Did the tube geometry change?
        if self.tube != self.prev_tube {
            self.reset_calculations = true;
        }

        if self.reset_calculations {
            self.prepare_calculations();
        }

        spectrum.reset(spectrum_length);

        // C++: with fewer than two frequencies (spectrum_length <= 8) index 0 reads index 1,
        // which prepare_calculations did not compute.
        for i in 0..self.num_freq {
            let v = match type_ {
                SpectrumType::InputImpedance => self.get_input_impedance(i, section),
                SpectrumType::OutputImpedance => self.get_output_impedance(i, section),
                SpectrumType::PressureSourceTf => self.get_pressure_source_tf(i, section),
                SpectrumType::FlowSourceTf => self.get_flow_source_tf(i, section),
                SpectrumType::Radiation => self.radiation_characteristic[i as usize],
            };
            spectrum.set_value(i, v);
        }

        // Set the values above the cutoff frequency to a very small value.
        const SMALL_VALUE: f64 = 0.000000001;
        for i in self.num_freq..=spectrum_length / 2 {
            spectrum.set_value(i, cv(SMALL_VALUE));
        }

        generate_negative_frequencies(spectrum); // Fill up the negative frequencies
    }

    /// The index of the most constricted tube section in the vocal tract.
    pub fn get_most_constricted_section(&self) -> i32 {
        let mut k = FIRST_PHARYNX_SECTION;

        for i in (FIRST_PHARYNX_SECTION + 1)..=LAST_MOUTH_SECTION {
            if self.sec(i).area_cm2 <= self.sec(k).area_cm2 {
                k = i;
            }
        }
        k
    }

    /// An approximation of the mean flow through the vocal tract for the pulmonary pressure
    /// (dPa), with Bernoulli pressure losses at the glottis and a supraglottal constriction.
    pub fn get_mean_flow(&mut self, lung_pressure_dpa: f64) -> f64 {
        let mut a_g = self.tube.section(LOWER_GLOTTIS_SECTION).area_cm2;
        let mut a_c = self.sec(self.get_most_constricted_section()).area_cm2;

        if a_g < TlModel::MIN_AREA_CM2 {
            a_g = TlModel::MIN_AREA_CM2;
        }
        if a_c < TlModel::MIN_AREA_CM2 {
            a_c = TlModel::MIN_AREA_CM2;
        }

        self.set_lung_pressure(lung_pressure_dpa);

        (2.0 * lung_pressure_dpa / (AMBIENT_DENSITY_CGS * (1.0 / (a_g * a_g) + 1.0 / (a_c * a_c)))).sqrt()
    }

    /// Sets a new value for the pulmonary pressure (dPa).
    pub fn set_lung_pressure(&mut self, lung_pressure_dpa: f64) {
        if lung_pressure_dpa != self.lung_pressure_dpa {
            self.reset_calculations = true;
        }
        self.lung_pressure_dpa = lung_pressure_dpa;
    }

    /// The formants of the vocal tract transfer function (frequency and bandwidth, at most
    /// `max_formants` of each, written to the two slices), with signs of nasality, a closure or a
    /// critical constriction. As in the C++, it leaves the lung pressure at 8000 dPa.
    pub fn get_formants(&mut self, formant_freq: &mut [f64], formant_bw: &mut [f64], max_formants: i32) -> FormantInfo {
        // Extract the transfer function.
        const SPECTRUM_LENGTH_EXPONENT: i32 = 11;
        const SPECTRUM_LENGTH: i32 = 1 << SPECTRUM_LENGTH_EXPONENT;
        let mut s = ComplexSignal::default();

        self.get_spectrum(SpectrumType::FlowSourceTf, &mut s, SPECTRUM_LENGTH, FIRST_PHARYNX_SECTION);

        // Determine the formants.
        let mut num_formants: i32 = 0;

        let f0 = SAMPLING_RATE as f64 / SPECTRUM_LENGTH as f64;
        let first_sample = (150.0 / f0) as i32; // Minimum frequency = 150 Hz
        let last_sample = (7000.0 / f0) as i32; // Maximum frequency = 7000 Hz
        // C++: double formantAmp[32], written past its end when more than 32 formants are found.
        let mut formant_amp = vec![0.0f64; (max_formants.max(0) as usize).max(32)];
        const ABS_MIN_THRESHOLD: f64 = 0.316; // Absolute threshold of -10 dB for all peaks
        const EPSILON: f64 = 0.000001;
        let mut left_bw_freq = 0.0;
        let mut right_bw_freq = 0.0;

        for i in first_sample..last_sample {
            // Is there a local maximum?
            let a0 = s.get_magnitude(i - 1);
            let a1 = s.get_magnitude(i);
            let a2 = s.get_magnitude(i + 1);

            if (a1 >= a0) && (a1 > a2) && (a1 >= ABS_MIN_THRESHOLD) && (num_formants < max_formants) {
                let nf = num_formants as usize;

                // Parabolic interpolation.
                formant_freq[nf] = f0 * (i as f64 + 0.5 * (a2 - a0) / (2.0 * a1 - a0 - a2));
                formant_amp[nf] = a1 + (a2 - a0) * (a2 - a0) / (8.0 * (2.0 * a1 - a0 - a2));
                formant_bw[nf] = 0.0;

                // Can we find samples to the left and the right of the current position, where
                // the magnitude dropped 1 dB below the current magnitude, without higher
                // magnitudes in between?
                let mut left_ok = false;
                let mut right_ok = false;
                let curr_height = s.get_magnitude(i);
                let mut threshold = curr_height * 0.891; // Factor for -1 dB

                let mut k = i - 1;
                while (k > first_sample) && (s.get_magnitude(k) <= curr_height) && (s.get_magnitude(k) > threshold) {
                    k -= 1;
                }
                if s.get_magnitude(k) <= threshold {
                    left_ok = true;
                }

                k = i + 1;
                while (k < last_sample) && (s.get_magnitude(k) <= curr_height) && (s.get_magnitude(k) > threshold) {
                    k += 1;
                }
                if s.get_magnitude(k) <= threshold {
                    right_ok = true;
                }

                // If so, regard the peak as a new formant.
                if left_ok && right_ok {
                    // Determine the bandwidth.
                    left_ok = false;
                    right_ok = false;
                    threshold = curr_height * 0.708; // Factor for -3 dB

                    k = i - 1;
                    while (k > first_sample)
                        && (s.get_magnitude(k) <= curr_height)
                        && (s.get_magnitude(k) > threshold)
                    {
                        k -= 1;
                    }
                    if s.get_magnitude(k) <= threshold {
                        left_ok = true;
                        let mut den = s.get_magnitude(k + 1) - s.get_magnitude(k);
                        if den < EPSILON {
                            den = EPSILON;
                        }
                        let t = (threshold - s.get_magnitude(k)) / den; // 0 <= t <= 1
                        left_bw_freq = (k as f64 + t) * f0;
                    }

                    k = i + 1;
                    while (k < last_sample)
                        && (s.get_magnitude(k) <= curr_height)
                        && (s.get_magnitude(k) > threshold)
                    {
                        k += 1;
                    }
                    if s.get_magnitude(k) <= threshold {
                        right_ok = true;
                        let mut den = s.get_magnitude(k) - s.get_magnitude(k - 1); // den < 0
                        if den > -EPSILON {
                            den = -EPSILON;
                        }
                        let t = (threshold - s.get_magnitude(k - 1)) / den; // 0 <= t <= 1
                        right_bw_freq = ((k - 1) as f64 + t) * f0;
                    }

                    // Set the new bandwidth value.
                    formant_bw[nf] = if right_ok && left_ok {
                        right_bw_freq - left_bw_freq
                    } else if left_ok {
                        2.0 * (formant_freq[nf] - left_bw_freq)
                    } else if right_ok {
                        2.0 * (right_bw_freq - formant_freq[nf])
                    } else {
                        100.0 // Default value for the error case
                    };

                    num_formants += 1;
                } // We had the necessary drop of -1 dB to each side
            }
        }

        // Is there a closure in the vocal tract tube? Assume that, when only one or no formant
        // peaks are above 0 dB below 4 kHz!
        let mut k = 0;
        let mut i = 0;
        while (i < num_formants) && (i < 3) {
            if (formant_amp[i as usize] >= 1.0) && (formant_freq[i as usize] < 4000.0) {
                k += 1;
            }
            i += 1;
        }
        let is_closure = k < 2;

        // Is friction noise being generated due to a critical constriction?
        let old_glottal_area0 = self.tube.section(LOWER_GLOTTIS_SECTION).area_cm2;
        let old_glottal_area1 = self.tube.section(LOWER_GLOTTIS_SECTION + 1).area_cm2;

        self.tube.section_mut(LOWER_GLOTTIS_SECTION).area_cm2 = 0.3; // Glottal opening for fricatives
        self.tube.section_mut(LOWER_GLOTTIS_SECTION + 1).area_cm2 = 0.3;

        let mean_flow = self.get_mean_flow(8000.0); // Mean volume velocity with 8000 dPa subglottal pressure

        let mut a_c = self.sec(self.get_most_constricted_section()).area_cm2;
        if a_c < TlModel::MIN_AREA_CM2 {
            a_c = TlModel::MIN_AREA_CM2;
        }

        let diameter = 2.0 * (a_c / M_PI).sqrt();
        let velocity = mean_flow / a_c;

        let re = velocity * diameter * AMBIENT_DENSITY_CGS / AIR_VISCOSITY_CGS; // Reynolds number
        const RE_CRIT: f64 = 1800.0; // A little bit higher than normal
        const RE_THRESHOLD: f64 = 70000000.0;

        let friction_noise = re * re - RE_CRIT * RE_CRIT > RE_THRESHOLD;

        self.tube.section_mut(LOWER_GLOTTIS_SECTION).area_cm2 = old_glottal_area0;
        self.tube.section_mut(UPPER_GLOTTIS_SECTION).area_cm2 = old_glottal_area1;

        // Is the nasal port open?
        const NASALITY_THRESHOLD_CM2: f64 = 0.01; // = 1 mm^2
        let is_nasal = self.sec(FIRST_NOSE_SECTION).area_cm2 > NASALITY_THRESHOLD_CM2;

        FormantInfo { num_formants, friction_noise, is_closure, is_nasal }
    }

    /// The circumference of a circle with the given area.
    pub fn get_circumference(area: f64) -> f64 {
        2.0 * (area * M_PI).sqrt()
    }

    /// Pre-calculates, for the frequency raster set by f0 and num_freq, the matrix product from
    /// the first tube section in each branch to every section, and the frequency data.
    pub fn prepare_calculations(&mut self) {
        // Keep in mind the current options and tube geometry.
        self.prev_options = self.options;
        self.prev_tube = self.tube.clone();

        // Pre-calculate some frequency data.
        self.reset_calculations = false;

        if self.num_freq > TlModel::MAX_NUM_FREQ {
            self.num_freq = TlModel::MAX_NUM_FREQ;
        }

        let mouth_area = self.sec(LAST_MOUTH_SECTION).area_cm2;
        let nose_area = self.sec(LAST_NOSE_SECTION).area_cm2;
        for i in 0..self.num_freq {
            let omega = 2.0 * M_PI * self.f0 * i as f64;
            let i = i as usize;

            self.discrete_omega[i] = omega;
            self.mouth_radiation_impedance[i] = self.get_radiation_impedance(omega, mouth_area);
            self.nose_radiation_impedance[i] = self.get_radiation_impedance(omega, nose_area);
            self.lung_termination_impedance[i] = cv(0.0);
            self.radiation_characteristic[i] = self.get_radiation_characteristic(omega);
        }

        // Calculate the mean flow through the vocal tract.
        let mut a_g = self.tube.section(LOWER_GLOTTIS_SECTION).area_cm2; // glottal area
        let min_area_section = self.get_most_constricted_section();
        let mut a_c = self.sec(min_area_section).area_cm2;

        if a_g < TlModel::MIN_AREA_CM2 {
            a_g = TlModel::MIN_AREA_CM2;
        }
        if a_c < TlModel::MIN_AREA_CM2 {
            a_c = TlModel::MIN_AREA_CM2;
        }

        // The mean flow through the vocal tract
        let mut mean_flow =
            (2.0 * self.lung_pressure_dpa / (AMBIENT_DENSITY_CGS * (1.0 / (a_g * a_g) + 1.0 / (a_c * a_c)))).sqrt();

        // When the nasal tract is coupled -> meanFlow = 0.0
        if self.sec(FIRST_NOSE_SECTION).area_cm2 > TlModel::MIN_AREA_CM2 {
            mean_flow = 0.0;
        }

        let opt = self.options;

        // Calculate the product matrices for the tube sections.
        for i in 0..self.num_freq {
            let omega = self.discrete_omega[i as usize];

            // Input impedance of the piriform fossa.
            let mut k_m = unit_matrix();
            for k in FIRST_FOSSA_SECTION..=LAST_FOSSA_SECTION {
                k_m *= self.get_section_matrix(omega, k);
                self.set_mp(k, i, k_m);
            }
            let fossa_input_impedance = k_m.a / k_m.c;
            self.fossa_input_impedance_array[i as usize] = fossa_input_impedance;

            // The matrix products of the subglottal system and pharynx.
            k_m.unit_matrix();

            for k in FIRST_TRACHEA_SECTION..=LAST_PHARYNX_SECTION {
                // Add an "inner length correction" (additional inductivity) between the previous
                // and the current tube section as described in Sondhi (1983).
                if (k > FIRST_PHARYNX_SECTION) && (k <= LAST_MOUTH_SECTION) && opt.inner_length_corrections {
                    let mut m = unit_matrix();
                    m.b = self.get_junction_impedance(omega, self.sec(k - 1).area_cm2, self.sec(k).area_cm2);
                    k_m *= m;
                }

                k_m *= self.get_section_matrix(omega, k);
                self.set_mp(k, i, k_m);

                // Add the differential small-signal resistance at the glottis
                if (k == LAST_TRACHEA_SECTION) && opt.static_pressure_drops {
                    let mut m = unit_matrix();
                    m.b = cv(AMBIENT_DENSITY_CGS * mean_flow / (a_g * a_g));
                    k_m *= m;
                }

                // Put a small-signal flow resistance at the entrance of the supraglottal constriction
                if (k == min_area_section - 1) && opt.static_pressure_drops {
                    let mut m = unit_matrix();
                    m.b = cv(AMBIENT_DENSITY_CGS * mean_flow / (a_c * a_c));
                    k_m *= m;
                }

                // Consider the piriform fossa as a side branch.
                if (k == FIRST_PHARYNX_SECTION + FOSSA_COUPLING_SECTION) && opt.piriform_fossa {
                    let mut m = unit_matrix();
                    m.c = 1.0 / fossa_input_impedance;
                    k_m *= m;
                }
            } // Loop for the sections of the trachea + glottis + pharynx

            // The matrix products of the mouth cavity.
            k_m.unit_matrix();
            for k in FIRST_MOUTH_SECTION..=LAST_MOUTH_SECTION {
                // Add an "inner length correction" (additional inductivity) between the previous
                // and the current tube section as described in Sondhi (1983).
                if (k > FIRST_PHARYNX_SECTION) && (k <= LAST_MOUTH_SECTION) && opt.inner_length_corrections {
                    let mut m = unit_matrix();
                    m.b = self.get_junction_impedance(omega, self.sec(k - 1).area_cm2, self.sec(k).area_cm2);
                    k_m *= m;
                }

                k_m *= self.get_section_matrix(omega, k);
                self.set_mp(k, i, k_m);

                // Put a small-signal flow resistance at the entrance of the supraglottal constriction
                if (k == min_area_section - 1) && opt.static_pressure_drops {
                    let mut m = unit_matrix();
                    m.b = cv(AMBIENT_DENSITY_CGS * mean_flow / (a_c * a_c));
                    k_m *= m;
                }
            } // Loop for the mouth sections

            // The matrix products of the nasal cavity.
            k_m.unit_matrix();
            for k in FIRST_NOSE_SECTION..=LAST_NOSE_SECTION {
                k_m *= self.get_section_matrix(omega, k);
                self.set_mp(k, i, k_m);

                // Coupling of the paranasal sinuses?
                if opt.paranasal_sinuses {
                    for m in 0..Tube::NUM_SINUS_SECTIONS {
                        if k == FIRST_NOSE_SECTION + Tube::SINUS_COUPLING_SECTION[m] as i32 {
                            let mut mm = self.get_section_matrix(omega, FIRST_SINUS_SECTION + m as i32);
                            let input_impedance = mm.a / mm.c;
                            mm.unit_matrix();
                            mm.c = 1.0 / input_impedance;
                            k_m *= mm;
                        }
                    }
                }
            } // Loop for the nose sections
        } // Loop for the frequencies
    }

    /// The spectral value of the radiation characteristic at the angular frequency omega.
    pub fn get_radiation_characteristic(&self, omega: f64) -> ComplexValue {
        const MICROPHONE_DISTANCE_CM: f64 = 25.0; // 25 cm

        let mut h = ComplexValue::new(0.0, (AMBIENT_DENSITY_CGS * omega) / (4.0 * M_PI * MICROPHONE_DISTANCE_CM));

        let angle = (omega * MICROPHONE_DISTANCE_CM) / SOUND_VELOCITY_CGS;
        let re = angle.cos();
        let im = -angle.sin();
        h *= ComplexValue::new(re, im);
        h
    }

    /// The radiation impedance at the angular frequency omega for the radiation area (cm^2).
    pub fn get_radiation_impedance(&self, mut omega: f64, mut radiation_area_cm2: f64) -> ComplexValue {
        // Init. the radiation impedance with 0 (no radiation)
        let mut radiation_impedance = ComplexValue::new(0.0, 0.0);

        if omega < TlModel::MIN_FREQ_RAD {
            omega = TlModel::MIN_FREQ_RAD;
        }
        if radiation_area_cm2 < TlModel::MIN_AREA_CM2 {
            radiation_area_cm2 = TlModel::MIN_AREA_CM2;
        }

        match self.options.radiation {
            // Approximation by a piston in an infinite wall.
            RadiationType::PistonInWallRadiation => {
                let a = (radiation_area_cm2 / M_PI).sqrt(); // Radius of the mouth opening in cm
                let k = omega / SOUND_VELOCITY_CGS; // Wave number
                let ka = k * a;

                let analog_impedance = (AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS) / radiation_area_cm2;
                radiation_impedance = analog_impedance * ComplexValue::new(0.5 * ka * ka, (8.0 * ka) / (3.0 * M_PI));
            }

            // Approximation by a piston in a sphere (Wakita, Fant).
            RadiationType::PistonInSphereRadiation => {
                let freq = omega / (2.0 * M_PI);
                let k = if freq < 1600.0 { (0.6 * freq) / 1600.0 + 1.0 } else { 1.6 };
                let r0 = (AMBIENT_DENSITY_CGS * omega * omega * k) / (4.0 * M_PI * SOUND_VELOCITY_CGS);
                let l0 = (8.0 * AMBIENT_DENSITY_CGS) / (3.0 * M_PI * (M_PI * radiation_area_cm2).sqrt());

                radiation_impedance = ComplexValue::new(r0, omega * l0);
            }

            // Approximation by a parallel impedance of a resistor and a coil
            RadiationType::ParallelRadiation => {
                let z1 =
                    cv((128.0 * AMBIENT_DENSITY_CGS * SOUND_VELOCITY_CGS) / (9.0 * M_PI * M_PI * radiation_area_cm2));
                let z2 = ComplexValue::new(
                    0.0,
                    (omega * 8.0 * AMBIENT_DENSITY_CGS) / (3.0 * M_PI * (M_PI * radiation_area_cm2).sqrt()),
                );

                radiation_impedance = (z1 * z2) / (z1 + z2);
            }

            RadiationType::NoRadiation | RadiationType::NumRadiationOptions => {}
        }

        radiation_impedance
    }

    /// The series impedance Za and the parallel impedance Zb of the two-port network of a tube
    /// section with lumped elements. C++: takes a pointer and gives Za = Zb = 0 for NULL.
    pub fn get_lumped_section_impedances(&self, mut omega: f64, ts: &Section) -> (ComplexValue, ComplexValue) {
        if omega < TlModel::MIN_FREQ_RAD {
            omega = TlModel::MIN_FREQ_RAD;
        }

        let mut area = ts.area_cm2;
        if area < TlModel::MIN_AREA_CM2 {
            area = TlModel::MIN_AREA_CM2;
        }

        let circ = TlModel::get_circumference(area);
        let length = ts.length_cm;

        let rs = rs_factor() * (0.5 * length * circ * omega.sqrt()) / (area * area);
        let ls = LS_FACTOR * (0.5 * length) / (area);
        let cp = CP_FACTOR * length * area;
        let gp = gp_factor() * length * circ * omega.sqrt();
        let rf = (4.0 * AIR_VISCOSITY_CGS * length * M_PI) / (area * area); // flow resistance for a circular tube

        // Series impedance.
        let mut za = ComplexValue::new(0.0, omega * ls);
        if self.options.boundary_layer {
            za += rs;
        }
        if self.options.hagen_resistance {
            za += rf;
        }

        // Parallel impedance.
        let mut zb = ComplexValue::new(0.0, omega * cp);
        if self.options.heat_conduction {
            zb += gp;
        }
        if self.options.soft_walls {
            let wall =
                ComplexValue::new(ts.wall_resistance_cgs, omega * ts.wall_mass_cgs - ts.wall_stiffness_cgs / omega);
            zb += 1.0 / (wall / (length * circ));
        }
        zb = 1.0 / zb; // From conductivity to impedance

        (za, zb)
    }

    /// The 2x2 matrix of a tube section in the form (P_in, U_in) = (A B C D)*(P_out, U_out).
    pub fn get_section_matrix(&self, mut omega: f64, section: i32) -> Matrix2x2 {
        let ts = self.sec(section);

        let mut m = Matrix2x2::default();

        if omega < TlModel::MIN_FREQ_RAD {
            omega = TlModel::MIN_FREQ_RAD;
        }

        let mut area = ts.area_cm2;
        if area < TlModel::MIN_AREA_CM2 {
            area = TlModel::MIN_AREA_CM2;
        }

        let circ = TlModel::get_circumference(area);
        let length = ts.length_cm;

        if (FIRST_SINUS_SECTION..=LAST_SINUS_SECTION).contains(&section) {
            // Special treatment of Helmholtz resonators.
            let inner_surface = 4.0 * M_PI * ((3.0 * ts.volume_cm3) / (4.0 * M_PI)).powf(2.0 / 3.0);

            let rs = rs_factor() * length * circ * omega.sqrt() / (area * area);
            let ls = LS_FACTOR * length / area;
            let cp = CP_FACTOR * ts.volume_cm3;
            let gp = inner_surface / 65000.0;

            let mut za = ComplexValue::new(0.0, omega * ls);
            if self.options.boundary_layer {
                za += rs;
            }

            let zb = 1.0 / ComplexValue::new(gp, omega * cp); // 1.0 / Sum of the conductivities

            m.d = cv(-1.0);
            m.b = -zb;
            m.c = 1.0 / zb;
            m.a = 1.0 + za / zb;
        } else if self.options.lumped_elements {
            // Approximation with lumped elements (quasi-static sound fields).
            let (za, zb) = self.get_lumped_section_impedances(omega, ts);

            // The matrix elements
            m.a = 1.0 + (za / zb);
            m.d = m.a;
            m.b = (za * za) / zb + 2.0 * za;
            m.c = 1.0 / zb;
        } else {
            // Real wave propagation.
            let rs = rs_factor() * circ * omega.sqrt() / (area * area);
            let ls = LS_FACTOR / area;
            let cp = CP_FACTOR * area;
            let gp = gp_factor() * circ * omega.sqrt();
            let rf = 8.0 * AIR_VISCOSITY_CGS * M_PI / (area * area);

            // The entire impedance in series (per length-unit)
            let mut z = ComplexValue::new(0.0, omega * ls);
            if self.options.boundary_layer {
                z += rs;
            }
            if self.options.hagen_resistance {
                z += rf;
            }

            // The entire conductivity in parallel (per length-unit)
            let mut y = ComplexValue::new(0.0, omega * cp);
            if self.options.heat_conduction {
                y += gp;
            }
            if self.options.soft_walls {
                let wall =
                    ComplexValue::new(ts.wall_resistance_cgs, omega * ts.wall_mass_cgs - ts.wall_stiffness_cgs / omega);
                y += 1.0 / (wall / circ);
            }

            let z0 = (z / y).sqrt();
            let gamma = (z * y).sqrt();

            // The matrix elements.
            m.a = (gamma * length).cosh();
            m.d = m.a;
            let sinh = (gamma * length).sinh();
            m.b = sinh * z0;
            m.c = sinh / z0;
        }

        m
    }

    /// The junction impedance between two adjacent tube sections with the given areas according
    /// to Sondhi (1983): an additional inductivity, a kind of "inner length correction" that
    /// affects the formant frequencies when the area function changes abruptly.
    pub fn get_junction_impedance(&self, omega: f64, mut a1_cm2: f64, mut a2_cm2: f64) -> ComplexValue {
        // Safety checks.
        if a1_cm2 < TlModel::MIN_AREA_CM2 {
            a1_cm2 = TlModel::MIN_AREA_CM2;
        }
        if a2_cm2 < TlModel::MIN_AREA_CM2 {
            a2_cm2 = TlModel::MIN_AREA_CM2;
        }

        // Radii of the bigger and smaller tube section
        let (a, b) = if a1_cm2 > a2_cm2 {
            ((a1_cm2 / M_PI).sqrt(), (a2_cm2 / M_PI).sqrt())
        } else {
            ((a2_cm2 / M_PI).sqrt(), (a1_cm2 / M_PI).sqrt())
        };

        let h = 1.0 - b / a;
        ComplexValue::new(0.0, omega * 8.0 * AMBIENT_DENSITY_CGS * h / (3.0 * M_PI * M_PI * b))
    }

    /// The input impedance looking into the given tube section to the right.
    pub fn get_input_impedance(&self, mut freq_index: i32, section: i32) -> ComplexValue {
        let mut m = Matrix2x2::default();
        let mut load_impedance = ComplexValue::default();

        if freq_index == 0 {
            freq_index = 1;
        }

        if (FIRST_TRACHEA_SECTION..=LAST_PHARYNX_SECTION).contains(&section) {
            // The tube section is in the branch lung/pharynx.
            let nose_input_impedance = self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
            let mouth_input_impedance = self.get_input_impedance(freq_index, FIRST_MOUTH_SECTION);
            load_impedance =
                (nose_input_impedance * mouth_input_impedance) / (nose_input_impedance + mouth_input_impedance);

            m.unit_matrix();
            if section > FIRST_TRACHEA_SECTION {
                m = self.mp(section - 1, freq_index);
                m.invert();
            }
            m *= self.mp(LAST_PHARYNX_SECTION, freq_index);
        } else if (FIRST_MOUTH_SECTION..=LAST_MOUTH_SECTION).contains(&section) {
            // The tube section is in the mouth.
            load_impedance = self.mouth_radiation_impedance[freq_index as usize];

            m.unit_matrix();
            if section > FIRST_MOUTH_SECTION {
                m = self.mp(section - 1, freq_index);
                m.invert();
            }
            m *= self.mp(LAST_MOUTH_SECTION, freq_index);
        } else if (FIRST_NOSE_SECTION..=LAST_NOSE_SECTION).contains(&section) {
            // The tube section is in the nasal cavity.
            load_impedance = self.nose_radiation_impedance[freq_index as usize];

            m.unit_matrix();
            if section > FIRST_NOSE_SECTION {
                m = self.mp(section - 1, freq_index);
                m.invert();
            }
            m *= self.mp(LAST_NOSE_SECTION, freq_index);
        }

        (m.a * load_impedance + m.b) / (m.c * load_impedance + m.d)
    }

    /// The output impedance of a tube section, looking into it to the left.
    pub fn get_output_impedance(&self, mut freq_index: i32, section: i32) -> ComplexValue {
        let mut m = Matrix2x2::default();
        let lung_impedance = self.lung_termination_impedance[freq_index as usize];

        if freq_index == 0 {
            freq_index = 1;
        }

        if (FIRST_TRACHEA_SECTION..=LAST_PHARYNX_SECTION).contains(&section) {
            // The tube section is in the branch lung/pharynx.
            m = self.mp(section, freq_index);
        } else if (FIRST_MOUTH_SECTION..=LAST_MOUTH_SECTION).contains(&section) {
            // The tube section is in the mouth.
            m = self.mp(LAST_PHARYNX_SECTION, freq_index);
            let mut k = unit_matrix();
            k.c = 1.0 / self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
            m *= k; // Coupling matrix for the nasal cavity
            m *= self.mp(section, freq_index);
        } else if (FIRST_NOSE_SECTION..=LAST_NOSE_SECTION).contains(&section) {
            // The tube section is in the nasal cavity.
            m = self.mp(LAST_PHARYNX_SECTION, freq_index);
            let mut k = unit_matrix();
            k.c = 1.0 / self.get_input_impedance(freq_index, FIRST_MOUTH_SECTION);
            m *= k; // Coupling matrix for the mouth cavity
            m *= self.mp(section, freq_index);
        }

        (lung_impedance * m.d + m.b) / (m.a + lung_impedance * m.c)
    }

    /// The transfer function from a sound pressure source right before the given section to the
    /// flow at the mouth and nose openings (U_out/P_in). With section == -1, the source is at the
    /// right end of the last oral tube section.
    pub fn get_pressure_source_tf(&self, mut freq_index: i32, section: i32) -> ComplexValue {
        let mut result = ComplexValue::default();
        let fi = |freq_index: i32| freq_index as usize;

        if freq_index == 0 {
            freq_index = 1;
        }

        if (FIRST_TRACHEA_SECTION..=LAST_PHARYNX_SECTION).contains(&section) {
            // The source is in the branch lung/pharynx.
            result = cv(0.0);

            // The input impedance looking to the right.
            let input_impedance = self.get_input_impedance(freq_index, section);

            // The output impedance looking to the left.
            let output_impedance = if section == FIRST_TRACHEA_SECTION {
                self.lung_termination_impedance[fi(freq_index)]
            } else {
                self.get_output_impedance(freq_index, section - 1)
            };

            let factor = 1.0 / (output_impedance + input_impedance);

            // The matrix from section -> LAST_PHARYNX_SECTION
            let mut m = unit_matrix();
            if section > FIRST_TRACHEA_SECTION {
                m = self.mp(section - 1, freq_index);
            }
            m.invert();
            m *= self.mp(LAST_PHARYNX_SECTION, freq_index);
            let pharynx_matrix = m;

            // The TF from section -> LAST_MOUTH_SECTION
            let mut k = pharynx_matrix;

            m.unit_matrix();
            m.c = 1.0 / self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
            k *= m; // Coupling matrix to the nasal cavity
            k *= self.mp(LAST_MOUTH_SECTION, freq_index);
            result += factor / (k.c * self.mouth_radiation_impedance[fi(freq_index)] + k.d);

            // The TF from section -> LAST_NOSE_SECTION
            k = pharynx_matrix;

            m.unit_matrix();
            m.c = 1.0 / self.get_input_impedance(freq_index, FIRST_MOUTH_SECTION);
            k *= m; // Coupling matrix to the mouth cavity
            k *= self.mp(LAST_NOSE_SECTION, freq_index);
            result += factor / (k.c * self.nose_radiation_impedance[fi(freq_index)] + k.d);
        } else if ((FIRST_MOUTH_SECTION..=LAST_MOUTH_SECTION).contains(&section)) || (section == -1) {
            // The source is in the mouth cavity.
            result = cv(0.0);

            // The input impedance looking to the right.
            let input_impedance = if section == -1 {
                self.mouth_radiation_impedance[fi(freq_index)]
            } else {
                self.get_input_impedance(freq_index, section)
            };

            // The output impedance looking to the left.
            let output_impedance = if section == -1 {
                self.get_output_impedance(freq_index, LAST_MOUTH_SECTION)
            } else if section == FIRST_MOUTH_SECTION {
                let za = self.get_output_impedance(freq_index, LAST_PHARYNX_SECTION);
                let zb = self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
                (za * zb) / (za + zb)
            } else {
                self.get_output_impedance(freq_index, section - 1)
            };

            let factor = 1.0 / (output_impedance + input_impedance);

            // The matrix from section -> LAST_MOUTH_SECTION
            let mut m;
            if section == -1 {
                m = unit_matrix();
            } else if section > FIRST_MOUTH_SECTION {
                m = self.mp(section - 1, freq_index);
                m.invert();
                m *= self.mp(LAST_MOUTH_SECTION, freq_index);
            } else {
                m = self.mp(LAST_MOUTH_SECTION, freq_index);
            }

            result += factor / (m.c * self.mouth_radiation_impedance[fi(freq_index)] + m.d);

            // The matrix from section -> LAST_NOSE_SECTION
            m.unit_matrix();
            if section == -1 {
                m = self.mp(LAST_MOUTH_SECTION, freq_index);
            } else if section > FIRST_MOUTH_SECTION {
                m = self.mp(section - 1, freq_index);
            }
            m.invert();

            let mut k = unit_matrix();
            k.c = 1.0 / self.get_output_impedance(freq_index, LAST_PHARYNX_SECTION);
            m *= k; // Coupling matrix for the sub-velar system

            m *= self.mp(LAST_NOSE_SECTION, freq_index);

            result += factor / (m.c * self.nose_radiation_impedance[fi(freq_index)] + m.d);
        }

        result
    }

    /// The volume velocity transfer function from a flow source in the center of the given tube
    /// section to the flow at the mouth and nose openings (U_out/U_in).
    pub fn get_flow_source_tf(&self, mut freq_index: i32, section: i32) -> ComplexValue {
        let mut result = ComplexValue::default();
        let fi = |freq_index: i32| freq_index as usize;

        if freq_index == 0 {
            freq_index = 1;
        }

        // If the section is the first section of the nasal cavity, treat the nasal cavity as if
        // it was closed at the posterior end.
        if section == FIRST_NOSE_SECTION {
            let k = self.mp(LAST_NOSE_SECTION, freq_index);
            return 1.0 / (k.c * self.nose_radiation_impedance[fi(freq_index)] + k.d);
        }

        if (FIRST_TRACHEA_SECTION..=LAST_PHARYNX_SECTION).contains(&section) {
            // The source is in the branch lung/pharynx.
            result = cv(0.0);

            // The input impedance looking to the right
            let mut input_impedance = if section == LAST_PHARYNX_SECTION {
                let za = self.get_input_impedance(freq_index, FIRST_MOUTH_SECTION);
                let zb = self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
                (za * zb) / (za + zb)
            } else {
                self.get_input_impedance(freq_index, section + 1)
            };

            // The output impedance looking to the left
            let mut output_impedance = if section == FIRST_TRACHEA_SECTION {
                self.lung_termination_impedance[fi(freq_index)]
            } else {
                self.get_output_impedance(freq_index, section - 1)
            };

            // The parallel source impedance of the tube section
            let (za, zb) = self.get_lumped_section_impedances(self.discrete_omega[fi(freq_index)], self.sec(section));
            input_impedance += za;
            output_impedance += za;
            let source_impedance = zb;

            // The factor for the TF
            let mut factor = (source_impedance * output_impedance) / (source_impedance + output_impedance);
            factor = factor / (input_impedance + factor);

            // The matrix from section -> LAST_PHARYNX_SECTION
            let mut m = self.mp(section, freq_index);
            m.invert();
            m *= self.mp(LAST_PHARYNX_SECTION, freq_index);

            let mut pharynx_matrix = unit_matrix();
            pharynx_matrix.b = za;
            pharynx_matrix *= m;

            // The TF from section -> LAST_MOUTH_SECTION
            let mut k = pharynx_matrix;

            m.unit_matrix();
            m.c = 1.0 / self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
            k *= m; // Coupling matrix to the nose cavity

            k *= self.mp(LAST_MOUTH_SECTION, freq_index);
            result += factor / (k.c * self.mouth_radiation_impedance[fi(freq_index)] + k.d);

            // The TF from section -> LAST_NOSE_SECTION
            k = pharynx_matrix;

            m.unit_matrix();
            m.c = 1.0 / self.get_input_impedance(freq_index, FIRST_MOUTH_SECTION);
            k *= m; // Coupling matrix to the mouth cavity

            k *= self.mp(LAST_NOSE_SECTION, freq_index);
            result += factor / (k.c * self.nose_radiation_impedance[fi(freq_index)] + k.d);
        } else if (FIRST_MOUTH_SECTION..=LAST_MOUTH_SECTION).contains(&section) {
            // The source is in the mouth cavity.
            result = cv(0.0);

            // The input impedance looking to the right
            let mut input_impedance = if section == LAST_MOUTH_SECTION {
                self.mouth_radiation_impedance[fi(freq_index)]
            } else {
                self.get_input_impedance(freq_index, section + 1)
            };

            // The output impedance looking to the left
            let mut output_impedance = if section == FIRST_MOUTH_SECTION {
                let za = self.get_output_impedance(freq_index, LAST_PHARYNX_SECTION);
                let zb = self.get_input_impedance(freq_index, FIRST_NOSE_SECTION);
                (za * zb) / (za + zb)
            } else {
                self.get_output_impedance(freq_index, section - 1)
            };

            // The parallel source impedance of the tube section
            let (za, zb) = self.get_lumped_section_impedances(self.discrete_omega[fi(freq_index)], self.sec(section));
            input_impedance += za;
            output_impedance += za;
            let source_impedance = zb;

            // The factor for the TF
            let mut factor = (source_impedance * output_impedance) / (source_impedance + output_impedance);
            factor = factor / (input_impedance + factor);

            // The matrix from section -> LAST_MOUTH_SECTION
            let mut m = self.mp(section, freq_index);
            m.invert();
            m *= self.mp(LAST_MOUTH_SECTION, freq_index);

            let mut k = unit_matrix();
            k.b = za;
            k *= m;

            result += factor / (k.c * self.mouth_radiation_impedance[fi(freq_index)] + k.d);

            // The matrix from section -> LAST_NOSE_SECTION
            m = self.mp(section, freq_index);
            m.invert();

            k.unit_matrix();
            k.c = 1.0 / self.get_output_impedance(freq_index, LAST_PHARYNX_SECTION);
            m *= k; // Coupling matrix for the sub-velar system

            m *= self.mp(LAST_NOSE_SECTION, freq_index);

            k.unit_matrix();
            k.b = za;
            k *= m;

            result += factor / (k.c * self.nose_radiation_impedance[fi(freq_index)] + k.d);
        }

        result
    }

    /// The matrix product of the tube sections up to the given section at the given frequency
    /// index (for analysis / debugging).
    pub fn get_matrix_product(&self, section: i32, freq_index: i32) -> Matrix2x2 {
        self.mp(section, freq_index)
    }

    /// The input impedance of the piriform fossa at the given frequency index.
    pub fn get_fossa_input_impedance(&self, freq_index: i32) -> ComplexValue {
        self.fossa_input_impedance_array[freq_index as usize]
    }

    /// The nose radiation impedance at the given frequency index.
    pub fn get_nose_radiation_impedance(&self, freq_index: i32) -> ComplexValue {
        self.nose_radiation_impedance[freq_index as usize]
    }

    /// The mouth radiation impedance at the given frequency index.
    pub fn get_mouth_radiation_impedance(&self, freq_index: i32) -> ComplexValue {
        self.mouth_radiation_impedance[freq_index as usize]
    }
}
