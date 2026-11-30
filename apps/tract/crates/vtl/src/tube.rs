// Port of Tube.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// The C++ keeps `Section *section[NUM_SECTIONS]`, pointers into the six section arrays; here
// that list is `section(i)` / `section_mut(i)`. Tube::operator= copies every member, which is
// `Clone` here. The section counts and indices are usize (they size arrays and index them).

use std::io::Write;

/// The articulator in whose region a tube section is (needed for the synthesis of fricatives).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum Articulator {
    VocalFolds = 0,
    Tongue = 1,
    LowerIncisors = 2,
    LowerLip = 3,
    #[default]
    OtherArticulator = 4,
}

impl Articulator {
    pub const NUM_ARTICULATORS: usize = 5;

    /// The articulator with the given C++ enum value (None for values outside the enum).
    pub fn from_i32(i: i32) -> Option<Articulator> {
        match i {
            0 => Some(Articulator::VocalFolds),
            1 => Some(Articulator::Tongue),
            2 => Some(Articulator::LowerIncisors),
            3 => Some(Articulator::LowerLip),
            4 => Some(Articulator::OtherArticulator),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Section {
    // Maybe later add a "shape factor" as defined by Dang, Honda, Suzuki (JASA, 1994)
    // to model elliptical sections (shape factor = 1 for a circle).
    pub pos_cm: f64, // relative position of the tube section
    pub area_cm2: f64,
    pub length_cm: f64,
    pub volume_cm3: f64,
    pub wall_mass_cgs: f64,
    pub wall_stiffness_cgs: f64,
    pub wall_resistance_cgs: f64,
    pub articulator: Articulator,
}

/// A discrete vocal tract area function (tube) including all side branches and the glottis.
/// Only the pharynx and mouth sections and the glottal sections are meant to change during
/// speaking; the first few sections of the nose change through set_velum_opening().
#[derive(Clone, Debug)]
pub struct Tube {
    pub trachea_section: [Section; Tube::NUM_TRACHEA_SECTIONS],
    pub glottis_section: [Section; Tube::NUM_GLOTTIS_SECTIONS],
    pub pharynx_mouth_section: [Section; Tube::NUM_PHARYNX_MOUTH_SECTIONS],
    pub nose_section: [Section; Tube::NUM_NOSE_SECTIONS],
    pub sinus_section: [Section; Tube::NUM_SINUS_SECTIONS],
    pub fossa_section: [Section; Tube::NUM_FOSSA_SECTIONS],

    /// Position of the incisors.
    pub teeth_position_cm: f64,
    /// Aspiration strength at the glottis.
    pub aspiration_strength_db: f64,
    /// Elevation of the tongue tip side (the TS3 parameter of the vocal tract model).
    pub tongue_tip_side_elevation: f64,

    static_parts_initialized: bool,
    subglottal_cavity_length_cm: f64,
    nasal_cavity_length_cm: f64,
    piriform_fossa_length_cm: f64,
    piriform_fossa_volume_cm3: f64,
    raw_velum_opening_cm2: f64,
}

impl Default for Tube {
    fn default() -> Self {
        Tube::new()
    }
}

impl Tube {
    pub const NUM_TRACHEA_SECTIONS: usize = 23; // 1 cm per section = 23 cm in total
    pub const NUM_GLOTTIS_SECTIONS: usize = 2;
    pub const NUM_PHARYNX_SECTIONS: usize = 16;
    pub const NUM_MOUTH_SECTIONS: usize = 24;
    pub const NUM_PHARYNX_MOUTH_SECTIONS: usize = Tube::NUM_PHARYNX_SECTIONS + Tube::NUM_MOUTH_SECTIONS;
    pub const NUM_NOSE_SECTIONS: usize = 19;
    pub const NUM_SINUS_SECTIONS: usize = 4;
    pub const NUM_FOSSA_SECTIONS: usize = 5;
    pub const NUM_SECTIONS: usize = Tube::NUM_TRACHEA_SECTIONS
        + Tube::NUM_GLOTTIS_SECTIONS
        + Tube::NUM_PHARYNX_MOUTH_SECTIONS
        + Tube::NUM_NOSE_SECTIONS
        + Tube::NUM_SINUS_SECTIONS
        + Tube::NUM_FOSSA_SECTIONS;

    pub const FIRST_TRACHEA_SECTION: usize = 0;
    pub const FIRST_GLOTTIS_SECTION: usize = Tube::FIRST_TRACHEA_SECTION + Tube::NUM_TRACHEA_SECTIONS;
    pub const LOWER_GLOTTIS_SECTION: usize = Tube::FIRST_GLOTTIS_SECTION;
    pub const UPPER_GLOTTIS_SECTION: usize = Tube::FIRST_GLOTTIS_SECTION + 1;
    pub const FIRST_PHARYNX_SECTION: usize = Tube::FIRST_GLOTTIS_SECTION + Tube::NUM_GLOTTIS_SECTIONS;
    pub const FIRST_MOUTH_SECTION: usize = Tube::FIRST_PHARYNX_SECTION + Tube::NUM_PHARYNX_SECTIONS;
    pub const FIRST_NOSE_SECTION: usize = Tube::FIRST_PHARYNX_SECTION + Tube::NUM_PHARYNX_MOUTH_SECTIONS;
    pub const FIRST_FOSSA_SECTION: usize = Tube::FIRST_NOSE_SECTION + Tube::NUM_NOSE_SECTIONS;
    pub const FIRST_SINUS_SECTION: usize = Tube::FIRST_FOSSA_SECTION + Tube::NUM_FOSSA_SECTIONS;

    pub const LAST_TRACHEA_SECTION: usize = Tube::FIRST_TRACHEA_SECTION + Tube::NUM_TRACHEA_SECTIONS - 1;
    pub const LAST_PHARYNX_SECTION: usize = Tube::FIRST_PHARYNX_SECTION + Tube::NUM_PHARYNX_SECTIONS - 1;
    pub const LAST_MOUTH_SECTION: usize = Tube::FIRST_MOUTH_SECTION + Tube::NUM_MOUTH_SECTIONS - 1;
    pub const LAST_NOSE_SECTION: usize = Tube::FIRST_NOSE_SECTION + Tube::NUM_NOSE_SECTIONS - 1;
    pub const LAST_FOSSA_SECTION: usize = Tube::FIRST_FOSSA_SECTION + Tube::NUM_FOSSA_SECTIONS - 1;
    pub const LAST_SINUS_SECTION: usize = Tube::FIRST_SINUS_SECTION + Tube::NUM_SINUS_SECTIONS - 1;

    /// Piriform fossa coupling section.
    pub const FOSSA_COUPLING_SECTION: usize = 3;
    /// Index of the nose sections, to which the paranasal sinuses are attached.
    pub const SINUS_COUPLING_SECTION: [usize; Tube::NUM_SINUS_SECTIONS] = [8, 9, 11, 12];

    // I gave the wall a higher resistance than proposed in the literature. With a lower
    // resistance, F1 increases very strongly (making it hard to get, e.g., a good /u/).
    // The wall stiffness mainly controls how long a voicebar lasts in the closure phase of a
    // plosive. It has little effect on the F1 damping.
    pub const STANDARD_WALL_MASS_CGS: f64 = 2.4;
    pub const STANDARD_WALL_RESISTANCE_CGS: f64 = 5000.0;
    pub const STANDARD_WALL_STIFFNESS_CGS: f64 = 100000.0;

    pub const MIN_AREA_CM2: f64 = 0.01e-2; // 0.01 mm^2

    /// The default strength of the aspiration source with respect to the maximum (= 0 dB).
    pub const DEFAULT_ASPIRATION_STRENGTH_DB: f64 = -40.0;

    // A tube of 23 cm for the subglottal system, which has a rather constant cross-section
    // along this part according to Weibel's data (1963), and gives F1_sub = 550 Hz and
    // F2_sub = 1270 Hz. Lulich et al. (2012) found subglottal resonances of men at 554, 1327,
    // and 2179 Hz.
    pub const DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM: f64 = 23.0;
    pub const DEFAULT_NASAL_CAVITY_LENGTH_CM: f64 = 11.4;
    pub const DEFAULT_PIRIFORM_FOSSA_LENGTH_CM: f64 = 3.0;
    pub const DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3: f64 = 2.0;

    pub const ARTICULATOR_LETTER: [char; Articulator::NUM_ARTICULATORS] = ['V', 'T', 'I', 'L', 'N'];

    /// Constructor. Initializes the area function.
    pub fn new() -> Self {
        let s = Section::default();
        let mut t = Tube {
            trachea_section: [s; Tube::NUM_TRACHEA_SECTIONS],
            glottis_section: [s; Tube::NUM_GLOTTIS_SECTIONS],
            pharynx_mouth_section: [s; Tube::NUM_PHARYNX_MOUTH_SECTIONS],
            nose_section: [s; Tube::NUM_NOSE_SECTIONS],
            sinus_section: [s; Tube::NUM_SINUS_SECTIONS],
            fossa_section: [s; Tube::NUM_FOSSA_SECTIONS],
            teeth_position_cm: 0.0,
            aspiration_strength_db: 0.0,
            tongue_tip_side_elevation: 0.0,
            static_parts_initialized: false,
            subglottal_cavity_length_cm: 0.0,
            nasal_cavity_length_cm: 0.0,
            piriform_fossa_length_cm: 0.0,
            piriform_fossa_volume_cm3: 0.0,
            raw_velum_opening_cm2: 0.0,
        };

        // Init the static parts.
        t.static_parts_initialized = false;

        t.init_subglottal_cavity(Tube::DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM);
        t.init_nasal_cavity(Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM);
        t.init_piriform_fossa(Tube::DEFAULT_PIRIFORM_FOSSA_LENGTH_CM, Tube::DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3);

        t.static_parts_initialized = true;

        t.reset_dynamic_part();

        t.set_velum_opening(0.0);
        t.set_glottis_area(0.0);
        t.set_aspiration_strength(Tube::DEFAULT_ASPIRATION_STRENGTH_DB);

        t.teeth_position_cm = 15.0;
        t.tongue_tip_side_elevation = 0.0;

        t.calc_positions();
        t
    }

    /// The tube section with the given index in the list of ALL sections (section[i]).
    pub fn section(&self, i: usize) -> &Section {
        if i < Tube::FIRST_GLOTTIS_SECTION {
            &self.trachea_section[i - Tube::FIRST_TRACHEA_SECTION]
        } else if i < Tube::FIRST_PHARYNX_SECTION {
            &self.glottis_section[i - Tube::FIRST_GLOTTIS_SECTION]
        } else if i < Tube::FIRST_NOSE_SECTION {
            &self.pharynx_mouth_section[i - Tube::FIRST_PHARYNX_SECTION]
        } else if i < Tube::FIRST_FOSSA_SECTION {
            &self.nose_section[i - Tube::FIRST_NOSE_SECTION]
        } else if i < Tube::FIRST_SINUS_SECTION {
            &self.fossa_section[i - Tube::FIRST_FOSSA_SECTION]
        } else {
            &self.sinus_section[i - Tube::FIRST_SINUS_SECTION]
        }
    }

    /// The tube section with the given index in the list of ALL sections, to change it.
    pub fn section_mut(&mut self, i: usize) -> &mut Section {
        if i < Tube::FIRST_GLOTTIS_SECTION {
            &mut self.trachea_section[i - Tube::FIRST_TRACHEA_SECTION]
        } else if i < Tube::FIRST_PHARYNX_SECTION {
            &mut self.glottis_section[i - Tube::FIRST_GLOTTIS_SECTION]
        } else if i < Tube::FIRST_NOSE_SECTION {
            &mut self.pharynx_mouth_section[i - Tube::FIRST_PHARYNX_SECTION]
        } else if i < Tube::FIRST_FOSSA_SECTION {
            &mut self.nose_section[i - Tube::FIRST_NOSE_SECTION]
        } else if i < Tube::FIRST_SINUS_SECTION {
            &mut self.fossa_section[i - Tube::FIRST_FOSSA_SECTION]
        } else {
            &mut self.sinus_section[i - Tube::FIRST_SINUS_SECTION]
        }
    }

    /// Inits the subglottal system (default length DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM).
    pub fn init_subglottal_cavity(&mut self, length_cm: f64) {
        const EPSILON: f64 = 0.000000001;
        if (length_cm - self.subglottal_cavity_length_cm).abs() < EPSILON {
            return;
        }

        self.subglottal_cavity_length_cm = length_cm;

        for ts in self.trachea_section.iter_mut() {
            ts.pos_cm = 0.0;
            ts.area_cm2 = 2.5; // 2.5 cm^2 trachea area
            ts.length_cm = length_cm / Tube::NUM_TRACHEA_SECTIONS as f64;
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.wall_mass_cgs = 0.25;
            ts.wall_resistance_cgs = 1000.0;
            ts.wall_stiffness_cgs = Tube::STANDARD_WALL_STIFFNESS_CGS;

            ts.articulator = Articulator::OtherArticulator;
        }

        let ts = &mut self.trachea_section[0];
        ts.area_cm2 = 4.0; // 4 cm^2 trachea area
        ts.length_cm = length_cm / Tube::NUM_TRACHEA_SECTIONS as f64;
        ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

        let ts = &mut self.trachea_section[1];
        ts.area_cm2 = 3.0; // 3 cm^2 trachea area
        ts.length_cm = length_cm / Tube::NUM_TRACHEA_SECTIONS as f64;
        ts.volume_cm3 = ts.area_cm2 * ts.length_cm;
    }

    /// Inits the nasal cavity (default length DEFAULT_NASAL_CAVITY_LENGTH_CM).
    pub fn init_nasal_cavity(&mut self, length_cm: f64) {
        const NOSE_WALL_MASS_CGS: f64 = Tube::STANDARD_WALL_MASS_CGS;
        const NOSE_WALL_RESISTANCE_CGS: f64 = Tube::STANDARD_WALL_RESISTANCE_CGS;
        const NOSE_WALL_STIFFNESS_CGS: f64 = Tube::STANDARD_WALL_STIFFNESS_CGS;

        const EPSILON: f64 = 0.000000001;
        if (length_cm - self.nasal_cavity_length_cm).abs() < EPSILON {
            return;
        }

        self.nasal_cavity_length_cm = length_cm;

        // Nose sections and nasal sinuses: measurements by Dang & Honda (1994), Subject 1,
        // taken from the center of the individual tube sections.
        const NOSE_LENGTH_CM: [f64; Tube::NUM_NOSE_SECTIONS] =
            [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6];

        const NOSE_AREA_CM2: [f64; Tube::NUM_NOSE_SECTIONS] = [
            1.63, 2.07, 2.72, 3.59, 4.24, 3.26, 3.04, 3.04, 2.72, 2.5, 2.39, 2.39, 1.85, 0.76, 1.41, 1.74, 1.30, 1.74,
            0.76,
        ];

        const SINUS_VOLUME_CM3: [f64; Tube::NUM_SINUS_SECTIONS] = [11.3, 6.8, 33.0, 6.2];
        const NECK_LENGTH_CM: [f64; Tube::NUM_SINUS_SECTIONS] = [0.3, 0.3, 0.45, 1.0];
        const NECK_AREA_CM2: [f64; Tube::NUM_SINUS_SECTIONS] = [0.185, 0.185, 0.145, 0.11];

        let length_factor = length_cm / Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM;

        // The nasal cavity.
        for (i, ts) in self.nose_section.iter_mut().enumerate() {
            ts.pos_cm = 0.0;

            // The area is only initialized once, because it can also be changed by
            // set_velum_opening().
            if !self.static_parts_initialized {
                ts.area_cm2 = NOSE_AREA_CM2[i];
            }

            ts.length_cm = length_factor * NOSE_LENGTH_CM[i];
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.wall_mass_cgs = NOSE_WALL_MASS_CGS;
            ts.wall_resistance_cgs = NOSE_WALL_RESISTANCE_CGS;
            ts.wall_stiffness_cgs = NOSE_WALL_STIFFNESS_CGS;

            ts.articulator = Articulator::OtherArticulator;
        }

        // The paranasal sinuses (they never change).
        if !self.static_parts_initialized {
            for (i, ts) in self.sinus_section.iter_mut().enumerate() {
                ts.pos_cm = 0.0;
                ts.area_cm2 = NECK_AREA_CM2[i];
                ts.length_cm = NECK_LENGTH_CM[i];
                ts.volume_cm3 = SINUS_VOLUME_CM3[i];

                ts.wall_mass_cgs = 0.0;
                ts.wall_resistance_cgs = 6500.0;
                ts.wall_stiffness_cgs = Tube::STANDARD_WALL_STIFFNESS_CGS;

                ts.articulator = Articulator::OtherArticulator;
            }
        }
    }

    /// Inits the sinus piriformis. length_cm: the effective acoustic length (including end
    /// correction); volume_cm3: the total volume of both the left and the right sinus.
    pub fn init_piriform_fossa(&mut self, length_cm: f64, volume_cm3: f64) {
        const EPSILON: f64 = 0.000000001;
        if ((length_cm - self.piriform_fossa_length_cm).abs() < EPSILON)
            && ((volume_cm3 - self.piriform_fossa_volume_cm3).abs() < EPSILON)
        {
            return;
        }

        self.piriform_fossa_length_cm = length_cm;
        self.piriform_fossa_volume_cm3 = volume_cm3;

        let max_area_cm2 = 2.0 * volume_cm3 / length_cm;
        let section_length_cm = length_cm / Tube::NUM_FOSSA_SECTIONS as f64;

        for (i, ts) in self.fossa_section.iter_mut().enumerate() {
            ts.pos_cm = 0.0;
            ts.area_cm2 = max_area_cm2 * (1.0 - (i as f64 + 0.5) / Tube::NUM_FOSSA_SECTIONS as f64);
            ts.length_cm = section_length_cm;
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.wall_mass_cgs = Tube::STANDARD_WALL_MASS_CGS;
            ts.wall_resistance_cgs = Tube::STANDARD_WALL_RESISTANCE_CGS;
            ts.wall_stiffness_cgs = Tube::STANDARD_WALL_STIFFNESS_CGS;

            ts.articulator = Articulator::OtherArticulator;
        }
    }

    /// Resets the dynamic part of the area function.
    pub fn reset_dynamic_part(&mut self) {
        // Glottal sections.
        for ts in self.glottis_section.iter_mut() {
            ts.pos_cm = 0.0;
            ts.area_cm2 = 0.1; // 0.1 cm^2 glottal area
            ts.length_cm = 0.3; // 0.3 cm tube section length
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.wall_mass_cgs = Tube::STANDARD_WALL_MASS_CGS;
            ts.wall_resistance_cgs = Tube::STANDARD_WALL_RESISTANCE_CGS;
            ts.wall_stiffness_cgs = Tube::STANDARD_WALL_STIFFNESS_CGS;

            ts.articulator = Articulator::VocalFolds;
        }

        // Pharynx and mouth sections.
        for ts in self.pharynx_mouth_section.iter_mut() {
            ts.pos_cm = 0.0;
            ts.area_cm2 = 4.0; // 4 cm^2
            ts.length_cm = 16.0 / Tube::NUM_PHARYNX_MOUTH_SECTIONS as f64;
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.wall_mass_cgs = Tube::STANDARD_WALL_MASS_CGS;
            ts.wall_resistance_cgs = Tube::STANDARD_WALL_RESISTANCE_CGS;
            ts.wall_stiffness_cgs = Tube::STANDARD_WALL_STIFFNESS_CGS;

            ts.articulator = Articulator::OtherArticulator;
        }
    }

    /// Sets the geometry of the pharynx and mouth sections from the lengths and areas of the
    /// NUM_PHARYNX_MOUTH_SECTIONS (slices of at least that length, as the C++ arrays).
    pub fn set_pharynx_mouth_geometry(
        &mut self,
        length_cm: &[f64],
        area_cm2: &[f64],
        articulator: &[Articulator],
        incisor_pos_cm: f64,
        tongue_tip_side_elevation: f64,
    ) {
        let mut pos_cm = 0.0;

        for (i, ts) in self.pharynx_mouth_section.iter_mut().enumerate() {
            ts.pos_cm = pos_cm;
            ts.length_cm = length_cm[i];
            ts.area_cm2 = area_cm2[i];
            if ts.area_cm2 < Tube::MIN_AREA_CM2 {
                ts.area_cm2 = Tube::MIN_AREA_CM2;
            }
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.articulator = articulator[i];

            pos_cm += ts.length_cm;
        }

        self.teeth_position_cm = incisor_pos_cm;
        self.tongue_tip_side_elevation = tongue_tip_side_elevation;

        self.calc_positions();
    }

    /// Sets the geometry of the lower and upper glottis sections.
    pub fn set_glottis_geometry(&mut self, length_cm: &[f64], area_cm2: &[f64]) {
        let mut pos_cm = 0.0;

        for (i, ts) in self.glottis_section.iter_mut().enumerate() {
            ts.pos_cm = pos_cm;
            ts.length_cm = length_cm[i];
            ts.area_cm2 = area_cm2[i];
            if ts.area_cm2 < Tube::MIN_AREA_CM2 {
                ts.area_cm2 = Tube::MIN_AREA_CM2;
            }
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;

            ts.articulator = Articulator::VocalFolds;

            pos_cm += ts.length_cm;
        }

        self.calc_positions();
    }

    /// Sets both sections of the glottis to the same given area.
    pub fn set_glottis_area(&mut self, area_cm2: f64) {
        let l_cm = [0.3, 0.3];
        let a_cm2 = [area_cm2, area_cm2];

        self.set_glottis_geometry(&l_cm, &a_cm2);
    }

    /// Modifies the first few areas of the nose for a naso-pharyngeal port of the given size.
    pub fn set_velum_opening(&mut self, opening_area_cm2: f64) {
        self.raw_velum_opening_cm2 = opening_area_cm2;
        const N: usize = 4; // only the first N-1 sections of the nose change their shape
        let target_area_cm2 = self.nose_section[N].area_cm2;

        for i in 0..N {
            let ts = &mut self.nose_section[i];
            ts.area_cm2 = opening_area_cm2
                + (((i * i) as i32 as f64) * (target_area_cm2 - opening_area_cm2)) / ((N * N) as i32 as f64);
            if ts.area_cm2 < Tube::MIN_AREA_CM2 {
                ts.area_cm2 = Tube::MIN_AREA_CM2;
            }
            ts.volume_cm3 = ts.area_cm2 * ts.length_cm;
        }
    }

    /// Sets the strength (amplification) of the aspiration noise source. 0 dB is the maximum
    /// strength (aspiration for voiceless plosives); negative numbers are less.
    pub fn set_aspiration_strength(&mut self, aspiration_strength_db: f64) {
        self.aspiration_strength_db = aspiration_strength_db;
    }

    /// Interpolates linearly between leftTube and rightTube to configure this tube:
    /// this = (1.0-ratio)*leftTube + ratio*rightTube, ratio in [0, 1].
    // C++: the tubes are pointers and may be this tube; here a caller clones first.
    pub fn interpolate(&mut self, left_tube: &Tube, right_tube: &Tube, ratio: f64) {
        let mut length_cm = [0.0; Tube::NUM_PHARYNX_MOUTH_SECTIONS];
        let mut area_cm2 = [0.0; Tube::NUM_PHARYNX_MOUTH_SECTIONS];
        let mut articulator = [Articulator::OtherArticulator; Tube::NUM_PHARYNX_MOUTH_SECTIONS];

        let ratio1 = 1.0 - ratio;

        for i in 0..Tube::NUM_PHARYNX_MOUTH_SECTIONS {
            let (l, r) = (&left_tube.pharynx_mouth_section[i], &right_tube.pharynx_mouth_section[i]);
            area_cm2[i] = ratio1 * l.area_cm2 + ratio * r.area_cm2;
            length_cm[i] = ratio1 * l.length_cm + ratio * r.length_cm;

            if ratio < 0.5 {
                articulator[i] = l.articulator;
            } else {
                articulator[i] = r.articulator;
            }
        }

        // Interpolate the teeth position and the tongue tip side elevation.
        let incisor_pos_cm = ratio1 * left_tube.teeth_position_cm + ratio * right_tube.teeth_position_cm;
        let tongue_tip_side_elevation =
            ratio1 * left_tube.tongue_tip_side_elevation + ratio * right_tube.tongue_tip_side_elevation;

        // Set the dimensions of the main vocal tract.
        self.set_pharynx_mouth_geometry(&length_cm, &area_cm2, &articulator, incisor_pos_cm, tongue_tip_side_elevation);

        // Interpolate the velum area.
        let left_opening_cm2 = left_tube.get_velum_opening_cm2();
        let right_opening_cm2 = right_tube.get_velum_opening_cm2();

        self.set_velum_opening(ratio1 * left_opening_cm2 + ratio * right_opening_cm2);

        // Interpolate the aspiration strength.
        self.aspiration_strength_db =
            ratio1 * left_tube.aspiration_strength_db + ratio * right_tube.aspiration_strength_db;

        // Interpolate the length of the subglottal system, the nasal cavity, and the piriform
        // fossae.
        let (l_sub, l_nasal, l_fossa_len, l_fossa_vol) = left_tube.get_static_tube_dimensions();
        let (r_sub, r_nasal, r_fossa_len, r_fossa_vol) = right_tube.get_static_tube_dimensions();

        self.init_subglottal_cavity(ratio1 * l_sub + ratio * r_sub);
        self.init_nasal_cavity(ratio1 * l_nasal + ratio * r_nasal);
        self.init_piriform_fossa(ratio1 * l_fossa_len + ratio * r_fossa_len, ratio1 * l_fossa_vol + ratio * r_fossa_vol);
    }

    /// The current naso-pharyngeal port area.
    pub fn get_velum_opening_cm2(&self) -> f64 {
        self.raw_velum_opening_cm2
    }

    /// (subglottalCavityLength_cm, nasalCavityLength_cm, piriformFossaLength_cm,
    /// piriformFossaVolume_cm3).
    pub fn get_static_tube_dimensions(&self) -> (f64, f64, f64, f64) {
        (
            self.subglottal_cavity_length_cm,
            self.nasal_cavity_length_cm,
            self.piriform_fossa_length_cm,
            self.piriform_fossa_volume_cm3,
        )
    }

    /// Calculates the absolute positions of the tube sections.
    pub fn calc_positions(&mut self) {
        const REFERENCE_POS: f64 = 0.0;

        let mut pos = REFERENCE_POS;

        // The two glottal tube sections.
        pos -= self.glottis_section[1].length_cm;
        self.glottis_section[1].pos_cm = pos;

        pos -= self.glottis_section[0].length_cm;
        self.glottis_section[0].pos_cm = pos;

        // Trachea sections.
        for i in (0..Tube::NUM_TRACHEA_SECTIONS).rev() {
            pos -= self.trachea_section[i].length_cm;
            self.trachea_section[i].pos_cm = pos;
        }

        // Pharynx and mouth segments.
        let mut fossa_pos = 0.0;
        let mut nose_pos = 0.0;
        pos = REFERENCE_POS;

        for i in 0..Tube::NUM_PHARYNX_MOUTH_SECTIONS {
            self.pharynx_mouth_section[i].pos_cm = pos;
            pos += self.pharynx_mouth_section[i].length_cm;

            if i == Tube::FOSSA_COUPLING_SECTION {
                fossa_pos = pos;
            }
            if i == Tube::NUM_PHARYNX_SECTIONS - 1 {
                nose_pos = pos;
            }
        }

        // Nose and piriform fossa segments.
        pos = nose_pos;
        for s in self.nose_section.iter_mut() {
            s.pos_cm = pos;
            pos += s.length_cm;
        }

        pos = fossa_pos;
        for s in self.fossa_section.iter_mut() {
            s.pos_cm = pos;
            pos += s.length_cm;
        }

        // Position of the paranasal sinuses.
        for i in 0..Tube::NUM_SINUS_SECTIONS {
            let coupling_section = Tube::SINUS_COUPLING_SECTION[i];
            self.sinus_section[i].pos_cm =
                self.nose_section[coupling_section].pos_cm + self.nose_section[coupling_section].length_cm;
        }
    }

    /// Prints the sections to stdout, as Tube::print().
    pub fn print(&self) {
        let mut out = Vec::new();
        self.print_to(&mut out).unwrap();
        print!("{}", String::from_utf8(out).unwrap());
    }

    /// What print() prints, written to `w`.
    pub fn print_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        for i in 0..Tube::NUM_SECTIONS {
            if i == Tube::FIRST_TRACHEA_SECTION {
                write!(w, "\n# Trachea sections\n")?;
            } else if i == Tube::FIRST_GLOTTIS_SECTION {
                write!(w, "\n# Glottis sections\n")?;
            } else if i == Tube::FIRST_PHARYNX_SECTION {
                write!(w, "\n# Pharynx-mouth sections\n")?;
            } else if i == Tube::FIRST_NOSE_SECTION {
                write!(w, "\n# Nose sections\n")?;
            } else if i == Tube::FIRST_FOSSA_SECTION {
                write!(w, "\n# Piriform fossa sections\n")?;
            } else if i == Tube::FIRST_SINUS_SECTION {
                write!(w, "\n# Paranasal sinus sections\n")?;
            }

            // printf("#%2d: x=%6.2f cm l=%6.2f cm A=%6.2f cm^2 V=%6.2f cm^3\n", ...).
            let s = self.section(i);
            writeln!(
                w,
                "#{:2}: x={} cm l={} cm A={} cm^2 V={} cm^3",
                i,
                f6_2(s.pos_cm),
                f6_2(s.length_cm),
                f6_2(s.area_cm2),
                f6_2(s.volume_cm3)
            )?;
        }
        Ok(())
    }
}

/// printf("%6.2f", x): Rust's fixed-point formatting rounds as glibc's does (ties to even), and
/// prints infinities and -0 the same; NaN is "nan" or "-nan" as glibc writes it.
fn f6_2(x: f64) -> String {
    if x.is_nan() {
        format!("{:>6}", if x.is_sign_negative() { "-nan" } else { "nan" })
    } else {
        format!("{:6.2}", x)
    }
}

/// Tube::operator==: are the tubes identical? (The aspiration strength, the velum opening and
/// the static dimensions are not compared.)
impl PartialEq for Tube {
    fn eq(&self, t: &Tube) -> bool {
        if (self.teeth_position_cm != t.teeth_position_cm)
            || (self.tongue_tip_side_elevation != t.tongue_tip_side_elevation)
        {
            return false;
        }

        let mut equal = true;

        for i in 0..Tube::NUM_SECTIONS {
            let a = self.section(i);
            let b = t.section(i);

            if (a.area_cm2 != b.area_cm2)
                || (a.length_cm != b.length_cm)
                || (a.pos_cm != b.pos_cm)
                || (a.volume_cm3 != b.volume_cm3)
                || (a.wall_mass_cgs != b.wall_mass_cgs)
                || (a.wall_resistance_cgs != b.wall_resistance_cgs)
                || (a.wall_stiffness_cgs != b.wall_stiffness_cgs)
                || (a.articulator != b.articulator)
            {
                equal = false;
                break;
            }
        }

        equal
    }
}
