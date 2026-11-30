// Port of VocalTractLabApi.cpp from VocalTractLab (Peter Birkholz, GPL-3): the functions that make
// sound and read shapes.
//
// The C++ keeps its models in globals of the library, set up by vtlInitialize() and freed by
// vtlClose(); here they are the struct `Vtl`: Vtl::initialize() is vtlInitialize(), close() (or
// dropping it) is vtlClose(), and every vtl* function is a method with the C++ name in Rust style
// (vtlGetTractParams → get_tract_params). Out-parameters are return values; a C++ return value
// other than 0 is Err(that value). The C++ return value 1, "the API has not been initialized",
// cannot happen: a Vtl exists only initialized.
//
// Differences in form:
// - vtlInitialize() with a speaker file that cannot be read: the C++ throws out of the function
//   (or dereferences a null vocal tract); here it is Err(1), the code for "loading failed".
// - The C++ writes the audio into the caller's buffer; here it is a Vec of the samples made. When
//   the WAV file cannot be saved, the C++ still fills the buffer and returns its error; here the
//   error is returned alone.
// - The vocal tract, the TdsModel and the synthesizer are boxed (together about 200 kB).
// - vtlGetVersion() names the C++ compile date; here the date is not known and the string says
//   "(Rust)" instead.
// - vtlApiTest() initializes the API itself; here it is a function that makes its own Vtl.
// - Not ported: the EMA and mesh exports, vtlExportTractSvg, the anatomy from age and the
//   anatomy parameters (PORTING.md).
// - Besides the gestural score functions that load a .ges file, the same after loading
//   (gestural_score_to_audio_with() and so on) for any synthesizer::GesturalParams, for a score
//   that is made in memory.

use crate::constants::SAMPLING_RATE;
use crate::gestural_score::GesturalScore;
use crate::glottis::{make_glottis, Glottis, GlottisModel, NUM_GLOTTIS_MODELS};
use crate::matrix2x2::ComplexValue;
use crate::segment_sequence::SegmentSequence;
use crate::signal::ComplexSignal;
use crate::speaker::{speaker_xml, Speaker};
use crate::synthesizer::{articulator_from_int, GesturalParams, Synthesizer};
use crate::tds::TdsModel;
use crate::tl_model::{self, RadiationType, TlModel};
use crate::tube::{Articulator, Tube};
use crate::vocal_tract::VocalTract;
use crate::wav::{AudioFile, AudioFileFormat};

const NUM_TRACT_PARAMS: usize = VocalTract::NUM_PARAMS;
const NUM_TUBE_SECTIONS: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
const NUM_CENTERLINE_POINTS: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;
const NUM_PROFILE_SAMPLES: usize = VocalTract::NUM_PROFILE_SAMPLES as usize;

/// The kind of transfer function (the API's SpectrumType).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpectrumType {
    /// Output flow over input flow.
    Uu,
    /// Output pressure over input flow.
    Pu,
}

/// The options for the calculation of the vocal tract transfer function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransferFunctionOptions {
    pub spectrum_type: SpectrumType,
    pub radiation_type: RadiationType,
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

impl TransferFunctionOptions {
    fn to_tl_options(self) -> tl_model::Options {
        tl_model::Options {
            radiation: self.radiation_type,
            boundary_layer: self.boundary_layer,
            heat_conduction: self.heat_conduction,
            soft_walls: self.soft_walls,
            hagen_resistance: self.hagen_resistance,
            inner_length_corrections: self.inner_length_corrections,
            lumped_elements: self.lumped_elements,
            paranasal_sinuses: self.paranasal_sinuses,
            piriform_fossa: self.piriform_fossa,
            static_pressure_drops: self.static_pressure_drops,
        }
    }
}

/// What vtlGetConstants() returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub audio_sampling_rate: i32,
    /// The number of supraglottal tube sections.
    pub num_tube_sections: i32,
    pub num_vocal_tract_params: i32,
    pub num_glottis_params: i32,
    pub num_audio_samples_per_tract_state: i32,
    pub internal_sampling_rate: f64,
}

/// What vtlGetTractParamInfo() and vtlGetGlottisParamInfo() return: the names, descriptions and
/// units separated by tabs, and the minimum, maximum and standard value of each parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamInfo {
    pub names: String,
    pub descriptions: String,
    pub units: String,
    pub min: Vec<f64>,
    pub max: Vec<f64>,
    pub standard: Vec<f64>,
}

/// What vtlTractToTube() and vtlFastTractToTube() return.
#[derive(Clone, Debug, PartialEq)]
pub struct TubeData {
    pub length_cm: [f64; NUM_TUBE_SECTIONS],
    pub area_cm2: [f64; NUM_TUBE_SECTIONS],
    pub articulator: [i32; NUM_TUBE_SECTIONS],
    pub incisor_pos_cm: f64,
    pub tongue_tip_side_elevation: f64,
    pub velum_opening_cm2: f64,
}

/// What vtlTractToFullTube() returns: all sections of the tube (trachea, glottis, pharynx and
/// mouth, nose, fossa, sinus).
#[derive(Clone, Debug, PartialEq)]
pub struct FullTubeData {
    pub length_cm: Vec<f64>,
    pub area_cm2: Vec<f64>,
    pub volume_cm3: Vec<f64>,
    pub wall_mass_cgs: Vec<f64>,
    pub wall_stiffness_cgs: Vec<f64>,
    pub wall_resistance_cgs: Vec<f64>,
    pub articulator: Vec<i32>,
    pub incisor_pos_cm: f64,
    pub tongue_tip_side_elevation: f64,
    pub velum_opening_cm2: f64,
    pub piriform_fossa_length_cm: f64,
    pub piriform_fossa_volume_cm3: f64,
}

/// What vtlGlottisCalcGeometry() and vtlGlottisIncTime() return.
#[derive(Clone, Debug, PartialEq)]
pub struct GlottisState {
    pub derived_params: Vec<f64>,
    pub tube_length_cm: [f64; Tube::NUM_GLOTTIS_SECTIONS],
    pub tube_area_cm2: [f64; Tube::NUM_GLOTTIS_SECTIONS],
}

/// What vtlGetGlottisStaticParamInfo() returns (the names separated by tabs).
#[derive(Clone, Debug, PartialEq)]
pub struct StaticParamInfo {
    pub names: String,
    pub min: Vec<f64>,
    pub max: Vec<f64>,
    pub standard: Vec<f64>,
}

/// The tube of vtlTdsSetTubeAndRun().
#[derive(Clone, Debug, PartialEq)]
pub struct TdsTubeInput<'a> {
    pub length_cm: &'a [f64],
    pub area_cm2: &'a [f64],
    pub articulator: &'a [i32],
    pub incisor_pos_cm: f64,
    pub velum_opening_cm2: f64,
    pub tongue_tip_side_elevation: f64,
}

/// What vtlTdsSetTubeAndRun() returns: the state of every tube section and branch current of
/// the TdsModel after the time step, and the radiated flows.
#[derive(Clone, Debug, PartialEq)]
pub struct TdsState {
    pub area: Vec<f64>,
    pub length: Vec<f64>,
    pub r0: Vec<f64>,
    pub r1: Vec<f64>,
    pub l: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
    pub e: Vec<f64>,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    pub pressure: Vec<f64>,
    pub branch_current: Vec<f64>,
    pub mouth_flow: f64,
    pub nostril_flow: f64,
    pub skin_flow: f64,
}

/// What vtlGetTLIntermediateValues() returns: the matrix product of every tube section and three
/// impedances at one frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct TlIntermediateValues {
    pub matrix_a: Vec<ComplexValue>,
    pub matrix_b: Vec<ComplexValue>,
    pub matrix_c: Vec<ComplexValue>,
    pub matrix_d: Vec<ComplexValue>,
    pub fossa_input_impedance: ComplexValue,
    pub nose_radiation_impedance: ComplexValue,
    pub mouth_radiation_impedance: ComplexValue,
}

/// What vtlGetProfiles() returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Profiles {
    pub upper: [f64; NUM_PROFILE_SAMPLES],
    pub lower: [f64; NUM_PROFILE_SAMPLES],
    /// point.x, point.y, normal.x, normal.y of the center line point, area and pos of its
    /// cross-section.
    pub centerline_info: [f64; 6],
}

/// The API: what the C++ keeps in its globals.
pub struct Vtl {
    /// One model of each type (GlottisModel order); the speaker file's replace them.
    pub glottis: Vec<Box<dyn Glottis>>,
    pub selected_glottis: usize,
    pub vocal_tract: Box<VocalTract>,
    pub tds_model: Box<TdsModel>,
    pub synthesizer: Box<Synthesizer>,
    /// The tube of vtlSynthesisAddTube() and vtlTdsSetTubeAndRun().
    pub tube: Tube,
}

impl Vtl {
    // ************************************************************************
    // Initialization.
    // ************************************************************************

    /// vtlInitialize: the synthesis with the given speaker file, e.g. "JD3.speaker".
    /// Err(1): loading the speaker file failed.
    pub fn initialize(speaker_file_name: &str) -> Result<Vtl, i32> {
        // The list with glottis models (replaced by the speaker's). The C++ first makes a
        // default VocalTract and calculates it; it is replaced by the speaker's in full.
        let mut glottis: Vec<Box<dyn Glottis>> = GlottisModel::ALL.iter().map(|&m| make_glottis(m)).collect();

        // vtlLoadSpeaker.
        let speaker = match Speaker::from_file(speaker_file_name) {
            Ok(s) => s,
            Err(_) => {
                println!("Error in vtlInitialize(): vtlLoadSpeaker() failed.");
                return Err(1);
            }
        };
        let selected_glottis = speaker.selected_glottis;
        // C++: a speaker with more than three glottis models writes past the end of the array.
        for (i, g) in speaker.glottis_models.into_iter().enumerate().take(NUM_GLOTTIS_MODELS) {
            glottis[i] = g;
        }

        let mut vtl = Vtl {
            glottis,
            selected_glottis,
            vocal_tract: speaker.vocal_tract,
            tds_model: Box::new(TdsModel::new()),
            synthesizer: Box::new(Synthesizer::new()),
            tube: Tube::new(),
        };
        vtl.synthesizer.init(&mut *vtl.glottis[vtl.selected_glottis], &mut vtl.tds_model);
        Ok(vtl)
    }

    /// vtlClose. Returns 0.
    pub fn close(self) -> i32 {
        0
    }

    /// The selected glottis model.
    pub fn selected_glottis(&self) -> &dyn Glottis {
        &*self.glottis[self.selected_glottis]
    }

    fn selected_glottis_mut(&mut self) -> &mut dyn Glottis {
        &mut *self.glottis[self.selected_glottis]
    }

    /// vtlSaveSpeaker: saves the vocal tract and the glottis models in a speaker file.
    /// Err(1): saving failed.
    pub fn save_speaker(&mut self, speaker_file_name: &str) -> Result<(), i32> {
        let xml = speaker_xml(&self.vocal_tract, &mut self.glottis, self.selected_glottis).map_err(|_| 1)?;
        std::fs::write(speaker_file_name, xml).map_err(|_| 1)
    }

    /// vtlCalcTongueRootAutomatically: switches the automatic calculation of the tongue root
    /// parameters TRX and TRY on or off (and calculates the vocal tract).
    pub fn calc_tongue_root_automatically(&mut self, automatic_calculation: bool) {
        self.vocal_tract.anatomy.automatic_tongue_root_calc = automatic_calculation;
        self.vocal_tract.calculate_all();
    }

    /// vtlGetVersion.
    pub fn get_version() -> String {
        "API 2.4.2 (Rust)".to_string()
    }

    // ************************************************************************
    // Information.
    // ************************************************************************

    /// vtlGetConstants.
    pub fn get_constants(&self) -> Constants {
        Constants {
            audio_sampling_rate: SAMPLING_RATE,
            num_tube_sections: NUM_TUBE_SECTIONS as i32,
            num_vocal_tract_params: NUM_TRACT_PARAMS as i32,
            num_glottis_params: self.selected_glottis().base().control_param.len() as i32,
            num_audio_samples_per_tract_state: Synthesizer::NUM_CHUNCK_SAMPLES,
            internal_sampling_rate: SAMPLING_RATE as f64 / Synthesizer::NUM_CHUNCK_SAMPLES as f64,
        }
    }

    /// vtlGetTractParamInfo.
    pub fn get_tract_param_info(&self) -> ParamInfo {
        let p = &self.vocal_tract.param;
        ParamInfo {
            names: join(p.iter().map(|q| q.name.as_str())),
            descriptions: join(p.iter().map(|q| q.description.as_str())),
            units: join(p.iter().map(|q| q.unit.as_str())),
            min: p.iter().map(|q| q.min).collect(),
            max: p.iter().map(|q| q.max).collect(),
            standard: p.iter().map(|q| q.neutral).collect(),
        }
    }

    /// vtlGetGlottisParamInfo.
    pub fn get_glottis_param_info(&self) -> ParamInfo {
        let p = &self.selected_glottis().base().control_param;
        ParamInfo {
            names: join(p.iter().map(|q| q.name.as_str())),
            descriptions: join(p.iter().map(|q| q.description.as_str())),
            units: join(p.iter().map(|q| q.cgs_unit.as_str())),
            min: p.iter().map(|q| q.min).collect(),
            max: p.iter().map(|q| q.max).collect(),
            standard: p.iter().map(|q| q.neutral).collect(),
        }
    }

    /// vtlGetGlottisStaticParamInfo.
    pub fn get_glottis_static_param_info(&self) -> StaticParamInfo {
        let p = &self.selected_glottis().base().static_param;
        StaticParamInfo {
            names: join(p.iter().map(|q| q.name.as_str())),
            min: p.iter().map(|q| q.min).collect(),
            max: p.iter().map(|q| q.max).collect(),
            standard: p.iter().map(|q| q.neutral).collect(),
        }
    }

    /// vtlGetGlottisParams: the glottis parameters of the shape with the given name in the
    /// speaker file. Err(2): there is no such shape.
    pub fn get_glottis_params(&self, shape_name: &str) -> Result<Vec<f64>, i32> {
        let g = self.selected_glottis().base();
        let index = g.get_shape_index(shape_name);
        if index == -1 {
            return Err(2);
        }
        let n = g.control_param.len();
        Ok(g.shape[index as usize].control_param[..n].to_vec())
    }

    /// vtlGetTractParams: the vocal tract parameters of the shape with the given name in the
    /// speaker file. Err(2): there is no such shape.
    pub fn get_tract_params(&self, shape_name: &str) -> Result<[f64; NUM_TRACT_PARAMS], i32> {
        let index = self.vocal_tract.get_shape_index(shape_name);
        if index == -1 {
            return Err(2);
        }
        Ok(self.vocal_tract.shapes[index as usize].param)
    }

    // ************************************************************************
    // Shapes.
    // ************************************************************************

    fn set_tract_params(&mut self, tract_params: &[f64]) {
        for i in 0..NUM_TRACT_PARAMS {
            self.vocal_tract.param[i].x = tract_params[i];
        }
    }

    fn tube_data(tube: &Tube) -> TubeData {
        let mut d = TubeData {
            length_cm: [0.0; NUM_TUBE_SECTIONS],
            area_cm2: [0.0; NUM_TUBE_SECTIONS],
            articulator: [0; NUM_TUBE_SECTIONS],
            incisor_pos_cm: tube.teeth_position_cm,
            tongue_tip_side_elevation: tube.tongue_tip_side_elevation,
            velum_opening_cm2: tube.get_velum_opening_cm2(),
        };
        for (i, ts) in tube.pharynx_mouth_section.iter().enumerate() {
            d.length_cm[i] = ts.length_cm;
            d.area_cm2[i] = ts.area_cm2;
            d.articulator[i] = ts.articulator as i32;
        }
        d
    }

    /// vtlTractToTube: the tube (the area function) for the given vocal tract parameters. The
    /// current parameters are stored and restored (and the vocal tract calculated again).
    pub fn tract_to_tube(&mut self, tract_params: &[f64]) -> TubeData {
        self.vocal_tract.store_control_params();
        self.set_tract_params(tract_params);

        let mut tube = Tube::new();
        self.vocal_tract.calculate_all();
        self.vocal_tract.get_tube(&mut tube);
        let d = Vtl::tube_data(&tube);

        self.vocal_tract.restore_control_params();
        d
    }

    /// vtlFastTractToTube: as tract_to_tube(), without storing and restoring the current
    /// parameters (so not during an incremental synthesis with synthesis_add_*).
    pub fn fast_tract_to_tube(&mut self, tract_params: &[f64]) -> TubeData {
        self.set_tract_params(tract_params);

        let mut tube = Tube::new();
        self.vocal_tract.calculate_all();
        self.vocal_tract.get_tube(&mut tube);
        Vtl::tube_data(&tube)
    }

    /// vtlTractToFullTube: all sections of the tube for the given vocal tract parameters (with
    /// a closed glottis); the parameters are not restored.
    pub fn tract_to_full_tube(&mut self, tract_params: &[f64]) -> FullTubeData {
        self.set_tract_params(tract_params);
        self.vocal_tract.calculate_all();

        let mut tube = Tube::new();
        self.vocal_tract.get_tube(&mut tube);
        tube.set_glottis_area(0.0);

        let sections: Vec<_> = (0..Tube::NUM_SECTIONS).map(|i| *tube.section(i)).collect();
        let (_, _, fossa_length, fossa_volume) = tube.get_static_tube_dimensions();

        FullTubeData {
            length_cm: sections.iter().map(|s| s.length_cm).collect(),
            area_cm2: sections.iter().map(|s| s.area_cm2).collect(),
            volume_cm3: sections.iter().map(|s| s.volume_cm3).collect(),
            wall_mass_cgs: sections.iter().map(|s| s.wall_mass_cgs).collect(),
            wall_stiffness_cgs: sections.iter().map(|s| s.wall_stiffness_cgs).collect(),
            wall_resistance_cgs: sections.iter().map(|s| s.wall_resistance_cgs).collect(),
            articulator: sections.iter().map(|s| s.articulator as i32).collect(),
            incisor_pos_cm: tube.teeth_position_cm,
            tongue_tip_side_elevation: tube.tongue_tip_side_elevation,
            velum_opening_cm2: tube.get_velum_opening_cm2(),
            piriform_fossa_length_cm: fossa_length,
            piriform_fossa_volume_cm3: fossa_volume,
        }
    }

    /// vtlGetDefaultTransferFunctionOptions.
    pub fn get_default_transfer_function_options() -> TransferFunctionOptions {
        TransferFunctionOptions {
            radiation_type: RadiationType::ParallelRadiation,
            boundary_layer: true,
            heat_conduction: false,
            soft_walls: true,
            hagen_resistance: false,
            lumped_elements: true,
            inner_length_corrections: false,
            paranasal_sinuses: true,
            piriform_fossa: true,
            static_pressure_drops: true,
            spectrum_type: SpectrumType::Uu,
        }
    }

    /// vtlGetTransferFunction: the transfer function of the vocal tract between the glottis and
    /// the lips for the given parameters, as (magnitude, phase_rad) at num_spectrum_samples
    /// equally spaced frequencies (at least 16; spacing SAMPLING_RATE / num_spectrum_samples).
    /// None for the options: the default ones. The parameters stay set.
    pub fn get_transfer_function(
        &mut self,
        tract_params: &[f64],
        mut num_spectrum_samples: i32,
        opts: Option<&TransferFunctionOptions>,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut s = ComplexSignal::new(0);

        if num_spectrum_samples < 16 {
            num_spectrum_samples = 16;
        }

        // Calculate the vocal tract shape from the vocal tract parameters.
        self.set_tract_params(tract_params);
        self.vocal_tract.calculate_all();

        // Calculate the transfer function.
        let mut tl_model = TlModel::new();

        let opts = match opts {
            Some(o) => *o,
            None => Vtl::get_default_transfer_function_options(),
        };
        tl_model.options = opts.to_tl_options();
        self.vocal_tract.get_tube(&mut tl_model.tube);
        tl_model.tube.set_glottis_area(0.0);

        tl_model.get_spectrum(
            tl_model::SpectrumType::FlowSourceTf,
            &mut s,
            num_spectrum_samples,
            Tube::FIRST_PHARYNX_SECTION as i32,
        );

        if opts.spectrum_type == SpectrumType::Pu {
            let mut radiation_spectrum = ComplexSignal::new(0);
            tl_model.get_spectrum(tl_model::SpectrumType::Radiation, &mut radiation_spectrum, num_spectrum_samples, 0);
            s *= &radiation_spectrum;
        }

        // Separate the transfer function into magnitude and phase.
        let magnitude = (0..num_spectrum_samples).map(|i| s.get_magnitude(i)).collect();
        let phase_rad = (0..num_spectrum_samples).map(|i| s.get_phase(i)).collect();
        (magnitude, phase_rad)
    }

    /// vtlGetTLIntermediateValues: the matrix products of all tube sections and the fossa,
    /// nose and mouth impedances at freq_index, after the transfer function of the given
    /// parameters (None: TlModel's default options). Err(2): freq_index is not below
    /// num_spectrum_samples / 2.
    pub fn get_tl_intermediate_values(
        &mut self,
        tract_params: &[f64],
        num_spectrum_samples: i32,
        opts: Option<&TransferFunctionOptions>,
        freq_index: i32,
    ) -> Result<TlIntermediateValues, i32> {
        let mut tl_model = TlModel::new();
        if let Some(o) = opts {
            tl_model.options = o.to_tl_options();
        }

        self.set_tract_params(tract_params);
        self.vocal_tract.calculate_all();
        self.vocal_tract.get_tube(&mut tl_model.tube);
        tl_model.tube.set_glottis_area(0.0);

        let mut dummy_spectrum = ComplexSignal::new(0);
        tl_model.get_spectrum(
            tl_model::SpectrumType::FlowSourceTf,
            &mut dummy_spectrum,
            num_spectrum_samples,
            Tube::FIRST_PHARYNX_SECTION as i32,
        );

        if freq_index < 0 || freq_index >= (num_spectrum_samples / 2) {
            return Err(2);
        }

        let m: Vec<_> = (0..Tube::NUM_SECTIONS as i32).map(|i| tl_model.get_matrix_product(i, freq_index)).collect();
        Ok(TlIntermediateValues {
            matrix_a: m.iter().map(|x| x.a).collect(),
            matrix_b: m.iter().map(|x| x.b).collect(),
            matrix_c: m.iter().map(|x| x.c).collect(),
            matrix_d: m.iter().map(|x| x.d).collect(),
            fossa_input_impedance: tl_model.get_fossa_input_impedance(freq_index),
            nose_radiation_impedance: tl_model.get_nose_radiation_impedance(freq_index),
            mouth_radiation_impedance: tl_model.get_mouth_radiation_impedance(freq_index),
        })
    }

    /// vtlInputTractToLimitedTract: the parameters as the vocal tract uses them (limited and
    /// restricted). The parameters stay set.
    pub fn input_tract_to_limited_tract(&mut self, in_tract_params: &[f64]) -> [f64; NUM_TRACT_PARAMS] {
        self.set_tract_params(in_tract_params);
        self.vocal_tract.calculate_all();
        std::array::from_fn(|i| self.vocal_tract.param[i].limited_x)
    }

    /// Sets the parameters, calls `f` on the calculated vocal tract, and restores the parameters
    /// (as the C++ shape functions below do).
    fn with_shape<T>(&mut self, tract_params: &[f64], f: impl FnOnce(&mut VocalTract) -> T) -> T {
        self.vocal_tract.store_control_params();
        self.set_tract_params(tract_params);
        self.vocal_tract.calculate_all();
        let r = f(&mut self.vocal_tract);
        self.vocal_tract.restore_control_params();
        r
    }

    /// vtlGetCrossSections: (area, pos, articulator) of the 129 cross-sections.
    pub fn get_cross_sections(&mut self, tract_params: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
        self.with_shape(tract_params, |vt| {
            let cs = &vt.cross_section[..NUM_CENTERLINE_POINTS];
            (
                cs.iter().map(|c| c.area).collect(),
                cs.iter().map(|c| c.pos).collect(),
                cs.iter().map(|c| c.articulator as i32).collect(),
            )
        })
    }

    /// vtlGetProfiles: the upper and lower profile at a center line point. Err(2): the index is
    /// not a center line point.
    pub fn get_profiles(&mut self, tract_params: &[f64], centerline_index: i32) -> Result<Profiles, i32> {
        if centerline_index < 0 || centerline_index >= NUM_CENTERLINE_POINTS as i32 {
            println!(
                "Error: centerlineIndex {} is out of range [0, {}).",
                centerline_index, NUM_CENTERLINE_POINTS
            );
            return Err(2);
        }
        let k = centerline_index as usize;
        Ok(self.with_shape(tract_params, |vt| {
            let mut upper = [0.0; NUM_PROFILE_SAMPLES];
            let mut lower = [0.0; NUM_PROFILE_SAMPLES];
            let (point, normal) = (vt.center_line[k].point, vt.center_line[k].normal);
            vt.get_cross_profiles(point, normal, &mut upper, &mut lower, true);
            let cl = &vt.center_line[k];
            let cs = &vt.cross_section[k];
            Profiles {
                upper,
                lower,
                centerline_info: [cl.point.x, cl.point.y, cl.normal.x, cl.normal.y, cs.area, cs.pos],
            }
        }))
    }

    /// vtlGetCenterline: x, y, normal x, normal y and pos of each of the 129 center line points.
    pub fn get_centerline(&mut self, tract_params: &[f64]) -> Vec<f64> {
        self.with_shape(tract_params, |vt| {
            vt.center_line[..NUM_CENTERLINE_POINTS]
                .iter()
                .flat_map(|c| [c.point.x, c.point.y, c.normal.x, c.normal.y, c.pos])
                .collect()
        })
    }

    /// vtlGetOutlines: the points (x, y) of the upper, lower, tongue and epiglottis outlines, and
    /// the number of points of each.
    pub fn get_outlines(&mut self, tract_params: &[f64]) -> (Vec<f64>, [i32; 4]) {
        self.with_shape(tract_params, |vt| {
            let mut data = Vec::new();
            let mut sizes = [0; 4];
            for (k, outline) in
                [&vt.upper_outline, &vt.lower_outline, &vt.tongue_outline, &vt.epiglottis_outline].iter().enumerate()
            {
                let n = outline.get_num_points();
                sizes[k] = n;
                for j in 0..n {
                    let p = outline.get_control_point(j);
                    data.push(p.x);
                    data.push(p.y);
                }
            }
            (data, sizes)
        })
    }

    /// vtlGetTongueRibData: point x, y, normal x, y, left and right side height of each tongue rib.
    pub fn get_tongue_rib_data(&mut self, tract_params: &[f64]) -> Vec<f64> {
        self.with_shape(tract_params, |vt| {
            vt.tongue_rib[..VocalTract::NUM_TONGUE_RIBS as usize]
                .iter()
                .flat_map(|r| [r.point.x, r.point.y, r.normal.x, r.normal.y, r.left_side_height, r.right_side_height])
                .collect()
        })
    }

    /// vtlGetTongueWidthBounds: min x and max x of each tongue rib.
    pub fn get_tongue_width_bounds(&mut self, tract_params: &[f64]) -> Vec<f64> {
        self.with_shape(tract_params, |vt| {
            vt.tongue_rib[..VocalTract::NUM_TONGUE_RIBS as usize].iter().flat_map(|r| [r.min_x, r.max_x]).collect()
        })
    }

    /// vtlGetSurfaceVertices: x, y, z of every vertex of a surface, with its number of ribs and
    /// rib points. Err(2): no such surface.
    pub fn get_surface_vertices(&mut self, tract_params: &[f64], surface_index: i32) -> Result<(Vec<f64>, i32, i32), i32> {
        if surface_index < 0 || surface_index >= VocalTract::NUM_SURFACES as i32 {
            println!("Error: Invalid surface index {surface_index}.");
            return Err(2);
        }
        Ok(self.with_shape(tract_params, |vt| {
            let s = &vt.surface[surface_index as usize];
            let mut data = Vec::with_capacity((s.num_ribs * s.num_rib_points * 3).max(0) as usize);
            for r in 0..s.num_ribs {
                for p in 0..s.num_rib_points {
                    let v = s.get_vertex(r, p);
                    data.extend_from_slice(&[v.x, v.y, v.z]);
                }
            }
            (data, s.num_ribs, s.num_rib_points)
        }))
    }

    /// vtlGetCuts: the raw triangle cuts at a center line point, 8 numbers each (see
    /// VocalTract::get_raw_cuts), at most 2048. Err(2): the index is not a center line point.
    pub fn get_cuts(&mut self, tract_params: &[f64], centerline_index: i32) -> Result<Vec<f64>, i32> {
        if centerline_index < 0 || centerline_index >= NUM_CENTERLINE_POINTS as i32 {
            println!(
                "Error: centerlineIndex {} is out of range [0, {}).",
                centerline_index, NUM_CENTERLINE_POINTS
            );
            return Err(2);
        }
        let k = centerline_index as usize;
        Ok(self.with_shape(tract_params, |vt| {
            const MAX_CUTS: i32 = 2048;
            let mut cut_data = vec![0.0; (MAX_CUTS * 8) as usize];
            let (point, normal) = (vt.center_line[k].point, vt.center_line[k].normal);
            let n = vt.get_raw_cuts(point, normal, &mut cut_data, MAX_CUTS);
            cut_data.truncate((n * 8) as usize);
            cut_data
        }))
    }

    // ************************************************************************
    // Incremental synthesis.
    // ************************************************************************

    /// vtlSynthesisReset: must be called before a new synthesis with synthesis_add_tube() or
    /// synthesis_add_tract().
    pub fn synthesis_reset(&mut self) {
        let g = &mut *self.glottis[self.selected_glottis];
        self.synthesizer.reset(g, &mut self.tds_model);
        self.tube.reset_dynamic_part();
    }

    /// vtlSynthesisAddTube: num_new_samples samples during which the tube changes linearly from
    /// the one of the previous call to this one. The first call after synthesis_reset() only
    /// sets the initial state (num_new_samples should be 0 then). Articulators: 1 tongue,
    /// 2 lower incisors, 3 lower lip, 4 other. Err(2): not num_new_samples samples were made.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesis_add_tube(
        &mut self,
        num_new_samples: i32,
        tube_length_cm: &[f64],
        tube_area_cm2: &[f64],
        tube_articulator: &[i32],
        incisor_pos_cm: f64,
        velum_opening_cm2: f64,
        tongue_tip_side_elevation: f64,
        new_glottis_params: &[f64],
    ) -> Result<Vec<f64>, i32> {
        let articulator: [Articulator; NUM_TUBE_SECTIONS] = std::array::from_fn(|i| articulator_from_int(tube_articulator[i]));

        // Set the properties of the target tube.
        self.tube
            .set_pharynx_mouth_geometry(tube_length_cm, tube_area_cm2, &articulator, incisor_pos_cm, tongue_tip_side_elevation);
        self.tube.set_velum_opening(velum_opening_cm2);
        // The aspiration strength is set from the glottis parameters in add_tube().
        self.tube.set_aspiration_strength(0.0);

        // Synthesize the speech signal part.
        let mut audio_vector = Vec::new();
        let g = &mut *self.glottis[self.selected_glottis];
        self.synthesizer.add_tube(g, &mut self.tds_model, new_glottis_params, &self.tube, num_new_samples, &mut audio_vector);

        if audio_vector.len() as i32 != num_new_samples {
            println!("Error in vtlSynthesisAddTube(): Number of audio samples is wrong.");
            return Err(2);
        }
        Ok(audio_vector)
    }

    /// vtlSynthesisAddTract: as synthesis_add_tube(), for a vocal tract shape given by its
    /// parameters. Err(2): not num_new_samples samples were made.
    pub fn synthesis_add_tract(
        &mut self,
        num_new_samples: i32,
        tract_params: &[f64],
        glottis_params: &[f64],
    ) -> Result<Vec<f64>, i32> {
        let mut audio_vector = Vec::new();
        let g = &mut *self.glottis[self.selected_glottis];
        self.synthesizer.add_tract(
            g,
            &mut self.vocal_tract,
            &mut self.tds_model,
            glottis_params,
            tract_params,
            num_new_samples,
            &mut audio_vector,
        );

        if audio_vector.len() as i32 != num_new_samples {
            println!("Error in vtlSynthesisAddTube(): Number of audio samples is wrong.");
            return Err(2);
        }
        Ok(audio_vector)
    }

    /// vtlSynthBlock: speech from a sequence of vocal tract and glottis states (each slice the
    /// states one after another), frame_step_samples apart; (num_frames - 1) * frame_step_samples
    /// samples.
    pub fn synth_block(
        &mut self,
        tract_params: &[f64],
        glottis_params: &[f64],
        num_frames: i32,
        frame_step_samples: i32,
        enable_console_output: bool,
    ) -> Vec<f64> {
        let num_glottis_params = self.selected_glottis().base().control_param.len();
        let mut audio = vec![0.0; ((num_frames - 1) * frame_step_samples).max(0) as usize];
        let mut sample_pos = 0usize;

        if enable_console_output {
            print!("Block synthesis in progress ...");
        }

        self.synthesis_reset();

        for i in 0..num_frames as usize {
            let tract = &tract_params[i * NUM_TRACT_PARAMS..];
            let glottis = &glottis_params[i * num_glottis_params..];
            if i == 0 {
                // Only set the initial state of the vocal tract and glottis without generating audio.
                let _ = self.synthesis_add_tract(0, tract, glottis);
            } else {
                // C++: the return value is not checked (it is always 0 here).
                if let Ok(part) = self.synthesis_add_tract(frame_step_samples, tract, glottis) {
                    audio[sample_pos..sample_pos + part.len()].copy_from_slice(&part);
                }
                sample_pos += frame_step_samples as usize;
            }

            if enable_console_output && (i % 20) == 0 {
                print!(".");
            }
        }

        if enable_console_output {
            println!(" finished");
        }

        audio
    }

    /// vtlApiTest: initializes the API with the given speaker file, synthesizes a transition
    /// /a/ → /i/ → /a/ from two tubes, and closes the API again. Err(1): the initialization failed.
    pub fn api_test(speaker_file_name: &str) -> Result<Vec<f64>, i32> {
        let Ok(mut vtl) = Vtl::initialize(speaker_file_name) else {
            println!("Error in  in vtlApiTest(): vtlInitialize() failed.");
            return Err(1);
        };

        println!("Compile date of the library: {}", Vtl::get_version());

        let c = vtl.get_constants();
        let audio_sampling_rate = c.audio_sampling_rate;
        let num_tube_sections = c.num_tube_sections as usize;
        let num_glottis_params = c.num_glottis_params as usize;

        println!("Audio sampling rate = {}", c.audio_sampling_rate);
        println!("Num. of tube sections = {}", c.num_tube_sections);
        println!("Num. of vocal tract parameters = {}", c.num_vocal_tract_params);
        println!("Num. of glottis parameters = {}", c.num_glottis_params);

        let _ = vtl.get_tract_param_info();
        let glottis_info = vtl.get_glottis_param_info();

        // Two target tube shapes: one for /a/ and one for /i/.
        // These parameters are the same for both /i/ and /a/:
        let incisor_pos_cm = 15.0;
        let velum_opening_cm2 = 0.0;
        let tongue_tip_side_elevation = 0.0;

        // The full tube length is 16 cm; the articulator is always the tongue (although not
        // fully correct here). /i/: wide pharynx sections, narrow mouth sections.
        let tube_length_cm: Vec<f64> = vec![16.0 / num_tube_sections as f64; num_tube_sections];
        let tube_articulator: Vec<i32> = vec![1; num_tube_sections];
        let tube_area_cm2_i: Vec<f64> =
            (0..num_tube_sections).map(|i| if i < num_tube_sections / 2 { 8.0 } else { 2.0 }).collect();
        // /a/: narrow pharynx sections, wide mouth sections.
        let tube_area_cm2_a: Vec<f64> =
            (0..num_tube_sections).map(|i| if i < num_tube_sections / 2 { 0.3 } else { 8.0 }).collect();

        // Glottis parameters at their default (neutral) values, which are suitable for phonation.
        let mut glottis_params = glottis_info.standard[..num_glottis_params].to_vec();

        // Synthesize a transition from /a/ to /i/ to /a/.
        let mut audio = Vec::new();

        vtl.synthesis_reset();

        // Initialize with /a/ at 120 Hz.
        glottis_params[0] = 120.0; // 120 Hz F0
        glottis_params[1] = 0.0; // P_sub = 0 dPa.
        let _ = vtl.synthesis_add_tube(
            0,
            &tube_length_cm,
            &tube_area_cm2_a,
            &tube_articulator,
            incisor_pos_cm,
            velum_opening_cm2,
            tongue_tip_side_elevation,
            &glottis_params,
        );

        // Make 0.2 s transition to /i/ at 100 Hz.
        glottis_params[0] = 100.0; // 100 Hz F0
        glottis_params[1] = 8000.0; // P_sub = 8000 dPa.
        let num_new_samples = crate::signal::double_to_int(0.2 * audio_sampling_rate as f64);
        println!("Adding {num_new_samples} samples...");
        if let Ok(part) = vtl.synthesis_add_tube(
            num_new_samples,
            &tube_length_cm,
            &tube_area_cm2_i,
            &tube_articulator,
            incisor_pos_cm,
            velum_opening_cm2,
            tongue_tip_side_elevation,
            &glottis_params,
        ) {
            audio.extend_from_slice(&part);
        }

        // Make 0.2 s transition to /a/ at 80 Hz.
        glottis_params[0] = 80.0; // 80 Hz F0
        let num_new_samples = crate::signal::double_to_int(0.2 * audio_sampling_rate as f64);
        println!("Adding {num_new_samples} samples...");
        if let Ok(part) = vtl.synthesis_add_tube(
            num_new_samples,
            &tube_length_cm,
            &tube_area_cm2_a,
            &tube_articulator,
            incisor_pos_cm,
            velum_opening_cm2,
            tongue_tip_side_elevation,
            &glottis_params,
        ) {
            audio.extend_from_slice(&part);
        }

        println!("Done.");

        // Clean up and close the VTL synthesis.
        vtl.close();

        Ok(audio)
    }

    // ************************************************************************
    // Block synthesis from files.
    // ************************************************************************

    /// Writes 16-bit mono audio at SAMPLING_RATE (AudioFile<double>::save as the C++ calls it).
    pub fn save_wav(audio: &[f64], wav_file_name: &str) -> bool {
        let mut audio_file: AudioFile<f64> = AudioFile::new();
        audio_file.set_audio_buffer_size(1, audio.len() as i32);
        audio_file.set_bit_depth(16);
        audio_file.set_sample_rate(SAMPLING_RATE as u32);
        audio_file.samples[0].copy_from_slice(audio);
        audio_file.save(wav_file_name, AudioFileFormat::Wave)
    }

    /// vtlTractSequenceToAudio: synthesizes a tract sequence file (glottis and vocal tract
    /// parameters every 110 samples) and saves it as a WAV file unless wav_file_name is "".
    /// Err(2): the synthesis failed; Err(3): the WAV file could not be saved.
    pub fn tract_sequence_to_audio(&mut self, tract_sequence_file_name: &str, wav_file_name: &str) -> Result<Vec<f64>, i32> {
        let mut audio_vector = Vec::new();

        let g = &mut *self.glottis[self.selected_glottis];
        let ok = Synthesizer::synthesize_tract_sequence(
            tract_sequence_file_name,
            g,
            &mut self.vocal_tract,
            &mut self.tds_model,
            &mut audio_vector,
        );

        if !ok {
            println!("Error in vtlTractSequenceToAudio(): Synthesis of the tract sequence file failed.");
            return Err(2);
        }

        // Save the result as WAV file (if the file name is not empty).
        if !wav_file_name.is_empty() && !Vtl::save_wav(&audio_vector, wav_file_name) {
            println!("Error in vtlTractSequenceToAudio(): The WAV file could not be saved!");
            return Err(3);
        }

        Ok(audio_vector)
    }

    /// vtlSegmentSequenceToGesturalScore: makes a gestural score file from a segment sequence
    /// file (the SAMPA phones and their durations), with a "standard" f0. Err(2): loading the
    /// segment sequence failed; Err(3): saving the gestural score failed.
    pub fn segment_sequence_to_gestural_score(
        &mut self,
        seg_file_name: &str,
        ges_file_name: &str,
        enable_console_output: bool,
    ) -> Result<(), i32> {
        // Create and load the segment sequence file.
        let mut segment_sequence = SegmentSequence::new();
        if !segment_sequence.read_from_file(seg_file_name) {
            println!("Error in vtlSegmentSequenceToGesturalScore(): Segment sequence file could not be loaded.");
            return Err(2);
        }

        // Create and save the gestural score.
        let k = self.selected_glottis;
        let mut gestural_score = GesturalScore::new(&mut self.vocal_tract, &mut *self.glottis[k]);
        gestural_score.create_from_segment_sequence(&segment_sequence, enable_console_output);
        if !gestural_score.save_gestures_xml(ges_file_name) {
            println!("Error in vtlSegmentSequenceToGesturalScore(): Gestural score file could not be saved.");
            return Err(3);
        }
        Ok(())
    }

    /// Loads a gestural score file for the API's models. Err(2): loading failed (the C++ throws
    /// out of the API for a missing or bad attribute; that is Err(2) here too); Err(3): values
    /// in the file are out of range.
    pub(crate) fn load_gestural_score<'a>(
        vocal_tract: &'a mut VocalTract,
        glottis: &'a mut dyn Glottis,
        ges_file_name: &str,
        caller: &str,
    ) -> Result<GesturalScore<'a>, i32> {
        let mut gestural_score = GesturalScore::new(vocal_tract, glottis);
        let mut all_values_in_range = true;
        if gestural_score.load_gestures_xml(ges_file_name, &mut all_values_in_range) != Ok(true) {
            println!("Error in {caller}: Loading the gestural score file failed!");
            return Err(2);
        }
        if !all_values_in_range {
            println!("Error in {caller}: Some values in the gestural score are out of range!");
            return Err(3);
        }
        Ok(gestural_score)
    }

    /// vtlGesturalScoreToAudio: synthesizes a gestural score file and saves the audio as a WAV
    /// file unless wav_file_name is "". Err(2): loading the score failed; Err(3): values in it
    /// are out of range; Err(4): the WAV file could not be saved.
    pub fn gestural_score_to_audio(
        &mut self,
        ges_file_name: &str,
        wav_file_name: &str,
        enable_console_output: bool,
    ) -> Result<Vec<f64>, i32> {
        let k = self.selected_glottis;
        let mut gestural_score = Vtl::load_gestural_score(
            &mut self.vocal_tract,
            &mut *self.glottis[k],
            ges_file_name,
            "vtlGesturalScoreToAudio()",
        )?;
        Vtl::gestural_score_to_audio_with(&mut gestural_score, &mut self.tds_model, wav_file_name, enable_console_output)
    }

    /// vtlGesturalScoreToTractSequence: writes the tract sequence file of a gestural score file
    /// (the glottis and vocal tract parameters every 110 samples). Err(2): loading the score
    /// failed; Err(3): values in it are out of range; Err(4): the file could not be saved.
    pub fn gestural_score_to_tract_sequence(&mut self, ges_file_name: &str, tract_sequence_file_name: &str) -> Result<(), i32> {
        let k = self.selected_glottis;
        let mut gestural_score = Vtl::load_gestural_score(
            &mut self.vocal_tract,
            &mut *self.glottis[k],
            ges_file_name,
            "vtlGesturalScoreToTractSequence()",
        )?;
        Vtl::gestural_score_to_tract_sequence_with(&mut gestural_score, tract_sequence_file_name)
    }

    /// vtlGetGesturalScoreDuration: (the number of audio samples a synthesis of the gestural
    /// score file makes, the duration of the score in samples). Err(2): loading the score
    /// failed; Err(3): values in it are out of range.
    pub fn get_gestural_score_duration(&mut self, ges_file_name: &str) -> Result<(i32, i32), i32> {
        let k = self.selected_glottis;
        let mut gestural_score = Vtl::load_gestural_score(
            &mut self.vocal_tract,
            &mut *self.glottis[k],
            ges_file_name,
            "vtlGesturalScoreToGlottisSignals",
        )?;
        Ok(Vtl::gestural_score_duration_with(&mut gestural_score))
    }

    /// vtlGesturalScoreToAudio after its gestural score is loaded (on the API's vocal tract and
    /// selected glottis, which it borrows; hence the TdsModel as an argument): synthesizes the
    /// score and saves it as a WAV file unless wav_file_name is "". Err(4): the WAV file could not
    /// be saved.
    pub fn gestural_score_to_audio_with(
        gestural_score: &mut dyn GesturalParams,
        tds_model: &mut TdsModel,
        wav_file_name: &str,
        enable_console_output: bool,
    ) -> Result<Vec<f64>, i32> {
        // Important !!!
        gestural_score.calc_curves();

        // Do the actual synthesis.
        let mut audio_vector = Vec::new();
        Synthesizer::synthesize_gestural_score(gestural_score, tds_model, &mut audio_vector, enable_console_output);

        // Save the result as WAV file (if the name is not an empty string).
        if !wav_file_name.is_empty() && !Vtl::save_wav(&audio_vector, wav_file_name) {
            println!("Error in vtlGesturalScoreToAudio(): The WAV file could not be saved!");
            return Err(4);
        }

        Ok(audio_vector)
    }

    /// vtlGesturalScoreToTractSequence after its gestural score is loaded: writes the tract
    /// sequence file. Err(4): the file could not be saved.
    pub fn gestural_score_to_tract_sequence_with(
        gestural_score: &mut dyn GesturalParams,
        tract_sequence_file_name: &str,
    ) -> Result<(), i32> {
        // Important !!!
        gestural_score.calc_curves();

        if !Synthesizer::gestural_score_to_tract_sequence_file(gestural_score, tract_sequence_file_name) {
            println!("Error in vtlGesturalScoreToTractSequence(): Saving the tract sequence file failed!");
            return Err(4);
        }
        Ok(())
    }

    /// vtlGetGesturalScoreDuration after its gestural score is loaded: (the number of audio
    /// samples a synthesis makes, the duration of the score in samples).
    pub fn gestural_score_duration_with(gestural_score: &mut dyn GesturalParams) -> (i32, i32) {
        const NUM_CHUNK_SAMPLES: i32 = 110;

        // Important !!!
        gestural_score.calc_curves();

        let num_gesture_samples = gestural_score.get_duration_pt();
        let num_audio_samples = ((gestural_score.get_duration_pt() / NUM_CHUNK_SAMPLES) + 1) * NUM_CHUNK_SAMPLES;
        (num_audio_samples, num_gesture_samples)
    }

    // ************************************************************************
    // The glottis.
    // ************************************************************************

    fn glottis_state(&self) -> GlottisState {
        let g = self.selected_glottis();
        let mut s = GlottisState {
            derived_params: g.base().derived_param.iter().map(|p| p.x).collect(),
            tube_length_cm: [0.0; Tube::NUM_GLOTTIS_SECTIONS],
            tube_area_cm2: [0.0; Tube::NUM_GLOTTIS_SECTIONS],
        };
        g.get_tube_data(&mut s.tube_length_cm, &mut s.tube_area_cm2);
        s
    }

    fn set_glottis_control_params(&mut self, control_params: &[f64]) {
        for (i, p) in self.selected_glottis_mut().base_mut().control_param.iter_mut().enumerate() {
            p.x = control_params[i];
        }
    }

    /// vtlGlottisCalcGeometry: sets the control parameters of the selected glottis model and
    /// returns its derived parameters and tube data.
    pub fn glottis_calc_geometry(&mut self, control_params: &[f64]) -> GlottisState {
        self.set_glottis_control_params(control_params);
        self.selected_glottis_mut().calc_geometry();
        self.glottis_state()
    }

    /// vtlGlottisIncTime: sets the control parameters, makes one time step with the given four
    /// pressures (subglottal, lower glottis, upper glottis, supraglottal), calculates the
    /// geometry and returns the new state.
    pub fn glottis_inc_time(
        &mut self,
        time_increment_s: f64,
        pressure_dpa: &[f64; 4],
        control_params: &[f64],
    ) -> GlottisState {
        self.set_glottis_control_params(control_params);
        let g = self.selected_glottis_mut();
        g.inc_time(time_increment_s, pressure_dpa);
        g.calc_geometry();
        self.glottis_state()
    }

    /// vtlGlottisResetMotion.
    pub fn glottis_reset_motion(&mut self) {
        self.selected_glottis_mut().reset_motion();
    }

    // ************************************************************************
    // The time-domain simulation.
    // ************************************************************************

    /// vtlTdsSetOptions.
    #[allow(clippy::too_many_arguments)]
    pub fn tds_set_options(
        &mut self,
        generate_noise_sources: bool,
        turbulence_losses: bool,
        soft_walls: bool,
        radiation_from_skin: bool,
        piriform_fossa: bool,
        inner_length_corrections: bool,
        transvelar_coupling: bool,
    ) {
        let o = &mut self.tds_model.options;
        o.generate_noise_sources = generate_noise_sources;
        o.turbulence_losses = turbulence_losses;
        o.soft_walls = soft_walls;
        o.radiation_from_skin = radiation_from_skin;
        o.piriform_fossa = piriform_fossa;
        o.inner_length_corrections = inner_length_corrections;
        o.transvelar_coupling = transvelar_coupling;
    }

    /// vtlTdsResetMotion.
    pub fn tds_reset_motion(&mut self) {
        self.tds_model.reset_motion();
    }

    /// vtlSetFossaDims: the piriform fossa of the API's tube.
    pub fn set_fossa_dims(&mut self, length_cm: f64, volume_cm3: f64) {
        self.tube.init_piriform_fossa(length_cm, volume_cm3);
    }

    /// vtlTdsSetTubeAndRun: sets the API's tube into the TdsModel, sets the pressure source
    /// (none for a negative section) and runs one time step.
    pub fn tds_set_tube_and_run(
        &mut self,
        tube: &TdsTubeInput,
        filtering: bool,
        pressure_source_section: i32,
        pressure_source_amp: f64,
    ) -> TdsState {
        // Set the tube geometry.
        let articulator: [Articulator; NUM_TUBE_SECTIONS] = std::array::from_fn(|i| articulator_from_int(tube.articulator[i]));
        self.tube.set_pharynx_mouth_geometry(
            tube.length_cm,
            tube.area_cm2,
            &articulator,
            tube.incisor_pos_cm,
            tube.tongue_tip_side_elevation,
        );
        self.tube.set_velum_opening(tube.velum_opening_cm2);

        // Load it into the TDS model.
        let tds = &mut self.tds_model;
        tds.set_tube(&self.tube, filtering);

        // Set the pressure source.
        if pressure_source_section >= 0 {
            tds.set_pressure_source(pressure_source_amp, pressure_source_section);
        } else {
            tds.pressure_source_section = -1;
            tds.pressure_source_amp = 0.0;
        }

        // Run one time step.
        let flow = tds.proceed_time_step("");

        // Copy out all internal state.
        let ts = &tds.tube_section;
        TdsState {
            area: ts.iter().map(|s| s.area).collect(),
            length: ts.iter().map(|s| s.length).collect(),
            r0: ts.iter().map(|s| s.r[0]).collect(),
            r1: ts.iter().map(|s| s.r[1]).collect(),
            l: ts.iter().map(|s| s.l).collect(),
            c: ts.iter().map(|s| s.c).collect(),
            d: ts.iter().map(|s| s.d).collect(),
            e: ts.iter().map(|s| s.e).collect(),
            alpha: ts.iter().map(|s| s.alpha).collect(),
            beta: ts.iter().map(|s| s.beta).collect(),
            pressure: ts.iter().map(|s| s.pressure).collect(),
            branch_current: tds.branch_current.iter().map(|b| b.magnitude).collect(),
            mouth_flow: flow.mouth_flow_cm3_s,
            nostril_flow: flow.nostril_flow_cm3_s,
            skin_flow: flow.skin_flow_cm3_s,
        }
    }
}

/// The strings joined with tabs (strcat with "\t" between them).
fn join<'a>(items: impl Iterator<Item = &'a str>) -> String {
    items.collect::<Vec<_>>().join("\t")
}
