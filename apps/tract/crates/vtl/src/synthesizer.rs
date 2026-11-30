// Port of Synthesizer.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// Incremental synthesis of a speech signal from a sequence of states of the vocal fold model and
// the vocal tract model (or the tube shape). In the time intervals between the provided states,
// the tube shapes and the glottis parameters are linearly interpolated sample by sample.
//
// Differences in form:
// - The C++ Synthesizer keeps pointers to the glottis, vocal tract and TdsModel it uses (it does
//   not own them, init() sets them); here they are arguments of the functions that use them, and
//   init() is reset(). add() with a tube needs no vocal tract (the C++ passes NULL for it).
// - add() with tract parameters keeps its tube in a function-local `static Tube tube` in the C++,
//   one for every Synthesizer of the process; here each Synthesizer has its own (tract_tube).
//   The tube keeps from call to call only its static parts (trachea, nose, sinus, fossa), which
//   VocalTract::getTube() sets from the anatomy alone, and getTube() sets everything else, so the
//   two give the same tube (tests/synth.rs runs many syntheses in one C++ process).
// - The two add() are add_tract() and add_tube(); the static functions that read and write files
//   return the C++ bool and print what the C++ prints.
// - synthesizeGesturalScore() and the two gesturalScoreTo...File() take the gestural score as a
//   `GesturalParams`: what they use of it, its glottis and vocal tract included.

use crate::constants::{M_PI, SAMPLING_RATE, SYNTHETIC_SPEECH_BANDWIDTH_HZ};
use crate::gestural_score::GesturalScore;
use crate::glottis::{Glottis, MAX_CONTROL_PARAMS, PRESSURE};
use crate::iir::IirFilter;
use crate::signal::{double_to_int, double_to_short, Signal16};
use crate::tds::TdsModel;
use crate::tube::{Articulator, Tube};
use crate::vocal_tract::VocalTract;
use crate::wav::format_g6;
use std::fmt::Write as _;
use std::io::Write as _;

const NUM_TRACT_PARAMS: usize = VocalTract::NUM_PARAMS;
const NUM_TUBE_SECTIONS: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;

/// What the synthesis takes from a gestural score (GesturalScore.h): its duration, its parameter
/// curves, the parameters at a time, and the models it is for.
pub trait GesturalParams {
    /// The duration in samples (getDuration_pt).
    fn get_duration_pt(&mut self) -> i32;
    /// Calculates the parameter curves from the gestures (calcCurves).
    fn calc_curves(&mut self);
    /// The vocal tract and the glottis parameters at pos_s (getParams).
    fn get_params(&mut self, pos_s: f64, tract_params: &mut [f64], glottis_params: &mut [f64]);
    /// The glottis and the vocal tract of the score (its `glottis` and `vocalTract`).
    fn models(&mut self) -> (&mut dyn Glottis, &mut VocalTract);
}

impl GesturalParams for GesturalScore<'_> {
    fn get_duration_pt(&mut self) -> i32 {
        GesturalScore::get_duration_pt(self)
    }

    fn calc_curves(&mut self) {
        GesturalScore::calc_curves(self)
    }

    fn get_params(&mut self, pos_s: f64, tract_params: &mut [f64], glottis_params: &mut [f64]) {
        GesturalScore::get_params(self, pos_s, Some(tract_params), Some(glottis_params))
    }

    fn models(&mut self) -> (&mut dyn Glottis, &mut VocalTract) {
        (&mut *self.glottis, &mut *self.vocal_tract)
    }
}

/// What add() with a tube changes (all of the C++ members but the three model pointers).
#[derive(Clone, Debug)]
struct State {
    prev_tube: Tube,
    tube: Tube,
    prev_glottis_params: [f64; MAX_CONTROL_PARAMS],
    output_flow: [f64; Synthesizer::TDS_BUFFER_LENGTH],
    output_pressure: [f64; Synthesizer::TDS_BUFFER_LENGTH],
    output_pressure_filter: IirFilter,
    initial_shapes_set: bool,
}

#[derive(Clone, Debug)]
pub struct Synthesizer {
    state: State,
    /// The tube of add_tract() (the C++ static, see the head of this file).
    tract_tube: Tube,
}

impl Default for Synthesizer {
    fn default() -> Self {
        Synthesizer::new()
    }
}

impl Synthesizer {
    /// The default step size for the incremental synthesis, about 2.5 ms at 44100 Hz.
    pub const NUM_CHUNCK_SAMPLES: i32 = 110;

    const TDS_BUFFER_LENGTH: usize = 256;
    const TDS_BUFFER_MASK: i32 = 255;

    pub fn new() -> Self {
        let mut output_pressure_filter = IirFilter::new();
        output_pressure_filter.create_chebyshev(SYNTHETIC_SPEECH_BANDWIDTH_HZ / SAMPLING_RATE as f64, false, 8);

        Synthesizer {
            state: State {
                prev_tube: Tube::new(),
                tube: Tube::new(),
                prev_glottis_params: [0.0; MAX_CONTROL_PARAMS],
                // C++: new double[] without values until reset().
                output_flow: [0.0; Synthesizer::TDS_BUFFER_LENGTH],
                output_pressure: [0.0; Synthesizer::TDS_BUFFER_LENGTH],
                output_pressure_filter,
                initial_shapes_set: false,
            },
            tract_tube: Tube::new(),
        }
    }

    /// init(): the models to use are the arguments of the other functions here, so this only
    /// resets them and the synthesizer.
    pub fn init(&mut self, glottis: &mut dyn Glottis, tds_model: &mut TdsModel) {
        self.reset(glottis, tds_model);
    }

    /// Resets the dynamic state of the models and clears the buffers for a new synthesis.
    pub fn reset(&mut self, glottis: &mut dyn Glottis, tds_model: &mut TdsModel) {
        glottis.reset_motion();
        tds_model.reset_motion();

        let s = &mut self.state;
        s.output_pressure_filter.reset_buffers(0.0);
        s.initial_shapes_set = false;
        s.output_flow = [0.0; Synthesizer::TDS_BUFFER_LENGTH];
        s.output_pressure = [0.0; Synthesizer::TDS_BUFFER_LENGTH];
    }

    /// Generates num_samples new samples during which the vocal tract and glottis shapes are
    /// interpolated between the previous shapes (of the previous call) and the given new ones.
    /// The first call after reset() only sets the initial states and generates no audio. The
    /// samples are in [-1, +1]; `audio` is resized to num_samples (left as it is when no audio
    /// is made).
    #[allow(clippy::too_many_arguments)]
    pub fn add_tract(
        &mut self,
        glottis: &mut dyn Glottis,
        vocal_tract: &mut VocalTract,
        tds_model: &mut TdsModel,
        new_glottis_params: &[f64],
        new_tract_params: &[f64],
        num_samples: i32,
        audio: &mut Vec<f64>,
    ) {
        // Calculate the vocal tract with the new parameters.
        for i in 0..NUM_TRACT_PARAMS {
            vocal_tract.param[i].x = new_tract_params[i];
        }
        vocal_tract.calculate_all();

        // Transform the vocal tract model into a tube.
        vocal_tract.get_tube(&mut self.tract_tube);

        // Synthesize the new audio samples based on the tube model.
        self.state.add(glottis, tds_model, new_glottis_params, &self.tract_tube, num_samples, audio);
    }

    /// As add_tract(), with the tube and glottis shapes interpolated between the previous ones
    /// and the given new ones.
    pub fn add_tube(
        &mut self,
        glottis: &mut dyn Glottis,
        tds_model: &mut TdsModel,
        new_glottis_params: &[f64],
        new_tube: &Tube,
        num_samples: i32,
        audio: &mut Vec<f64>,
    ) {
        self.state.add(glottis, tds_model, new_glottis_params, new_tube, num_samples, audio);
    }

    /// Sets the tube add_tract() keeps (for parallel::synthesize_frames(), which makes the tubes
    /// elsewhere and leaves the synthesizer as add_tract() leaves it).
    pub(crate) fn set_tract_tube(&mut self, tube: &Tube) {
        self.tract_tube.clone_from(tube);
    }

    // ************************************************************************

    /// Copies the samples in [-1, +1] of the source signal to start_pos_in_target in the target
    /// signal, scaled linearly to the range of signed short.
    pub fn copy_signal(source_signal: &[f64], target_signal: &mut Signal16, start_pos_in_target: i32) {
        for (i, &x) in source_signal.iter().enumerate() {
            let value = double_to_short(x * 32767.0);
            target_signal.set_value(start_pos_in_target + i as i32, value);
        }
    }

    /// Synthesis of a complete gestural score (blocking synthesis) with its glottis and vocal
    /// tract.
    pub fn synthesize_gestural_score(
        gestural_score: &mut dyn GesturalParams,
        tds_model: &mut TdsModel,
        audio: &mut Vec<f64>,
        enable_console_output: bool,
    ) {
        let mut signal_part: Vec<f64> = Vec::new();
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let score_length_pt = gestural_score.get_duration_pt();
        let num_chunks = (score_length_pt / Synthesizer::NUM_CHUNCK_SAMPLES) + 1;

        let mut synth = Synthesizer::new();

        // Save the current state of the glottis and the vocal tract.
        let (glottis, vocal_tract) = gestural_score.models();
        glottis.store_control_params();
        vocal_tract.store_control_params();

        // Important: Calc. the parameter curves from the gestural score.
        gestural_score.calc_curves();

        // Generate the audio signal in small sections of about 2.5 ms length each (= 110 samples).
        synth.init(gestural_score.models().0, tds_model);
        audio.clear();

        if enable_console_output {
            print!("Synthesis of gestural score startet ");
        }

        // Get the parameters right at the beginning.
        gestural_score.get_params(0.0, &mut tract_params, &mut glottis_params);
        let (glottis, vocal_tract) = gestural_score.models();
        synth.add_tract(glottis, vocal_tract, tds_model, &glottis_params, &tract_params, 0, &mut signal_part);

        for i in 1..=num_chunks {
            if ((i & 63) == 0) && enable_console_output {
                print!(".");
            }

            let pos_s = (i as f64 * Synthesizer::NUM_CHUNCK_SAMPLES as f64) / SAMPLING_RATE as f64;
            gestural_score.get_params(pos_s, &mut tract_params, &mut glottis_params);
            let (glottis, vocal_tract) = gestural_score.models();
            synth.add_tract(
                glottis,
                vocal_tract,
                tds_model,
                &glottis_params,
                &tract_params,
                Synthesizer::NUM_CHUNCK_SAMPLES,
                &mut signal_part,
            );
            audio.extend_from_slice(&signal_part);
        }

        if enable_console_output {
            println!(" finished.");
        }

        // Restore the current state of the glottis and the vocal tract.
        let (glottis, vocal_tract) = gestural_score.models();
        glottis.restore_control_params();
        vocal_tract.restore_control_params();
    }

    /// Synthesis (blocking) of a tube sequence from the data in a text file (as
    /// gestural_score_to_tube_sequence_file() writes it).
    pub fn synthesize_tube_sequence(
        file_name: &str,
        glottis: &mut dyn Glottis,
        tds_model: &mut TdsModel,
        audio: &mut Vec<f64>,
    ) -> bool {
        // Open the file.
        let Ok(data) = std::fs::read(file_name) else {
            println!("Error in synthesizeTubeSequence(): File could not be opened.");
            return false;
        };
        let mut file = Lines::new(&data);

        // Save the current state of the glottis.
        glottis.store_control_params();

        // Read the comment lines, the glottis model type, and the number of states.
        for _ in 0..10 {
            file.getline();
        }

        // Read the type of glottis model.
        // C++: here and below the early returns leave the stored control params stored.
        if file.getline() != glottis.get_name().as_bytes() {
            println!("Error in synthesizeTubeSequence(): The selected glottis model does not correspond to the one used in the file.");
            return false;
        }

        // Read the number of states.
        let mut temp = [0.0];
        if !Synthesizer::parse_text_line(file.getline(), 1, &mut temp) {
            println!("Error in synthesizeTubeSequence(): Invalid number of states.");
            return false;
        }

        let num_states = double_to_int(temp[0]);

        // Generate the audio signal.
        let mut signal_part: Vec<f64> = Vec::new();
        let num_glottis_params = glottis.base().control_param.len();
        let mut tube = Tube::new();

        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        // For incisor position, nasal port area, and tongue tip side elevation.
        let mut misc_data = [0.0; 3];
        let mut tube_area = [0.0; NUM_TUBE_SECTIONS];
        let mut tube_length = [0.0; NUM_TUBE_SECTIONS];
        let mut tube_articulator_double = [0.0; NUM_TUBE_SECTIONS];
        let mut tube_articulator = [Articulator::OtherArticulator; NUM_TUBE_SECTIONS];

        let mut state_ok = true;

        // The vocal tract model is not needed here.
        let mut synth = Synthesizer::new();
        synth.init(glottis, tds_model);
        audio.clear();

        let mut i = 0;
        while (i < num_states) && state_ok {
            let glottis_params_ok = Synthesizer::parse_text_line(file.getline(), num_glottis_params, &mut glottis_params);
            let misc_data_ok = Synthesizer::parse_text_line(file.getline(), 3, &mut misc_data);
            let tube_area_ok = Synthesizer::parse_text_line(file.getline(), NUM_TUBE_SECTIONS, &mut tube_area);
            let tube_length_ok = Synthesizer::parse_text_line(file.getline(), NUM_TUBE_SECTIONS, &mut tube_length);
            let tube_articulator_ok =
                Synthesizer::parse_text_line(file.getline(), NUM_TUBE_SECTIONS, &mut tube_articulator_double);

            if glottis_params_ok && misc_data_ok && tube_area_ok && tube_length_ok && tube_articulator_ok {
                state_ok = true;

                // Convert the type of the tube articulators.
                for k in 0..NUM_TUBE_SECTIONS {
                    tube_articulator[k] = articulator_from_int(double_to_int(tube_articulator_double[k]));
                }
                let incisor_pos = misc_data[0];
                let velum_opening = misc_data[1];
                let tongue_tip_side_elevation = misc_data[2];

                tube.set_pharynx_mouth_geometry(
                    &tube_length,
                    &tube_area,
                    &tube_articulator,
                    incisor_pos,
                    tongue_tip_side_elevation,
                );
                tube.set_velum_opening(velum_opening);

                synth.add_tube(
                    glottis,
                    tds_model,
                    &glottis_params,
                    &tube,
                    Synthesizer::NUM_CHUNCK_SAMPLES,
                    &mut signal_part,
                );
                audio.extend_from_slice(&signal_part);
            } else {
                state_ok = false;
            }
            i += 1;
        }

        // Restore the previous state of the glottis.
        glottis.restore_control_params();

        if state_ok {
            println!("The tube sequence was synthesized with {num_states} states.");
            true
        } else {
            println!("Error: The tube sequence file was corrupted.");
            false
        }
    }

    /// Synthesis (blocking) of a sequence of glottis and vocal tract parameters from the data in
    /// a text file (a tract sequence file, as gestural_score_to_tract_sequence_file() writes it).
    pub fn synthesize_tract_sequence(
        file_name: &str,
        glottis: &mut dyn Glottis,
        vocal_tract: &mut VocalTract,
        tds_model: &mut TdsModel,
        audio: &mut Vec<f64>,
    ) -> bool {
        // Open the file.
        let Ok(data) = std::fs::read(file_name) else {
            println!("Error in synthesizeTractSequence(): File could not be opened.");
            return false;
        };
        let mut file = Lines::new(&data);

        // Save the current state of the glottis and the vocal tract.
        glottis.store_control_params();
        vocal_tract.store_control_params();

        // Read the six comment lines, the type of the glottis model, and the number of states.
        for _ in 0..6 {
            file.getline();
        }

        // Read the type of glottis model.
        // C++: here and below the early returns leave the stored control params stored.
        if file.getline() != glottis.get_name().as_bytes() {
            println!("Error in synthesizeTractSequence(): The selected glottis model does not correspond to the one used in the file.");
            return false;
        }

        // Read the number of states.
        let mut temp = [0.0];
        if !Synthesizer::parse_text_line(file.getline(), 1, &mut temp) {
            println!("Error in synthesizeTractSequence(): Invalid number of states.");
            return false;
        }

        let num_states = double_to_int(temp[0]);

        // Generate the audio signal.
        let mut signal_part: Vec<f64> = Vec::new();
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let num_glottis_params = glottis.base().control_param.len();
        let mut state_ok = true;

        let mut synth = Synthesizer::new();
        synth.init(glottis, tds_model);
        audio.clear();

        let mut i = 0;
        while (i < num_states) && state_ok {
            let glottis_params_ok = Synthesizer::parse_text_line(file.getline(), num_glottis_params, &mut glottis_params);
            let tract_params_ok = Synthesizer::parse_text_line(file.getline(), NUM_TRACT_PARAMS, &mut tract_params);

            if glottis_params_ok && tract_params_ok {
                state_ok = true;
                synth.add_tract(
                    glottis,
                    vocal_tract,
                    tds_model,
                    &glottis_params,
                    &tract_params,
                    Synthesizer::NUM_CHUNCK_SAMPLES,
                    &mut signal_part,
                );
                audio.extend_from_slice(&signal_part);
            } else {
                state_ok = false;
            }
            i += 1;
        }

        // Restore the previous state of the vocal tract and glottis.
        glottis.restore_control_params();
        vocal_tract.restore_control_params();

        if state_ok {
            println!("The tract sequence was synthesized with {num_states} states.");
            true
        } else {
            println!("Error: The tract sequence file was corrupted.");
            false
        }
    }

    /// Synthesizes (blocking) a static sound with the given glottis and vocal tract: the
    /// pressure rises to 800 Pa, stays, and falls back. With use_constant_f0 the f0 set in the
    /// glottis model is used; otherwise f0 goes from 110 to 100 Hz.
    pub fn synthesize_static_phoneme(
        glottis: &mut dyn Glottis,
        vocal_tract: &mut VocalTract,
        tds_model: &mut TdsModel,
        short_length: bool,
        use_constant_f0: bool,
        audio: &mut Vec<f64>,
    ) {
        let mut synth = Synthesizer::new();
        let mut signal_part: Vec<f64> = Vec::new();

        // Obtain the arrays with tract and glottis parameters.
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];

        for (i, p) in glottis.base().control_param.iter().enumerate() {
            glottis_params[i] = p.x;
        }

        for i in 0..NUM_TRACT_PARAMS {
            tract_params[i] = vocal_tract.param[i].x;
        }

        // Save the current state of the glottis and the vocal tract.
        glottis.store_control_params();
        vocal_tract.store_control_params();

        // Generate the audio signal in three sections.
        synth.init(glottis, tds_model);
        audio.clear();

        let chunk = double_to_int(0.005 * SAMPLING_RATE as f64);
        let mut add = |synth: &mut Synthesizer,
                       glottis: &mut dyn Glottis,
                       vocal_tract: &mut VocalTract,
                       tds_model: &mut TdsModel,
                       glottis_params: &[f64],
                       n: i32,
                       audio: &mut Vec<f64>| {
            synth.add_tract(glottis, vocal_tract, tds_model, glottis_params, &tract_params, n, &mut signal_part);
            audio.extend_from_slice(&signal_part);
        };

        // Pressure starts at 0 dPa.
        glottis_params[PRESSURE] = 0.0;
        if !use_constant_f0 {
            glottis_params[crate::glottis::FREQUENCY] = 110.0;
        }
        add(&mut synth, glottis, vocal_tract, tds_model, &glottis_params, 0, audio);

        // Pressure rises up to 800 Pa.
        for i in 0..10 {
            let factor = 0.5 * (-(M_PI * i as f64 / 10.0).cos() + 1.0);
            glottis_params[PRESSURE] = 8000.0 * factor; // in dPa
            add(&mut synth, glottis, vocal_tract, tds_model, &glottis_params, chunk, audio);
        }

        // Stationary part.
        glottis_params[PRESSURE] = 8000.0; // in dPa
        if !use_constant_f0 {
            glottis_params[crate::glottis::FREQUENCY] = 100.0;
        }

        let num_samples = if short_length {
            double_to_int(0.200 * SAMPLING_RATE as f64) // 300 ms
        } else {
            double_to_int(0.400 * SAMPLING_RATE as f64) // 600 ms
        };
        add(&mut synth, glottis, vocal_tract, tds_model, &glottis_params, num_samples, audio);

        // Pressure is falling back to zero.
        for i in 0..10 {
            let factor = 0.5 * ((M_PI * (i + 1) as f64 / 10.0).cos() + 1.0);
            glottis_params[PRESSURE] = 8000.0 * factor; // in dPa
            add(&mut synth, glottis, vocal_tract, tds_model, &glottis_params, chunk, audio);
        }

        // Pressure stays zero until the impulse response of the vocal tract completely decayed.
        glottis_params[PRESSURE] = 0.0; // in dPa
        add(
            &mut synth,
            glottis,
            vocal_tract,
            tds_model,
            &glottis_params,
            double_to_int(0.030 * SAMPLING_RATE as f64),
            audio,
        );

        // Restore the previous state of the vocal tract and glottis.
        glottis.restore_control_params();
        vocal_tract.restore_control_params();
    }

    /// Writes a text file with a sequence of vocal fold and vocal tract control parameters (in
    /// steps of 110 samples, about 2.5 ms) from the given gestural score. The numbers are
    /// written as `file << x` writes them (6 significant digits).
    pub fn gestural_score_to_tract_sequence_file(gestural_score: &mut dyn GesturalParams, file_name: &str) -> bool {
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let glottis_name = gestural_score.models().0.get_name();
        let num_glottis_params = gestural_score.models().0.base().control_param.len();
        let score_length_pt = gestural_score.get_duration_pt();
        let num_states = (score_length_pt / Synthesizer::NUM_CHUNCK_SAMPLES) + 2;

        let Ok(mut file) = std::fs::File::create(file_name) else {
            println!("Error in gesturalScoreToTractSequenceFile(): The file could not be opened!");
            return false;
        };
        let mut s = String::new();

        // Write some header data into the file.
        s.push_str("# The first two lines (below the comment lines) indicate the name of the vocal fold model and the number of states.\n");
        s.push_str("# The following lines contain the control parameters of the vocal folds and the vocal tract (states)\n");
        s.push_str("# in steps of 110 audio samples (corresponding to about 2.5 ms for the sampling rate of 44100 Hz).\n");
        s.push_str("# For every step, there is one line with the vocal fold parameters followed by\n");
        s.push_str("# one line with the vocal tract parameters.\n");
        s.push_str("#\n");

        // Write the name of the glottis model and the number of states.
        let _ = writeln!(s, "{glottis_name}");
        let _ = writeln!(s, "{num_states}");

        // Important: Calc. the parameter curves from the gestural score.
        gestural_score.calc_curves();

        // Write the vocal tract and glottis parameters to the file every 110 samples.
        for i in 0..num_states {
            let pos_s = (i as f64 * Synthesizer::NUM_CHUNCK_SAMPLES as f64) / SAMPLING_RATE as f64;
            gestural_score.get_params(pos_s, &mut tract_params, &mut glottis_params);

            for x in glottis_params.iter().take(num_glottis_params) {
                let _ = write!(s, "{} ", format_g6(*x));
            }
            s.push('\n');

            for x in tract_params.iter() {
                let _ = write!(s, "{} ", format_g6(*x));
            }
            s.push('\n');
        }

        // C++: write errors are not checked.
        let _ = file.write_all(s.as_bytes());
        true
    }

    /// Writes a text file with a sequence of vocal fold control parameters and enhanced area
    /// functions (in steps of 110 samples, about 2.5 ms) from the given gestural score.
    pub fn gestural_score_to_tube_sequence_file(gestural_score: &mut dyn GesturalParams, file_name: &str) -> bool {
        let mut tract_params = [0.0; NUM_TRACT_PARAMS];
        let mut glottis_params = [0.0; MAX_CONTROL_PARAMS];
        let glottis_name = gestural_score.models().0.get_name();
        let num_glottis_params = gestural_score.models().0.base().control_param.len();
        let score_length_pt = gestural_score.get_duration_pt();
        let num_states = (score_length_pt / Synthesizer::NUM_CHUNCK_SAMPLES) + 2;
        let mut tube = Tube::new();

        let Ok(mut file) = std::fs::File::create(file_name) else {
            println!("Error in gesturalScoreToTubeSequenceFile(): The file could not be opened!");
            return false;
        };
        let mut s = String::new();

        // Save the current state of the vocal tract.
        gestural_score.models().1.store_control_params();

        // Write some header data into the file.
        s.push_str("# The first two lines (below the comment lines) indicate the name of the vocal fold model and the number of states.\n");
        s.push_str("# The following lines contain a sequence of states of the vocal folds and the tube geometry\n");
        s.push_str("# in steps of 110 audio samples (corresponding to about 2.5 ms for the sampling rate of 44100 Hz).\n");
        s.push_str("# Each state is represented in terms of five lines:\n");
        s.push_str("# Line 1: glottis_param_0 glottis_param_1 ...\n");
        s.push_str("# Line 2: incisor_position_in_cm, velo_pharyngeal_opening_in_cm^2, tongue_tip_side_elevation[-1...1]\n");
        s.push_str("# Line 3: area0 area1 area2 area3 ... (Areas of the tube sections in cm^2 from glottis to mouth)\n");
        s.push_str("# Line 4: length0 length1 length2 length3 ... (Lengths of the tube sections in cm from glottis to mouth)\n");
        s.push_str("# Line 5: artic0 artic1 artic2 artic3 ... (Articulators of the tube sections between glottis and lips : 1 = tongue; 2 = lower incisors; 3 = lower lip; 4 = other)\n");
        s.push_str("#\n");

        // Write the name of the glottis model and the number of states.
        let _ = writeln!(s, "{glottis_name}");
        let _ = writeln!(s, "{num_states}");

        // Important: Calc. the parameter curves from the gestural score.
        gestural_score.calc_curves();

        print!("Writing the tube sequence file started ...");

        for i in 0..num_states {
            if (i & 63) == 0 {
                print!(".");
            }

            let pos_s = (i as f64 * Synthesizer::NUM_CHUNCK_SAMPLES as f64) / SAMPLING_RATE as f64;
            gestural_score.get_params(pos_s, &mut tract_params, &mut glottis_params);

            // Calculate the vocal tract with the new parameters.
            let vocal_tract = gestural_score.models().1;
            for k in 0..NUM_TRACT_PARAMS {
                vocal_tract.param[k].x = tract_params[k];
            }
            vocal_tract.calculate_all();

            // Transform the vocal tract model into a tube.
            vocal_tract.get_tube(&mut tube);

            // Write the new parameters to the file.
            for x in glottis_params.iter().take(num_glottis_params) {
                let _ = write!(s, "{} ", format_g6(*x));
            }
            s.push('\n');

            let _ = writeln!(
                s,
                "{} {} {}",
                format_g6(tube.teeth_position_cm),
                format_g6(tube.get_velum_opening_cm2()),
                format_g6(tube.tongue_tip_side_elevation)
            );

            for ts in tube.pharynx_mouth_section.iter() {
                let _ = write!(s, "{} ", format_g6(ts.area_cm2));
            }
            s.push('\n');

            for ts in tube.pharynx_mouth_section.iter() {
                let _ = write!(s, "{} ", format_g6(ts.length_cm));
            }
            s.push('\n');

            for ts in tube.pharynx_mouth_section.iter() {
                let _ = write!(s, "{} ", ts.articulator as i32);
            }
            s.push('\n');
        }

        // Restore the current state of the vocal tract.
        gestural_score.models().1.restore_control_params();

        // C++: write errors are not checked.
        let _ = file.write_all(s.as_bytes());

        println!("finished.");

        true
    }

    /// Reads num_values space-separated numbers from a text line into values, as
    /// `istringstream(line) >> values[i]` does; false if there are fewer (or one is not a number).
    pub fn parse_text_line(line: &[u8], num_values: usize, values: &mut [f64]) -> bool {
        let mut iss = NumberStream::new(line);
        let mut ok = true;
        let mut i = 0;
        while (i < num_values) && ok {
            if !iss.read(&mut values[i]) {
                ok = false;
            }
            i += 1;
        }
        ok
    }
}

impl State {
    fn add(
        &mut self,
        glottis: &mut dyn Glottis,
        tds_model: &mut TdsModel,
        new_glottis_params: &[f64],
        new_tube: &Tube,
        num_samples: i32,
        audio: &mut Vec<f64>,
    ) {
        let num_glottis_params = glottis.base().control_param.len();

        if !self.initial_shapes_set {
            self.prev_tube.clone_from(new_tube);
            self.prev_glottis_params[..num_glottis_params].copy_from_slice(&new_glottis_params[..num_glottis_params]);

            self.initial_shapes_set = true;
            return;
        }

        if num_samples < 1 {
            return;
        }

        audio.resize(num_samples as usize, 0.0);

        // Lengths and areas of the glottis sections.
        let mut length_cm = [0.0; Tube::NUM_GLOTTIS_SECTIONS];
        let mut area_cm2 = [0.0; Tube::NUM_GLOTTIS_SECTIONS];
        let mut pressure_dpa = [0.0; 4];

        // Run through all new samples.
        for i in 0..num_samples {
            let ratio = i as f64 / num_samples as f64;
            let ratio1 = 1.0 - ratio;

            // Interpolate the tube.
            self.tube.interpolate(&self.prev_tube, new_tube, ratio);

            // Interpolate the glottis geometry.
            for (k, p) in glottis.base_mut().control_param.iter_mut().enumerate() {
                p.x = ratio1 * self.prev_glottis_params[k] + ratio * new_glottis_params[k];
            }

            glottis.calc_geometry();
            glottis.get_tube_data(&mut length_cm, &mut area_cm2);

            self.tube.set_glottis_geometry(&length_cm, &area_cm2);
            self.tube.set_aspiration_strength(glottis.get_aspiration_strength_db());

            // Do the acoustic simulation.
            let filtering = tds_model.get_sample_index() != 0;

            tds_model.set_tube(&self.tube, filtering);
            tds_model.set_flow_source(0.0, -1);
            tds_model.set_pressure_source(glottis.base().control_param[PRESSURE].x, Tube::FIRST_TRACHEA_SECTION as i32);

            // The four pressure values for the glottis model: subglottal, lower glottis, upper
            // glottis, supraglottal.
            pressure_dpa[0] = tds_model.get_section_pressure(Tube::LAST_TRACHEA_SECTION as i32);
            pressure_dpa[1] = tds_model.get_section_pressure(Tube::LOWER_GLOTTIS_SECTION as i32);
            pressure_dpa[2] = tds_model.get_section_pressure(Tube::UPPER_GLOTTIS_SECTION as i32);
            pressure_dpa[3] = tds_model.get_section_pressure(Tube::FIRST_PHARYNX_SECTION as i32);

            // Increment the time/sample number.
            glottis.inc_time(1.0 / SAMPLING_RATE as f64, &pressure_dpa);

            let total_flow_cm3_s = tds_model.proceed_time_step("").radiated_flow;

            let pos = tds_model.get_sample_index();
            let k = pos & Synthesizer::TDS_BUFFER_MASK;
            let (ku, k1) = (k as usize, ((k - 1) & Synthesizer::TDS_BUFFER_MASK) as usize);
            self.output_flow[ku] = total_flow_cm3_s;
            self.output_pressure[ku] = (self.output_flow[ku] - self.output_flow[k1]) / tds_model.time_step;
            // Scale the output to the range [-1, +1].
            audio[i as usize] = self.output_pressure_filter.get_output_sample(self.output_pressure[ku]) * 1e-7;
        }

        self.prev_tube.clone_from(new_tube);
        self.prev_glottis_params[..num_glottis_params].copy_from_slice(&new_glottis_params[..num_glottis_params]);
    }
}

/// (Tube::Articulator)i. C++: a number outside the enum is kept as it is (an articulator no
/// test in TdsModel matches); here it is OtherArticulator.
pub(crate) fn articulator_from_int(i: i32) -> Articulator {
    Articulator::from_i32(i).unwrap_or(Articulator::OtherArticulator)
}

/// std::getline on the bytes of a file: the next line without its '\n', and an empty line once
/// the end of the file is reached.
pub(crate) struct Lines<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Lines<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Lines { data, pos: 0 }
    }

    pub(crate) fn getline(&mut self) -> &'a [u8] {
        let rest = &self.data[self.pos..];
        match rest.iter().position(|&c| c == b'\n') {
            Some(n) => {
                self.pos += n + 1;
                &rest[..n]
            }
            None => {
                self.pos = self.data.len();
                rest
            }
        }
    }
}

/// `iss >> x` for doubles on an istringstream (libstdc++ num_get: skip white space, gather the
/// characters of a number, convert them with strtod), with its eof and fail flags.
struct NumberStream<'a> {
    s: &'a [u8],
    pos: usize,
    eof: bool,
    fail: bool,
}

impl<'a> NumberStream<'a> {
    fn new(s: &'a [u8]) -> Self {
        NumberStream { s, pos: 0, eof: false, fail: false }
    }

    /// is >> x; false if the stream failed. x is set to 0 when the characters are not a number,
    /// and left as it is when the stream was not good or only white space was left.
    // C++: a number beyond the double range sets x to +-DBL_MAX and fails; here x is +-inf.
    fn read(&mut self, x: &mut f64) -> bool {
        if self.eof || self.fail {
            self.fail = true;
            return false;
        }
        let s = self.s;
        let is_space = |c: u8| c == b' ' || (0x09..=0x0d).contains(&c);
        while self.pos < s.len() && is_space(s[self.pos]) {
            self.pos += 1;
        }
        if self.pos == s.len() {
            self.eof = true;
            self.fail = true;
            return false;
        }

        let start = self.pos;
        if s[self.pos] == b'+' || s[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut found_mantissa = false;
        let mut found_dec = false;
        let mut found_exp = false;
        loop {
            if self.pos == s.len() {
                self.eof = true;
                break;
            }
            let c = s[self.pos];
            if c.is_ascii_digit() {
                found_mantissa = true;
                self.pos += 1;
            } else if c == b'.' && !found_dec && !found_exp {
                found_dec = true;
                self.pos += 1;
            } else if (c == b'e' || c == b'E') && !found_exp && found_mantissa {
                found_exp = true;
                self.pos += 1;
                if self.pos < s.len() && (s[self.pos] == b'+' || s[self.pos] == b'-') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }

        match std::str::from_utf8(&s[start..self.pos]).ok().and_then(|t| t.parse::<f64>().ok()) {
            Some(v) if v.is_finite() => {
                *x = v;
                true
            }
            Some(v) => {
                *x = v;
                self.fail = true;
                false
            }
            None => {
                *x = 0.0;
                self.fail = true;
                false
            }
        }
    }
}
