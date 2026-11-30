// Port of TubeSequence.h from VocalTractLab (Peter Birkholz, GPL-3).

use crate::tube::Tube;

/// An INTERFACE to classes that generate a complete area function (tube) including the glottis
/// for each sample of a speech signal: gestural scores, songs, static vowels, static fricatives,
/// etc. The out-parameters are kept as in the C++ (a section of -1 means none).
pub trait TubeSequence {
    fn get_tube(&mut self, tube: &mut Tube);
    fn get_flow_source(&mut self, flow_cm3_s: &mut f64, section: &mut i32);
    fn get_pressure_source(&mut self, pressure_dpa: &mut f64, section: &mut i32);

    // These functions set or get positions or durations in terms of sample numbers at a
    // sampling rate of 44 kHz.
    fn reset_sequence(&mut self);
    /// Requires four pressure values: subglottal, lower glottis, upper glottis, supraglottal.
    fn inc_pos(&mut self, pressure_dpa: &[f64]);
    fn get_duration_pt(&mut self) -> i32;
    fn get_pos_pt(&mut self) -> i32;
}
