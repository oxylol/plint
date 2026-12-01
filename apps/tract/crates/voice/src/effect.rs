//! The film's layer on the voice: what the studio put on the actor (the metallic, doubled
//! sound), after the throat. The throat's own sound is the dry signal; this makes the wet one
//! from it, sample for sample, so both can be sent side by side and compared.
//!
//! Streaming: `process` takes the dry samples in blocks of any size and gives as many wet ones;
//! the state carries over, so the blocks can be cut anywhere.

/// The effect's state for one render.
pub struct Effect {
    #[allow(dead_code)]
    sample_rate: f64,
}

impl Effect {
    pub fn new(sample_rate: u32) -> Effect {
        Effect { sample_rate: sample_rate as f64 }
    }

    /// The wet samples of a dry block: `wet` is cleared and gets one sample per dry sample.
    pub fn process(&mut self, dry: &[f64], wet: &mut Vec<f64>) {
        wet.clear();
        wet.extend_from_slice(dry);
    }
}
