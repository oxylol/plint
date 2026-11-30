//! VocalTractLab, ported to Rust from the C++ backend by Peter Birkholz
//! (github.com/TUD-STKS/VocalTractLabBackend-dev, GPL-3; the commit is in `reference/build.sh`).
//! Each module names the C++ file it comes from. The port is faithful: same arithmetic in the
//! same order, so the tests can ask for the C++ result to the last bit. See `PORTING.md`.

pub mod constants;
pub mod geometry;
pub mod splines;
pub mod xml;
pub mod matrix2x2;
pub mod time_function;
pub mod tube;
pub mod tube_sequence;
pub mod wav;

pub mod signal;
pub mod dsp;
pub mod iir;

pub mod surface;
pub mod vocal_tract;
pub mod glottis;
pub mod tds;
pub mod tl_model;

pub mod sampa;
pub mod segment_sequence;
pub mod gestural_score;
pub mod speaker;
pub mod synthesizer;
pub mod api;

// Plint's own, not a port.
pub mod parallel;
