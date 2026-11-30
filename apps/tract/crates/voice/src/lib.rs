//! The English voice for Tract: vocal tract shapes for General American English, added to
//! VocalTractLab's speaker JD3 (a German man), fitted to measured formants of American men.
//! `SHAPES.md` lists the shapes, their sources, and how each English phone is made with them.
//!
//! - `targets`: the published formants (sources/), read and brought to the targets of the fits;
//! - `fit`: a shape's acoustics (the tube's formants), its cost, and the CMA-ES that fits it;
//! - `shapes`: the shapes to make and how each is fitted;
//! - `speaker_file`: the speaker file JD3 + the new shapes (`speaker/tract.speaker`);
//! - `sustain`, `lpc`: a shape as a sustained sound and its formants measured from the audio.
//!
//! `fit_shapes` (src/bin) makes the speaker file again.

pub mod fit;
pub mod lpc;
pub mod shapes;
pub mod speaker_file;
pub mod sustain;
pub mod targets;

/// The speaker file this crate's shapes are made for: JD3, from the VocalTractLab source the
/// reference build keeps (`TRACT_REF`, by default /mnt/storage/plint/tract).
pub fn jd3_speaker_path() -> String {
    let base = std::env::var("TRACT_REF").unwrap_or_else(|_| "/mnt/storage/plint/tract".into());
    format!("{base}/vtl-src/resources/JD3.speaker")
}

/// The speaker file of this crate: JD3 plus the English shapes.
pub fn tract_speaker_path() -> String {
    format!("{}/speaker/tract.speaker", env!("CARGO_MANIFEST_DIR"))
}
