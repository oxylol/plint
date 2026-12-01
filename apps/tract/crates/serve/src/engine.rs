//! Which voice speaks: the real one (feature `voice`) or the stand-in (feature `standin`). Both
//! have the same shape, so the rest of the server does not know which it has:
//!   `plan(text, opts)`                     what will be said (phones, pitch, how many samples), fast
//!   `synthesize(voice, plan, opts, sink)`  the samples, in small blocks as they are made
//!   `Effect::new(rate)`, `.process(dry, wet)`  the film's layer, a wet sample a dry sample

#[cfg(feature = "voice")]
pub use voice::effect::Effect;
#[cfg(feature = "voice")]
pub use voice::render::{plan, synthesize, Plan, SAMPLE_RATE};
#[cfg(feature = "voice")]
pub use voice::{RenderError, RenderOptions, Voice};

#[cfg(all(feature = "standin", not(feature = "voice")))]
pub use crate::standin::{plan, synthesize, Effect, Plan, RenderError, RenderOptions, Voice, SAMPLE_RATE};

#[cfg(not(any(feature = "standin", feature = "voice")))]
compile_error!("tract-serve needs a voice: build it with --features voice (or standin, for tests)");

/// The name /health gives.
pub const NAME: &str = if cfg!(feature = "voice") { "voice" } else { "standin" };
