//! Which voice speaks: the real one (feature `voice`) or the stand-in (feature `standin`). Both
//! have the same shape, so the rest of the server does not know which it has.

#[cfg(feature = "voice")]
pub use voice::{RenderOptions, Rendered, Voice};

#[cfg(all(feature = "standin", not(feature = "voice")))]
pub use crate::standin::{RenderOptions, Rendered, Voice};

#[cfg(not(any(feature = "standin", feature = "voice")))]
compile_error!("tract-serve needs a voice: build it with --features voice (or standin, for tests)");

/// The name /health gives.
pub const NAME: &str = if cfg!(feature = "voice") { "voice" } else { "standin" };
