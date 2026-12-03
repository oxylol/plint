//! The stocks lab's scorer: a candidate model's score table in, its paper book replayed through the lab's own
//! book, costs and holding rule, and its record against the index out. Built for the model search
//! (`stocks/search`), where thousands of candidates are scored; checked against the Python backtest.

pub mod engine;
pub mod intraday;
pub mod market;
pub mod run;

#[cfg(feature = "python")]
mod py;
