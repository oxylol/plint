//! Plint · Travvault collector: saves what ATG shows before every trot race into the vault spool.
//! See apps/travvault/README.md ("What it collects", "Collector") and .scratch/spec-travvault.md.

pub mod calendar;
pub mod collector;
pub mod limiter;
pub mod push;
pub mod schedule;
pub mod spool;
pub mod status;
pub mod timeutil;
pub mod watchdog;
