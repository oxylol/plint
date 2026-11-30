// Port of Constants.h from VocalTractLab (Peter Birkholz, GPL-3).

// Physical constants according to Flanagan (1965).

pub const STATIC_PRESSURE_CGS: f64 = 1.013e6; // deci-Pa = ubar
pub const AMBIENT_DENSITY_CGS: f64 = 1.14e-3; // g/cm^3
pub const ADIABATIC_CONSTANT: f64 = 1.4;
pub const SOUND_VELOCITY_CGS: f64 = 3.5e4; // cm/s
pub const AIR_VISCOSITY_CGS: f64 = 1.86e-4; // dyne-s/cm^2
pub const SPECIFIC_HEAT_CGS: f64 = 0.24; // cal/g-K
pub const HEAT_CONDUCTION_CGS: f64 = 0.055e-3; // cal/cm-s-K

pub const CRITICAL_REYNOLDS_NUMBER: f64 = 1800.0;

// Constants for the synthesis.

pub const SAMPLING_RATE: i32 = 44100;
pub const SYNTHETIC_SPEECH_BANDWIDTH_HZ: f64 = 12000.0;

/// M_PI from <cmath> (glibc), the same double as std::f64::consts::PI.
pub const M_PI: f64 = std::f64::consts::PI;
