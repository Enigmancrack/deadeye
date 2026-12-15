//! `aim-predict` — zero-dependency head-motion prediction and smoothing.
//!
//! The crate is a pure-Rust, std-only library built around the [`Predictor`] trait.
//! All timestamps are absolute timestamps in **seconds** (`f64`), matching the
//! Python v8 reference which passes `time.monotonic()` values. Measurements and
//! returned vectors are 2D screen-space coordinates in pixels (`Vec2 = [f32; 2]`).
//! [`AnglePredictor`] works in degrees (`[f32; 3]` = pitch, yaw, roll).
//!
//! The crate is 100% safe Rust and never returns NaN or infinity.

#![forbid(unsafe_code)]

mod alpha_beta;
mod alpha_beta_gamma;
mod angle;
pub mod config;
mod const_accel;
mod damped;
mod one_euro;
mod predictor;
mod self_tuning;
mod util;
mod v8;
mod weighted_lsq;

pub use alpha_beta::AlphaBeta;
pub use alpha_beta_gamma::AlphaBetaGamma;
pub use angle::AnglePredictor;
pub use config::{AlgKind, PredictCfg, PresetTable};
pub use const_accel::ConstAccelKalman;
pub use damped::DampedVelocity;
pub use one_euro::OneEuro;
pub use predictor::{make_predictor, Predictor, Update};
pub use self_tuning::{SelfTuning, TunablePredictor};
pub use util::Vec2;
pub use v8::{PinnedMarker, V8Kalman, V8Raw};
pub use weighted_lsq::WeightedLsq;
