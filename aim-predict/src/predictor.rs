//! Predictor trait, per-update result, and constructor.

use crate::config::{AlgKind, PredictCfg};
use crate::util::Vec2;
use crate::{
    AlphaBeta, AlphaBetaGamma, AnglePredictor, ConstAccelKalman, DampedVelocity, OneEuro,
    SelfTuning, V8Kalman, WeightedLsq,
};

/// Result of feeding one measurement to a predictor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Update {
    /// Filtered position at the measurement timestamp, in pixels.
    pub pos: Vec2,
    /// Estimated velocity at the measurement timestamp, in pixels/second.
    pub vel: Vec2,
    /// `hypot(vel[0], vel[1])`, pixels/second.
    pub speed: f32,
    /// Lead horizon chosen for the current speed, in seconds.
    pub lead_s: f32,
    /// Output rendered for the measurement timestamp: the prediction at
    /// `t + lead_s` (ticks: `pos` when speed is zero).
    pub shown: Vec2,
}

/// A causal 2D motion predictor.
///
/// Timestamps are absolute seconds (`f64`). [`Predictor::update`] consumes a
/// measured position at time `t`; [`Predictor::predict_at`] returns the
/// predicted position at any render timestamp `now` (in particular at
/// `t + horizon` for 45/80/120 ms benchmark horizons). Between updates
/// `predict_at` is a continuous, C1 function of `now` for all algorithms
/// except the bit-exact v8 port, whose reference hard-clips the extrapolation
/// window to `[0, 0.4]` s.
pub trait Predictor {
    /// Feed measurement `y` (pixels) observed at absolute time `t` (seconds).
    /// Non-finite inputs are ignored and leave the state unchanged.
    fn update(&mut self, t: f64, y: Vec2) -> Update;

    /// Predicted position at absolute time `now` (seconds).
    fn predict_at(&self, now: f64) -> Vec2;

    /// Spec-order adapter: `update_pos(pos, now_s)` is equivalent to
    /// `update(now_s, pos)`.
    fn update_pos(&mut self, pos: Vec2, now_s: f64) -> Update {
        self.update(now_s, pos)
    }

    /// Return to the pristine, uninitialised state.
    fn reset(&mut self);

    /// Stable name matching [`AlgKind::as_str`].
    fn name(&self) -> &'static str;
}

/// Construct the predictor selected by `cfg.kind` with the parameters in `cfg`.
pub fn make_predictor(cfg: &PredictCfg) -> Box<dyn Predictor> {
    match cfg.kind {
        AlgKind::V8 => Box::new(V8Kalman::new(cfg)),
        AlgKind::OneEuro => Box::new(OneEuro::new(cfg)),
        AlgKind::AlphaBeta => Box::new(AlphaBeta::new(cfg)),
        AlgKind::ConstAccel => Box::new(ConstAccelKalman::new(cfg)),
        AlgKind::DampedVelocity => Box::new(DampedVelocity::new(cfg)),
        AlgKind::Angle => Box::new(AnglePredictor::new(cfg)),
        AlgKind::AlphaBetaGamma => Box::new(AlphaBetaGamma::new(cfg)),
        AlgKind::WeightedLsq => Box::new(WeightedLsq::new(cfg)),
        AlgKind::SelfTuning => Box::new(SelfTuning::new(WeightedLsq::new(cfg), cfg)),
    }
}
