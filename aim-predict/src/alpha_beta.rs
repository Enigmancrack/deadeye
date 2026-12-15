//! Alpha-beta tracker with continuous-time prediction.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{clamp_dt, horizon_of, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct AlphaBeta {
    alpha: f32,
    beta: f32,
    horizon_s: f32,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
    x: [f32; 2],
    v: [f32; 2],
    t: f64,
    ready: bool,
}

impl AlphaBeta {
    pub fn new(cfg: &PredictCfg) -> AlphaBeta {
        let alpha = if cfg.ab_alpha.is_finite() {
            cfg.ab_alpha.clamp(1.0e-3, 1.0)
        } else {
            0.5
        };
        let beta = if cfg.ab_beta.is_finite() {
            cfg.ab_beta.clamp(0.0, 2.0)
        } else {
            0.1
        };
        AlphaBeta {
            alpha,
            beta,
            horizon_s: horizon_of(cfg),
            lead_min_ms: cfg.lead_min_ms,
            lead_max_ms: cfg.lead_max_ms,
            lead_speed_ref: cfg.lead_speed_ref,
            x: [0.0; 2],
            v: [0.0; 2],
            t: 0.0,
            ready: false,
        }
    }

    fn lead_s(&self, speed: f32) -> f32 {
        let speed = if speed.is_finite() {
            speed.max(0.0)
        } else {
            0.0
        };
        let ref_speed = if self.lead_speed_ref.is_finite() && self.lead_speed_ref > 1.0e-3 {
            self.lead_speed_ref
        } else {
            1.0
        };
        let ts = (speed / ref_speed).clamp(0.0, 1.0);
        let min_ms = sanitize(self.lead_min_ms).max(0.0);
        let max_ms = sanitize(self.lead_max_ms).max(min_ms);
        let ms = min_ms + ts * (max_ms - min_ms);
        let horizon = if self.horizon_s.is_finite() {
            self.horizon_s.max(0.0)
        } else {
            0.0
        };
        (ms * 1.0e-3).clamp(0.0, horizon)
    }

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos = [sanitize(self.x[0]), sanitize(self.x[1])];
        let vel = [sanitize(self.v[0]), sanitize(self.v[1])];
        let speed = sanitize((vel[0] * vel[0] + vel[1] * vel[1]).sqrt());
        let lead_s = self.lead_s(speed);
        // `lead_s` is already clamped to `[0, horizon_s]`, so the shown point
        // is a plain linear extrapolation without re-running smooth_clamp.
        let shown = [
            sanitize(pos[0] + vel[0] * lead_s),
            sanitize(pos[1] + vel[1] * lead_s),
        ];
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown,
        }
    }
}

impl Predictor for AlphaBeta {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let y = [sanitize(y[0]), sanitize(y[1])];
        if !self.ready {
            self.x = y;
            self.v = [0.0; 2];
            self.t = t;
            self.ready = true;
            return self.snapshot();
        }
        let dt = clamp_dt(t - self.t);
        for axis in 0..2 {
            let pred = self.x[axis] + self.v[axis] * dt;
            let r = y[axis] - pred;
            self.x[axis] = pred + self.alpha * r;
            self.v[axis] += (self.beta / dt) * r;
        }
        self.t = t;
        self.snapshot()
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let dt = smooth_clamp((now - self.t) as f32, self.horizon_s);
        [
            sanitize(self.x[0] + self.v[0] * dt),
            sanitize(self.x[1] + self.v[1] * dt),
        ]
    }

    fn reset(&mut self) {
        self.x = [0.0; 2];
        self.v = [0.0; 2];
        self.t = 0.0;
        self.ready = false;
    }

    fn name(&self) -> &'static str {
        "AlphaBeta"
    }
}
