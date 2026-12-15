//! Speed-damped velocity predictor (`lead = k * v / (1 + tau * speed)`).

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{clamp_dt, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct DampedVelocity {
    pos_alpha: f32,
    vel_alpha: f32,
    k: f32,
    tau: f32,
    horizon_s: f32,
    x: [f32; 2],
    prev_y: [f32; 2],
    v: [f32; 2],
    t: f64,
    ready: bool,
}

impl DampedVelocity {
    pub fn new(cfg: &PredictCfg) -> DampedVelocity {
        let clamp01 = |v: f32, default: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                default
            }
        };
        let k = if cfg.damp_k.is_finite() {
            cfg.damp_k.max(0.0)
        } else {
            0.12
        };
        let tau = if cfg.damp_tau.is_finite() {
            cfg.damp_tau.max(0.0)
        } else {
            0.008
        };
        DampedVelocity {
            pos_alpha: clamp01(cfg.damp_pos_alpha, 0.5).max(1.0e-3),
            vel_alpha: clamp01(cfg.damp_vel_alpha, 0.25).max(1.0e-3),
            k,
            tau,
            horizon_s: horizon_of(cfg),
            x: [0.0; 2],
            prev_y: [0.0; 2],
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
        let denom = 1.0 + self.tau * speed;
        let lead = if denom.is_finite() && denom > 0.0 {
            self.k / denom
        } else {
            0.0
        };
        lead.clamp(0.0, self.horizon_s.max(0.0))
    }

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos = [sanitize(self.x[0]), sanitize(self.x[1])];
        let vel = [sanitize(self.v[0]), sanitize(self.v[1])];
        let speed = sanitize(hypot2(vel[0], vel[1]));
        let lead_s = self.lead_s(speed);
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown: self.predict_at(self.t + lead_s as f64),
        }
    }
}

impl Predictor for DampedVelocity {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let y = [sanitize(y[0]), sanitize(y[1])];
        if !self.ready {
            self.x = y;
            self.prev_y = y;
            self.v = [0.0; 2];
            self.t = t;
            self.ready = true;
            return self.snapshot();
        }
        let dt = clamp_dt(t - self.t);
        for axis in 0..2 {
            let raw_v = (y[axis] - self.prev_y[axis]) / dt;
            self.v[axis] += self.vel_alpha * (raw_v - self.v[axis]);
            self.x[axis] += self.pos_alpha * (y[axis] - self.x[axis]);
        }
        self.prev_y = y;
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
        self.prev_y = [0.0; 2];
        self.v = [0.0; 2];
        self.t = 0.0;
        self.ready = false;
    }

    fn name(&self) -> &'static str {
        "DampedVelocity"
    }
}
