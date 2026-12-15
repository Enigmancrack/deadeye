//! Alpha-beta-gamma tracker (position, velocity, acceleration) with
//! continuous-time prediction and damping of the acceleration term.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{adaptive_lead_s, clamp_dt, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct AlphaBetaGamma {
    alpha: f32,
    beta: f32,
    gamma: f32,
    accel_gain: f32,
    horizon_s: f32,
    lead_cfg: PredictCfg,
    x: [f32; 2],
    v: [f32; 2],
    a: [f32; 2],
    t: f64,
    ready: bool,
}

fn finite(v: f32, default: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        default
    }
}

impl AlphaBetaGamma {
    pub fn new(cfg: &PredictCfg) -> AlphaBetaGamma {
        let mut lead_cfg = PredictCfg::for_kind(crate::AlgKind::AlphaBetaGamma);
        lead_cfg.horizon_s = horizon_of(cfg);
        lead_cfg.lead_min_ms = cfg.lead_min_ms;
        lead_cfg.lead_max_ms = cfg.lead_max_ms;
        lead_cfg.lead_speed_ref = cfg.lead_speed_ref;
        AlphaBetaGamma {
            alpha: finite(cfg.abg_alpha, 0.55).clamp(1.0e-3, 1.0),
            beta: finite(cfg.abg_beta, 0.27).clamp(0.0, 2.0),
            gamma: finite(cfg.abg_gamma, 0.006).clamp(0.0, 1.0),
            accel_gain: finite(cfg.abg_accel_gain, 0.5).clamp(0.0, 1.0),
            horizon_s: horizon_of(cfg),
            lead_cfg,
            x: [0.0; 2],
            v: [0.0; 2],
            a: [0.0; 2],
            t: 0.0,
            ready: false,
        }
    }

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos_f = self.predict_inner(0.0);
        let pos = [sanitize(pos_f[0]), sanitize(pos_f[1])];
        let vel = [sanitize(self.v[0]), sanitize(self.v[1])];
        let speed = sanitize(hypot2(vel[0], vel[1]));
        let lead_s = adaptive_lead_s(&self.lead_cfg, speed);
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown: self.predict_at(self.t + lead_s as f64),
        }
    }

    fn predict_inner(&self, dt_raw: f64) -> [f32; 2] {
        if !self.ready {
            return [0.0, 0.0];
        }
        let dt = smooth_clamp(dt_raw as f32, self.horizon_s);
        let mut out = [0.0f32; 2];
        for axis in 0..2 {
            let value = self.x[axis] as f64
                + self.v[axis] as f64 * dt as f64
                + 0.5 * self.accel_gain as f64 * self.a[axis] as f64 * dt as f64 * dt as f64;
            out[axis] = value as f32;
        }
        out
    }
}

impl Predictor for AlphaBetaGamma {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let yy = [sanitize(y[0]), sanitize(y[1])];
        if !self.ready {
            self.x = yy;
            self.v = [0.0; 2];
            self.a = [0.0; 2];
            self.t = t;
            self.ready = true;
            return self.snapshot();
        }
        let raw = t - self.t;
        if raw <= 0.0 || raw > 0.25 {
            self.x = yy;
            self.v = [0.0; 2];
            self.a = [0.0; 2];
            self.t = t;
            return self.snapshot();
        }
        let dt = clamp_dt(raw);
        for axis in 0..2 {
            let pred = self.x[axis] + self.v[axis] * dt + 0.5 * self.a[axis] * dt * dt;
            let r = yy[axis] - pred;
            self.x[axis] = pred + self.alpha * r;
            self.v[axis] += self.a[axis] * dt + (self.beta / dt) * r;
            self.a[axis] += (2.0 * self.gamma / (dt * dt)) * r;
            if !self.x[axis].is_finite() {
                self.x[axis] = yy[axis];
            }
            if !self.v[axis].is_finite() {
                self.v[axis] = 0.0;
            }
            if !self.a[axis].is_finite() {
                self.a[axis] = 0.0;
            }
        }
        self.t = t;
        self.snapshot()
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let p = self.predict_inner(now - self.t);
        [sanitize(p[0]), sanitize(p[1])]
    }

    fn reset(&mut self) {
        self.x = [0.0; 2];
        self.v = [0.0; 2];
        self.a = [0.0; 2];
        self.t = 0.0;
        self.ready = false;
    }

    fn name(&self) -> &'static str {
        "AlphaBetaGamma"
    }
}
