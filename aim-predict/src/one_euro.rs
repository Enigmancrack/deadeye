//! One-Euro filter with continuous-time prediction.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{clamp_dt, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    horizon_s: f32,
    lead: LeadParams,
    x: [f32; 2],
    dx: [f32; 2],
    last_y: [f32; 2],
    t: f64,
    ready: bool,
}

#[derive(Clone, Copy, Debug)]
struct LeadParams {
    min_ms: f32,
    max_ms: f32,
    speed_ref: f32,
}

impl OneEuro {
    pub fn new(cfg: &PredictCfg) -> OneEuro {
        let pos = |v: f32, default: f32| if v.is_finite() { v } else { default };
        OneEuro {
            min_cutoff: pos(cfg.one_euro_min_cutoff, 1.0).max(1.0e-3),
            beta: pos(cfg.one_euro_beta, 0.1).max(0.0),
            d_cutoff: pos(cfg.one_euro_d_cutoff, 1.0).max(1.0e-3),
            horizon_s: horizon_of(cfg),
            lead: LeadParams {
                min_ms: cfg.lead_min_ms,
                max_ms: cfg.lead_max_ms,
                speed_ref: cfg.lead_speed_ref,
            },
            x: [0.0; 2],
            dx: [0.0; 2],
            last_y: [0.0; 2],
            t: 0.0,
            ready: false,
        }
    }

    fn lead_s(&self, speed: f32) -> f32 {
        lead_from(&self.lead, speed, self.horizon_s)
    }

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos = [sanitize(self.x[0]), sanitize(self.x[1])];
        let vel = [sanitize(self.dx[0]), sanitize(self.dx[1])];
        let speed = sanitize(hypot2(vel[0], vel[1]));
        let lead_s = self.lead_s(speed);
        let shown = self.predict_at(self.t + lead_s as f64);
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown,
        }
    }
}

impl Predictor for OneEuro {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let y = [sanitize(y[0]), sanitize(y[1])];
        if !self.ready {
            self.x = y;
            self.dx = [0.0; 2];
            self.last_y = y;
            self.t = t;
            self.ready = true;
            return self.snapshot();
        }
        let dt = clamp_dt(t - self.t);
        let a_d = alpha(self.d_cutoff, dt);
        for axis in 0..2 {
            let raw_dx = (y[axis] - self.last_y[axis]) / dt;
            self.dx[axis] = a_d * raw_dx + (1.0 - a_d) * self.dx[axis];
            let cutoff = self.min_cutoff + self.beta * self.dx[axis].abs();
            let a = alpha(cutoff, dt);
            self.x[axis] = a * y[axis] + (1.0 - a) * self.x[axis];
            self.last_y[axis] = y[axis];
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
            sanitize(self.x[0] + self.dx[0] * dt),
            sanitize(self.x[1] + self.dx[1] * dt),
        ]
    }

    fn reset(&mut self) {
        self.x = [0.0; 2];
        self.dx = [0.0; 2];
        self.last_y = [0.0; 2];
        self.t = 0.0;
        self.ready = false;
    }

    fn name(&self) -> &'static str {
        "OneEuro"
    }
}

#[inline]
fn alpha(cutoff: f32, dt: f32) -> f32 {
    let cutoff = if cutoff.is_finite() {
        cutoff.max(1.0e-4)
    } else {
        1.0
    };
    let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff);
    1.0 / (1.0 + tau / dt)
}

#[inline]
fn lead_from(p: &LeadParams, speed: f32, horizon_s: f32) -> f32 {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    let ref_speed = if p.speed_ref.is_finite() && p.speed_ref > 1.0e-3 {
        p.speed_ref
    } else {
        1.0
    };
    let ts = (speed / ref_speed).clamp(0.0, 1.0);
    let min_ms = if p.min_ms.is_finite() {
        p.min_ms.max(0.0)
    } else {
        0.0
    };
    let max_ms = if p.max_ms.is_finite() {
        p.max_ms.max(min_ms)
    } else {
        min_ms
    };
    ((min_ms + ts * (max_ms - min_ms)) * 1.0e-3).clamp(0.0, horizon_s.max(0.0))
}
