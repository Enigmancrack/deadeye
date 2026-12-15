//! Port of the v8 `EMA` + `AngularTracker` (reference lines 1009-1034) for
//! three Euler angles (pitch, yaw, roll in degrees), plus a 2D `Predictor`
//! adapter so `make_predictor(AlgKind::Angle)` works in the benchmark matrix.
//!
//! The reference `predict(dt)` takes a lead horizon; this crate exposes
//! `predict_dt_angles(dt)` with the same meaning and `predict_at_angles(now)`
//! / `predict_at(now)` which accept an absolute render timestamp and use
//! `now - last_t`, saturated with [`smooth_clamp`] (identity up to
//! `0.75 * horizon_s`, so v8 leads of 45..220 ms at horizon 0.4 s are exact).

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{adaptive_lead_s, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct AnglePredictor {
    alpha: f32,
    omega_alpha: f32,
    horizon_s: f32,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
    ema: [f32; 3],
    omega: [f32; 3],
    prev: Option<(f64, [f32; 3])>,
    last_t: f64,
    ready: bool,
}

impl AnglePredictor {
    pub fn new(cfg: &PredictCfg) -> AnglePredictor {
        let alpha = if cfg.angle_ema_alpha.is_finite() {
            cfg.angle_ema_alpha.clamp(0.0, 1.0)
        } else {
            0.45
        };
        let omega_alpha = if cfg.angle_omega_alpha.is_finite() {
            cfg.angle_omega_alpha.clamp(0.0, 1.0)
        } else {
            0.35
        };
        AnglePredictor {
            alpha,
            omega_alpha,
            horizon_s: horizon_of(cfg),
            lead_min_ms: cfg.lead_min_ms,
            lead_max_ms: cfg.lead_max_ms,
            lead_speed_ref: cfg.lead_speed_ref,
            ema: [0.0; 3],
            omega: [0.0; 3],
            prev: None,
            last_t: 0.0,
            ready: false,
        }
    }

    /// Feed one (pitch, yaw, roll) tuple at time `t` (seconds). Returns the
    /// EMA-filtered angles, matching `AngularTracker.update`.
    pub fn update_angles(&mut self, t: f64, angles: [f32; 3]) -> [f32; 3] {
        if !t.is_finite() || angles.iter().any(|a| !a.is_finite()) {
            return self.ema;
        }
        let angles = [
            sanitize(angles[0]),
            sanitize(angles[1]),
            sanitize(angles[2]),
        ];
        if !self.ready {
            self.ema = angles;
            self.omega = [0.0; 3];
            self.prev = Some((t, angles));
            self.last_t = t;
            self.ready = true;
            return self.ema;
        }
        for axis in 0..3 {
            self.ema[axis] = self.alpha * angles[axis] + (1.0 - self.alpha) * self.ema[axis];
        }
        if let Some((prev_t, prev_a)) = self.prev {
            let dt = (t - prev_t).max(1.0e-3) as f32;
            for axis in 0..3 {
                self.omega[axis] = self.omega_alpha * (angles[axis] - prev_a[axis]) / dt
                    + (1.0 - self.omega_alpha) * self.omega[axis];
            }
        }
        self.prev = Some((t, angles));
        self.last_t = t;
        self.ema
    }

    /// Reference `AngularTracker.predict(dt)` with horizon-saturated `dt`.
    pub fn predict_dt_angles(&self, dt: f32) -> [f32; 3] {
        if !self.ready {
            return [0.0; 3];
        }
        let d = smooth_clamp(dt, self.horizon_s);
        [
            sanitize(self.ema[0] + self.omega[0] * d),
            sanitize(self.ema[1] + self.omega[1] * d),
            sanitize(self.ema[2] + self.omega[2] * d),
        ]
    }

    /// Predicted pitch/yaw/roll at absolute render time `now` (seconds).
    pub fn predict_at_angles(&self, now: f64) -> [f32; 3] {
        if !self.ready || !now.is_finite() {
            return [0.0; 3];
        }
        let dt = (now - self.last_t) as f32;
        self.predict_dt_angles(dt)
    }

    /// EMA-filtered angles at the last update.
    pub fn filtered(&self) -> [f32; 3] {
        self.ema
    }

    /// Angular velocity estimate (deg/s) per axis.
    pub fn omega(&self) -> [f32; 3] {
        self.omega
    }

    fn lead_s(&self, speed: f32) -> f32 {
        let cfg = PredictCfg {
            lead_min_ms: self.lead_min_ms,
            lead_max_ms: self.lead_max_ms,
            lead_speed_ref: self.lead_speed_ref,
            horizon_s: self.horizon_s,
            ..PredictCfg::default()
        };
        adaptive_lead_s(&cfg, speed)
    }

    fn snapshot2(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos = [sanitize(self.ema[0]), sanitize(self.ema[1])];
        let vel = [sanitize(self.omega[0]), sanitize(self.omega[1])];
        let speed = sanitize(hypot2(vel[0], vel[1]));
        let lead_s = self.lead_s(speed);
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown: self.predict_at(self.last_t + lead_s as f64),
        }
    }

    /// Reset the 3-angle tracker.
    pub fn reset_angles(&mut self) {
        self.ema = [0.0; 3];
        self.omega = [0.0; 3];
        self.prev = None;
        self.last_t = 0.0;
        self.ready = false;
    }
}

impl Default for AnglePredictor {
    fn default() -> AnglePredictor {
        AnglePredictor::new(&PredictCfg::for_kind(crate::AlgKind::Angle))
    }
}

impl Predictor for AnglePredictor {
    /// 2D adapter: feeds the first two angles (x = pitch, y = yaw), keeping
    /// roll at 0 during updates.
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot2();
        }
        self.update_angles(t, [y[0], y[1], 0.0]);
        self.snapshot2()
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let a = self.predict_at_angles(now);
        [sanitize(a[0]), sanitize(a[1])]
    }

    fn reset(&mut self) {
        self.reset_angles();
    }

    fn name(&self) -> &'static str {
        "Angle"
    }
}
