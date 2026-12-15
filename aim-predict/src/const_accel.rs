//! Constant-acceleration 3-state Kalman filter with continuous-time prediction.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{adaptive_lead_s, clamp_dt, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

#[derive(Clone, Debug)]
pub struct ConstAccelKalman {
    x: [[f32; 2]; 3],
    p: [[f32; 3]; 3],
    q: f32,
    r: f32,
    accel_gain: f32,
    horizon_s: f32,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
    t: f64,
    ready: bool,
}

impl ConstAccelKalman {
    pub fn new(cfg: &PredictCfg) -> ConstAccelKalman {
        let q = if cfg.ca_q.is_finite() {
            cfg.ca_q.max(0.0)
        } else {
            200.0
        };
        let r = if cfg.ca_r.is_finite() && cfg.ca_r > 0.0 {
            cfg.ca_r
        } else {
            0.5
        };
        let accel_gain = if cfg.ca_accel_gain.is_finite() {
            cfg.ca_accel_gain.clamp(0.0, 1.0)
        } else {
            0.6
        };
        ConstAccelKalman {
            x: [[0.0; 2]; 3],
            p: identity3(),
            q,
            r,
            accel_gain,
            horizon_s: horizon_of(cfg),
            lead_min_ms: cfg.lead_min_ms,
            lead_max_ms: cfg.lead_max_ms,
            lead_speed_ref: cfg.lead_speed_ref,
            t: 0.0,
            ready: false,
        }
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

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos = [sanitize(self.x[0][0]), sanitize(self.x[0][1])];
        let vel = [sanitize(self.x[1][0]), sanitize(self.x[1][1])];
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

    /// Predicted displacement for a horizon `dt` (already clamped/saturated).
    fn displacement(&self, dt: f32) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        for (axis, cell) in out.iter_mut().enumerate() {
            let v = self.x[1][axis];
            let a = self.x[2][axis];
            *cell = v * dt + 0.5 * self.accel_gain * a * dt * dt;
        }
        out
    }
}

impl Predictor for ConstAccelKalman {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let y = [sanitize(y[0]), sanitize(y[1])];
        if !self.ready {
            self.x = [[0.0; 2]; 3];
            self.x[0] = y;
            self.p = [[self.r, 0.0, 0.0], [0.0, 1.0e3, 0.0], [0.0, 0.0, 1.0e5]];
            self.t = t;
            self.ready = true;
            return self.snapshot();
        }
        let dt = clamp_dt(t - self.t);
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt3 * dt;
        let dt5 = dt4 * dt;
        let f = [[1.0, dt, 0.5 * dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]];
        let q = self.q;
        let qm = [
            [q * (dt5 / 20.0), q * (dt4 / 8.0), q * (dt3 / 6.0)],
            [q * (dt4 / 8.0), q * (dt3 / 3.0), q * (dt2 / 2.0)],
            [q * (dt3 / 6.0), q * (dt2 / 2.0), q * dt],
        ];

        // x = F @ x
        let mut x_new = [[0.0f32; 2]; 3];
        for (i, row) in x_new.iter_mut().enumerate() {
            for (axis, cell) in row.iter_mut().enumerate() {
                *cell = f[i][0] * self.x[0][axis]
                    + f[i][1] * self.x[1][axis]
                    + f[i][2] * self.x[2][axis];
            }
        }
        self.x = x_new;

        // P = F @ P @ F^T + Q
        let fp = mat3_mul(&f, &self.p);
        let ft = transpose3(&f);
        let fpft = mat3_mul(&fp, &ft);
        for (i, row) in self.p.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = fpft[i][j] + qm[i][j];
            }
        }

        // K = P[:, 0] / (P[0, 0] + R)
        let denom = self.p[0][0] + self.r;
        let k = [
            self.p[0][0] / denom,
            self.p[1][0] / denom,
            self.p[2][0] / denom,
        ];

        // x = x + outer(K, y - x[0])
        let pred0 = [self.x[0][0], self.x[0][1]];
        let diff = [y[0] - pred0[0], y[1] - pred0[1]];
        for (i, row) in self.x.iter_mut().enumerate() {
            row[0] += k[i] * diff[0];
            row[1] += k[i] * diff[1];
        }

        // P = P - outer(K, P[0, :])
        let p_row0 = self.p[0];
        for (i, row) in self.p.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell -= k[i] * p_row0[j];
            }
        }
        self.t = t;
        self.snapshot()
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let dt = smooth_clamp((now - self.t) as f32, self.horizon_s);
        let d = self.displacement(dt);
        [sanitize(self.x[0][0] + d[0]), sanitize(self.x[0][1] + d[1])]
    }

    fn reset(&mut self) {
        self.x = [[0.0; 2]; 3];
        self.p = identity3();
        self.t = 0.0;
        self.ready = false;
    }

    fn name(&self) -> &'static str {
        "ConstAccel"
    }
}

fn identity3() -> [[f32; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn transpose3(a: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[j][i];
        }
    }
    out
}

fn mat3_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}
