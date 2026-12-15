//! Exact Rust port of the v8 Python reference (`reference/v8_predictor_reference.py`).
//!
//! * [`V8Kalman`] ports `AdaptiveKalman` (lines 708-747) using `f64` internal
//!   state and matrix arithmetic so the trajectory matches the Python/numpy
//!   reference within 1e-9 (see `tests/v8_equiv.rs`).
//! * [`PinnedMarker`] ports `PinnedMarker` (lines 749-790), including its
//!   one-euro-ish smoothing, lead gating, cap and reversal damping.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{f32_as_f64, sanitize, Vec2};

/// Output of one raw `AdaptiveKalman.update` call (v8 units).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V8Raw {
    pub speed: f64,
    pub vx: f64,
    pub vy: f64,
}

/// Port of `AdaptiveKalman`.
///
/// State layout differs from the numpy reference only in memory order:
/// Python keeps `x[state, axis]` as a 3x3 matrix, this port keeps the first two
/// axes as `x[state][axis]` with `axis in {0, 1}`, and keeps the shared 3x3
/// covariance `p`. The third (depth) axis is independent in the reference, so
/// dropping it does not change x/y results.
#[derive(Clone, Debug)]
pub struct V8Kalman {
    x: [[f64; 2]; 3],
    p: [[f64; 3]; 3],
    q: f64,
    t: f64,
    ready: bool,
    r: f64,
    q0: f64,
    kf_scale: f64,
    horizon_s: f64,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
}

impl V8Kalman {
    pub fn new(cfg: &PredictCfg) -> V8Kalman {
        let r = if cfg.v8_r.is_finite() && cfg.v8_r > 0.0 {
            f32_as_f64(cfg.v8_r)
        } else {
            0.5
        };
        let q0 = if cfg.v8_q0.is_finite() && cfg.v8_q0 >= 0.0 {
            f32_as_f64(cfg.v8_q0)
        } else {
            2.0e6
        };
        let kf_scale = if cfg.v8_kf_scale.is_finite() && cfg.v8_kf_scale > 0.0 {
            f32_as_f64(cfg.v8_kf_scale)
        } else {
            12.0
        };
        let horizon_s = if cfg.horizon_s.is_finite() {
            f32_as_f64(cfg.horizon_s.clamp(0.0, 2.0))
        } else {
            0.4
        };
        let mut k = V8Kalman {
            x: [[0.0; 2]; 3],
            p: identity3(),
            q: q0,
            t: 0.0,
            ready: false,
            r,
            q0,
            kf_scale,
            horizon_s,
            lead_min_ms: cfg.lead_min_ms,
            lead_max_ms: cfg.lead_max_ms,
            lead_speed_ref: cfg.lead_speed_ref,
        };
        k.reset_state();
        k
    }

    fn reset_state(&mut self) {
        self.x = [[0.0; 2]; 3];
        self.p = identity3();
        self.q = self.q0;
        self.t = 0.0;
        self.ready = false;
    }

    /// Exact port of `AdaptiveKalman.update` for one 2D measurement.
    pub fn step_f64(&mut self, now: f64, z: [f64; 2]) -> V8Raw {
        if !now.is_finite() || !z[0].is_finite() || !z[1].is_finite() {
            return V8Raw::default();
        }
        if !self.ready {
            self.x = [[0.0; 2]; 3];
            self.x[0] = z;
            self.p = [[self.r, 0.0, 0.0], [0.0, 1.0e5, 0.0], [0.0, 0.0, 1.0e7]];
            self.t = now;
            self.ready = true;
            return V8Raw::default();
        }
        let dt = (now - self.t).clamp(1.0e-3, 0.25);
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt3 * dt;
        let dt5 = dt4 * dt;

        // F = [[1, dt, .5*dt^2], [0, 1, dt], [0, 0, 1]]
        let f = [[1.0, dt, 0.5 * dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]];
        // Q = q * [[dt^5/20, dt^4/8, dt^3/6], [dt^4/8, dt^3/3, dt^2/2], [dt^3/6, dt^2/2, dt]]
        let q = self.q;
        let qm = [
            [q * (dt5 / 20.0), q * (dt4 / 8.0), q * (dt3 / 6.0)],
            [q * (dt4 / 8.0), q * (dt3 / 3.0), q * (dt2 / 2.0)],
            [q * (dt3 / 6.0), q * (dt2 / 2.0), q * dt],
        ];

        // x = F @ x
        let mut x_new = [[0.0; 2]; 3];
        for (i, row) in x_new.iter_mut().enumerate() {
            for (axis, cell) in row.iter_mut().enumerate() {
                *cell = f[i][0] * self.x[0][axis]
                    + f[i][1] * self.x[1][axis]
                    + f[i][2] * self.x[2][axis];
            }
        }
        self.x = x_new;

        // P = F @ P @ F.T + Q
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

        // x = x + outer(K, z - x[0])
        let pred0 = [self.x[0][0], self.x[0][1]];
        let diff = [z[0] - pred0[0], z[1] - pred0[1]];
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

        self.t = now;
        let vx = self.x[1][0] / 30.0;
        let vy = self.x[1][1] / 30.0;
        let speed = vx.hypot(vy);
        self.q = self.q0 * (0.25 + 3.75 * (speed / self.kf_scale).min(1.0));
        V8Raw { speed, vx, vy }
    }

    /// Exact port of `AdaptiveKalman.predict_dt` (position x/y only).
    pub fn predict_dt_f64(&self, sec: f64) -> [f64; 2] {
        if !self.ready || !sec.is_finite() {
            return [0.0, 0.0];
        }
        let v = [self.x[1][0], self.x[1][1]];
        let mut g = ((v[0].hypot(v[1]) - 25.0) / 60.0).clamp(0.0, 1.0);
        g = g * g * (3.0 - 2.0 * g);
        let dt = sec.clamp(0.0, self.horizon_s);
        [
            self.x[0][0] + g * (v[0] * dt + 0.5 * 0.6 * self.x[2][0] * dt * dt),
            self.x[0][1] + g * (v[1] * dt + 0.5 * 0.6 * self.x[2][1] * dt * dt),
        ]
    }

    /// Raw internal state `[state][axis]` (state = pos, vel, acc).
    pub fn state_f64(&self) -> [[f64; 2]; 3] {
        self.x
    }

    /// Raw internal covariance.
    pub fn covariance_f64(&self) -> [[f64; 3]; 3] {
        self.p
    }

    /// Current adaptive process-noise scalar `q`.
    pub fn q_f64(&self) -> f64 {
        self.q
    }

    /// Timestamp of the last accepted measurement.
    pub fn last_t_f64(&self) -> f64 {
        self.t
    }

    /// Whether at least one measurement has been consumed.
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    fn make_update(&self, raw: V8Raw) -> Update {
        let pos = [sanitize(self.x[0][0] as f32), sanitize(self.x[0][1] as f32)];
        let vel = [sanitize(raw.vx as f32), sanitize(raw.vy as f32)];
        let speed = sanitize(raw.speed as f32);
        let lead_s = adaptive_lead_s_from(
            speed,
            self.lead_min_ms,
            self.lead_max_ms,
            self.lead_speed_ref,
            self.horizon_s as f32,
        );
        let shown = if self.ready {
            self.predict_at(self.t + lead_s as f64)
        } else {
            pos
        };
        Update {
            pos,
            vel,
            speed,
            lead_s,
            shown,
        }
    }
}

impl Default for V8Kalman {
    fn default() -> V8Kalman {
        V8Kalman::new(&PredictCfg::default())
    }
}

impl Predictor for V8Kalman {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.make_update(V8Raw::default());
        }
        let raw = self.step_f64(t, [y[0] as f64, y[1] as f64]);
        self.make_update(raw)
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let p = self.predict_dt_f64(now - self.t);
        [sanitize(p[0] as f32), sanitize(p[1] as f32)]
    }

    fn reset(&mut self) {
        self.reset_state();
    }

    fn name(&self) -> &'static str {
        "V8"
    }
}

/// Port of the v8 `PinnedMarker` smoother (reference lines 749-790).
#[derive(Clone, Debug)]
pub struct PinnedMarker {
    x: Option<[f64; 2]>,
    t: f64,
    shown: [f64; 2],
    moving_t: f64,
    still_t: f64,
    lead: [f64; 2],
    prev_vel: [f64; 2],
    locked: bool,
    /// Mirrors `PinnedMarker.lead_on` (key E in v8); default true.
    pub lead_on: bool,
    pub lead_s: f64,
    pub lead_cap: f64,
    pub lead_ema_tau: f64,
}

impl PinnedMarker {
    pub fn new() -> PinnedMarker {
        PinnedMarker {
            x: None,
            t: 0.0,
            shown: [0.0; 2],
            moving_t: 0.0,
            still_t: 0.0,
            lead: [0.0; 2],
            prev_vel: [0.0; 2],
            locked: false,
            lead_on: true,
            lead_s: 0.045,
            lead_cap: 0.08,
            lead_ema_tau: 0.08,
        }
    }

    pub fn reset(&mut self) {
        *self = PinnedMarker::new();
    }

    pub fn x(&self) -> Option<[f64; 2]> {
        self.x
    }

    pub fn shown(&self) -> [f64; 2] {
        self.shown
    }

    pub fn lead(&self) -> [f64; 2] {
        self.lead
    }

    pub fn locked(&self) -> bool {
        self.locked
    }

    pub fn moving_t(&self) -> f64 {
        self.moving_t
    }

    pub fn still_t(&self) -> f64 {
        self.still_t
    }

    #[inline]
    fn smoothstep(x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// Feed one measurement and return the shown (smoothed + lead) position.
    ///
    /// `m` = measured position, `v` = velocity (v8 state units, px/s as
    /// returned by `AdaptiveKalman` raw velocity), `now` = timestamp (s),
    /// `acc` = optional acceleration, `fw` = face width in pixels.
    pub fn update(
        &mut self,
        m: [f64; 2],
        v: [f64; 2],
        now: f64,
        acc: Option<[f64; 2]>,
        fw: f64,
    ) -> [f64; 2] {
        let m = [
            if m[0].is_finite() { m[0] } else { 0.0 },
            if m[1].is_finite() { m[1] } else { 0.0 },
        ];
        let v = [
            if v[0].is_finite() { v[0] } else { 0.0 },
            if v[1].is_finite() { v[1] } else { 0.0 },
        ];
        let a = match acc {
            Some(a) => [
                if a[0].is_finite() { a[0] } else { 0.0 },
                if a[1].is_finite() { a[1] } else { 0.0 },
            ],
            None => [0.0, 0.0],
        };
        let _ = a; // reference accepts acc but does not use it in the lead math
        let now = if now.is_finite() { now } else { 0.0 };
        let fw = if fw.is_finite() { fw.max(40.0) } else { 150.0 };
        let k = fw / 200.0;

        if self.x.is_none() {
            self.x = Some(m);
            self.t = now;
            self.shown = m;
            self.prev_vel = v;
            return m;
        }
        let dt = (now - self.t).max(1.0e-3);
        self.t = now;
        let sp = v[0].hypot(v[1]);
        let spn = sp / k;
        let cut = 3.5 + 0.025 * spn;
        let tau = 1.0 / (2.0 * std::f64::consts::PI * cut);
        let alpha = 1.0 / (1.0 + tau / dt);
        if let Some(x) = self.x.as_mut() {
            x[0] += alpha * (m[0] - x[0]);
            x[1] += alpha * (m[1] - x[1]);
        }
        if spn > 22.0 {
            self.moving_t += dt;
            self.still_t = 0.0;
        } else {
            self.still_t += dt;
            self.moving_t = (self.moving_t - dt * 0.5).max(0.0);
        }
        self.locked = self.still_t > 1.0 && spn < 8.0;
        let mut lead = [0.0, 0.0];
        if self.lead_on && self.moving_t > 0.4 && !self.locked {
            let strength =
                Self::smoothstep((spn - 30.0) / 100.0) * Self::smoothstep(self.moving_t / 1.0);
            lead = [strength * v[0] * self.lead_s, strength * v[1] * self.lead_s];
            let n = lead[0].hypot(lead[1]);
            let cap = self.lead_cap * fw;
            if n > cap {
                let s = cap / n;
                lead[0] *= s;
                lead[1] *= s;
            }
            let dv = [v[0] - self.prev_vel[0], v[1] - self.prev_vel[1]];
            if sp > 1.0e-6 && v[0] * dv[0] + v[1] * dv[1] < 0.0 {
                lead[0] *= 0.25;
                lead[1] *= 0.25;
            }
        }
        self.prev_vel = v;
        let beta = 1.0 - (-dt / self.lead_ema_tau).exp();
        self.lead[0] += beta * (lead[0] - self.lead[0]);
        self.lead[1] += beta * (lead[1] - self.lead[1]);
        let x = self.x.unwrap_or(m);
        self.shown = [x[0] + self.lead[0], x[1] + self.lead[1]];
        [finite_f64(self.shown[0]), finite_f64(self.shown[1])]
    }
}

#[inline]
fn finite_f64(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(-1.0e12, 1.0e12)
    } else {
        0.0
    }
}

impl Default for PinnedMarker {
    fn default() -> PinnedMarker {
        PinnedMarker::new()
    }
}

fn adaptive_lead_s_from(
    speed: f32,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
    horizon_s: f32,
) -> f32 {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    let ref_speed = if lead_speed_ref.is_finite() && lead_speed_ref > 1.0e-3 {
        lead_speed_ref
    } else {
        1.0
    };
    let ts = (speed / ref_speed).clamp(0.0, 1.0);
    let min_ms = if lead_min_ms.is_finite() {
        lead_min_ms.max(0.0)
    } else {
        0.0
    };
    let max_ms = if lead_max_ms.is_finite() {
        lead_max_ms.max(min_ms)
    } else {
        min_ms
    };
    let horizon = if horizon_s.is_finite() {
        horizon_s.max(0.0)
    } else {
        0.0
    };
    ((min_ms + ts * (max_ms - min_ms)) * 1.0e-3).clamp(0.0, horizon)
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn transpose3(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[j][i];
        }
    }
    out
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}
