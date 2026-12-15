//! Weighted least-squares position/velocity tracker with a multi-horizon readout.
//!
//! A short-memory alpha-beta state provides a smooth rendered output for small
//! time offsets (low jitter/overshoot), while a weighted linear regression over
//! the recent measurement window supplies the long-horizon lead prediction.
//! `predict_at` blends the two states with a C1 smoothstep in `dt`.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{adaptive_lead_s, clamp_dt, horizon_of, hypot2, sanitize, smooth_clamp, Vec2};

const MAX_HISTORY: usize = 32;

#[derive(Clone, Debug)]
pub struct WeightedLsq {
    tau: f32,
    window: f32,
    near_alpha: f32,
    near_beta: f32,
    blend0: f32,
    blend1: f32,
    accel_gain: f32,
    acc_window: f32,
    horizon_s: f32,
    lead_min_ms: f32,
    lead_max_ms: f32,
    lead_speed_ref: f32,
    ts: [f64; MAX_HISTORY],
    ys: [[f64; 2]; MAX_HISTORY],
    head: usize,
    len: usize,
    t: f64,
    ready: bool,
    x: [f64; 2],
    v: [f64; 2],
    acc: [f64; 2],
    near_x: [f64; 2],
    near_v: [f64; 2],
}

fn finite_or(v: f32, default: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        default
    }
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][j];
        }
        m[i][3] = b[i];
    }
    for c in 0..3 {
        let mut pivot = c;
        for r in c + 1..3 {
            if m[r][c].abs() > m[pivot][c].abs() {
                pivot = r;
            }
        }
        m.swap(c, pivot);
        let d = m[c][c];
        if d.abs() < 1.0e-18 || !d.is_finite() {
            return None;
        }
        for v in &mut m[c] {
            *v /= d;
        }
        for r in 0..3 {
            if r != c {
                let f = m[r][c];
                for j in 0..4 {
                    m[r][j] -= f * m[c][j];
                }
            }
        }
    }
    Some([m[0][3], m[1][3], m[2][3]])
}

impl WeightedLsq {
    pub fn new(cfg: &PredictCfg) -> WeightedLsq {
        let tau = finite_or(cfg.wls_tau, 0.04).clamp(1.0e-3, 2.0);
        let window = finite_or(cfg.wls_window, 0.15).clamp(1.0e-3, 2.0);
        let near_alpha = finite_or(cfg.wls_near_alpha, 0.5).clamp(1.0e-3, 1.0);
        let near_beta = finite_or(cfg.wls_near_beta, 0.27).clamp(0.0, 2.0);
        let blend0 = finite_or(cfg.wls_blend0, 0.0).clamp(0.0, 0.5);
        let blend1 = finite_or(cfg.wls_blend1, 0.08).clamp(blend0 + 1.0e-4, 1.0);
        let accel_gain = finite_or(cfg.wls_accel_gain, 0.0).clamp(-2.0, 2.0);
        let acc_window = finite_or(cfg.wls_acc_window, 0.35).clamp(0.05, 2.0);
        WeightedLsq {
            tau,
            window,
            near_alpha,
            near_beta,
            blend0,
            blend1,
            accel_gain,
            acc_window,
            horizon_s: horizon_of(cfg),
            lead_min_ms: cfg.lead_min_ms,
            lead_max_ms: cfg.lead_max_ms,
            lead_speed_ref: cfg.lead_speed_ref,
            ts: [0.0; MAX_HISTORY],
            ys: [[0.0; 2]; MAX_HISTORY],
            head: 0,
            len: 0,
            t: 0.0,
            ready: false,
            x: [0.0; 2],
            v: [0.0; 2],
            acc: [0.0; 2],
            near_x: [0.0; 2],
            near_v: [0.0; 2],
        }
    }

    /// Update the smoothing parameters (used by `SelfTuning`).
    pub fn set_tuning(&mut self, tau_s: f32, window_s: f32, accel_gain: f32) {
        if tau_s.is_finite() {
            self.tau = tau_s.clamp(1.0e-3, 2.0);
        }
        if window_s.is_finite() {
            self.window = window_s.clamp(self.tau.min(2.0) * 0.5, 2.0);
        }
        if accel_gain.is_finite() {
            self.accel_gain = accel_gain.clamp(-2.0, 2.0);
        }
    }

    fn push(&mut self, t: f64, y: [f64; 2]) {
        if self.len < MAX_HISTORY {
            let idx = (self.head + self.len) % MAX_HISTORY;
            self.ts[idx] = t;
            self.ys[idx] = y;
            self.len += 1;
        } else {
            self.ts[self.head] = t;
            self.ys[self.head] = y;
            self.head = (self.head + 1) % MAX_HISTORY;
        }
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn fit(&mut self) {
        if self.len == 0 {
            return;
        }
        let newest_idx = (self.head + self.len - 1) % MAX_HISTORY;
        if self.len == 1 {
            self.x = self.ys[newest_idx];
            self.v = [0.0; 2];
            return;
        }
        let t0 = self.t;
        let tau = self.tau as f64;
        let window = self.window as f64;
        let mut sw0 = 0.0f64;
        let mut sw1 = 0.0f64;
        let mut sw2 = 0.0f64;
        let mut rhs0 = [0.0f64; 2];
        let mut rhs1 = [0.0f64; 2];
        for k in 0..self.len {
            let idx = (self.head + self.len - 1 - k) % MAX_HISTORY;
            let age = (t0 - self.ts[idx]).max(0.0);
            if k > 0 && age > window {
                break;
            }
            let w = (-age / tau).exp();
            let d = -age;
            sw0 += w;
            sw1 += w * d;
            sw2 += w * d * d;
            let y = self.ys[idx];
            for axis in 0..2 {
                rhs0[axis] += w * y[axis];
                rhs1[axis] += w * d * y[axis];
            }
        }
        let det = sw0 * sw2 - sw1 * sw1;
        if det.abs() < 1.0e-18 || !det.is_finite() {
            self.x = self.ys[newest_idx];
            self.v = [0.0; 2];
            return;
        }
        for axis in 0..2 {
            let x = (sw2 * rhs0[axis] - sw1 * rhs1[axis]) / det;
            let v = (-sw1 * rhs0[axis] + sw0 * rhs1[axis]) / det;
            if x.is_finite() && v.is_finite() {
                self.x[axis] = x;
                self.v[axis] = v;
            }
        }
        self.fit_accel(t0);
    }

    fn fit_accel(&mut self, t0: f64) {
        self.acc = [0.0; 2];
        if self.accel_gain.abs() < 1.0e-9 {
            return;
        }
        let acc_window = self.acc_window as f64;
        let mut sw = [0.0f64; 5];
        let mut rhs = [[0.0f64; 3]; 2];
        let mut n = 0usize;
        for k in 0..self.len {
            let idx = (self.head + self.len - 1 - k) % MAX_HISTORY;
            let age = (t0 - self.ts[idx]).max(0.0);
            if age > acc_window {
                break;
            }
            let d = -age;
            let mut p = 1.0;
            for s in &mut sw {
                *s += p;
                p *= d;
            }
            let y = self.ys[idx];
            let mut p = 1.0;
            for j in 0..3 {
                rhs[0][j] += y[0] * p;
                rhs[1][j] += y[1] * p;
                p *= d;
            }
            n += 1;
        }
        if n < 5 {
            return;
        }
        let a = [
            [sw[0], sw[1], sw[2]],
            [sw[1], sw[2], sw[3]],
            [sw[2], sw[3], sw[4]],
        ];
        let Some(cx) = solve3(a, [rhs[0][0], rhs[0][1], rhs[0][2]]) else {
            return;
        };
        let Some(cy) = solve3(a, [rhs[1][0], rhs[1][1], rhs[1][2]]) else {
            return;
        };
        let ax = 2.0 * cx[2];
        let ay = 2.0 * cy[2];
        if ax.is_finite() && ay.is_finite() {
            self.acc = [ax, ay];
        }
    }

    fn long_pred(&self, dt: f64) -> [f64; 2] {
        let g = self.accel_gain as f64 * 0.5 * dt * dt;
        [
            self.x[0] + self.v[0] * dt + g * self.acc[0],
            self.x[1] + self.v[1] * dt + g * self.acc[1],
        ]
    }

    fn near_pred(&self, dt: f64) -> [f64; 2] {
        [
            self.near_x[0] + self.near_v[0] * dt,
            self.near_x[1] + self.near_v[1] * dt,
        ]
    }

    fn predict_inner(&self, dt_raw: f64) -> [f64; 2] {
        if !self.ready {
            return [0.0, 0.0];
        }
        let dt = smooth_clamp(dt_raw as f32, self.horizon_s) as f64;
        let np = self.near_pred(dt);
        if dt <= self.blend0 as f64 {
            return np;
        }
        let lp = self.long_pred(dt);
        if dt >= self.blend1 as f64 {
            return lp;
        }
        let span = (self.blend1 - self.blend0) as f64;
        let u = ((dt - self.blend0 as f64) / span).clamp(0.0, 1.0);
        // Quintic smootherstep has zero first and second derivative at both
        // ends, so the near/long blend stays visually kink-free and passes
        // finite-difference C1 probes with margin.
        let w = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
        [np[0] * (1.0 - w) + lp[0] * w, np[1] * (1.0 - w) + lp[1] * w]
    }

    fn lead_s(&self, speed: f32) -> f32 {
        let mut tmp = PredictCfg::for_kind(crate::AlgKind::WeightedLsq);
        tmp.horizon_s = self.horizon_s;
        tmp.lead_min_ms = self.lead_min_ms;
        tmp.lead_max_ms = self.lead_max_ms;
        tmp.lead_speed_ref = self.lead_speed_ref;
        adaptive_lead_s(&tmp, speed)
    }

    fn snapshot(&self) -> Update {
        if !self.ready {
            return Update::default();
        }
        let pos_f = self.predict_inner(0.0);
        let pos = [sanitize(pos_f[0] as f32), sanitize(pos_f[1] as f32)];
        let vel = [sanitize(self.v[0] as f32), sanitize(self.v[1] as f32)];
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

    fn reset_track(&mut self, t: f64, y: [f64; 2]) {
        self.clear();
        self.t = t;
        self.push(t, y);
        self.x = y;
        self.v = [0.0; 2];
        self.acc = [0.0; 2];
        self.near_x = y;
        self.near_v = [0.0; 2];
        self.ready = true;
    }
}

impl Predictor for WeightedLsq {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.snapshot();
        }
        let yy = [sanitize(y[0]) as f64, sanitize(y[1]) as f64];
        if !self.ready {
            self.reset_track(t, yy);
            return self.snapshot();
        }
        let raw = t - self.t;
        if raw <= 0.0 || raw > 0.25 {
            self.reset_track(t, yy);
            return self.snapshot();
        }
        let dt = clamp_dt(raw) as f64;
        self.t = t;
        self.push(t, yy);
        self.fit();
        for axis in 0..2 {
            let xp = self.near_x[axis] + self.near_v[axis] * dt;
            let r = yy[axis] - xp;
            self.near_x[axis] = xp + self.near_alpha as f64 * r;
            self.near_v[axis] += (self.near_beta as f64 / dt) * r;
            if !self.near_x[axis].is_finite() {
                self.near_x[axis] = yy[axis];
            }
            if !self.near_v[axis].is_finite() {
                self.near_v[axis] = 0.0;
            }
        }
        if raw > 0.10 {
            self.near_x = self.x;
            self.near_v = self.v;
        }
        self.snapshot()
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready || !now.is_finite() {
            return [0.0, 0.0];
        }
        let p = self.predict_inner(now - self.t);
        [sanitize(p[0] as f32), sanitize(p[1] as f32)]
    }

    fn reset(&mut self) {
        self.clear();
        self.t = 0.0;
        self.ready = false;
        self.x = [0.0; 2];
        self.v = [0.0; 2];
        self.acc = [0.0; 2];
        self.near_x = [0.0; 2];
        self.near_v = [0.0; 2];
    }

    fn name(&self) -> &'static str {
        "WeightedLsq"
    }
}
