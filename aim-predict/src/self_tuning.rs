//! Online self-tuning wrapper around a tunable predictor.
//!
//! Per update it estimates the measurement noise sigma from a robust EWMA of
//! normalized second-difference residuals (clipped to `3.5 * sigma`), and the
//! motion activity from the magnitude of a quadratic-fit acceleration over a
//! short measurement window (smoothed with an EWMA). `(sigma, activity)` is
//! mapped to bounded inner smoothing parameters through three activity levels
//! and two noise levels with hysteresis and a minimum dwell time, so the
//! parameters do not oscillate. Track loss (`dt > 0.25 s` or a large
//! measurement jump) triggers a smooth reset to the new measurement.

use crate::config::PredictCfg;
use crate::predictor::{Predictor, Update};
use crate::util::{sanitize, Vec2};
use crate::weighted_lsq::WeightedLsq;

const ACT_HISTORY: usize = 64;

/// Inner predictors that accept bounded smoothing parameters.
pub trait TunablePredictor: Predictor {
    fn apply_tuning(&mut self, tau_s: f32, window_s: f32, accel_gain: f32);
}

impl TunablePredictor for WeightedLsq {
    fn apply_tuning(&mut self, tau_s: f32, window_s: f32, accel_gain: f32) {
        self.set_tuning(tau_s, window_s, accel_gain);
    }
}

#[derive(Clone, Debug)]
pub struct SelfTuning<P: TunablePredictor = WeightedLsq> {
    inner: P,
    t: f64,
    ready: bool,
    last_update: Update,
    prev2: Option<(f64, [f64; 2])>,
    prev1: Option<(f64, [f64; 2])>,
    act_ts: [f64; ACT_HISTORY],
    act_ys: [[f64; 2]; ACT_HISTORY],
    act_head: usize,
    act_len: usize,
    sigma: f32,
    activity: f32,
    activity_ms: f32,
    level: u8,
    noise_level: u8,
    last_switch_t: f64,
    tau_min: f32,
    tau_max: f32,
    win_min: f32,
    win_max: f32,
    sigma_init: f32,
    sigma_min: f32,
    sigma_max: f32,
    sigma_tau: f32,
    act_tau: f32,
    act_window: f32,
    act_lo: f32,
    act_hi: f32,
    hyst: f32,
    dwell: f32,
    noise_hi: f32,
    noise_mult: f32,
    switches: u32,
    last_tau: f32,
    last_win: f32,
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

impl<P: TunablePredictor> SelfTuning<P> {
    pub fn new(inner: P, cfg: &PredictCfg) -> SelfTuning<P> {
        let tau_min = finite_or(cfg.st_tau_min, 0.032).clamp(1.0e-3, 2.0);
        let tau_max = finite_or(cfg.st_tau_max, 0.10).clamp(tau_min, 2.0);
        let win_min = finite_or(cfg.st_win_min, 0.06).clamp(1.0e-3, 2.0);
        let win_max = finite_or(cfg.st_win_max, 0.32).clamp(win_min, 2.0);
        let sigma_init = finite_or(cfg.st_sigma_init, 1.0).clamp(0.05, 50.0);
        let sigma_min = finite_or(cfg.st_sigma_min, 0.05).clamp(0.01, 50.0);
        let sigma_max = finite_or(cfg.st_sigma_max, 10.0).clamp(sigma_min, 80.0);
        let mut st = SelfTuning {
            inner,
            t: 0.0,
            ready: false,
            last_update: Update::default(),
            prev2: None,
            prev1: None,
            act_ts: [0.0; ACT_HISTORY],
            act_ys: [[0.0; 2]; ACT_HISTORY],
            act_head: 0,
            act_len: 0,
            sigma: sigma_init.clamp(sigma_min, sigma_max),
            activity: 0.0,
            activity_ms: 0.0,
            level: 0,
            noise_level: 0,
            last_switch_t: f64::NEG_INFINITY,
            tau_min,
            tau_max,
            win_min,
            win_max,
            sigma_init,
            sigma_min,
            sigma_max,
            sigma_tau: finite_or(cfg.st_sigma_tau, 0.15).clamp(1.0e-3, 5.0),
            act_tau: finite_or(cfg.st_act_tau, 0.15).clamp(1.0e-3, 5.0),
            act_window: finite_or(cfg.st_act_window, 0.35).clamp(0.05, 2.0),
            act_lo: finite_or(cfg.st_act_lo, 180.0).max(0.0),
            act_hi: finite_or(cfg.st_act_hi, 320.0).max(0.0),
            hyst: finite_or(cfg.st_hyst, 0.15).clamp(0.0, 0.9),
            dwell: finite_or(cfg.st_dwell_s, 0.08).clamp(0.0, 5.0),
            noise_hi: finite_or(cfg.st_noise_hi, 2.0).clamp(0.05, 50.0),
            noise_mult: finite_or(cfg.st_noise_mult, 1.4).clamp(0.25, 4.0),
            switches: 0,
            last_tau: 0.0,
            last_win: 0.0,
        };
        st.apply_params();
        st
    }

    #[doc(hidden)]
    pub fn debug_state(&self) -> (u8, u8, f32, f32, f32, f32, u32) {
        (
            self.level,
            self.noise_level,
            self.activity,
            self.sigma,
            self.last_tau,
            self.last_win,
            self.switches,
        )
    }

    fn apply_params(&mut self) {
        let mult = if self.noise_level > 0 {
            self.noise_mult
        } else {
            1.0
        };
        let (base_tau, base_win) = match self.level {
            0 => (0.08f32, 0.22f32),
            1 => (0.05f32, 0.18f32),
            _ => (0.04f32, 0.12f32),
        };
        let tau = (base_tau * mult).clamp(self.tau_min, self.tau_max);
        let win = (base_win * mult).clamp(self.win_min, self.win_max);
        let win = win.max(tau * 0.5);
        let accel_gain = 0.0f32;
        self.last_tau = tau;
        self.last_win = win;
        self.inner.apply_tuning(tau, win, accel_gain);
    }

    fn push_act(&mut self, t: f64, y: [f64; 2]) {
        if self.act_len < ACT_HISTORY {
            let idx = (self.act_head + self.act_len) % ACT_HISTORY;
            self.act_ts[idx] = t;
            self.act_ys[idx] = y;
            self.act_len += 1;
        } else {
            self.act_ts[self.act_head] = t;
            self.act_ys[self.act_head] = y;
            self.act_head = (self.act_head + 1) % ACT_HISTORY;
        }
    }

    fn clear_act(&mut self) {
        self.act_head = 0;
        self.act_len = 0;
    }

    fn measure_activity(&self, t: f64) -> Option<f32> {
        let mut sw = [0.0f64; 5];
        let mut rhs = [[0.0f64; 3]; 2];
        let mut n = 0usize;
        for k in 0..self.act_len {
            let idx = (self.act_head + self.act_len - 1 - k) % ACT_HISTORY;
            let age = t - self.act_ts[idx];
            if age > self.act_window as f64 {
                break;
            }
            let d = -age.max(0.0);
            let mut p = 1.0;
            for s in &mut sw {
                *s += p;
                p *= d;
            }
            let y = self.act_ys[idx];
            let mut p = 1.0;
            for j in 0..3 {
                rhs[0][j] += y[0] * p;
                rhs[1][j] += y[1] * p;
                p *= d;
            }
            n += 1;
        }
        if n < 5 {
            return None;
        }
        let a = [
            [sw[0], sw[1], sw[2]],
            [sw[1], sw[2], sw[3]],
            [sw[2], sw[3], sw[4]],
        ];
        let cx = solve3(a, [rhs[0][0], rhs[0][1], rhs[0][2]])?;
        let cy = solve3(a, [rhs[1][0], rhs[1][1], rhs[1][2]])?;
        let ax = 2.0 * cx[2];
        let ay = 2.0 * cy[2];
        let mag = (ax * ax + ay * ay).sqrt();
        if mag.is_finite() {
            Some(mag.min(5000.0) as f32)
        } else {
            None
        }
    }

    fn update_noise(&mut self, t: f64, y: [f64; 2]) {
        let (Some((t2, y2)), Some((t1, y1))) = (self.prev2, self.prev1) else {
            return;
        };
        let dt1 = t1 - t2;
        let dt2 = t - t1;
        if dt1 <= 1.0e-4 || dt2 <= 1.0e-4 || dt2 >= 0.25 {
            return;
        }
        let r = dt2 / dt1;
        let factor = (1.0 + (1.0 + r) * (1.0 + r) + r * r).sqrt();
        let ex = (y[0] - (y1[0] + (y1[0] - y2[0]) * r)) / factor;
        let ey = (y[1] - (y1[1] + (y1[1] - y2[1]) * r)) / factor;
        let mag = ((ex * ex + ey * ey) * 0.5).sqrt();
        let clip = 3.5 * self.sigma as f64;
        let mag = mag.min(clip).max(0.05) as f32;
        let rate = (dt2 as f32 / self.sigma_tau).clamp(0.01, 0.5);
        self.sigma += rate * (mag - self.sigma);
        self.sigma = self.sigma.clamp(self.sigma_min, self.sigma_max);
    }

    fn update_levels(&mut self, t: f64) {
        let h = self.hyst;
        let new_level = match self.level {
            0 => {
                if self.activity > self.act_lo * (1.0 + h) {
                    1
                } else {
                    0
                }
            }
            1 => {
                if self.activity > self.act_hi * (1.0 + h) {
                    2
                } else if self.activity < self.act_lo * (1.0 - h) {
                    0
                } else {
                    1
                }
            }
            _ => {
                if self.activity < self.act_hi * (1.0 - h) {
                    1
                } else {
                    2
                }
            }
        };
        let new_noise = match self.noise_level {
            0 => {
                if self.sigma > self.noise_hi * (1.0 + h) {
                    1
                } else {
                    0
                }
            }
            _ => {
                if self.sigma < self.noise_hi * (1.0 - h) {
                    0
                } else {
                    1
                }
            }
        };
        let changed = new_level != self.level || new_noise != self.noise_level;
        if changed && (t - self.last_switch_t) >= self.dwell as f64 {
            self.level = new_level;
            self.noise_level = new_noise;
            self.last_switch_t = t;
            self.switches += 1;
            self.apply_params();
        }
    }

    fn track_reset(&mut self, t: f64, y: [f64; 2]) {
        self.inner.reset();
        self.sigma = self.sigma_init.clamp(self.sigma_min, self.sigma_max);
        self.activity = 0.0;
        self.activity_ms = 0.0;
        self.level = 0;
        self.noise_level = 0;
        self.last_switch_t = f64::NEG_INFINITY;
        self.apply_params();
        self.prev2 = None;
        self.prev1 = Some((t, y));
        self.clear_act();
        self.push_act(t, y);
        self.t = t;
        self.ready = true;
        self.last_update = self.inner.update(t, [y[0] as f32, y[1] as f32]);
    }
}

impl<P: TunablePredictor> Predictor for SelfTuning<P> {
    fn update(&mut self, t: f64, y: Vec2) -> Update {
        if !t.is_finite() || !y[0].is_finite() || !y[1].is_finite() {
            return self.last_update;
        }
        let yy = [sanitize(y[0]) as f64, sanitize(y[1]) as f64];
        if !self.ready {
            self.inner.reset();
            self.apply_params();
            self.sigma = self.sigma_init.clamp(self.sigma_min, self.sigma_max);
            self.activity = 0.0;
            self.activity_ms = 0.0;
            self.level = 0;
            self.noise_level = 0;
            self.last_switch_t = f64::NEG_INFINITY;
            self.t = t;
            self.ready = true;
            self.prev2 = None;
            self.prev1 = Some((t, yy));
            self.clear_act();
            self.push_act(t, yy);
            self.last_update = self.inner.update(t, y);
            return self.last_update;
        }
        let raw = t - self.t;
        if raw <= 0.0 {
            return self.last_update;
        }
        let jump_limit = (80.0 + 16.0 * self.sigma as f64).min(400.0);
        let jumped = self.prev1.is_some_and(|(_, py)| {
            ((yy[0] - py[0]).powi(2) + (yy[1] - py[1]).powi(2)).sqrt() > jump_limit
        });
        if raw > 0.25 || jumped {
            self.track_reset(t, yy);
            return self.last_update;
        }
        self.update_noise(t, yy);
        self.push_act(t, yy);
        if let Some(mag) = self.measure_activity(t) {
            let mag2 = mag * mag;
            let rate = (raw as f32 / self.act_tau).clamp(0.0005, 0.5);
            self.activity_ms += rate * (mag2 - self.activity_ms);
            self.activity_ms = self.activity_ms.clamp(0.0, 25.0e6);
            self.activity = self.activity_ms.sqrt();
        }
        let upd = self.inner.update(t, y);
        self.update_levels(t);
        self.prev2 = self.prev1;
        self.prev1 = Some((t, yy));
        self.t = t;
        self.last_update = upd;
        upd
    }

    fn predict_at(&self, now: f64) -> Vec2 {
        if !self.ready {
            return [0.0, 0.0];
        }
        self.inner.predict_at(now)
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.t = 0.0;
        self.ready = false;
        self.last_update = Update::default();
        self.prev2 = None;
        self.prev1 = None;
        self.clear_act();
        self.sigma = self.sigma_init.clamp(self.sigma_min, self.sigma_max);
        self.activity = 0.0;
        self.activity_ms = 0.0;
        self.level = 0;
        self.noise_level = 0;
        self.last_switch_t = f64::NEG_INFINITY;
        self.apply_params();
    }

    fn name(&self) -> &'static str {
        "SelfTuning"
    }
}
