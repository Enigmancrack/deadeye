//! Smoothed marker with lead prediction (v8 `PinnedMarker`, `_norm_T`).

use aim_vision::{homography_dlt, Mat3};
use std::f64::consts::PI;

/// v8 `PinnedMarker`.
#[derive(Clone, Debug)]
pub struct PinnedMarker {
    /// Enable velocity lead.
    pub lead_on: bool,
    /// Smoothed x/y position.
    pub x: Option<[f64; 2]>,
    /// Last update timestamp.
    pub t: Option<f64>,
    /// Output shown position (smoothed + lead).
    pub shown: Option<[f64; 2]>,
    /// Time accumulated while moving fast.
    pub moving_t: f64,
    /// Time accumulated while still.
    pub still_t: f64,
    /// Smoothed lead vector.
    pub lead: [f64; 2],
    /// Previous velocity for reversal detection.
    pub prev_vel: [f64; 2],
    /// Locked flag.
    pub locked: bool,
}

impl Default for PinnedMarker {
    fn default() -> Self {
        Self::new()
    }
}

impl PinnedMarker {
    /// Lead horizon in seconds.
    pub const LEAD_S: f64 = 0.045;
    /// Lead cap as fraction of frame width.
    pub const LEAD_CAP: f64 = 0.08;

    /// Fresh marker.
    pub fn new() -> Self {
        Self {
            lead_on: true,
            x: None,
            t: None,
            shown: None,
            moving_t: 0.0,
            still_t: 0.0,
            lead: [0.0, 0.0],
            prev_vel: [0.0, 0.0],
            locked: false,
        }
    }

    fn smoothstep(x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// Update with measured position `m` and velocity `v`.
    pub fn update(
        &mut self,
        m: [f64; 2],
        v: [f64; 2],
        now: f64,
        _acc: Option<[f64; 2]>,
        fw: f64,
    ) -> [f64; 2] {
        let fw = fw.max(40.0);
        let k = fw / 200.0;
        if self.x.is_none() {
            self.x = Some(m);
            self.t = Some(now);
            self.shown = Some(m);
            self.prev_vel = v;
            return m;
        }
        let prev_t = self.t.unwrap_or(now);
        let dt = (now - prev_t).max(1e-3);
        self.t = Some(now);
        let sp = (v[0] * v[0] + v[1] * v[1]).sqrt();
        let spn = sp / k;
        let cut = 3.5 + 0.025 * spn;
        let tau = 1.0 / (2.0 * PI * cut);
        let alpha = 1.0 / (1.0 + tau / dt);
        let mut x = self.x.unwrap_or(m);
        x[0] += alpha * (m[0] - x[0]);
        x[1] += alpha * (m[1] - x[1]);
        self.x = Some(x);
        if spn > 22.0 {
            self.moving_t += dt;
            self.still_t = 0.0;
        } else {
            self.still_t += dt;
            self.moving_t = (self.moving_t - dt * 0.5).max(0.0);
        }
        self.locked = self.still_t > 1.0 && spn < 8.0;
        let mut lead = [0.0f64; 2];
        if self.lead_on && self.moving_t > 0.4 && !self.locked {
            let strength =
                Self::smoothstep((spn - 30.0) / 100.0) * Self::smoothstep(self.moving_t / 1.0);
            lead[0] = strength * v[0] * Self::LEAD_S;
            lead[1] = strength * v[1] * Self::LEAD_S;
            let n = (lead[0] * lead[0] + lead[1] * lead[1]).sqrt();
            let cap = Self::LEAD_CAP * fw;
            if n > cap && n > 0.0 {
                lead[0] *= cap / n;
                lead[1] *= cap / n;
            }
        }
        let dv = [v[0] - self.prev_vel[0], v[1] - self.prev_vel[1]];
        if sp > 1e-6 && v[0] * dv[0] + v[1] * dv[1] < 0.0 {
            lead[0] *= 0.25;
            lead[1] *= 0.25;
        }
        self.prev_vel = v;
        let a = 1.0 - (-dt / 0.08).exp();
        self.lead[0] += a * (lead[0] - self.lead[0]);
        self.lead[1] += a * (lead[1] - self.lead[1]);
        let shown = [x[0] + self.lead[0], x[1] + self.lead[1]];
        self.shown = Some(shown);
        shown
    }
}

/// v8 `_norm_T`: similarity normalization matrix.
pub fn norm_t(points: &[[f64; 2]]) -> Mat3 {
    let n = points.len().max(1) as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in points {
        cx += p[0];
        cy += p[1];
    }
    cx /= n;
    cy /= n;
    let mut md = 0.0;
    for p in points {
        md += ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
    }
    md /= n;
    let s = std::f64::consts::SQRT_2 / (md + 1e-9);
    [[s, 0.0, -s * cx], [0.0, s, -s * cy], [0.0, 0.0, 1.0]]
}

/// Re-export v8 `homography_dlt` (normalized DLT via aim-vision).
pub fn homography(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Mat3> {
    homography_dlt(src, dst)
}
