//! Port of v8's `AdaptiveKalman`: a 3-D constant-acceleration Kalman filter with
//! one shared 3x3 covariance and a process noise that adapts to the estimated
//! speed. Used to lead the forehead point so the marker can be drawn ahead of a
//! moving head.

use crate::geom::Mat3;

/// Default measurement noise (`R`).
pub const DEFAULT_R: f64 = 0.5;
/// Default base process noise (`Q0`).
pub const DEFAULT_Q0: f64 = 2.0e6;
/// Default speed reference from `Cfg::kf_scale`.
pub const DEFAULT_KF_SCALE: f64 = 12.0;

/// Adaptive constant-acceleration Kalman filter over a 3D point.
///
/// The state is `x[i] = [position, velocity, acceleration]` per coordinate, with
/// a single covariance shared by all three coordinates — exactly the reference
/// implementation, quirks included (that shared covariance is what makes the
/// filter track `speed/30` rather than an absolute velocity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveKalman {
    x: Mat3,
    p: Mat3,
    q: f64,
    t: f64,
    ready: bool,
    r: f64,
    q0: f64,
}

impl Default for AdaptiveKalman {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveKalman {
    /// Fresh filter with the reference constants.
    #[must_use]
    pub fn new() -> Self {
        Self {
            x: [[0.0; 3]; 3],
            p: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            q: DEFAULT_Q0,
            t: 0.0,
            ready: false,
            r: DEFAULT_R,
            q0: DEFAULT_Q0,
        }
    }

    /// Filter with explicit noise parameters.
    #[must_use]
    pub fn with_noise(r: f64, q0: f64) -> Self {
        let mut k = Self::new();
        k.r = r;
        k.q0 = q0;
        k.q = q0;
        k
    }

    /// Drop all state (new track).
    pub fn reset(&mut self) {
        *self = Self {
            r: self.r,
            q0: self.q0,
            ..Self::new()
        };
    }

    /// `true` after the first `update`.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        self.ready
    }

    /// Timestamp of the last accepted measurement.
    #[must_use]
    pub const fn last_time(&self) -> f64 {
        self.t
    }

    /// Current state matrix `3x3` (`[pos, vel, acc]` per coordinate).
    #[must_use]
    pub const fn state(&self) -> Mat3 {
        self.x
    }

    /// Current covariance.
    #[must_use]
    pub const fn covariance(&self) -> Mat3 {
        self.p
    }

    /// Speed of the tracked point in px/pt derived from the state (`|v|/30`).
    #[must_use]
    pub fn speed(&self) -> f64 {
        let vx = self.x[1][0] / 30.0;
        let vy = self.x[1][1] / 30.0;
        (vx * vx + vy * vy).sqrt()
    }

    /// Feed a measurement taken at time `now` (seconds).
    ///
    /// Returns `(speed, vx, vy)` like the reference implementation: the first
    /// call initialises the state and returns zeros.
    pub fn update(&mut self, z: [f64; 3], now: f64, kf_scale: f64) -> (f64, f64, f64) {
        if !self.ready {
            self.x = [[0.0; 3]; 3];
            self.x[0] = z;
            self.p = [[self.r, 0.0, 0.0], [0.0, 1.0e5, 0.0], [0.0, 0.0, 1.0e7]];
            self.t = now;
            self.ready = true;
            return (0.0, 0.0, 0.0);
        }

        let dt = (now - self.t).clamp(1e-3, 0.25);
        let f: Mat3 = [[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]];
        let qt = self.q;
        let q: Mat3 = [
            [
                dt.powi(5) / 20.0 * qt,
                dt.powi(4) / 8.0 * qt,
                dt.powi(3) / 6.0 * qt,
            ],
            [
                dt.powi(4) / 8.0 * qt,
                dt.powi(3) / 3.0 * qt,
                dt.powi(2) / 2.0 * qt,
            ],
            [dt.powi(3) / 6.0 * qt, dt.powi(2) / 2.0 * qt, dt * qt],
        ];

        // x = F x
        let mut x = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += f[i][k] * self.x[k][j];
                }
                x[i][j] = acc;
            }
        }
        // P = F P F^T + Q
        let mut fp = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += f[i][k] * self.p[k][j];
                }
                fp[i][j] = acc;
            }
        }
        let mut p = q;
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += fp[i][k] * f[j][k];
                }
                p[i][j] += acc;
            }
        }

        // K = P[:,0] / (P[0,0] + R)
        let denom = p[0][0] + self.r;
        let gain = [p[0][0] / denom, p[1][0] / denom, p[2][0] / denom];

        // x += outer(K, z - x[0]); P -= outer(K, P[0,:])
        let innov = [z[0] - x[0][0], z[1] - x[0][1], z[2] - x[0][2]];
        let p0 = [p[0][0], p[0][1], p[0][2]];
        for i in 0..3 {
            for j in 0..3 {
                x[i][j] += gain[i] * innov[j];
                p[i][j] -= gain[i] * p0[j];
            }
        }

        self.x = x;
        self.p = p;
        self.t = now;

        let vx = self.x[1][0] / 30.0;
        let vy = self.x[1][1] / 30.0;
        let speed = (vx * vx + vy * vy).sqrt();
        self.q = self.q0 * (0.25 + 3.75 * (speed / kf_scale).min(1.0));
        (speed, vx, vy)
    }

    /// Lead prediction `predict_dt(sec)` -> `[x, y, z, vx, vy, vz]` (velocity /30).
    #[must_use]
    pub fn predict_dt(&self, sec: f64) -> [f64; 6] {
        let v = self.x[1];
        let raw = (((v[0] * v[0] + v[1] * v[1]).sqrt() - 25.0) / 60.0).clamp(0.0, 1.0);
        let g = raw * raw * (3.0 - 2.0 * raw);
        let dt = sec.clamp(0.0, 0.4);
        let mut pos = [0.0_f64; 3];
        for i in 0..3 {
            pos[i] = self.x[0][i] + g * (v[i] * dt + 0.5 * 0.6 * self.x[2][i] * dt * dt);
        }
        [
            pos[0],
            pos[1],
            pos[2],
            v[0] / 30.0,
            v[1] / 30.0,
            v[2] / 30.0,
        ]
    }

    /// Lead prediction `n` frames ahead at 30 fps (`predict_at(n)` in v8).
    #[must_use]
    pub fn predict_at(&self, frame_offset: f64) -> [f64; 6] {
        self.predict_dt(frame_offset / 30.0)
    }

    /// Predicted `(x, y)` only — `FaceTrack::pred_xy` in v8.
    #[must_use]
    pub fn predict_xy(&self, now: f64) -> [f64; 2] {
        let p = self.predict_dt(now - self.t);
        [p[0], p[1]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_update_initialises_without_velocity() {
        let mut k = AdaptiveKalman::new();
        let (speed, vx, vy) = k.update([100.0, 50.0, 10.0], 1.0, DEFAULT_KF_SCALE);
        assert_eq!((speed, vx, vy), (0.0, 0.0, 0.0));
        assert!(k.is_ready());
        assert_eq!(k.last_time(), 1.0);
        assert_eq!(k.state()[0], [100.0, 50.0, 10.0]);
        assert_eq!(k.predict_dt(0.0), [100.0, 50.0, 10.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn constant_input_converges_to_zero_speed() {
        let mut k = AdaptiveKalman::new();
        let mut t = 0.0;
        for _ in 0..120 {
            t += 1.0 / 30.0;
            k.update([100.0, 50.0, 10.0], t, DEFAULT_KF_SCALE);
        }
        assert!(k.speed() < 1e-9, "{}", k.speed());
        let pred = k.predict_dt(0.05);
        assert!((pred[0] - 100.0).abs() < 1e-9);
        assert!((pred[1] - 50.0).abs() < 1e-9);
    }

    #[test]
    fn reset_clears_state() {
        let mut k = AdaptiveKalman::new();
        k.update([1.0, 2.0, 3.0], 0.5, DEFAULT_KF_SCALE);
        k.reset();
        assert!(!k.is_ready());
        assert_eq!(k.state(), [[0.0; 3]; 3]);
    }

    #[test]
    fn dt_is_clamped() {
        let mut k = AdaptiveKalman::new();
        k.update([0.0, 0.0, 0.0], 0.0, DEFAULT_KF_SCALE);
        // A 10 s gap must behave like the 0.25 s clamp, not blow up.
        k.update([1.0, 0.0, 0.0], 10.0, DEFAULT_KF_SCALE);
        assert!(k.state()[0][0].is_finite());
        assert!(k.state()[0][0] >= 0.0 && k.state()[0][0] <= 1.0);
    }
}
