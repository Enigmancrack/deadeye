//! Temporal trackers: EMA, angular velocity, blink, yawn, focus, gesture.

use std::collections::{HashMap, VecDeque};

/// v8 `EMA`.
#[derive(Clone, Debug)]
pub struct Ema {
    /// Smoothing factor in `(0, 1]`.
    pub alpha: f64,
    /// Current smoothed value, if any.
    pub value: Option<f64>,
}

impl Ema {
    /// New EMA with smoothing factor `a`.
    pub fn new(a: f64) -> Self {
        Self {
            alpha: a,
            value: None,
        }
    }

    /// Update with `x`; first call initializes.
    pub fn update(&mut self, x: f64) -> f64 {
        self.value = Some(match self.value {
            None => x,
            Some(v) => self.alpha * x + (1.0 - self.alpha) * v,
        });
        self.value.unwrap()
    }

    /// Clear value.
    pub fn reset(&mut self) {
        self.value = None;
    }
}

/// v8 `AngularTracker`.
#[derive(Clone, Debug)]
pub struct AngularTracker {
    /// Smoothed pitch EMA (alpha 0.45).
    pub p: Ema,
    /// Smoothed yaw EMA.
    pub y: Ema,
    /// Smoothed roll EMA.
    pub r: Ema,
    /// Angular velocity of pitch in deg/s.
    pub op: f64,
    /// Angular velocity of yaw in deg/s.
    pub oy: f64,
    /// Angular velocity of roll in deg/s.
    pub or_: f64,
    /// Previous `(t, p, y, r)`.
    pub prev: Option<(f64, f64, f64, f64)>,
}

impl Default for AngularTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl AngularTracker {
    /// New tracker with alpha 0.45 EMA and omega alpha 0.35.
    pub fn new() -> Self {
        Self {
            p: Ema::new(0.45),
            y: Ema::new(0.45),
            r: Ema::new(0.45),
            op: 0.0,
            oy: 0.0,
            or_: 0.0,
            prev: None,
        }
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.p.reset();
        self.y.reset();
        self.r.reset();
        self.op = 0.0;
        self.oy = 0.0;
        self.or_ = 0.0;
        self.prev = None;
    }

    /// Update with raw angles `(p, y, r)` at `t`; returns smoothed angles.
    pub fn update(&mut self, t: f64, p: f64, y: f64, r: f64) -> (f64, f64, f64) {
        let pe = self.p.update(p);
        let ye = self.y.update(y);
        let re = self.r.update(r);
        if let Some((pt, pp, py, pr)) = self.prev {
            let dt = (t - pt).max(1e-3);
            let a = 0.35;
            self.op = a * (p - pp) / dt + (1.0 - a) * self.op;
            self.oy = a * (y - py) / dt + (1.0 - a) * self.oy;
            self.or_ = a * (r - pr) / dt + (1.0 - a) * self.or_;
        }
        self.prev = Some((t, p, y, r));
        (pe, ye, re)
    }

    /// Linear prediction `dt` seconds ahead.
    pub fn predict(&self, dt: f64) -> (f64, f64, f64) {
        (
            self.p.value.unwrap_or(0.0) + self.op * dt,
            self.y.value.unwrap_or(0.0) + self.oy * dt,
            self.r.value.unwrap_or(0.0) + self.or_ * dt,
        )
    }
}

/// v8 `BlinkDetector`.
#[derive(Clone, Debug)]
pub struct BlinkDetector {
    /// Previous closed state.
    pub prev: bool,
    /// Timestamp when eyes closed.
    pub closed_since: Option<f64>,
    /// Completed blink count.
    pub count: i64,
    /// Timestamp of last completed blink.
    pub last_t: Option<f64>,
    /// `(now, closed)` samples in the 60 s PERCLOS window.
    pub samples: VecDeque<(f64, bool)>,
}

impl Default for BlinkDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl BlinkDetector {
    /// New detector.
    pub fn new() -> Self {
        Self {
            prev: false,
            closed_since: None,
            count: 0,
            last_t: None,
            samples: VecDeque::new(),
        }
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.prev = false;
        self.closed_since = None;
        self.count = 0;
        self.last_t = None;
        self.samples.clear();
    }

    /// Update from left/right blendshape blink scores at `now`.
    /// Returns `(blinked, perclos)`.
    pub fn update(&mut self, bl: f64, br: f64, now: f64) -> (bool, f64) {
        let closed = bl > 0.45 && br > 0.45;
        let mut blinked = false;
        if closed && !self.prev {
            self.closed_since = Some(now);
        } else if !closed && self.prev {
            if let Some(since) = self.closed_since {
                let d = now - since;
                if (0.04..=0.45).contains(&d) {
                    self.count += 1;
                    self.last_t = Some(now);
                    blinked = true;
                }
                self.closed_since = None;
            }
        }
        self.samples.push_back((now, closed));
        while let Some(&(t, _)) = self.samples.front() {
            if now - t > 60.0 {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        let p = if self.samples.is_empty() {
            0.0
        } else {
            self.samples.iter().filter(|(_, c)| *c).count() as f64 / self.samples.len() as f64
        };
        self.prev = closed;
        (blinked, p)
    }
}

/// v8 `YawnDetector`.
#[derive(Clone, Debug)]
pub struct YawnDetector {
    /// Timestamp when the mouth opened above threshold.
    pub open_since: Option<f64>,
    /// Yawn completion timestamps in the rolling window.
    pub events: VecDeque<f64>,
}

impl Default for YawnDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl YawnDetector {
    /// New detector.
    pub fn new() -> Self {
        Self {
            open_since: None,
            events: VecDeque::new(),
        }
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.open_since = None;
        self.events.clear();
    }

    /// Feed `jawOpen` at `now`; returns true when a yawn completes.
    pub fn update(&mut self, jaw: f64, now: f64) -> bool {
        let mut y = false;
        if jaw > 0.55 {
            if self.open_since.is_none() {
                self.open_since = Some(now);
            }
        } else {
            if let Some(since) = self.open_since {
                if now - since >= 1.2 {
                    self.events.push_back(now);
                    y = true;
                }
            }
            self.open_since = None;
        }
        while let Some(&t) = self.events.front() {
            if now - t > 120.0 {
                self.events.pop_front();
            } else {
                break;
            }
        }
        y
    }

    /// Number of yawns in the 120 s window.
    pub fn count(&self) -> usize {
        self.events.len()
    }
}

/// v8 `FocusTracker`.
#[derive(Clone, Debug)]
pub struct FocusTracker {
    /// `(now, focused)` samples in the 30 s window.
    pub samples: VecDeque<(f64, bool)>,
    /// Fraction of focused samples.
    pub score: f64,
}

impl Default for FocusTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FocusTracker {
    /// New tracker.
    pub fn new() -> Self {
        Self {
            samples: VecDeque::new(),
            score: 0.0,
        }
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.score = 0.0;
    }

    /// Update with yaw/pitch at `now`; returns focus score `[0, 1]`.
    pub fn update(&mut self, now: f64, yaw: f64, pitch: f64) -> f64 {
        let f = yaw.abs() < 20.0 && pitch.abs() < 20.0;
        self.samples.push_back((now, f));
        while let Some(&(t, _)) = self.samples.front() {
            if now - t > 30.0 {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        if !self.samples.is_empty() {
            self.score =
                self.samples.iter().filter(|(_, v)| *v).count() as f64 / self.samples.len() as f64;
        }
        self.score
    }
}

/// v8 `GestureDetector`.
#[derive(Clone, Debug, Default)]
pub struct GestureDetector {
    /// Recent x velocities (max 24).
    pub vx: VecDeque<f64>,
    /// Recent y velocities (max 24).
    pub vy: VecDeque<f64>,
    /// Last trigger time per label.
    pub last: HashMap<String, f64>,
}

impl GestureDetector {
    /// New detector.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all state.
    pub fn reset(&mut self) {
        self.vx.clear();
        self.vy.clear();
        self.last.clear();
    }

    /// Count significant sign flips (`abs > 2.0`, at least 3 kept samples).
    pub fn flips<I: IntoIterator<Item = f64>>(seq: I) -> i64 {
        let a: Vec<f32> = seq.into_iter().map(|v| v as f32).collect();
        if a.len() < 3 {
            return 0;
        }
        let f: Vec<f32> = a.into_iter().filter(|v| v.abs() > 2.0).collect();
        if f.len() < 3 {
            return 0;
        }
        let mut count = 0i64;
        for i in 1..f.len() {
            if f[i].signum() != f[i - 1].signum() {
                count += 1;
            }
        }
        count
    }

    /// Feed velocity `(vx, vy)` at `now`; returns `"NOD"` / `"SHAKE"` or `None`.
    pub fn update(&mut self, vx: f64, vy: f64, now: f64) -> Option<&'static str> {
        self.vx.push_back(vx);
        self.vy.push_back(vy);
        if self.vx.len() > 24 {
            self.vx.pop_front();
        }
        if self.vy.len() > 24 {
            self.vy.pop_front();
        }
        if self.vx.len() < 24 {
            return None;
        }
        let mut lbl: Option<&'static str> = None;
        let mean_vy = self.vy.iter().sum::<f64>() / self.vy.len() as f64;
        let mean_vx = self.vx.iter().sum::<f64>() / self.vx.len() as f64;
        if Self::flips(self.vy.iter().copied()) >= 2 && mean_vy.abs() > 2.0 {
            lbl = Some("NOD");
        } else if Self::flips(self.vx.iter().copied()) >= 2 && mean_vx.abs() > 2.0 {
            lbl = Some("SHAKE");
        }
        let lbl = lbl?;
        let last = self.last.get(lbl).copied().unwrap_or(0.0);
        if now - last < 0.9 {
            return None;
        }
        self.last.insert(lbl.to_string(), now);
        Some(lbl)
    }
}
