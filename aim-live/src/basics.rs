//! Stateless liveness measurements, gaze, entropy signature, euler, face ROI.

use aim_vision::{bgr_to_gray, euler_from_matrix, resize, sobel3, Bgr, Gray, Interp};
use std::collections::VecDeque;

use crate::util::crop_bgr;

/// v8 `depth_consistency`.
pub fn depth_consistency(lm: &[[f64; 3]], w: f64, h: f64) -> f64 {
    if lm.is_empty() {
        return 0.0;
    }
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for p in lm {
        zmin = zmin.min(p[2]);
        zmax = zmax.max(p[2]);
        let x = p[0] * w;
        let y = p[1] * h;
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    let zr = zmax - zmin;
    let fs = (xmax - xmin).max(ymax - ymin);
    if fs < 1e-3 {
        return 0.0;
    }
    zr / (fs / w)
}

/// v8 `boundary_sharpness`.
pub fn boundary_sharpness(fg: &Gray, lmxy: &[[f64; 2]], w: f64, h: f64) -> f64 {
    if lmxy.is_empty() || fg.width() == 0 || fg.height() == 0 {
        return 0.0;
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for p in lmxy {
        let x = p[0] * w;
        let y = p[1] * h;
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    let x0 = xmin.max(0.0) as i32;
    let x1 = xmax.min(w - 1.0) as i32;
    let y0 = ymin.max(0.0) as i32;
    let y1 = ymax.min(h - 1.0) as i32;
    if x1 - x0 < 16 || y1 - y0 < 16 {
        return 0.0;
    }
    let rf = fg.width() as f64;
    let rh = fg.height() as f64;
    let cx0 = (x0 as f64).clamp(0.0, rf) as usize;
    let cx1 = (x1 as f64).clamp(0.0, rf) as usize;
    let cy0 = (y0 as f64).clamp(0.0, rh) as usize;
    let cy1 = (y1 as f64).clamp(0.0, rh) as usize;
    if cx1 <= cx0 || cy1 <= cy0 {
        return 0.0;
    }
    let roi = crate::util::crop_gray(fg, cx0, cy0, cx1, cy1);
    let (gx, gy) = sobel3(&roi);
    let rw = roi.width();
    let rh2 = roi.height();
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..rh2 {
        for x in 0..rw {
            if y < 3 || y + 3 >= rh2 || x < 3 || x + 3 >= rw {
                let idx = y * rw + x;
                sum += gx[idx].hypot(gy[idx]);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// v8 `GazeTracker`.
#[derive(Clone, Debug, Default)]
pub struct GazeTracker {
    /// Latest normalized gaze x.
    pub gx: f64,
    /// Latest normalized gaze y.
    pub gy: f64,
}

impl GazeTracker {
    /// Fresh instance with zero gaze.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset to `(0, 0)`.
    pub fn reset(&mut self) {
        self.gx = 0.0;
        self.gy = 0.0;
    }

    /// Update from 478-point landmarks in normalized coordinates.
    pub fn update(&mut self, lm: &[[f64; 3]], w: f64, h: f64) -> (f64, f64) {
        if lm.len() <= 474 {
            return (self.gx, self.gy);
        }
        let need = [468usize, 473, 33, 133, 362, 263, 159, 145, 386, 374];
        if need.iter().any(|&i| i >= lm.len()) {
            return (self.gx, self.gy);
        }
        let pt = |i: usize| -> (f64, f64) { (lm[i][0] * w, lm[i][1] * h) };
        let rel = |iris: (f64, f64),
                   inner: (f64, f64),
                   outer: (f64, f64),
                   top: (f64, f64),
                   bot: (f64, f64)|
         -> (f64, f64) {
            let ew = ((outer.0 - inner.0).powi(2) + (outer.1 - inner.1).powi(2)).sqrt() + 1e-6;
            let eh = ((bot.0 - top.0).powi(2) + (bot.1 - top.1).powi(2)).sqrt() + 1e-6;
            let cx = (inner.0 + outer.0) / 2.0;
            let cy = (top.1 + bot.1) / 2.0;
            ((iris.0 - cx) / (ew * 0.5), (iris.1 - cy) / (eh * 0.5))
        };
        let (lx, ly) = rel(pt(468), pt(33), pt(133), pt(159), pt(145));
        let (rx, ry) = rel(pt(473), pt(362), pt(263), pt(386), pt(374));
        self.gx = ((lx + rx) / 2.0).clamp(-1.0, 1.0);
        self.gy = ((ly + ry) / 2.0).clamp(-1.0, 1.0);
        (self.gx, self.gy)
    }
}

/// Landmark indices used by v8 `_SIG_IDX`.
pub const SIG_IDX: [usize; 10] = [33, 263, 1, 61, 291, 152, 10, 234, 454, 168];

/// v8 `face_sig`: pairwise-distance shape signature (45 values).
pub fn face_sig(lm: &[[f64; 3]]) -> Vec<f64> {
    let p: Vec<(f64, f64)> = SIG_IDX
        .iter()
        .map(|&i| {
            if i < lm.len() {
                (lm[i][0], lm[i][1])
            } else {
                (0.0, 0.0)
            }
        })
        .collect();
    let mut v = Vec::with_capacity(45);
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            v.push(((p[i].0 - p[j].0).powi(2) + (p[i].1 - p[j].1).powi(2)).sqrt());
        }
    }
    let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
    for x in &mut v {
        *x /= m + 1e-9;
    }
    v
}

/// v8 `euler_from_matrix` on a 4x4 row-major transformation matrix.
pub fn euler_from_matrix4(m: &[[f64; 4]; 4]) -> (f64, f64, f64) {
    let r = [
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ];
    euler_from_matrix(&r)
}

/// v8 `face_gray_roi`: cropped face gray resized to `size x size` (INTER_AREA).
/// Returns `(gray, (x0, y0, x1, y1))` with exclusive `x1,y1`.
pub fn face_gray_roi(
    frame: &Bgr,
    lm: &[[f64; 3]],
    w: f64,
    h: f64,
    size: usize,
) -> Option<(Gray, (i32, i32, i32, i32))> {
    if lm.is_empty() || frame.width() == 0 || frame.height() == 0 || size == 0 {
        return None;
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for p in lm {
        let x = p[0] * w;
        let y = p[1] * h;
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    let x0 = xmin.max(0.0) as i32;
    let x1 = xmax.min(w - 1.0) as i32;
    let y0 = ymin.max(0.0) as i32;
    let y1 = ymax.min(h - 1.0) as i32;
    if x1 - x0 < 8 || y1 - y0 < 8 {
        return None;
    }
    let fw = frame.width() as i32;
    let fh = frame.height() as i32;
    let cx0 = x0.clamp(0, fw) as usize;
    let cx1 = x1.clamp(0, fw) as usize;
    let cy0 = y0.clamp(0, fh) as usize;
    let cy1 = y1.clamp(0, fh) as usize;
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let roi = crop_bgr(frame, cx0, cy0, cx1, cy1);
    let gray = bgr_to_gray(&roi);
    let resized = resize(&gray, size, size, Interp::Area);
    Some((resized, (x0, y0, x1, y1)))
}

/// Unused import guard for `VecDeque` (public helper type available).
#[allow(dead_code)]
pub fn deque_len<T>(d: &VecDeque<T>) -> usize {
    d.len()
}
