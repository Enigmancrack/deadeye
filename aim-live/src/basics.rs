//! Stateless liveness measurements, gaze, entropy signature, euler, face ROI.

use aim_vision::{euler_from_matrix, Bgr, Gray};
use std::collections::VecDeque;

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

/// Reusable scratch for [`boundary_sharpness_with`].
#[derive(Clone, Debug, Default)]
pub struct BoundaryScratch {
    roi: Vec<u8>,
    gx: Vec<f64>,
    gy: Vec<f64>,
}

impl BoundaryScratch {
    /// Empty scratch; reserve with the full frame's pixel count to avoid growth.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve room for up to `pixels` ROI pixels.
    pub fn reserve(&mut self, pixels: usize) {
        if self.roi.len() < pixels {
            self.roi.resize(pixels, 0);
        }
        if self.gx.len() < pixels {
            self.gx.resize(pixels, 0.0);
            self.gy.resize(pixels, 0.0);
        }
    }
}

#[inline]
fn reflect101(mut i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * (n - 1) - i };
    }
    i as usize
}

/// v8 `boundary_sharpness` using caller-owned scratch (zero allocations once reserved).
#[allow(clippy::too_many_arguments)]
pub fn boundary_sharpness_with(
    fg: &Gray,
    lmxy: &[[f64; 2]],
    w: f64,
    h: f64,
    scratch: &mut BoundaryScratch,
) -> f64 {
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
    let rw = cx1 - cx0;
    let rh2 = cy1 - cy0;
    let _ = scratch;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..rh2 {
        for x in 0..rw {
            if y < 3 || y + 3 >= rh2 || x < 3 || x + 3 >= rw {
                let (xf, yf) = (x as isize, y as isize);
                let sample = |sx: isize, sy: isize| -> f64 {
                    let ry = reflect101(sy, rh2);
                    let rx = reflect101(sx, rw);
                    f64::from(fg.get(cx0 + rx, cy0 + ry))
                };
                let tl = sample(xf - 1, yf - 1);
                let t = sample(xf, yf - 1);
                let tr = sample(xf + 1, yf - 1);
                let l = sample(xf - 1, yf);
                let r = sample(xf + 1, yf);
                let bl = sample(xf - 1, yf + 1);
                let b = sample(xf, yf + 1);
                let br = sample(xf + 1, yf + 1);
                let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
                sum += gx.hypot(gy);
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

/// v8 `boundary_sharpness`.
pub fn boundary_sharpness(fg: &Gray, lmxy: &[[f64; 2]], w: f64, h: f64) -> f64 {
    let mut scratch = BoundaryScratch::new();
    boundary_sharpness_with(fg, lmxy, w, h, &mut scratch)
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

/// v8 `face_sig`: pairwise-distance shape signature (45 values, fixed array).
pub fn face_sig_fixed(lm: &[[f64; 3]]) -> [f64; 45] {
    let mut p = [(0.0f64, 0.0f64); 10];
    for (k, &i) in SIG_IDX.iter().enumerate() {
        if i < lm.len() {
            p[k] = (lm[i][0], lm[i][1]);
        }
    }
    let mut v = [0.0f64; 45];
    let mut n = 0usize;
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            v[n] = ((p[i].0 - p[j].0).powi(2) + (p[i].1 - p[j].1).powi(2)).sqrt();
            n += 1;
        }
    }
    let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
    for x in &mut v {
        *x /= m + 1e-9;
    }
    v
}

/// v8 `face_sig`: pairwise-distance shape signature (45 values).
pub fn face_sig(lm: &[[f64; 3]]) -> Vec<f64> {
    face_sig_fixed(lm).to_vec()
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

/// Reusable scratch for [`face_gray_roi_with`].
#[derive(Clone, Debug, Default)]
pub struct FaceRoiScratch {
    gray: Vec<u8>,
    mid: Vec<f64>,
}

impl FaceRoiScratch {
    /// Empty scratch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve for a frame of `max_pixels` and output `size` (mid = `size * max_side`).
    pub fn reserve(&mut self, max_pixels: usize, mid_len: usize) {
        if self.gray.len() < max_pixels {
            self.gray.resize(max_pixels, 0);
        }
        if self.mid.len() < mid_len {
            self.mid.resize(mid_len, 0.0);
        }
    }
}

#[inline]
fn round_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

/// Area-resample taps of destination pixel `d` from `src_n` pixels, mirroring
/// `aim_vision::resize::area_taps` arithmetic exactly without allocation.
#[inline]
fn area_tap_bounds(src_n: usize, dst_n: usize, d: usize) -> (usize, usize, usize, f64, f64) {
    let scale = src_n as f64 / dst_n as f64;
    let start = d as f64 * scale;
    let end = (d + 1) as f64 * scale;
    let first = start.floor() as usize;
    let last = (end.ceil() as usize).min(src_n);
    (first, last, src_n, start, end)
}

/// Luma fixed-point identical to `aim_vision::luma`.
#[inline]
fn luma_u8(b: u8, g: u8, r: u8) -> u8 {
    let y = (4899 * i32::from(r) + 9617 * i32::from(g) + 1868 * i32::from(b) + 8192) >> 14;
    y.clamp(0, 255) as u8
}

/// v8 `face_gray_roi` writing into reused `out` (must be `size x size`) and scratch.
/// Returns the ROI box `(x0, y0, x1, y1)` with exclusive `x1,y1`.
#[allow(clippy::too_many_arguments)]
pub fn face_gray_roi_with(
    frame: &Bgr,
    lm: &[[f64; 3]],
    w: f64,
    h: f64,
    size: usize,
    scratch: &mut FaceRoiScratch,
    out: &mut Gray,
) -> Option<(i32, i32, i32, i32)> {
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
    let rw = cx1 - cx0;
    let rh = cy1 - cy0;
    let n = rw * rh;
    scratch.reserve(n, size * frame.height());
    let gray = &mut scratch.gray[..n];
    let src = frame.as_slice();
    let sw = frame.width();
    for y in 0..rh {
        for x in 0..rw {
            let p = ((cy0 + y) * sw + cx0 + x) * 3;
            gray[y * rw + x] = luma_u8(src[p], src[p + 1], src[p + 2]);
        }
    }
    let mid = &mut scratch.mid[..size * rh];
    // Horizontal pass (dst width = size, src height = rh).
    for y in 0..rh {
        for dx in 0..size {
            let (first, last, _, start, end) = area_tap_bounds(rw, size, dx);
            let scale = rw as f64 / size as f64;
            let mut acc = 0.0f64;
            for i in first..last {
                let lo = (i as f64).max(start);
                let hi = ((i + 1) as f64).min(end);
                if hi > lo {
                    let weight = (hi - lo) / scale;
                    acc += f64::from(gray[y * rw + i]) * weight;
                }
            }
            mid[y * size + dx] = acc;
        }
    }
    // Vertical pass (dst height = size).
    let out_data = out.as_mut_slice();
    for dy in 0..size {
        let (first, last, _, start, end) = area_tap_bounds(rh, size, dy);
        let scale = rh as f64 / size as f64;
        for dx in 0..size {
            let mut acc = 0.0f64;
            for i in first..last {
                let lo = (i as f64).max(start);
                let hi = ((i + 1) as f64).min(end);
                if hi > lo {
                    let weight = (hi - lo) / scale;
                    acc += mid[i * size + dx] * weight;
                }
            }
            out_data[dy * size + dx] = round_u8(acc);
        }
    }
    Some((x0, y0, x1, y1))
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
    let mut scratch = FaceRoiScratch::new();
    let mut out = Gray::new(size.max(1), size.max(1));
    let boxed = face_gray_roi_with(frame, lm, w, h, size, &mut scratch, &mut out)?;
    Some((out, boxed))
}

/// Unused import guard for `VecDeque` (public helper type available).
#[allow(dead_code)]
pub fn deque_len<T>(d: &VecDeque<T>) -> usize {
    d.len()
}
