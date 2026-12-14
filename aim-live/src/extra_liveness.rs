//! v8 `ExtraLiveness`: blink/EAR, static-face, rigid-sheet, border-rect flags.

use aim_vision::{bgr_to_gray, canny, dilate3x3, homography_dlt, project_homography, Bgr, Gray};
use std::collections::VecDeque;

use crate::util::{crop_bgr, gaussian_blur3x3, mean, median, std_dev};

/// Right eye EAR landmarks (v8 `EAR_R`).
pub const EAR_R: [usize; 6] = [33, 160, 158, 133, 153, 144];
/// Left eye EAR landmarks (v8 `EAR_L`).
pub const EAR_L: [usize; 6] = [362, 385, 387, 263, 373, 380];
/// Rigid-sheet landmark indices (v8 `RIGID_IDX`).
pub const RIGID_IDX: [usize; 46] = [
    1, 4, 6, 9, 10, 33, 46, 52, 61, 66, 70, 78, 105, 107, 133, 152, 159, 145, 172, 199, 234, 263,
    276, 282, 291, 296, 300, 308, 334, 336, 362, 386, 374, 397, 400, 454, 127, 356, 93, 323, 168,
    195, 197, 2, 98, 327,
];

/// Minimal local wrapper: bilinear resize matching aim-vision's tap geometry
/// but truncating instead of rounding. cv2's 8-bit INTER_LINEAR fixed-point
/// result differs by up to 1 from aim-vision's round-half resize on ~12% of
/// pixels, which flips the borderline top-side hit in the v8 border golden.
fn resize_linear_trunc(src: &Gray, dst_w: usize, dst_h: usize) -> Gray {
    let sw = src.width();
    let sh = src.height();
    let taps = |src_n: usize, dst_n: usize| -> Vec<Vec<(usize, f64)>> {
        let scale = src_n as f64 / dst_n as f64;
        let mut out = Vec::with_capacity(dst_n);
        for d in 0..dst_n {
            let fx = ((d as f64 + 0.5) * scale - 0.5).max(0.0);
            let x0 = (fx.floor() as usize).min(src_n - 1);
            let x1 = (x0 + 1).min(src_n - 1);
            let frac = fx - x0 as f64;
            if x0 == x1 || frac <= 0.0 {
                out.push(vec![(x0, 1.0)]);
            } else {
                out.push(vec![(x0, 1.0 - frac), (x1, frac)]);
            }
        }
        out
    };
    let tx = taps(sw, dst_w);
    let ty = taps(sh, dst_h);
    let mut mid = vec![0.0f64; dst_w * sh];
    for y in 0..sh {
        for (dx, t) in tx.iter().enumerate() {
            let mut acc = 0.0;
            for &(sx, w) in t {
                acc += src.get(sx, y) as f64 * w;
            }
            mid[y * dst_w + dx] = acc;
        }
    }
    let mut out = Gray::new(dst_w, dst_h);
    for (dy, t) in ty.iter().enumerate() {
        for dx in 0..dst_w {
            let mut acc = 0.0;
            for &(sy, w) in t {
                acc += mid[sy * dst_w + dx] * w;
            }
            let v = acc.clamp(0.0, 255.0) as u8;
            out.put(dx, dy, v);
        }
    }
    out
}

/// v8 `ExtraLiveness`.
#[derive(Clone, Debug)]
pub struct ExtraLiveness {
    /// Segment start time.
    pub t0: Option<f64>,
    /// Last update time.
    pub last_t: f64,
    /// Last blink time.
    pub last_blink: Option<f64>,
    /// `(now, ear, mar, brow)` history, max 400.
    pub hist: VecDeque<(f64, f64, f64, f64)>,
    /// EAR calibration samples, max 90.
    pub ear_base: VecDeque<f64>,
    /// Closed-eye state (0/1).
    pub closed: i32,
    /// Time eyes closed started.
    pub closed_t: f64,
    /// Completed blink timestamps, max 50.
    pub blinks: VecDeque<f64>,
    /// Previous rigid landmark coordinates.
    pub prev: Option<Vec<[f64; 2]>>,
    /// Rigid-sheet normalized residuals, max 90.
    pub rig: VecDeque<f64>,
    /// Border rectangle EMA.
    pub border: f64,
    /// Frame counter.
    pub n: i64,
}

impl Default for ExtraLiveness {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtraLiveness {
    /// New tracker.
    pub fn new() -> Self {
        Self {
            t0: None,
            last_t: 0.0,
            last_blink: None,
            hist: VecDeque::new(),
            ear_base: VecDeque::new(),
            closed: 0,
            closed_t: 0.0,
            blinks: VecDeque::new(),
            prev: None,
            rig: VecDeque::new(),
            border: 0.0,
            n: 0,
        }
    }

    /// Reset per-segment state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feed one frame's landmarks and image.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        lm: &[[f64; 3]],
        w: f64,
        h: f64,
        now: f64,
        frame: &Bgr,
        _fw: f64,
        rot: f64,
    ) {
        if lm.len() < 468 {
            return;
        }
        if self.t0.is_none() || now - self.last_t > 1.0 {
            self.reset();
            self.t0 = Some(now);
            self.last_blink = Some(now);
        }
        self.last_t = now;
        self.n += 1;
        let p = |i: usize| -> [f64; 2] { [lm[i][0] * w, lm[i][1] * h] };
        let norm = |a: [f64; 2], b: [f64; 2]| -> f64 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
        };
        let ioc = norm(p(33), p(263));
        if ioc < 8.0 {
            return;
        }
        let ear = |idx: [usize; 6]| -> f64 {
            let pts: Vec<[f64; 2]> = idx.iter().map(|&i| p(i)).collect();
            (norm(pts[1], pts[5]) + norm(pts[2], pts[4])) / (2.0 * norm(pts[0], pts[3]) + 1e-6)
        };
        let e = 0.5 * (ear(EAR_R) + ear(EAR_L));
        let mar = norm(p(13), p(14)) / (norm(p(78), p(308)) + 1e-6);
        let brow = ((p(105)[1] - p(159)[1]).abs() + (p(334)[1] - p(386)[1]).abs()) / (2.0 * ioc);
        self.hist.push_back((now, e, mar, brow));
        if self.hist.len() > 400 {
            self.hist.pop_front();
        }
        if rot > 55.0 {
            self.last_blink = Some(now);
        }
        self.ear_base.push_back(e);
        if self.ear_base.len() > 90 {
            self.ear_base.pop_front();
        }
        if self.ear_base.len() >= 20 {
            let vals: Vec<f64> = self.ear_base.iter().copied().collect();
            let med = median(&vals).unwrap_or(0.0);
            if e < 0.72 * med {
                if self.closed == 0 {
                    self.closed = 1;
                    self.closed_t = now;
                } else if now - self.closed_t > 0.6 {
                    self.last_blink = Some(now);
                }
            } else if self.closed != 0 && e > 0.85 * med {
                if now - self.closed_t < 0.6 {
                    self.blinks.push_back(now);
                    if self.blinks.len() > 50 {
                        self.blinks.pop_front();
                    }
                    self.last_blink = Some(now);
                }
                self.closed = 0;
            }
        }
        let pts: Vec<[f64; 2]> = RIGID_IDX.iter().map(|&i| p(i)).collect();
        if let Some(prev) = &self.prev {
            let mut move_sum = 0.0;
            for i in 0..pts.len() {
                move_sum +=
                    ((pts[i][0] - prev[i][0]).powi(2) + (pts[i][1] - prev[i][1]).powi(2)).sqrt();
            }
            let mv = 100.0 * (move_sum / pts.len() as f64) / ioc;
            if mv > 2.0 {
                if let Some(hm) = homography_dlt(prev, &pts) {
                    let mut q = Vec::with_capacity(pts.len());
                    let mut all_finite = true;
                    for pt in prev {
                        let qq = project_homography(&hm, *pt);
                        if !qq[0].is_finite() || !qq[1].is_finite() {
                            all_finite = false;
                            break;
                        }
                        q.push(qq);
                    }
                    if all_finite {
                        let mut res = 0.0;
                        for i in 0..pts.len() {
                            res += ((q[i][0] - pts[i][0]).powi(2) + (q[i][1] - pts[i][1]).powi(2))
                                .sqrt();
                        }
                        self.rig.push_back(100.0 * (res / pts.len() as f64) / ioc);
                        if self.rig.len() > 90 {
                            self.rig.pop_front();
                        }
                    }
                }
            }
        }
        self.prev = Some(pts);
        if self.n % 6 == 0 {
            self.update_border(lm, w, h, frame);
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn update_border(&mut self, lm: &[[f64; 3]], w: f64, h: f64, frame: &Bgr) {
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
        let fx0 = xmin;
        let fx1 = xmax;
        let fy0 = ymin;
        let fy1 = ymax;
        let fwid = fx1 - fx0;
        let x0 = ((fx0 - fwid).max(0.0)) as i32;
        let x1 = ((fx1 + fwid).min(w)) as i32;
        let y0 = ((fy0 - 0.9 * fwid).max(0.0)) as i32;
        let y1 = ((fy1 + 0.9 * fwid).min(h)) as i32;
        if x1 - x0 < 40 || y1 - y0 < 40 {
            return;
        }
        let fw_i = frame.width() as i32;
        let fh_i = frame.height() as i32;
        let cx0 = x0.clamp(0, fw_i) as usize;
        let cx1 = x1.clamp(0, fw_i) as usize;
        let cy0 = y0.clamp(0, fh_i) as usize;
        let cy1 = y1.clamp(0, fh_i) as usize;
        if cx1 <= cx0 || cy1 <= cy0 {
            return;
        }
        let crop = crop_bgr(frame, cx0, cy0, cx1, cy1);
        let g = bgr_to_gray(&crop);
        let s = 160usize;
        if g.width() == 0 || g.height() == 0 {
            return;
        }
        let sx = s as f64 / g.width() as f64;
        let sy = s as f64 / g.height() as f64;
        let g160 = resize_linear_trunc(&g, s, s);
        let gb = gaussian_blur3x3(&g160);
        let e_img = dilate3x3(&canny(&gb, 50.0, 140.0));
        let mut e = vec![vec![0u8; s]; s];
        for y in 0..s {
            for x in 0..s {
                e[y][x] = if e_img.get(x, y) > 0 { 1 } else { 0 };
            }
        }
        let cl = |v: f64| -> usize { v.min(s as f64).max(0.0) as usize };
        let a0 = cl((fx0 - x0 as f64) * sx);
        let a1 = cl((fx1 - x0 as f64) * sx);
        let b0 = cl((fy0 - y0 as f64) * sy);
        let b1 = cl((fy1 - y0 as f64) * sy);
        let gap = 6usize;
        let hit_cols = |cols: (usize, usize), len: i32| -> i32 {
            if len <= 0 || cols.1 <= cols.0 {
                return 0;
            }
            let mut best = 0i32;
            for x in cols.0..cols.1 {
                let mut sum = 0i32;
                for y in b0..b1 {
                    sum += e[y][x] as i32;
                }
                best = best.max(sum);
            }
            if best as f64 >= 0.65 * len as f64 {
                1
            } else {
                0
            }
        };
        let hit_rows = |rows: (usize, usize), len: i32| -> i32 {
            if len <= 0 || rows.1 <= rows.0 {
                return 0;
            }
            let mut best = 0i32;
            for y in rows.0..rows.1 {
                let mut sum = 0i32;
                for x in a0..a1 {
                    sum += e[y][x] as i32;
                }
                best = best.max(sum);
            }
            if best as f64 >= 0.65 * len as f64 {
                1
            } else {
                0
            }
        };
        let hlen = (b1 - b0) as i32;
        let wlen = (a1 - a0) as i32;
        let left_cols = (0usize, a0.saturating_sub(gap));
        let right_cols = ((a1 + gap).min(s), s);
        let top_rows = (0usize, b0.saturating_sub(gap));
        let bottom_rows = ((b1 + gap).min(s), s);
        let sides = hit_cols(left_cols, hlen)
            + hit_cols(right_cols, hlen)
            + hit_rows(top_rows, wlen)
            + hit_rows(bottom_rows, wlen);
        self.border = 0.85 * self.border + 0.15 * if sides >= 3 { 1.0 } else { 0.0 };
    }

    /// Current extra liveness flags.
    pub fn flags(&self, now: f64) -> Vec<String> {
        let mut out = Vec::new();
        let t0 = match self.t0 {
            Some(t) => t,
            None => return out,
        };
        let age = now - t0;
        let last_blink = self.last_blink.unwrap_or(t0);
        if age >= 10.0 && now - last_blink > 10.0 {
            out.push("NO_BLINK".to_string());
        }
        if age >= 6.0 {
            let rec: Vec<&(f64, f64, f64, f64)> =
                self.hist.iter().filter(|r| r.0 >= now - 6.0).collect();
            if rec.len() >= 30 {
                let es: Vec<f64> = rec.iter().map(|r| r.1).collect();
                let ms: Vec<f64> = rec.iter().map(|r| r.2).collect();
                let bs: Vec<f64> = rec.iter().map(|r| r.3).collect();
                let em = mean(&es);
                if std_dev(&es) / em.max(1e-3) < 0.04
                    && std_dev(&ms) < 0.015
                    && std_dev(&bs) < 0.006
                {
                    out.push("STATIC_FACE".to_string());
                }
            }
        }
        if self.rig.len() >= 40 {
            let vals: Vec<f64> = self.rig.iter().copied().collect();
            if median(&vals).unwrap_or(f64::INFINITY) < 0.35 {
                out.push("RIGID_SHEET".to_string());
            }
        }
        if age >= 3.0 && self.border > 0.6 {
            out.push("BORDER_RECT".to_string());
        }
        out
    }

    /// Debug line identical to v8 `debug()`.
    pub fn debug(&self) -> String {
        let skip = self.hist.len().saturating_sub(90);
        let rec: Vec<&(f64, f64, f64, f64)> = self.hist.iter().skip(skip).collect();
        let es = if rec.len() > 5 {
            let vals: Vec<f64> = rec.iter().map(|r| r.1).collect();
            let m = mean(&vals);
            std_dev(&vals) / m.max(1e-3)
        } else {
            0.0
        };
        let rg = if self.rig.is_empty() {
            -1.0
        } else {
            let vals: Vec<f64> = self.rig.iter().copied().collect();
            median(&vals).unwrap_or(-1.0)
        };
        format!(
            "blk {} ear~{:.3} rig {:.2} brd {:.2}",
            self.blinks.len(),
            es,
            rg,
            self.border
        )
    }
}
