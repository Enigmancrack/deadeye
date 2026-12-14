//! v8 `ExtraLiveness`: blink/EAR, static-face, rigid-sheet, border-rect flags.

use aim_vision::{homography_dlt, luma, project_homography, Bgr};
use std::collections::VecDeque;

use crate::util::{mean, median, std_dev, ReasonSet};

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

const EDGE_S: usize = 160;
const N_EDGE: usize = EDGE_S * EDGE_S;
const TG22: f64 = 0.414_213_562_373_095_1;
const DX: [i32; 8] = [-1, -1, 0, 1, 1, 1, 0, -1];
const DY: [i32; 8] = [0, -1, -1, -1, 0, 1, 1, 1];

fn reflect101(mut i: i32, n: usize) -> usize {
    let n = n as i32;
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * (n - 1) - i };
    }
    i as usize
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
    spare_pts: Vec<[f64; 2]>,
    sorted: Vec<f64>,
    mid: Vec<f64>,
    g160: Vec<u8>,
    gauss_tmp: Vec<f64>,
    gauss: Vec<u8>,
    gx: Vec<f64>,
    gy: Vec<f64>,
    mag: Vec<f64>,
    thin: Vec<u8>,
    weak: Vec<u8>,
    keep: Vec<u8>,
    stack: Vec<usize>,
    e: Vec<u8>,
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
            hist: VecDeque::with_capacity(400),
            ear_base: VecDeque::with_capacity(90),
            closed: 0,
            closed_t: 0.0,
            blinks: VecDeque::with_capacity(50),
            prev: None,
            rig: VecDeque::with_capacity(90),
            border: 0.0,
            n: 0,
            spare_pts: Vec::with_capacity(RIGID_IDX.len()),
            sorted: Vec::with_capacity(400),
            mid: Vec::with_capacity(N_EDGE),
            g160: vec![0u8; N_EDGE],
            gauss_tmp: vec![0.0f64; N_EDGE],
            gauss: vec![0u8; N_EDGE],
            gx: vec![0.0f64; N_EDGE],
            gy: vec![0.0f64; N_EDGE],
            mag: vec![0.0f64; N_EDGE],
            thin: vec![0u8; N_EDGE],
            weak: vec![0u8; N_EDGE],
            keep: vec![0u8; N_EDGE],
            stack: Vec::with_capacity(N_EDGE),
            e: vec![0u8; N_EDGE],
        }
    }

    /// Reset per-segment state (keeps scratch allocations).
    pub fn reset(&mut self) {
        self.t0 = None;
        self.last_t = 0.0;
        self.last_blink = None;
        self.hist.clear();
        self.ear_base.clear();
        self.closed = 0;
        self.closed_t = 0.0;
        self.blinks.clear();
        if let Some(mut v) = self.prev.take() {
            v.clear();
            self.spare_pts = v;
        }
        self.rig.clear();
        self.border = 0.0;
        self.n = 0;
    }

    fn median_deque(&mut self, which: u8) -> f64 {
        self.sorted.clear();
        match which {
            0 => self.sorted.extend(self.ear_base.iter().copied()),
            _ => self.sorted.extend(self.rig.iter().copied()),
        }
        self.sorted.sort_by(|a, b| a.total_cmp(b));
        median(&self.sorted).unwrap_or(0.0)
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
            let mut pts = [[0.0f64; 2]; 6];
            for (k, &i) in idx.iter().enumerate() {
                pts[k] = p(i);
            }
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
            let med = self.median_deque(0);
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
        let mut prev_buf = self.prev.take();
        let had_prev = prev_buf.is_some();
        let mut old = [[0.0f64; 2]; 46];
        if let Some(v) = prev_buf.as_ref() {
            if v.len() == 46 {
                old.copy_from_slice(v);
            }
        }
        let mut pts = match prev_buf.take() {
            Some(mut v) => {
                v.clear();
                v
            }
            None => std::mem::take(&mut self.spare_pts),
        };
        if pts.capacity() < RIGID_IDX.len() {
            pts.reserve(RIGID_IDX.len() - pts.capacity());
        }
        for &i in &RIGID_IDX {
            pts.push(p(i));
        }
        if had_prev {
            let mut move_sum = 0.0;
            for i in 0..pts.len() {
                move_sum +=
                    ((pts[i][0] - old[i][0]).powi(2) + (pts[i][1] - old[i][1]).powi(2)).sqrt();
            }
            let mv = 100.0 * (move_sum / pts.len() as f64) / ioc;
            if mv > 2.0 {
                if let Some(hm) = homography_dlt(&old, &pts) {
                    let mut q = [[0.0f64; 2]; 46];
                    let mut all_finite = true;
                    for (k, pt) in old.iter().enumerate() {
                        let qq = project_homography(&hm, *pt);
                        if !qq[0].is_finite() || !qq[1].is_finite() {
                            all_finite = false;
                            break;
                        }
                        q[k] = qq;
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
        let cw = cx1 - cx0;
        let ch = cy1 - cy0;
        let fdata = frame.as_slice();
        let fw = frame.width();
        let sx = EDGE_S as f64 / cw as f64;
        let sy = EDGE_S as f64 / ch as f64;
        let inv_sx = cw as f64 / EDGE_S as f64;
        let inv_sy = ch as f64 / EDGE_S as f64;
        // Horizontal bilinear pass (truncating), computing luma inline over the crop.
        self.mid.clear();
        let need_mid = EDGE_S * ch;
        if self.mid.capacity() < need_mid {
            self.mid.reserve(need_mid - self.mid.capacity());
        }
        for y in 0..ch {
            let row = (cy0 + y) * fw + cx0;
            for dx in 0..EDGE_S {
                let fx = ((dx as f64 + 0.5) * inv_sx - 0.5).max(0.0);
                let sx0 = (fx.floor() as usize).min(cw - 1);
                let sx1 = (sx0 + 1).min(cw - 1);
                let frac = fx - sx0 as f64;
                let p0 = (row + sx0) * 3;
                let g0 = luma(fdata[p0], fdata[p0 + 1], fdata[p0 + 2]);
                let acc = if sx0 == sx1 || frac <= 0.0 {
                    f64::from(g0) * 1.0
                } else {
                    let p1 = (row + sx1) * 3;
                    let g1 = luma(fdata[p1], fdata[p1 + 1], fdata[p1 + 2]);
                    let mut a = 0.0;
                    a += f64::from(g0) * (1.0 - frac);
                    a += f64::from(g1) * frac;
                    a
                };
                self.mid.push(acc);
            }
        }
        for dy in 0..EDGE_S {
            let fy = ((dy as f64 + 0.5) * inv_sy - 0.5).max(0.0);
            let sy0 = (fy.floor() as usize).min(ch - 1);
            let sy1 = (sy0 + 1).min(ch - 1);
            let frac = fy - sy0 as f64;
            for dx in 0..EDGE_S {
                let acc = if sy0 == sy1 || frac <= 0.0 {
                    self.mid[sy0 * EDGE_S + dx] * 1.0
                } else {
                    let mut a = 0.0;
                    a += self.mid[sy0 * EDGE_S + dx] * (1.0 - frac);
                    a += self.mid[sy1 * EDGE_S + dx] * frac;
                    a
                };
                self.g160[dy * EDGE_S + dx] = acc.clamp(0.0, 255.0) as u8;
            }
        }
        // gaussian_blur3x3 (reflect101, separable [1,2,1]/4)
        for y in 0..EDGE_S {
            for x in 0..EDGE_S {
                let xl = reflect101(x as i32 - 1, EDGE_S);
                let xr = reflect101(x as i32 + 1, EDGE_S);
                let a = f64::from(self.g160[y * EDGE_S + xl]);
                let b = f64::from(self.g160[y * EDGE_S + x]);
                let c = f64::from(self.g160[y * EDGE_S + xr]);
                self.gauss_tmp[y * EDGE_S + x] = 0.25 * a + 0.5 * b + 0.25 * c;
            }
        }
        for y in 0..EDGE_S {
            let yu = reflect101(y as i32 - 1, EDGE_S);
            let yd = reflect101(y as i32 + 1, EDGE_S);
            for x in 0..EDGE_S {
                let v = 0.25 * self.gauss_tmp[yu * EDGE_S + x]
                    + 0.5 * self.gauss_tmp[y * EDGE_S + x]
                    + 0.25 * self.gauss_tmp[yd * EDGE_S + x];
                self.gauss[y * EDGE_S + x] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        // sobel3 (reflect101)
        for y in 0..EDGE_S {
            let yf = y as i32;
            for x in 0..EDGE_S {
                let xf = x as i32;
                let s = |xx: i32, yy: i32| -> f64 {
                    f64::from(self.gauss[reflect101(yy, EDGE_S) * EDGE_S + reflect101(xx, EDGE_S)])
                };
                let tl = s(xf - 1, yf - 1);
                let t = s(xf, yf - 1);
                let tr = s(xf + 1, yf - 1);
                let l = s(xf - 1, yf);
                let r = s(xf + 1, yf);
                let bl = s(xf - 1, yf + 1);
                let b = s(xf, yf + 1);
                let br = s(xf + 1, yf + 1);
                let idx = y * EDGE_S + x;
                self.gx[idx] = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                self.gy[idx] = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
            }
        }
        for i in 0..N_EDGE {
            self.mag[i] = self.gx[i].abs() + self.gy[i].abs();
            self.thin[i] = 0;
            self.weak[i] = 0;
            self.keep[i] = 0;
        }
        let mag_at = |mag: &[f64], x: i32, y: i32| -> f64 {
            if x < 0 || y < 0 || x >= EDGE_S as i32 || y >= EDGE_S as i32 {
                0.0
            } else {
                mag[y as usize * EDGE_S + x as usize]
            }
        };
        for y in 0..EDGE_S {
            for x in 0..EDGE_S {
                let i = y * EDGE_S + x;
                let m = self.mag[i];
                if m <= 0.0 {
                    continue;
                }
                let a = self.gx[i].abs();
                let b = self.gy[i].abs();
                let (n1, n2) = if a > b && a * TG22 > b {
                    (
                        mag_at(&self.mag, x as i32 - 1, y as i32),
                        mag_at(&self.mag, x as i32 + 1, y as i32),
                    )
                } else if b * TG22 > a {
                    (
                        mag_at(&self.mag, x as i32, y as i32 - 1),
                        mag_at(&self.mag, x as i32, y as i32 + 1),
                    )
                } else if self.gx[i] * self.gy[i] > 0.0 {
                    (
                        mag_at(&self.mag, x as i32 - 1, y as i32 - 1),
                        mag_at(&self.mag, x as i32 + 1, y as i32 + 1),
                    )
                } else {
                    (
                        mag_at(&self.mag, x as i32 - 1, y as i32 + 1),
                        mag_at(&self.mag, x as i32 + 1, y as i32 - 1),
                    )
                };
                self.thin[i] = u8::from(m > n1 && m >= n2);
            }
        }
        self.stack.clear();
        for i in 0..N_EDGE {
            if self.thin[i] != 0 {
                if self.mag[i] > 140.0 {
                    self.stack.push(i);
                } else if self.mag[i] > 50.0 {
                    self.weak[i] = 1;
                }
            }
        }
        while let Some(i) = self.stack.pop() {
            if self.keep[i] != 0 {
                continue;
            }
            self.keep[i] = 1;
            let x = (i % EDGE_S) as i32;
            let y = (i / EDGE_S) as i32;
            for d in 0..8 {
                let nx = x + DX[d];
                let ny = y + DY[d];
                if nx < 0 || ny < 0 || nx >= EDGE_S as i32 || ny >= EDGE_S as i32 {
                    continue;
                }
                let ni = ny as usize * EDGE_S + nx as usize;
                if self.weak[ni] != 0 && self.keep[ni] == 0 {
                    self.stack.push(ni);
                }
            }
        }
        // dilate3x3 on the canny edge map
        for y in 0..EDGE_S {
            for x in 0..EDGE_S {
                let mut any = false;
                for dy in -1..=1_i32 {
                    for dx in -1..=1_i32 {
                        let px = x as i32 + dx;
                        let py = y as i32 + dy;
                        if px >= 0
                            && py >= 0
                            && (px as usize) < EDGE_S
                            && (py as usize) < EDGE_S
                            && self.keep[py as usize * EDGE_S + px as usize] != 0
                        {
                            any = true;
                        }
                    }
                }
                self.e[y * EDGE_S + x] = u8::from(any);
            }
        }
        let cl = |v: f64| -> usize { v.min(EDGE_S as f64).max(0.0) as usize };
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
                    sum += i32::from(self.e[y * EDGE_S + x]);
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
                    sum += i32::from(self.e[y * EDGE_S + x]);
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
        let right_cols = ((a1 + gap).min(EDGE_S), EDGE_S);
        let top_rows = (0usize, b0.saturating_sub(gap));
        let bottom_rows = ((b1 + gap).min(EDGE_S), EDGE_S);
        let sides = hit_cols(left_cols, hlen)
            + hit_cols(right_cols, hlen)
            + hit_rows(top_rows, wlen)
            + hit_rows(bottom_rows, wlen);
        self.border = 0.85 * self.border + 0.15 * if sides >= 3 { 1.0 } else { 0.0 };
    }

    /// Zero-allocation steady-state version of [`Self::flags`].
    pub fn flag_set(&mut self, now: f64) -> ReasonSet {
        let mut out = ReasonSet::new();
        let Some(t0) = self.t0 else {
            return out;
        };
        let age = now - t0;
        let last_blink = self.last_blink.unwrap_or(t0);
        if age >= 10.0 && now - last_blink > 10.0 {
            out.push("NO_BLINK");
        }
        if age >= 6.0 {
            let threshold = now - 6.0;
            let nrec = self.hist.iter().filter(|r| r.0 >= threshold).count();
            if nrec >= 30 {
                let nf = nrec as f64;
                let mut se = 0.0;
                let mut sm = 0.0;
                let mut sb = 0.0;
                for r in self.hist.iter().filter(|r| r.0 >= threshold) {
                    se += r.1;
                    sm += r.2;
                    sb += r.3;
                }
                let em = se / nf;
                let me = sm / nf;
                let mb = sb / nf;
                let mut ve = 0.0;
                let mut vm = 0.0;
                let mut vb = 0.0;
                for r in self.hist.iter().filter(|r| r.0 >= threshold) {
                    ve += (r.1 - em) * (r.1 - em);
                    vm += (r.2 - me) * (r.2 - me);
                    vb += (r.3 - mb) * (r.3 - mb);
                }
                let sd_e = (ve / nf).sqrt();
                let sd_m = (vm / nf).sqrt();
                let sd_b = (vb / nf).sqrt();
                if sd_e / em.max(1e-3) < 0.04 && sd_m < 0.015 && sd_b < 0.006 {
                    out.push("STATIC_FACE");
                }
            }
        }
        if self.rig.len() >= 40 {
            let med = self.median_deque(1);
            if med < 0.35 {
                out.push("RIGID_SHEET");
            }
        }
        if age >= 3.0 && self.border > 0.6 {
            out.push("BORDER_RECT");
        }
        out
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
