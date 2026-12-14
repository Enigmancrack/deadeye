//! Remote photoplethysmography (v8 `RPPG`).

use aim_vision::{luma, Bgr, Gray};
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::util::std_dev;

const WINDOW_S: f64 = 8.0;
const UPDATE_INTERVAL: f64 = 1.5;
const MIN_BPM: f64 = 45.0;
const MAX_BPM: f64 = 180.0;
const SCRATCH_CAP: usize = 1024;

fn round_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

#[inline]
fn mask_pixel(b: u8, g: u8, r: u8) -> u8 {
    let yy = i32::from(luma(b, g, r));
    let cr = round_u8(0.713 * f64::from(i32::from(r) - yy) + 128.0);
    let cb = round_u8(0.564 * f64::from(i32::from(b) - yy) + 128.0);
    let on = (133..=173).contains(&cr) && (77..=127).contains(&cb);
    if on {
        255
    } else {
        0
    }
}

/// v8 `RPPG`.
pub struct Rppg {
    /// `(now, r, g, b)` samples.
    pub samples: VecDeque<(f64, f64, f64, f64)>,
    /// Latest heart-rate estimate in bpm.
    pub bpm: Option<f64>,
    /// Latest quality score in `[0, 1]`.
    pub quality: f64,
    /// Timestamp of the last FFT update.
    pub last_update: f64,
    scratch_w: usize,
    scratch_h: usize,
    words: usize,
    bits_mask: Vec<u64>,
    bits_a: Vec<u64>,
    bits_b: Vec<u64>,
    hrow: Vec<u64>,
    t: Vec<f64>,
    rv: Vec<f64>,
    gv: Vec<f64>,
    bv: Vec<f64>,
    rn: Vec<f64>,
    gn: Vec<f64>,
    bn: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    s: Vec<f64>,
    tu: Vec<f64>,
    su: Vec<f64>,
    hanning: Vec<f64>,
    buf: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
    spec: Vec<f64>,
    freqs: Vec<f64>,
    sm: Vec<f64>,
    planner: FftPlanner<f64>,
}

impl fmt::Debug for Rppg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rppg")
            .field("samples", &self.samples)
            .field("bpm", &self.bpm)
            .field("quality", &self.quality)
            .field("last_update", &self.last_update)
            .finish()
    }
}

impl Default for Rppg {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Rppg {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        out.samples = self.samples.clone();
        out.bpm = self.bpm;
        out.quality = self.quality;
        out.last_update = self.last_update;
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn bitset_pass(
    src: &[u64],
    dst: &mut [u64],
    w: usize,
    h: usize,
    words: usize,
    erode: bool,
    hrow: &mut [u64],
) {
    let last_mask = if w % 64 == 0 {
        u64::MAX
    } else {
        (1u64 << (w % 64)) - 1
    };
    let mask_for = |k: usize| if k + 1 == words { last_mask } else { u64::MAX };
    let dil = |raw: u64, k: usize| -> u64 {
        if erode {
            !raw & mask_for(k)
        } else {
            raw
        }
    };
    for y in 0..h {
        let ya = y.saturating_sub(1);
        let ye = (y + 1).min(h - 1);
        for k in 0..words {
            let mut v = 0u64;
            for yy in ya..=ye {
                v |= dil(src[yy * words + k], k);
            }
            hrow[k] = v;
        }
        let ys = y.saturating_sub(2);
        let y_e = (y + 2).min(h - 1);
        for k in 0..words {
            let v = hrow[k];
            let l1 = (v << 1) | if k > 0 { hrow[k - 1] >> 63 } else { 0 };
            let r1 = (v >> 1) | if k + 1 < words { hrow[k + 1] << 63 } else { 0 };
            let l2 = (v << 2) | if k > 0 { hrow[k - 1] >> 62 } else { 0 };
            let r2 = (v >> 2) | if k + 1 < words { hrow[k + 1] << 62 } else { 0 };
            let mut out = v | l1 | r1 | l2 | r2;
            for yy in ys..=y_e {
                out |= dil(src[yy * words + k], k);
            }
            dst[y * words + k] = if erode { !out & mask_for(k) } else { out };
        }
    }
}

/// `RPPG._skin_mask`: YCrCb in-range + ellipse open/close + inner 3/5 crop.
pub fn skin_mask(roi_bgr: &Bgr) -> Option<Gray> {
    let w = roi_bgr.width();
    let h = roi_bgr.height();
    if w == 0 || h == 0 {
        return None;
    }
    let words = w.div_ceil(64);
    let n = words * h;
    let mut mask = vec![0u64; n];
    let mut a = vec![0u64; n];
    let mut b = vec![0u64; n];
    let mut rv = vec![0u64; words];
    for y in 0..h {
        for x in 0..w {
            let p = roi_bgr.pixel(x, y);
            if mask_pixel(p[0], p[1], p[2]) != 0 {
                mask[y * words + (x >> 6)] |= 1u64 << (x & 63);
            }
        }
    }
    bitset_pass(&mask, &mut a, w, h, words, true, &mut rv);
    bitset_pass(&a, &mut b, w, h, words, false, &mut rv);
    bitset_pass(&b, &mut a, w, h, words, false, &mut rv);
    bitset_pass(&a, &mut b, w, h, words, true, &mut rv);
    let y0 = h / 5;
    let y1 = 4 * h / 5;
    let x0 = w / 5;
    let x1 = 4 * w / 5;
    let mut count = 0usize;
    let mut inner = Gray::new(w, h);
    for y in y0..y1 {
        for x in x0..x1 {
            let v = if (b[y * words + (x >> 6)] >> (x & 63)) & 1 != 0 {
                255
            } else {
                0
            };
            inner.put(x, y, v);
            if v != 0 {
                count += 1;
            }
        }
    }
    if count < 50 {
        return None;
    }
    Some(inner)
}

impl Rppg {
    /// Fresh instance (empty window).
    #[must_use]
    pub fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(SCRATCH_CAP),
            bpm: None,
            quality: 0.0,
            last_update: 0.0,
            scratch_w: 0,
            scratch_h: 0,
            words: 0,
            bits_mask: Vec::new(),
            bits_a: Vec::new(),
            bits_b: Vec::new(),
            hrow: Vec::new(),
            t: Vec::with_capacity(SCRATCH_CAP),
            rv: Vec::with_capacity(SCRATCH_CAP),
            gv: Vec::with_capacity(SCRATCH_CAP),
            bv: Vec::with_capacity(SCRATCH_CAP),
            rn: Vec::with_capacity(SCRATCH_CAP),
            gn: Vec::with_capacity(SCRATCH_CAP),
            bn: Vec::with_capacity(SCRATCH_CAP),
            x: Vec::with_capacity(SCRATCH_CAP),
            y: Vec::with_capacity(SCRATCH_CAP),
            s: Vec::with_capacity(SCRATCH_CAP),
            tu: Vec::with_capacity(SCRATCH_CAP),
            su: Vec::with_capacity(SCRATCH_CAP),
            hanning: Vec::with_capacity(SCRATCH_CAP),
            buf: Vec::with_capacity(SCRATCH_CAP),
            fft_scratch: vec![Complex64::new(0.0, 0.0); SCRATCH_CAP],
            spec: Vec::with_capacity(SCRATCH_CAP),
            freqs: Vec::with_capacity(SCRATCH_CAP),
            sm: Vec::with_capacity(SCRATCH_CAP),
            planner: FftPlanner::<f64>::new(),
        }
    }

    /// Clear all state.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.bpm = None;
        self.quality = 0.0;
        self.last_update = 0.0;
    }

    /// Feed one face ROI at timestamp `now`.
    pub fn update(&mut self, now: f64, roi_bgr: &Bgr) {
        let (w, h) = (roi_bgr.width(), roi_bgr.height());
        self.update_region(now, roi_bgr, 0, 0, w, h);
    }

    /// Feed a face ROI sub-rectangle of `frame` without cropping/copying it.
    pub fn update_roi(
        &mut self,
        now: f64,
        frame: &Bgr,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) {
        let w = x1.saturating_sub(x0).min(frame.width().saturating_sub(x0));
        let h = y1.saturating_sub(y0).min(frame.height().saturating_sub(y0));
        self.update_region(now, frame, x0, y0, w, h);
    }

    fn update_region(&mut self, now: f64, src: &Bgr, ox: usize, oy: usize, w: usize, h: usize) {
        if w == 0 || h == 0 {
            return;
        }
        let words = w.div_ceil(64);
        if self.scratch_w != w || self.scratch_h != h {
            self.bits_mask.resize(words * h, 0);
            self.bits_a.resize(words * h, 0);
            self.bits_b.resize(words * h, 0);
            self.hrow.resize(words, 0);
            self.words = words;
            self.scratch_w = w;
            self.scratch_h = h;
        }
        let words = self.words;
        let sw = src.width();
        let data = src.as_slice();
        self.bits_mask[..words * h].fill(0);
        for y in 0..h {
            let row = ((oy + y) * sw + ox) * 3;
            let brow = y * words;
            for x in 0..w {
                let i = row + x * 3;
                if mask_pixel(data[i], data[i + 1], data[i + 2]) != 0 {
                    self.bits_mask[brow + (x >> 6)] |= 1u64 << (x & 63);
                }
            }
        }
        bitset_pass(
            &self.bits_mask,
            &mut self.bits_a,
            w,
            h,
            words,
            true,
            &mut self.hrow,
        );
        bitset_pass(
            &self.bits_a,
            &mut self.bits_b,
            w,
            h,
            words,
            false,
            &mut self.hrow,
        );
        bitset_pass(
            &self.bits_b,
            &mut self.bits_a,
            w,
            h,
            words,
            false,
            &mut self.hrow,
        );
        bitset_pass(
            &self.bits_a,
            &mut self.bits_b,
            w,
            h,
            words,
            true,
            &mut self.hrow,
        );
        let y0 = h / 5;
        let y1 = 4 * h / 5;
        let x0 = w / 5;
        let x1 = 4 * w / 5;
        let mut n = 0usize;
        let mut sb = 0.0f64;
        let mut sg = 0.0f64;
        let mut sr = 0.0f64;
        for y in y0..y1 {
            let brow = y * words;
            for x in x0..x1 {
                if (self.bits_b[brow + (x >> 6)] >> (x & 63)) & 1 != 0 {
                    let i = ((oy + y) * sw + ox + x) * 3;
                    sb += f64::from(data[i]);
                    sg += f64::from(data[i + 1]);
                    sr += f64::from(data[i + 2]);
                    n += 1;
                }
            }
        }
        if n < 30 {
            return;
        }
        let nf = n as f32;
        let b = (sb as f32 / nf) as f64;
        let g = (sg as f32 / nf) as f64;
        let r = (sr as f32 / nf) as f64;
        self.samples.push_back((now, r, g, b));
        while let Some(&(t0, _, _, _)) = self.samples.front() {
            if now - t0 > WINDOW_S {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        if self.samples.len() < 60 {
            return;
        }
        if now - self.last_update < UPDATE_INTERVAL {
            return;
        }
        self.last_update = now;
        let len = self.samples.len();
        let t0 = self.samples.front().unwrap().0;

        self.t.clear();
        for s in &self.samples {
            self.t.push(s.0 - t0);
        }
        if self.t[self.t.len() - 1] < 3.0 {
            return;
        }
        self.rv.clear();
        self.gv.clear();
        self.bv.clear();
        for s in &self.samples {
            self.rv.push(s.1);
            self.gv.push(s.2);
            self.bv.push(s.3);
        }
        let rmean = self.rv.iter().sum::<f64>() / len as f64 + 1e-6;
        let gmean = self.gv.iter().sum::<f64>() / len as f64 + 1e-6;
        let bmean = self.bv.iter().sum::<f64>() / len as f64 + 1e-6;
        self.rn.clear();
        self.gn.clear();
        self.bn.clear();
        for v in &self.rv {
            self.rn.push(v / rmean);
        }
        for v in &self.gv {
            self.gn.push(v / gmean);
        }
        for v in &self.bv {
            self.bn.push(v / bmean);
        }
        self.x.clear();
        self.y.clear();
        for i in 0..len {
            self.x.push(3.0 * self.rn[i] - 2.0 * self.gn[i]);
            self.y
                .push(1.5 * self.rn[i] + self.gn[i] - 1.5 * self.bn[i]);
        }
        let sx = std_dev(&self.x);
        let sy = std_dev(&self.y);
        if sy < 1e-6 {
            return;
        }
        self.s.clear();
        for i in 0..len {
            self.s.push(self.x[i] - (sx / sy) * self.y[i]);
        }
        let smean = self.s.iter().sum::<f64>() / len as f64;
        for v in &mut self.s {
            *v -= smean;
        }
        let ss = std_dev(&self.s);
        if ss < 1e-6 {
            self.bpm = None;
            self.quality = 0.0;
            return;
        }
        for v in &mut self.s {
            *v /= ss;
        }
        let span = self.t[self.t.len() - 1] - self.t[0];
        let fs = if span > 1e-6 {
            (((len - 1) as f64) / span).clamp(5.0, 120.0)
        } else {
            30.0
        };
        let last_t = self.t[self.t.len() - 1];
        self.tu.clear();
        let mut k = 0usize;
        loop {
            let v = k as f64 / fs;
            if v >= last_t {
                break;
            }
            self.tu.push(v);
            k += 1;
        }
        if self.tu.len() < 30 {
            return;
        }
        self.su.clear();
        interp_into(&self.tu, &self.t, &self.s, &mut self.su);
        let n = self.su.len();
        self.hanning.clear();
        for i in 0..n {
            let h = if n == 1 {
                1.0
            } else {
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()
            };
            self.hanning.push(h);
        }
        self.buf.clear();
        for i in 0..n {
            self.buf
                .push(Complex64::new(self.su[i] * self.hanning[i], 0.0));
        }
        let fft: Arc<dyn Fft<f64>> = self.planner.plan_fft_forward(n);
        let need = fft.get_inplace_scratch_len();
        if self.fft_scratch.len() < need {
            self.fft_scratch.resize(need, Complex64::new(0.0, 0.0));
        }
        fft.process_with_scratch(&mut self.buf, &mut self.fft_scratch);
        let nbins = n / 2 + 1;
        self.spec.clear();
        for c in &self.buf[..nbins] {
            self.spec.push(c.norm());
        }
        self.freqs.clear();
        for i in 0..nbins {
            self.freqs.push(i as f64 * fs / n as f64);
        }
        self.sm.clear();
        self.sm.resize(nbins, 0.0);
        let mut valid_any = false;
        for i in 0..nbins {
            if self.freqs[i] >= MIN_BPM / 60.0 && self.freqs[i] <= MAX_BPM / 60.0 {
                self.sm[i] = self.spec[i];
                valid_any = true;
            }
        }
        if !valid_any {
            return;
        }
        let mut pi = 0usize;
        for i in 1..nbins {
            if self.sm[i] > self.sm[pi] {
                pi = i;
            }
        }
        let pf = self.freqs[pi];
        let pm = self.sm[pi];
        let tot: f64 = self.sm.iter().sum();
        if tot < 1e-9 {
            return;
        }
        let mut q = pm / tot;
        if 2 * pi < nbins && self.sm[2 * pi] > 0.6 * pm {
            q *= 0.5;
        }
        self.bpm = Some(pf * 60.0);
        self.quality = (q * 3.0).clamp(0.0, 1.0);
    }
}

fn interp_into(x: &[f64], xp: &[f64], fp: &[f64], out: &mut Vec<f64>) {
    let n = xp.len();
    for &xv in x {
        if xv <= xp[0] {
            out.push(fp[0]);
        } else if xv >= xp[n - 1] {
            out.push(fp[n - 1]);
        } else {
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if xp[mid] <= xv {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let dx = xp[hi] - xp[lo];
            if dx <= 0.0 {
                out.push(fp[lo]);
            } else {
                let f = (xv - xp[lo]) / dx;
                out.push(fp[lo] + f * (fp[hi] - fp[lo]));
            }
        }
    }
}
