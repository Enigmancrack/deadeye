//! Remote photoplethysmography (v8 `RPPG`).

use aim_vision::{bgr_to_ycrcb, Bgr, Gray};
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use std::collections::VecDeque;

use crate::util::{morph_close5, morph_open5, std_dev};

const WINDOW_S: f64 = 8.0;
const UPDATE_INTERVAL: f64 = 1.5;
const MIN_BPM: f64 = 45.0;
const MAX_BPM: f64 = 180.0;

/// v8 `RPPG`.
#[derive(Clone, Debug, Default)]
pub struct Rppg {
    /// `(now, r, g, b)` samples.
    pub samples: VecDeque<(f64, f64, f64, f64)>,
    /// Latest heart-rate estimate in bpm.
    pub bpm: Option<f64>,
    /// Latest quality score in `[0, 1]`.
    pub quality: f64,
    /// Timestamp of the last FFT update.
    pub last_update: f64,
}

/// `RPPG._skin_mask`: YCrCb in-range + ellipse open/close + inner 3/5 crop.
pub fn skin_mask(roi_bgr: &Bgr) -> Option<Gray> {
    let w = roi_bgr.width();
    let h = roi_bgr.height();
    if w == 0 || h == 0 {
        return None;
    }
    let ycrcb = bgr_to_ycrcb(roi_bgr);
    let mut mask = Gray::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let yy = ycrcb.at(x, y, 0);
            let cr = ycrcb.at(x, y, 1);
            let cb = ycrcb.at(x, y, 2);
            let _ = yy;
            let on = (133..=173).contains(&cr) && (77..=127).contains(&cb);
            mask.put(x, y, if on { 255 } else { 0 });
        }
    }
    let opened = morph_open5(&mask);
    let closed = morph_close5(&opened);
    let mut inner = Gray::new(w, h);
    let y0 = h / 5;
    let y1 = 4 * h / 5;
    let x0 = w / 5;
    let x1 = 4 * w / 5;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let v = closed.get(x, y);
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
    pub fn new() -> Self {
        Self::default()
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
        if roi_bgr.width() == 0 || roi_bgr.height() == 0 {
            return;
        }
        let mask = match skin_mask(roi_bgr) {
            Some(m) => m,
            None => return,
        };
        let w = roi_bgr.width();
        let h = roi_bgr.height();
        let mut n = 0usize;
        let mut sb = 0.0f64;
        let mut sg = 0.0f64;
        let mut sr = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                if mask.get(x, y) > 0 {
                    let p = roi_bgr.pixel(x, y);
                    sb += p[0] as f64;
                    sg += p[1] as f64;
                    sr += p[2] as f64;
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
        let t: Vec<f64> = self.samples.iter().map(|s| s.0 - t0).collect();
        if t[t.len() - 1] < 3.0 {
            return;
        }
        let rv: Vec<f64> = self.samples.iter().map(|s| s.1).collect();
        let gv: Vec<f64> = self.samples.iter().map(|s| s.2).collect();
        let bv: Vec<f64> = self.samples.iter().map(|s| s.3).collect();
        let rmean = rv.iter().sum::<f64>() / len as f64 + 1e-6;
        let gmean = gv.iter().sum::<f64>() / len as f64 + 1e-6;
        let bmean = bv.iter().sum::<f64>() / len as f64 + 1e-6;
        let rn: Vec<f64> = rv.iter().map(|v| v / rmean).collect();
        let gn: Vec<f64> = gv.iter().map(|v| v / gmean).collect();
        let bn: Vec<f64> = bv.iter().map(|v| v / bmean).collect();
        let x: Vec<f64> = (0..len).map(|i| 3.0 * rn[i] - 2.0 * gn[i]).collect();
        let y: Vec<f64> = (0..len)
            .map(|i| 1.5 * rn[i] + gn[i] - 1.5 * bn[i])
            .collect();
        let sx = std_dev(&x);
        let sy = std_dev(&y);
        if sy < 1e-6 {
            return;
        }
        let mut s: Vec<f64> = (0..len).map(|i| x[i] - (sx / sy) * y[i]).collect();
        let smean = s.iter().sum::<f64>() / len as f64;
        for v in &mut s {
            *v -= smean;
        }
        let ss = std_dev(&s);
        if ss < 1e-6 {
            self.bpm = None;
            self.quality = 0.0;
            return;
        }
        for v in &mut s {
            *v /= ss;
        }
        let span = t[t.len() - 1] - t[0];
        let fs = if span > 1e-6 {
            (((len - 1) as f64) / span).clamp(5.0, 120.0)
        } else {
            30.0
        };
        let last_t = t[t.len() - 1];
        let mut tu = Vec::new();
        let mut k = 0usize;
        loop {
            let v = k as f64 / fs;
            if v >= last_t {
                break;
            }
            tu.push(v);
            k += 1;
        }
        if tu.len() < 30 {
            return;
        }
        let su = interp(&tu, &t, &s);
        let n = su.len();
        let hanning: Vec<f64> = (0..n)
            .map(|i| {
                if n == 1 {
                    1.0
                } else {
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()
                }
            })
            .collect();
        let mut buf: Vec<Complex64> = su
            .iter()
            .zip(&hanning)
            .map(|(v, h)| Complex64::new(v * h, 0.0))
            .collect();
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        fft.process(&mut buf);
        let nbins = n / 2 + 1;
        let spec: Vec<f64> = buf[..nbins].iter().map(|c| c.norm()).collect();
        let freqs: Vec<f64> = (0..nbins).map(|i| i as f64 * fs / n as f64).collect();
        let mut sm = vec![0.0f64; nbins];
        let mut valid_any = false;
        for i in 0..nbins {
            if freqs[i] >= MIN_BPM / 60.0 && freqs[i] <= MAX_BPM / 60.0 {
                sm[i] = spec[i];
                valid_any = true;
            }
        }
        if !valid_any {
            return;
        }
        let mut pi = 0usize;
        for i in 1..nbins {
            if sm[i] > sm[pi] {
                pi = i;
            }
        }
        let pf = freqs[pi];
        let pm = sm[pi];
        let tot: f64 = sm.iter().sum();
        if tot < 1e-9 {
            return;
        }
        let mut q = pm / tot;
        if 2 * pi < nbins && sm[2 * pi] > 0.6 * pm {
            q *= 0.5;
        }
        self.bpm = Some(pf * 60.0);
        self.quality = (q * 3.0).clamp(0.0, 1.0);
    }
}

fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let mut out = Vec::with_capacity(x.len());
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
    out
}
