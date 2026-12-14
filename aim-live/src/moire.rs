//! Screen moire detector (v8 `moire_score`).

use aim_vision::Gray;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::util::{median, percentile};

/// v8 `moire_score`: spectral peak-to-median ratio in the frequency ring.
pub fn moire_score(fg: &Gray) -> f64 {
    let h = fg.height();
    let w = fg.width();
    if h == 0 || w == 0 || h < 32 || w < 32 {
        return 0.0;
    }
    let mut rows: Vec<Vec<Complex64>> = Vec::with_capacity(h);
    for y in 0..h {
        rows.push(
            (0..w)
                .map(|x| Complex64::new(fg.get(x, y) as f64, 0.0))
                .collect(),
        );
    }
    let mut planner = FftPlanner::<f64>::new();
    let fft_w = planner.plan_fft_forward(w);
    let fft_h = planner.plan_fft_forward(h);
    for row in &mut rows {
        fft_w.process(row);
    }
    let mut cols: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); h]; w];
    for x in 0..w {
        for y in 0..h {
            cols[x][y] = rows[y][x];
        }
        fft_h.process(&mut cols[x]);
    }
    let ch = h / 2;
    let cw = w / 2;
    let r = h.min(w) / 8;
    let rr = (r * r) as isize;
    let mut hi = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let sy = (y + h / 2) % h;
            let sx = (x + w / 2) % w;
            let mag = cols[sx][sy].norm().ln_1p();
            let dx = x as isize - cw as isize;
            let dy = y as isize - ch as isize;
            if dx * dx + dy * dy > rr {
                hi.push(mag);
            }
        }
    }
    if hi.is_empty() {
        return 0.0;
    }
    let med = match median(&hi) {
        Some(m) => m,
        None => return 0.0,
    };
    if med < 1e-6 {
        return 0.0;
    }
    let pk = match percentile(&hi, 0.995) {
        Some(v) => v,
        None => return 0.0,
    };
    ((pk / med - 3.0) / 10.0).clamp(0.0, 1.0)
}
