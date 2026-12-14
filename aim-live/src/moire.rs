//! Screen moire detector (v8 `moire_score`).

use aim_vision::Gray;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

/// Reusable scratch buffers for [`moire_score_with`] (no allocations once sized).
pub struct MoireScratch {
    planner: FftPlanner<f64>,
    rows: Vec<Vec<Complex64>>,
    cols: Vec<Vec<Complex64>>,
    hi: Vec<f64>,
    sorted: Vec<f64>,
    fft_scratch: Vec<Complex64>,
    w: usize,
    h: usize,
}

impl std::fmt::Debug for MoireScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoireScratch")
            .field("w", &self.w)
            .field("h", &self.h)
            .finish()
    }
}

impl Default for MoireScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl MoireScratch {
    /// Empty scratch; grows on first call.
    #[must_use]
    pub fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            hi: Vec::new(),
            sorted: Vec::new(),
            fft_scratch: Vec::new(),
            w: 0,
            h: 0,
        }
    }

    fn prepare(&mut self, w: usize, h: usize) {
        if self.w != w || self.h != h {
            self.rows = (0..h).map(|_| vec![Complex64::new(0.0, 0.0); w]).collect();
            self.cols = (0..w).map(|_| vec![Complex64::new(0.0, 0.0); h]).collect();
            self.w = w;
            self.h = h;
        }
        let fft_w = self.planner.plan_fft_forward(w);
        let fft_h = self.planner.plan_fft_forward(h);
        let need = fft_w
            .get_inplace_scratch_len()
            .max(fft_h.get_inplace_scratch_len());
        if self.fft_scratch.len() < need {
            self.fft_scratch.resize(need, Complex64::new(0.0, 0.0));
        }
    }
}

/// v8 `moire_score`: spectral peak-to-median ratio in the frequency ring.
pub fn moire_score(fg: &Gray) -> f64 {
    let mut scratch = MoireScratch::new();
    moire_score_with(fg, &mut scratch)
}

/// Zero-allocation steady-state [`moire_score`] using caller-owned scratch.
pub fn moire_score_with(fg: &Gray, scratch: &mut MoireScratch) -> f64 {
    let h = fg.height();
    let w = fg.width();
    if h == 0 || w == 0 || h < 32 || w < 32 {
        return 0.0;
    }
    scratch.prepare(w, h);
    let MoireScratch {
        planner,
        rows,
        cols,
        hi,
        sorted,
        fft_scratch,
        ..
    } = scratch;
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = Complex64::new(f64::from(fg.get(x, y)), 0.0);
        }
    }
    let fft_w = planner.plan_fft_forward(w);
    let fft_h = planner.plan_fft_forward(h);
    for row in rows.iter_mut() {
        fft_w.process_with_scratch(row, fft_scratch);
    }
    for x in 0..w {
        for y in 0..h {
            cols[x][y] = rows[y][x];
        }
        fft_h.process_with_scratch(&mut cols[x], fft_scratch);
    }
    let ch = h / 2;
    let cw = w / 2;
    let r = h.min(w) / 8;
    let rr = (r * r) as isize;
    hi.clear();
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
    sorted.clear();
    sorted.extend_from_slice(hi);
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let med = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    if med < 1e-6 {
        return 0.0;
    }
    let pos = (n - 1) as f64 * 0.995;
    let lo = pos.floor() as usize;
    let hi_i = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    let pk = sorted[lo] + (sorted[hi_i] - sorted[lo]) * frac;
    ((pk / med - 3.0) / 10.0).clamp(0.0, 1.0)
}
