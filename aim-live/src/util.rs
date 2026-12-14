//! Small numeric and image helpers shared by the liveness units.

use aim_vision::{Bgr, Gray};

/// Mean of a slice with `ddof = 0`; returns 0 for an empty slice.
pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// Population standard deviation (`numpy.std`, `ddof = 0`).
pub fn std_dev(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = mean(v);
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
    var.sqrt()
}

/// `numpy.median`: average of the two middle values for even lengths.
pub fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    Some(if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    })
}

/// `numpy.percentile` with linear interpolation.
pub fn percentile(v: &[f64], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = (s.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let frac = pos - lo as f64;
    Some(s[lo] + (s[hi] - s[lo]) * frac)
}

/// Crop a BGR image using exclusive bounds.
pub fn crop_bgr(img: &Bgr, x0: usize, y0: usize, x1: usize, y1: usize) -> Bgr {
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let mut out = Bgr::new(w, h);
    for y in 0..h {
        for x in 0..w {
            out.set_pixel(x, y, img.pixel(x0 + x, y0 + y));
        }
    }
    out
}

/// Crop a Gray image using exclusive bounds.
pub fn crop_gray(img: &Gray, x0: usize, y0: usize, x1: usize, y1: usize) -> Gray {
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let mut out = Gray::new(w, h);
    for y in 0..h {
        for x in 0..w {
            out.put(x, y, img.get(x0 + x, y0 + y));
        }
    }
    out
}

/// Fixed-size deduplicated set of static reason names (no heap allocation).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReasonSet {
    names: [&'static str; 20],
    len: usize,
}

impl ReasonSet {
    /// Empty set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            names: [""; 20],
            len: 0,
        }
    }

    /// Add a reason if not already present.
    pub fn push(&mut self, r: &'static str) {
        if !self.contains(r) && self.len < self.names.len() {
            self.names[self.len] = r;
            self.len += 1;
        }
    }

    /// Whether `r` is in the set.
    #[must_use]
    pub fn contains(&self, r: &str) -> bool {
        self.names[..self.len].contains(&r)
    }

    /// Number of reasons.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterate reasons in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.names[..self.len].iter().copied()
    }
}

/// Map a known reason name to its `'static` form.
#[must_use]
pub fn intern_reason(r: &str) -> Option<&'static str> {
    Some(match r {
        "STATIC" => "STATIC",
        "NO_BLINK" => "NO_BLINK",
        "NO_MICRO" => "NO_MICRO",
        "FLAT_TEX" => "FLAT_TEX",
        "BLOWN" => "BLOWN",
        "SCREEN" => "SCREEN",
        "NO_RPPG" => "NO_RPPG",
        "MOIRE" => "MOIRE",
        "LOW_TREMOR" => "LOW_TREMOR",
        "FLAT_DEPTH" => "FLAT_DEPTH",
        "SHARP_EDGE" => "SHARP_EDGE",
        "GAZE_STUCK" => "GAZE_STUCK",
        "STATIC_FACE" => "STATIC_FACE",
        "RIGID_SHEET" => "RIGID_SHEET",
        "BORDER_RECT" => "BORDER_RECT",
        "NEURAL_SPOOF" => "NEURAL_SPOOF",
        _ => return None,
    })
}

/// `cv2.Laplacian(gray, CV_64F)` (ksize 1) variance with reflect101 borders.
pub fn laplacian_var(gray: &Gray) -> f64 {
    let mut vals = Vec::new();
    laplacian_var_scratch(gray, &mut vals)
}

/// Zero-allocation steady-state [`laplacian_var`] using caller-owned scratch.
pub fn laplacian_var_scratch(gray: &Gray, vals: &mut Vec<f64>) -> f64 {
    let w = gray.width();
    let h = gray.height();
    if w == 0 || h == 0 {
        return 0.0;
    }
    let wi = w as isize;
    let hi = h as isize;
    let refl = |i: isize, n: isize| -> isize {
        if n == 1 {
            return 0;
        }
        let mut v = i;
        loop {
            if v < 0 {
                v = -v;
            } else if v >= n {
                v = 2 * n - 2 - v;
            } else {
                return v;
            }
        }
    };
    vals.clear();
    for y in 0..h {
        for x in 0..w {
            let center = gray.get(x, y) as f64;
            let up = gray.get(x, refl(y as isize - 1, hi) as usize) as f64;
            let down = gray.get(x, refl(y as isize + 1, hi) as usize) as f64;
            let left = gray.get(refl(x as isize - 1, wi) as usize, y) as f64;
            let right = gray.get(refl(x as isize + 1, wi) as usize, y) as f64;
            vals.push(up + down + left + right - 4.0 * center);
        }
    }
    std_dev(vals).powi(2)
}

/// `cv2.GaussianBlur(gray, (3, 3), 0)`: [1, 2, 1]/4 separable, reflect101.
pub fn gaussian_blur3x3(gray: &Gray) -> Gray {
    let w = gray.width();
    let h = gray.height();
    if w == 0 || h == 0 {
        return Gray::new(0, 0);
    }
    let refl = |i: isize, n: isize| -> isize {
        if n == 1 {
            return 0;
        }
        let mut v = i;
        loop {
            if v < 0 {
                v = -v;
            } else if v >= n {
                v = 2 * n - 2 - v;
            } else {
                return v;
            }
        }
    };
    let wi = w as isize;
    let hi = h as isize;
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let xl = refl(x as isize - 1, wi) as usize;
            let xr = refl(x as isize + 1, wi) as usize;
            let a = gray.get(xl, y) as f64;
            let b = gray.get(x, y) as f64;
            let c = gray.get(xr, y) as f64;
            tmp[y * w + x] = 0.25 * a + 0.5 * b + 0.25 * c;
        }
    }
    let mut out = Gray::new(w, h);
    for y in 0..h {
        let yu = refl(y as isize - 1, hi) as usize;
        let yd = refl(y as isize + 1, hi) as usize;
        for x in 0..w {
            let v = 0.25 * tmp[yu * w + x] + 0.5 * tmp[y * w + x] + 0.25 * tmp[yd * w + x];
            out.put(x, y, v.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// One 5x5 ellipse pass into caller-owned slices. The ellipse footprint is the
/// union of a 3x5 horizontal box and a 5x1 vertical bar, so we split it into a
/// vertical-3 scratch pass followed by horizontal-5 + vertical-5 combine.
#[allow(clippy::too_many_arguments)]
pub(crate) fn morph_pass_into(
    src: &[u8],
    w: usize,
    h: usize,
    erode: bool,
    tmp: &mut [u8],
    out: &mut [u8],
) {
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let row = y * w;
        for x in 0..w {
            let mut acc: u8 = if erode { 255 } else { 0 };
            for yy in y0..=y1 {
                let v = src[yy * w + x];
                acc = if erode { acc.min(v) } else { acc.max(v) };
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..h {
        let row = y * w;
        let ys = y.saturating_sub(2);
        let ye = (y + 2).min(h - 1);
        for x in 0..w {
            let mut acc: u8 = if erode { 255 } else { 0 };
            let xs = x.saturating_sub(2);
            let xe = (x + 2).min(w - 1);
            for xx in xs..=xe {
                let v = tmp[row + xx];
                acc = if erode { acc.min(v) } else { acc.max(v) };
            }
            for yy in ys..=ye {
                let v = src[yy * w + x];
                acc = if erode { acc.min(v) } else { acc.max(v) };
            }
            out[row + x] = acc;
        }
    }
}

fn morph_pass(src: &Gray, erode: bool) -> Gray {
    let w = src.width();
    let h = src.height();
    let mut tmp = vec![0u8; w * h];
    let mut data = vec![0u8; w * h];
    morph_pass_into(src.as_slice(), w, h, erode, &mut tmp, &mut data);
    let mut out = Gray::new(w, h);
    out.as_mut_slice().copy_from_slice(&data);
    out
}

/// `cv2.morphologyEx(mask, MORPH_OPEN, ellipse5)`.
pub fn morph_open5(mask: &Gray) -> Gray {
    morph_pass(&morph_pass(mask, true), false)
}

/// `cv2.morphologyEx(mask, MORPH_CLOSE, ellipse5)`.
pub fn morph_close5(mask: &Gray) -> Gray {
    morph_pass(&morph_pass(mask, false), true)
}
