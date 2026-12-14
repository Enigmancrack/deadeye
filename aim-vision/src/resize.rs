//! `cv2.resize` equivalents: `INTER_AREA` for downscale, `INTER_LINEAR` otherwise.

use crate::image::Image;

/// Interpolation selector, mirroring the two OpenCV modes the v8 pipeline uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interp {
    /// `cv2.INTER_LINEAR`
    Linear,
    /// `cv2.INTER_AREA` (falls back to linear when upscaling, like OpenCV)
    Area,
}

/// Per-destination-pixel source taps and weights along one axis.
type Taps = Vec<Vec<(usize, f64)>>;

fn area_taps(src_n: usize, dst_n: usize) -> Taps {
    let scale = src_n as f64 / dst_n as f64;
    let mut out = Vec::with_capacity(dst_n);
    for d in 0..dst_n {
        let start = d as f64 * scale;
        let end = (d + 1) as f64 * scale;
        let mut taps = Vec::with_capacity(scale.ceil() as usize + 1);
        let first = start.floor() as isize;
        let last = end.ceil() as isize;
        for i in first..last {
            let lo = (i as f64).max(start);
            let hi = ((i + 1) as f64).min(end);
            if hi > lo && i >= 0 && (i as usize) < src_n {
                taps.push((i as usize, (hi - lo) / scale));
            }
        }
        debug_assert!(!taps.is_empty(), "area tap set must not be empty");
        out.push(taps);
    }
    out
}

fn linear_taps(src_n: usize, dst_n: usize) -> Taps {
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
}

fn taps(src_n: usize, dst_n: usize, interp: Interp) -> Taps {
    match interp {
        // OpenCV's area path degenerates to nearest-neighbour when zooming.
        Interp::Area => area_taps(src_n, dst_n),
        Interp::Linear => linear_taps(src_n, dst_n),
    }
}

fn round_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

/// Reusable scratch space for [`resize_with`], so a frame loop can resample
/// without allocating.
#[derive(Debug, Default, Clone)]
pub struct ResizeScratch {
    mid: Vec<f64>,
}

impl ResizeScratch {
    /// Empty scratch; grows on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self { mid: Vec::new() }
    }

    /// Current scratch capacity in `f64` elements.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.mid.len()
    }

    fn reserve(&mut self, len: usize) {
        if self.mid.len() < len {
            self.mid.resize(len, 0.0);
        }
    }
}

/// Resize to `dst_w` x `dst_h`, allocating its own scratch.
///
/// Hot loops should prefer [`resize_with`] and keep one [`ResizeScratch`].
#[must_use]
pub fn resize<const C: usize>(
    src: &Image<C>,
    dst_w: usize,
    dst_h: usize,
    interp: Interp,
) -> Image<C> {
    let mut scratch = ResizeScratch::new();
    resize_with(src, dst_w, dst_h, interp, &mut scratch)
}

/// Resize to `dst_w` x `dst_h` using caller-owned scratch.
///
/// Separable: horizontal pass into an `f64` scratch buffer, vertical pass with
/// rounding. Weights are normalised per destination pixel, so a constant image
/// stays constant to +/-1 LSB. Only the output image is allocated.
#[must_use]
pub fn resize_with<const C: usize>(
    src: &Image<C>,
    dst_w: usize,
    dst_h: usize,
    interp: Interp,
    scratch: &mut ResizeScratch,
) -> Image<C> {
    assert!(dst_w > 0 && dst_h > 0, "destination must be non-empty");
    if src.width() == dst_w && src.height() == dst_h {
        return src.clone();
    }
    let xt = taps(src.width(), dst_w, interp);
    let yt = taps(src.height(), dst_h, interp);

    // Horizontal pass: dst_w x src_h, f64.
    let mid_len = dst_w * src.height() * C;
    scratch.reserve(mid_len);
    let mid = &mut scratch.mid[..mid_len];
    mid.fill(0.0);
    for y in 0..src.height() {
        for (dx, tap) in xt.iter().enumerate() {
            let mut acc = [0.0_f64; C];
            for &(sx, weight) in tap {
                let px = src.pixel(sx, y);
                for c in 0..C {
                    acc[c] += f64::from(px[c]) * weight;
                }
            }
            let base = (y * dst_w + dx) * C;
            mid[base..base + C].copy_from_slice(&acc);
        }
    }

    let mut out = vec![0u8; dst_w * dst_h * C];
    for (dy, tap) in yt.iter().enumerate() {
        for dx in 0..dst_w {
            let mut acc = [0.0_f64; C];
            for &(sy, weight) in tap {
                let base = (sy * dst_w + dx) * C;
                for c in 0..C {
                    acc[c] += mid[base + c] * weight;
                }
            }
            let base = (dy * dst_w + dx) * C;
            for c in 0..C {
                out[base + c] = round_u8(acc[c]);
            }
        }
    }
    Image::from_vec(dst_w, dst_h, out).expect("buffer shape is consistent")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Gray;

    #[test]
    fn area_2x_downscale_averages_a_block() {
        // 2x2 blocks: 0, 40, 80, 200
        let mut img = Gray::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let v = match (x / 2, y / 2) {
                    (0, 0) => 0,
                    (1, 0) => 40,
                    (0, 1) => 120,
                    _ => 200,
                };
                img.put(x, y, v);
            }
        }
        let out = resize(&img, 2, 2, Interp::Area);
        assert_eq!(out.get(0, 0), 0);
        assert_eq!(out.get(1, 0), 40);
        assert_eq!(out.get(0, 1), 120);
        assert_eq!(out.get(1, 1), 200);

        // Bilinear samples only the block corners (0,0),(2,0),... of the source.
        let lin = resize(&img, 2, 2, Interp::Linear);
        assert_eq!(lin.get(0, 0), 0);
        assert_eq!(lin.get(1, 1), 200);
    }

    #[test]
    fn resize_with_reuses_scratch_and_matches() {
        let img = Gray::from_fn(9, 7, |x, y| [(x * 7 + y * 11) as u8]);
        let mut scratch = ResizeScratch::new();
        let once = resize_with(&img, 4, 3, Interp::Area, &mut scratch);
        let cap = scratch.capacity();
        for _ in 0..3 {
            let again = resize_with(&img, 4, 3, Interp::Area, &mut scratch);
            assert_eq!(again.as_slice(), once.as_slice());
        }
        assert_eq!(scratch.capacity(), cap, "scratch must not grow on reuse");
        assert_eq!(once.as_slice(), resize(&img, 4, 3, Interp::Area).as_slice());
        // Growing the destination grows the scratch, never shrinks it.
        let big = resize_with(&img, 9, 7, Interp::Linear, &mut scratch);
        assert_eq!(big.as_slice(), img.as_slice());
        assert!(scratch.capacity() >= cap);
    }

    #[test]
    fn constant_stays_constant() {
        let img = Gray::filled(7, 5, 123);
        for interp in [Interp::Area, Interp::Linear] {
            for (w, h) in [(3, 2), (14, 10), (5, 5)] {
                let out = resize(&img, w, h, interp);
                assert!(
                    out.as_slice().iter().all(|&v| v == 123),
                    "{interp:?} {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn area_upscale_is_nearest_neighbour() {
        // cv2 documents INTER_AREA zooming as nearest-like; each destination
        // pixel lies inside exactly one source pixel.
        let img = Gray::from_fn(4, 4, |x, y| [(x * 10 + y * 3) as u8]);
        let a = resize(&img, 8, 8, Interp::Area);
        assert_eq!(a.get(0, 0), 0);
        assert_eq!(a.get(1, 0), 0);
        assert_eq!(a.get(2, 0), 10);
        assert_eq!(a.get(3, 1), 10);
        assert_eq!(a.get(7, 7), 39);
    }
}
