//! `estimateAffinePartial2D` (4-DoF similarity) with LMeDS, plus
//! `warpAffine` with bilinear sampling.

use crate::geom::Mat3;
use crate::image::Image;

/// Robust estimator selector, mirroring `cv2.estimateAffinePartial2D(method=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineMethod {
    /// `cv2.LMEDS`
    Lmeds,
    /// `cv2.RANSAC` (points on a similarity are still fitted exactly)
    Ransac,
}

/// Number of correspondences a minimal similarity sample needs.
const MIN_SAMPLE: usize = 2;
/// RANSAC reprojection threshold in pixels (OpenCV default).
const RANSAC_THRESHOLD: f64 = 3.0;
/// Upper bound on random minimal samples when the exhaustive enumeration is too big.
const MAX_RANDOM_TRIES: usize = 1000;

fn apply(m: &Mat3, p: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2],
    ]
}

/// Map a 2D point through an affine/similarity matrix.
#[must_use]
pub fn transform_point(m: &Mat3, p: [f64; 2]) -> [f64; 2] {
    apply(m, p)
}

/// Least-squares 4-DoF similarity `[a -b tx; b a ty; 0 0 1]` mapping `src` to `dst`.
///
/// Closed form: the rotation+scale part is the 2D Procrustes solution
/// (`a = <p,q>/<p,p>`, `b = <p x q>/<p,p>` about the centroids), then the
/// translation follows from the centroids.
#[must_use]
pub fn fit_affine_partial_ls(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Mat3> {
    if src.len() != dst.len() || src.len() < MIN_SAMPLE {
        return None;
    }
    let n = src.len() as f64;
    let smx = src.iter().map(|p| p[0]).sum::<f64>() / n;
    let smy = src.iter().map(|p| p[1]).sum::<f64>() / n;
    let dmx = dst.iter().map(|p| p[0]).sum::<f64>() / n;
    let dmy = dst.iter().map(|p| p[1]).sum::<f64>() / n;

    let mut den = 0.0;
    let mut aa = 0.0;
    let mut bb = 0.0;
    for (s, d) in src.iter().zip(dst) {
        let px = s[0] - smx;
        let py = s[1] - smy;
        let qx = d[0] - dmx;
        let qy = d[1] - dmy;
        den += px * px + py * py;
        aa += px * qx + py * qy;
        bb += px * qy - py * qx;
    }
    if den < 1e-12 {
        return None;
    }
    let a = aa / den;
    let b = bb / den;
    let tx = dmx - a * smx + b * smy;
    let ty = dmy - b * smx - a * smy;
    let m: Mat3 = [[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]];
    if m.iter().flat_map(|row| row.iter()).all(|v| v.is_finite()) {
        Some(m)
    } else {
        None
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::INFINITY;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

fn squared_residuals(m: &Mat3, src: &[[f64; 2]], dst: &[[f64; 2]]) -> Vec<f64> {
    src.iter()
        .zip(dst)
        .map(|(s, d)| {
            let p = apply(m, *s);
            let dx = p[0] - d[0];
            let dy = p[1] - d[1];
            dx * dx + dy * dy
        })
        .collect()
}

/// Deterministic xorshift, used only for the non-exhaustive sampling path.
struct Rng(u64);

impl Rng {
    fn next_usize(&mut self, bound: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x % bound as u64) as usize
    }
}

/// Candidate minimal samples: every 2-subset when that is affordable, otherwise
/// a fixed pseudo-random sequence (deterministic across runs).
fn minimal_samples(n: usize) -> Vec<[usize; MIN_SAMPLE]> {
    let total = n * (n - 1) / 2;
    if total <= MAX_RANDOM_TRIES {
        let mut out = Vec::with_capacity(total);
        for i in 0..n {
            for j in i + 1..n {
                out.push([i, j]);
            }
        }
        out
    } else {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(MAX_RANDOM_TRIES);
        while out.len() < MAX_RANDOM_TRIES {
            let i = rng.next_usize(n);
            let j = rng.next_usize(n);
            if i != j {
                out.push([i.min(j), i.max(j)]);
            }
        }
        out
    }
}

/// `cv2.estimateAffinePartial2D(src, dst, method=...)`.
///
/// Returns the 3x3 similarity matrix and the per-point inlier mask. The robust
/// stage samples minimal 2-point similarities, scores them by the *median*
/// squared residual (LMeDS) or by the inlier count (RANSAC), and then refits the
/// closed form on the winning inlier set.
#[must_use]
pub fn estimate_affine_partial_2d(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    method: AffineMethod,
) -> Option<(Mat3, Vec<bool>)> {
    if src.len() != dst.len() || src.len() < MIN_SAMPLE {
        return None;
    }
    if src.len() == MIN_SAMPLE {
        let m = fit_affine_partial_ls(src, dst)?;
        return Some((m, vec![true; src.len()]));
    }

    let mut best: Option<(f64, usize, Mat3)> = None;
    for sample in minimal_samples(src.len()) {
        let s: Vec<[f64; 2]> = sample.iter().map(|&i| src[i]).collect();
        let d: Vec<[f64; 2]> = sample.iter().map(|&i| dst[i]).collect();
        let Some(m) = fit_affine_partial_ls(&s, &d) else {
            continue;
        };
        let mut res = squared_residuals(&m, src, dst);
        let score = match method {
            AffineMethod::Lmeds => median(&mut res),
            AffineMethod::Ransac => {
                let thr = RANSAC_THRESHOLD * RANSAC_THRESHOLD;
                -(res.iter().filter(|&&r| r <= thr).count() as f64)
            }
        };
        if best.as_ref().is_none_or(|(b, _, _)| score < *b) {
            best = Some((score, sample[0], m));
        }
    }
    let (_, _, model) = best?;

    let residuals = squared_residuals(&model, src, dst);
    let inliers: Vec<bool> = match method {
        AffineMethod::Lmeds => {
            // OpenCV: sigma = 2.5 * 1.4826 * (1 + 5/(n-2)) * sqrt(median residual)
            let mut res = residuals.clone();
            let med = median(&mut res);
            let sigma = 2.5 * 1.4826 * (1.0 + 5.0 / (src.len() - MIN_SAMPLE) as f64) * med.sqrt();
            let thr = (3.0 * sigma * sigma).max(1e-9);
            residuals.iter().map(|&r| r <= thr).collect()
        }
        AffineMethod::Ransac => {
            let thr = RANSAC_THRESHOLD * RANSAC_THRESHOLD;
            residuals.iter().map(|&r| r <= thr).collect()
        }
    };

    let mut in_src = Vec::new();
    let mut in_dst = Vec::new();
    for (i, &ok) in inliers.iter().enumerate() {
        if ok {
            in_src.push(src[i]);
            in_dst.push(dst[i]);
        }
    }
    if in_src.len() >= MIN_SAMPLE {
        let refined = fit_affine_partial_ls(&in_src, &in_dst)?;
        return Some((refined, inliers));
    }
    Some((model, inliers))
}

/// Bilinear sample at a fractional position.
///
/// Mirrors OpenCV's `remap`/`warpAffine` with `BORDER_CONSTANT`: a destination
/// pixel is interpolated only when the floor of its source coordinate lands in
/// `[0, w-2] x [0, h-2]`; every other pixel takes the border value (`0`),
/// including the last source row/column. Returns `None` for that border case.
#[must_use]
pub fn bilinear_sample<const C: usize>(src: &Image<C>, p: [f64; 2]) -> Option<[u8; C]> {
    let (w, h) = (src.width(), src.height());
    if w < 2 || h < 2 || !p[0].is_finite() || !p[1].is_finite() || p[0] < 0.0 || p[1] < 0.0 {
        return None;
    }
    let fx0 = p[0].floor();
    let fy0 = p[1].floor();
    if fx0 > (w - 2) as f64 || fy0 > (h - 2) as f64 {
        return None;
    }
    let x0 = fx0 as usize;
    let y0 = fy0 as usize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let fx = p[0] - fx0;
    let fy = p[1] - fy0;

    let p00 = src.pixel(x0, y0);
    let p10 = src.pixel(x1, y0);
    let p01 = src.pixel(x0, y1);
    let p11 = src.pixel(x1, y1);
    let mut out = [0u8; C];
    for (c, slot) in out.iter_mut().enumerate() {
        let top = f64::from(p00[c]) * (1.0 - fx) + f64::from(p10[c]) * fx;
        let bot = f64::from(p01[c]) * (1.0 - fx) + f64::from(p11[c]) * fx;
        let v = top * (1.0 - fy) + bot * fy;
        *slot = if v <= 0.0 {
            0
        } else if v >= 255.0 {
            255
        } else {
            (v + 0.5) as u8
        };
    }
    Some(out)
}

/// `cv2.warpAffine(src, M, (w, h), borderValue=0)` with `INTER_LINEAR`.
#[must_use]
pub fn warp_affine<const C: usize>(src: &Image<C>, m: &Mat3, w: usize, h: usize) -> Image<C> {
    let Some(inv) = crate::geom::invert3(m) else {
        return Image::new(w, h);
    };
    let mut out = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            if let Some(px) = bilinear_sample(src, apply(&inv, [x as f64, y as f64])) {
                out.set_pixel(x, y, px);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Gray;

    #[test]
    fn ls_recovers_known_similarity() {
        let m: Mat3 = [[0.5, -0.3, 12.0], [0.3, 0.5, -7.0], [0.0, 0.0, 1.0]];
        let src = [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [5.0, 3.0],
        ];
        let dst: Vec<[f64; 2]> = src.iter().map(|p| apply(&m, *p)).collect();
        let est = fit_affine_partial_ls(&src, &dst).unwrap();
        for i in 0..2 {
            for j in 0..3 {
                assert!((est[i][j] - m[i][j]).abs() < 1e-12, "{est:?} vs {m:?}");
            }
        }
    }

    #[test]
    fn lmeds_ignores_one_gross_outlier() {
        let m: Mat3 = [[0.8, -0.1, 3.0], [0.1, 0.8, -2.0], [0.0, 0.0, 1.0]];
        let mut src = vec![
            [0.0, 0.0],
            [40.0, 2.0],
            [41.0, 39.0],
            [1.0, 41.0],
            [20.0, 20.0],
            [35.0, 8.0],
        ];
        let mut dst: Vec<[f64; 2]> = src.iter().map(|p| apply(&m, *p)).collect();
        src.push([10.0, 10.0]);
        dst.push([300.0, -400.0]);
        let (est, mask) = estimate_affine_partial_2d(&src, &dst, AffineMethod::Lmeds).unwrap();
        assert_eq!(mask, vec![true, true, true, true, true, true, false]);
        for i in 0..2 {
            for j in 0..3 {
                assert!((est[i][j] - m[i][j]).abs() < 1e-9, "{est:?} vs {m:?}");
            }
        }
    }

    #[test]
    fn degenerate_input_is_rejected() {
        let pts = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]];
        assert!(fit_affine_partial_ls(&pts, &pts).is_none());
        assert!(estimate_affine_partial_2d(&pts, &pts, AffineMethod::Lmeds).is_none());
    }

    #[test]
    fn warp_affine_upsamples_a_constant() {
        let src = Gray::filled(4, 4, 77);
        let m: Mat3 = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
        let out = warp_affine(&src, &m, 8, 8);
        // The far border falls outside the source and must stay black.
        assert_eq!(out.get(0, 0), 77);
        assert_eq!(out.get(7, 7), 0);
    }
}
