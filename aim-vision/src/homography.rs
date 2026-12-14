//! Direct linear transform homography estimation (v8 `homography_dlt`) plus the
//! projective warp it feeds.

use crate::geom::{invert3, mul3, norm2, Mat3};
use crate::image::Image;

/// Similarity (isotropic) normalisation matrix used by the DLT.
fn normalising_transform(pts: &[[f64; 2]]) -> Mat3 {
    let n = pts.len() as f64;
    let cx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mean_dist = pts
        .iter()
        .map(|p| norm2([p[0] - cx, p[1] - cy]))
        .sum::<f64>()
        / n;
    let scale = std::f64::consts::SQRT_2 / (mean_dist + 1e-9);
    [
        [scale, 0.0, -scale * cx],
        [0.0, scale, -scale * cy],
        [0.0, 0.0, 1.0],
    ]
}

fn apply(m: &Mat3, p: [f64; 2]) -> [f64; 2] {
    let x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2];
    let y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2];
    let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
    if w.abs() < 1e-12 {
        [x, y]
    } else {
        [x / w, y / w]
    }
}

fn is_collinear(pts: &[[f64; 2]]) -> bool {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let (mut sxx, mut sxy, mut syy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for p in pts {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let half_tr = 0.5 * (sxx + syy);
    let disc = (half_tr * half_tr - (sxx * syy - sxy * sxy))
        .max(0.0)
        .sqrt();
    let l1 = half_tr + disc;
    let l2 = half_tr - disc;
    l1 <= 1e-12 || l2 <= 1e-12 * l1
}

/// Homography mapping `src` onto `dst` by normalised DLT.
///
/// Returns `None` for fewer than four correspondences, degenerate (collinear)
/// input, or a numerically unusable solution (`|H22| < 1e-12`). The result is
/// scaled so `H[2][2] == 1`, matching v8's `homography_dlt`.
#[must_use]
pub fn homography_dlt(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Mat3> {
    if src.len() != dst.len() || src.len() < 4 {
        return None;
    }
    // Four collinear points cannot determine a homography; the DLT would happily
    // return an arbitrary member of the family, so reject up front.
    if is_collinear(src) || is_collinear(dst) {
        return None;
    }
    let ts = normalising_transform(src);
    let td = normalising_transform(dst);

    let mut ata = [[0.0_f64; 9]; 9];
    for (sp, dp) in src.iter().zip(dst) {
        let [x, y] = apply(&ts, *sp);
        let [u, v] = apply(&td, *dp);
        let rows = [
            [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u],
            [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v],
        ];
        for row in rows {
            for (i, &ri) in row.iter().enumerate() {
                for (j, &rj) in row.iter().enumerate() {
                    ata[i][j] += ri * rj;
                }
            }
        }
    }

    let (_val, h) = crate::geom::smallest_eigenvector(ata);
    let hn: Mat3 = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
    let td_inv = invert3(&td)?;
    let mut m = mul3(&mul3(&td_inv, &hn), &ts);
    let norm = m[2][2];
    if norm.abs() < 1e-12 {
        return None;
    }
    for row in &mut m {
        for cell in row {
            *cell /= norm;
        }
    }
    if m.iter().flat_map(|r| r.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    Some(m)
}

/// Mean reprojection error of a homography over its own correspondences.
#[must_use]
pub fn homography_error(m: &Mat3, src: &[[f64; 2]], dst: &[[f64; 2]]) -> f64 {
    if src.is_empty() || src.len() != dst.len() {
        return f64::INFINITY;
    }
    let mut acc = 0.0;
    for (s, d) in src.iter().zip(dst) {
        let p = apply(m, *s);
        let dx = p[0] - d[0];
        let dy = p[1] - d[1];
        acc += (dx * dx + dy * dy).sqrt();
    }
    acc / src.len() as f64
}

/// Point mapped through a homography.
#[must_use]
pub fn project_homography(m: &Mat3, p: [f64; 2]) -> [f64; 2] {
    apply(m, p)
}

/// `cv2.warpPerspective(src, H, (w, h))` with `INTER_LINEAR` and zero border.
#[must_use]
pub fn warp_perspective<const C: usize>(src: &Image<C>, m: &Mat3, w: usize, h: usize) -> Image<C> {
    let inv = match invert3(m) {
        Some(v) => v,
        None => return Image::new(w, h),
    };
    let mut out = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = apply(&inv, [x as f64, y as f64]);
            if let Some(px) = crate::affine::bilinear_sample(src, p) {
                out.set_pixel(x, y, px);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Mat3, b: &Mat3, tol: f64) {
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (a[i][j] - b[i][j]).abs() <= tol,
                    "m[{i}][{j}]: {} vs {}",
                    a[i][j],
                    b[i][j]
                );
            }
        }
    }

    #[test]
    fn recovers_known_homography() {
        let truth: Mat3 = [
            [1.2, 0.1, -30.0],
            [-0.05, 0.9, 12.0],
            [0.0002, -0.0001, 1.0],
        ];
        let src = [
            [10.0, 20.0],
            [210.0, 30.0],
            [200.0, 180.0],
            [20.0, 210.0],
            [80.0, 90.0],
        ];
        let dst: Vec<[f64; 2]> = src.iter().map(|p| apply(&truth, *p)).collect();
        let est = homography_dlt(&src, &dst).unwrap();
        close(&est, &truth, 1e-9);
        assert!(homography_error(&est, &src, &dst) < 1e-9);
    }

    #[test]
    fn four_points_are_exact() {
        let src = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let dst = [[3.0, 4.0], [8.0, 5.0], [9.0, 12.0], [2.0, 11.0]];
        let est = homography_dlt(&src, &dst).unwrap();
        for (s, d) in src.iter().zip(&dst) {
            let p = project_homography(&est, *s);
            assert!((p[0] - d[0]).abs() < 1e-9 && (p[1] - d[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn collinear_points_are_rejected() {
        let src = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let dst = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        assert!(homography_dlt(&src, &dst).is_none());
    }

    #[test]
    fn too_few_points_are_rejected() {
        let src = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        assert!(homography_dlt(&src, &src).is_none());
    }
}
