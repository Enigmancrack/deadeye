//! Canny edge detector matching `cv2.Canny(gray, low, high)` with `apertureSize=3`
//! and `L2gradient=False` on `CV_8U` input.
//!
//! Pipeline: 3x3 Sobel (`BORDER_REFLECT_101`) -> L1 non-maximum suppression with
//! the classic `TG22 = tan(22.5 deg)` bucket split -> hysteresis with 8-connected
//! flood fill. Thresholds are compared against the *unscaled* Sobel sums, exactly
//! as OpenCV does for `apertureSize=3`, so v8's `Canny(gray, 40, 140)` call maps
//! to `canny(&gray, 40.0, 140.0)`.

use crate::image::Gray;

/// `tan(22.5 deg)`, the bucket boundary between axial and diagonal gradients.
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

fn sample(src: &Gray, x: i32, y: i32) -> f64 {
    f64::from(src.get(reflect101(x, src.width()), reflect101(y, src.height())))
}

/// Sobel gradients `(gx, gy)` of a gray image, `BORDER_REFLECT_101`.
///
/// Uses the aperture-3 `[1 0 -1]`-style kernels OpenCV applies with `scale=1`,
/// i.e. the values are four times the analytic derivative.
#[must_use]
pub fn sobel3(src: &Gray) -> (Vec<f64>, Vec<f64>) {
    let w = src.width();
    let h = src.height();
    let mut gx = vec![0.0; w * h];
    let mut gy = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as i32, y as i32);
            let tl = sample(src, xf - 1, yf - 1);
            let t = sample(src, xf, yf - 1);
            let tr = sample(src, xf + 1, yf - 1);
            let l = sample(src, xf - 1, yf);
            let r = sample(src, xf + 1, yf);
            let bl = sample(src, xf - 1, yf + 1);
            let b = sample(src, xf, yf + 1);
            let br = sample(src, xf + 1, yf + 1);
            gx[y * w + x] = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
            gy[y * w + x] = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
        }
    }
    (gx, gy)
}

/// 3x3 dilation with a rectangular structuring element (all ones).
#[must_use]
pub fn dilate3x3(src: &Gray) -> Gray {
    let w = src.width();
    let h = src.height();
    let mut out = Gray::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut any = false;
            for dy in -1..=1_i32 {
                for dx in -1..=1_i32 {
                    let sx = x as i32 + dx;
                    let sy = y as i32 + dy;
                    if sx >= 0
                        && sy >= 0
                        && (sx as usize) < w
                        && (sy as usize) < h
                        && src.get(sx as usize, sy as usize) != 0
                    {
                        any = true;
                    }
                }
            }
            if any {
                out.put(x, y, 255);
            }
        }
    }
    out
}

/// Canny edge map: `255` where an edge survives, `0` elsewhere.
///
/// `low` and `high` are the v8 thresholds (`40.0`, `140.0`).
#[must_use]
pub fn canny(src: &Gray, low: f64, high: f64) -> Gray {
    let w = src.width();
    let h = src.height();
    let (gx, gy) = sobel3(src);
    let mag: Vec<f64> = gx.iter().zip(&gy).map(|(a, b)| a.abs() + b.abs()).collect();

    // Non-maximum suppression, buckets decided from |gx| vs |gy|.
    let mut thin = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let m = mag[i];
            if m <= 0.0 {
                continue;
            }
            let a = gx[i].abs();
            let b = gy[i].abs();
            let (n1, n2) = if a > b && a * TG22 > b {
                // gradient mostly along x
                (neighbor(&mag, w, h, x as i32 - 1, y as i32), {
                    neighbor(&mag, w, h, x as i32 + 1, y as i32)
                })
            } else if b * TG22 > a {
                // gradient mostly along y
                (neighbor(&mag, w, h, x as i32, y as i32 - 1), {
                    neighbor(&mag, w, h, x as i32, y as i32 + 1)
                })
            } else if gx[i] * gy[i] > 0.0 {
                (neighbor(&mag, w, h, x as i32 - 1, y as i32 - 1), {
                    neighbor(&mag, w, h, x as i32 + 1, y as i32 + 1)
                })
            } else {
                (neighbor(&mag, w, h, x as i32 - 1, y as i32 + 1), {
                    neighbor(&mag, w, h, x as i32 + 1, y as i32 - 1)
                })
            };
            thin[i] = m > n1 && m >= n2;
        }
    }

    // Hysteresis: strong seeds, then 8-connected flood fill over weak pixels.
    let mut out = Gray::new(w, h);
    let mut strong = vec![false; w * h];
    let mut weak = vec![false; w * h];
    for i in 0..w * h {
        if thin[i] {
            if mag[i] > high {
                strong[i] = true;
            } else if mag[i] > low {
                weak[i] = true;
            }
        }
    }
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| strong[i]).collect();
    let mut keep = vec![false; w * h];
    while let Some(i) = stack.pop() {
        if keep[i] {
            continue;
        }
        keep[i] = true;
        let x = (i % w) as i32;
        let y = (i / w) as i32;
        for d in 0..8 {
            let nx = x + DX[d];
            let ny = y + DY[d];
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if weak[ni] && !keep[ni] {
                stack.push(ni);
            }
        }
    }
    for (dst, &kept) in out.as_mut_slice().iter_mut().zip(&keep) {
        if kept {
            *dst = 255;
        }
    }
    out
}

fn neighbor(mag: &[f64], w: usize, h: usize, x: i32, y: i32) -> f64 {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        0.0
    } else {
        mag[y as usize * w + x as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sobel_of_a_vertical_step() {
        // Left half 0, right half 255: gx is 4*255 on the transition columns.
        let img = Gray::from_fn(6, 3, |x, _| [if x < 3 { 0 } else { 255 }]);
        let (gx, gy) = sobel3(&img);
        assert_eq!(gx[8], 1020.0);
        assert_eq!(gx[9], 1020.0);
        assert!(gy.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn flat_image_has_no_edges() {
        let img = Gray::filled(8, 8, 42);
        let e = canny(&img, 40.0, 140.0);
        assert!(e.as_slice().iter().all(|&v| v == 0));
    }

    #[test]
    fn single_step_yields_one_pixel_thick_edge() {
        let img = Gray::from_fn(16, 8, |x, _| [if x < 8 { 0 } else { 255 }]);
        let e = canny(&img, 40.0, 140.0);
        let cols: Vec<(usize, usize)> = (0..8)
            .flat_map(|y| (0..16).map(move |x| (x, y)))
            .filter(|&(x, y)| e.get(x, y) != 0)
            .collect();
        assert_eq!(cols.len(), 8, "{cols:?}");
        assert!(cols.iter().all(|&(x, _)| x == 7), "{cols:?}");
    }

    #[test]
    fn noise_below_threshold_is_rejected() {
        let mut img = Gray::filled(10, 10, 100);
        img.put(5, 5, 120); // weak blob, gradient far below low
        let e = canny(&img, 40.0, 140.0);
        assert!(e.as_slice().iter().all(|&v| v == 0));
    }

    #[test]
    fn dilate_grows_by_one_pixel() {
        let mut img = Gray::new(5, 5);
        img.put(2, 2, 255);
        let d = dilate3x3(&img);
        let on: Vec<(usize, usize)> = (0..5)
            .flat_map(|y| (0..5).map(move |x| (x, y)))
            .filter(|&(x, y)| d.get(x, y) != 0)
            .collect();
        assert_eq!(on.len(), 9);
    }
}
