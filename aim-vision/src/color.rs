//! `cv2.cvtColor` equivalents used by the v8 pipeline.
//!
//! Constants reproduce OpenCV 5.0.0 byte output:
//! * luma `Y = 0.299 R + 0.587 G + 0.114 B`, evaluated in 14-bit fixed point
//!   (`(4899 R + 9617 G + 1868 B + 8192) >> 14`), same as `CV_RGB2GRAY`;
//! * `YCrCb` derives `Cr = 0.713 (R - Y) + 128`, `Cb = 0.564 (B - Y) + 128`
//!   from the integer `Y`, which is what `CV_BGR2YCrCb` does for `CV_8U`.

use crate::image::{Bgr, Gray, Image, Rgb};

/// Fixed-point weights for the Rec.601 luma combination (14-bit, OpenCV values).
const R2Y: i32 = 4899;
const G2Y: i32 = 9617;
const B2Y: i32 = 1868;
const YUV_SHIFT: i32 = 14;
const DELTA: f64 = 128.0;

/// Luma of one BGR triplet, rounded like `CV_RGB2GRAY`.
#[must_use]
pub fn luma(b: u8, g: u8, r: u8) -> u8 {
    let acc = i32::from(r) * R2Y + i32::from(g) * G2Y + i32::from(b) * B2Y + (1 << (YUV_SHIFT - 1));
    (acc >> YUV_SHIFT) as u8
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

/// BGR -> gray.
#[must_use]
pub fn bgr_to_gray(src: &Bgr) -> Gray {
    Gray::from_fn(src.width(), src.height(), |x, y| {
        let p = src.pixel(x, y);
        [luma(p[0], p[1], p[2])]
    })
}

/// Gray -> BGR (replicated planes).
#[must_use]
pub fn gray_to_bgr(src: &Gray) -> Bgr {
    Bgr::from_fn(src.width(), src.height(), |x, y| {
        let v = src.get(x, y);
        [v, v, v]
    })
}

/// BGR -> RGB (channel reversal).
#[must_use]
pub fn bgr_to_rgb(src: &Bgr) -> Rgb {
    Rgb::from_fn(src.width(), src.height(), |x, y| {
        let p = src.pixel(x, y);
        [p[2], p[1], p[0]]
    })
}

/// RGB -> BGR.
#[must_use]
pub fn rgb_to_bgr(src: &Rgb) -> Bgr {
    bgr_to_rgb(src)
}

/// BGR -> YCrCb, channel order `[Y, Cr, Cb]` (what OpenCV emits).
#[must_use]
pub fn bgr_to_ycrcb(src: &Bgr) -> Image<3> {
    Image::from_fn(src.width(), src.height(), |x, y| {
        let [b, g, r] = src.pixel(x, y);
        let yy = i32::from(luma(b, g, r));
        let cr = 0.713 * f64::from(i32::from(r) - yy) + DELTA;
        let cb = 0.564 * f64::from(i32::from(b) - yy) + DELTA;
        [yy as u8, round_u8(cr), round_u8(cb)]
    })
}

/// YCrCb -> BGR, inverse of [`bgr_to_ycrcb`] (full-range JPEG scaling).
#[must_use]
pub fn ycrcb_to_bgr(src: &Image<3>) -> Bgr {
    Bgr::from_fn(src.width(), src.height(), |x, y| {
        let [yy, cr, cb] = src.pixel(x, y);
        let yy = f64::from(yy);
        let r = yy + 1.402 * (f64::from(cr) - DELTA);
        let b = yy + 1.772 * (f64::from(cb) - DELTA);
        let g = (yy - 0.714 * (f64::from(cr) - DELTA) - 0.344 * (f64::from(cb) - DELTA)).max(0.0);
        [round_u8(b), round_u8(g), round_u8(r)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(b: u8, g: u8, r: u8) -> Bgr {
        Bgr::from_fn(1, 1, |_, _| [b, g, r])
    }

    #[test]
    fn luma_hand_values() {
        // 0.299 R + 0.587 G + 0.114 B
        assert_eq!(luma(0, 0, 0), 0);
        assert_eq!(luma(255, 255, 255), 255);
        assert_eq!(luma(255, 0, 0), 29); // 0.114 * 255 = 29.07
        assert_eq!(luma(0, 255, 0), 150); // 0.587 * 255 = 149.7
        assert_eq!(luma(0, 0, 255), 76); // 0.299 * 255 = 76.2
        assert_eq!(luma(100, 100, 100), 100);
    }

    #[test]
    fn bgr_to_rgb_reverses() {
        let img = one(10, 20, 30);
        assert_eq!(bgr_to_rgb(&img).pixel(0, 0), [30, 20, 10]);
        assert_eq!(bgr_to_rgb(&bgr_to_rgb(&img)).pixel(0, 0), [10, 20, 30]);
    }

    #[test]
    fn ycrcb_hand_values() {
        // values cross-checked against cv2.cvtColor(..., COLOR_BGR2YCrCb) 5.0.0
        assert_eq!(
            bgr_to_ycrcb(&one(100, 100, 100)).pixel(0, 0),
            [100, 128, 128]
        );
        assert_eq!(bgr_to_ycrcb(&one(0, 0, 255)).pixel(0, 0), [76, 255, 85]);
        assert_eq!(bgr_to_ycrcb(&one(255, 0, 0)).pixel(0, 0), [29, 107, 255]);
        assert_eq!(bgr_to_ycrcb(&one(0, 255, 0)).pixel(0, 0), [150, 21, 43]);
        assert_eq!(bgr_to_ycrcb(&one(200, 100, 50)).pixel(0, 0), [96, 95, 187]);
    }

    #[test]
    fn ycrcb_roundtrip_is_close() {
        let img = one(200, 100, 50);
        let back = ycrcb_to_bgr(&bgr_to_ycrcb(&img));
        let [b, g, r] = back.pixel(0, 0);
        assert!((i32::from(b) - 200).abs() <= 2, "b={b}");
        assert!((i32::from(g) - 100).abs() <= 2, "g={g}");
        assert!((i32::from(r) - 50).abs() <= 2, "r={r}");
    }
}
