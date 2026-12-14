//! Parity against cv2 5.0.0 goldens for `cvtColor` and `resize`.
//!
//! Goldens live in `tests/data/` and were produced by
//! `/tmp/opencode/t4-gen-golden.py` (`cv2.cvtColor`, `cv2.resize`).

mod support;

use aim_vision::{bgr_to_gray, bgr_to_rgb, bgr_to_ycrcb, resize, Interp};
use support::*;

/// Colour conversion is expected to be bit-exact: the fixed-point constants are
/// OpenCV's own, so the only tolerated delta is zero.
#[test]
fn color_conversion_is_bit_exact() {
    let bgr = load_c3("bgr8x8.txt");
    for (name, mine, reference) in [
        (
            "BGR2GRAY",
            bgr_to_gray(&bgr).into_vec(),
            load_gray("gray8x8.txt").into_vec(),
        ),
        (
            "BGR2RGB",
            bgr_to_rgb(&bgr).into_vec(),
            load_c3("rgb8x8.txt").into_vec(),
        ),
        (
            "BGR2YCrCb",
            bgr_to_ycrcb(&bgr).into_vec(),
            load_c3("ycrcb8x8.txt").into_vec(),
        ),
    ] {
        let (max, count) = max_diff(&mine, &reference);
        println!(
            "{name}: max |delta| {max} LSB over {} samples ({count} differ)",
            mine.len()
        );
        assert_eq!(max, 0, "{name} is not bit-exact");
    }
}

/// INTER_AREA on an exact 2x downscale must reproduce cv2 byte for byte.
#[test]
fn resize_area_downscale_is_bit_exact() {
    let bgr = load_c3("bgr8x8.txt");
    for (w, h) in [(4, 4), (3, 3)] {
        let mine = resize(&bgr, w, h, Interp::Area).into_vec();
        let reference = load_c3(&format!("area{w}x{h}.txt")).into_vec();
        let (max, count) = max_diff(&mine, &reference);
        println!("area {w}x{h}: max |delta| {max} LSB ({count} samples differ)");
        if w == 4 && h == 4 {
            assert_eq!(max, 0, "2x INTER_AREA must be exact");
        } else {
            // Non-integer ratios: weight quantisation can shift a sample by 1 LSB.
            assert!(max <= 1, "area {w}x{h}: max {max} exceeds 1 LSB");
        }
    }
}

/// Bilinear resampling agrees with cv2 within one LSB (fixed-point vs f64
/// rounding differences only).
#[test]
fn resize_linear_matches_within_one_lsb() {
    let bgr = load_c3("bgr8x8.txt");
    for (w, h) in [(4, 4), (3, 3), (5, 5), (16, 16)] {
        let mine = resize(&bgr, w, h, Interp::Linear).into_vec();
        let reference = load_c3(&format!("lin{w}x{h}.txt")).into_vec();
        let (max, count) = max_diff(&mine, &reference);
        println!("linear {w}x{h}: max |delta| {max} LSB ({count} samples differ)");
        assert!(max <= 1, "linear {w}x{h}: max {max} exceeds 1 LSB");
    }
}

/// INTER_AREA zooming behaves like nearest neighbour in OpenCV, not bilinear.
#[test]
fn resize_area_upscale_matches_cv2_nearest_behaviour() {
    let bgr = load_c3("bgr8x8.txt");
    let mine = resize(&bgr, 16, 16, Interp::Area).into_vec();
    let reference = load_c3("area16x16.txt").into_vec();
    let (max, count) = max_diff(&mine, &reference);
    println!("area 16x16 (upscale): max |delta| {max} LSB ({count} samples differ)");
    assert_eq!(
        max, 0,
        "INTER_AREA upscale must mirror cv2's nearest behaviour"
    );
}

/// The 5 hand-picked pixels pin the Rec.601 constants independently of the
/// random 8x8 fixture.
#[test]
fn luma_and_ycrcb_hand_values_match_cv2() {
    let px = load_c3("ptr_bgr.txt");
    assert_eq!(
        max_diff(
            bgr_to_gray(&px).as_slice(),
            load_gray("ptr_gray.txt").as_slice()
        )
        .0,
        0
    );
    assert_eq!(
        max_diff(
            bgr_to_ycrcb(&px).as_slice(),
            load_c3("ptr_ycrcb.txt").as_slice()
        )
        .0,
        0
    );
}
