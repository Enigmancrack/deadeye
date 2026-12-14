//! Kernel tests: pure byte-slice conversions, no camera, no files beyond the two
//! tiny JPEG fixtures in `tests/data/`.
//!
//! Expected values were derived by hand from the fixed-point BT.601 form in
//! `src/kernels.rs`:
//! `R = (298*(Y-16) + 409*(V-128) + 128) >> 8` etc.

use aim_capture::{
    mjpg_to_bgr8, mjpg_to_rgb8, rgb8_to_bgr8_in_place, yuyv_row_bytes, yuyv_to_bgr8,
    yuyv_to_bgr8_packed, yuyv_to_rgb8, yuyv_to_rgb8_packed, CaptureError,
};

/// 32x24 solid red (BGR 0,0,255 encoded as JPEG q95) — 647 bytes.
const RED_JPG: &[u8] = include_bytes!("data/red32x24.jpg");
/// 64x48 vertical gradient — 925 bytes.
const GRAD_JPG: &[u8] = include_bytes!("data/grad64x48.jpg");

const RED_W: usize = 32;
const RED_H: usize = 24;

fn gray_frame(width: usize, height: usize, y: u8) -> Vec<u8> {
    let mut src = vec![0u8; yuyv_row_bytes(width) * height];
    for px in src.chunks_exact_mut(4) {
        px.copy_from_slice(&[y, 128, y, 128]);
    }
    src
}

#[test]
fn yuyv_row_bytes_tracks_macropixels() {
    assert_eq!(yuyv_row_bytes(0), 0);
    assert_eq!(yuyv_row_bytes(1), 4);
    assert_eq!(yuyv_row_bytes(2), 4);
    assert_eq!(yuyv_row_bytes(3), 8);
    assert_eq!(yuyv_row_bytes(640), 1280);
    assert_eq!(yuyv_row_bytes(641), 1284);
}

#[test]
fn yuyv_neutral_gray_decodes_to_130() {
    // 2x1: one macropixel, both pixels neutral luma 128.
    let src = [128u8, 128, 128, 128];
    let mut rgb = [0u8; 6];
    yuyv_to_rgb8(&src, 4, 2, 1, &mut rgb).expect("2x1 rgb");
    assert_eq!(rgb, [130, 130, 130, 130, 130, 130]);

    let mut bgr = [0u8; 6];
    yuyv_to_bgr8(&src, 4, 2, 1, &mut bgr).expect("2x1 bgr");
    assert_eq!(bgr, [130, 130, 130, 130, 130, 130]);
}

#[test]
fn yuyv_red_primaries_in_rgb_and_bgr() {
    // Y=76 U=85 V=255 is the classic "red" YUV triple.
    let src = [76u8, 85, 76, 255];
    let mut rgb = [0u8; 6];
    yuyv_to_rgb8(&src, 4, 2, 1, &mut rgb).expect("red rgb");
    assert_eq!(&rgb[..3], &[255, 0, 0]);
    assert_eq!(&rgb[3..], &[255, 0, 0]);

    let mut bgr = [0u8; 6];
    yuyv_to_bgr8(&src, 4, 2, 1, &mut bgr).expect("red bgr");
    assert_eq!(&bgr[..3], &[0, 0, 255]);
    assert_eq!(&bgr[3..], &[0, 0, 255]);
}

#[test]
fn yuyv_clamps_out_of_gamut_values() {
    let src = [255u8, 0, 255, 0];
    let mut rgb = [0u8; 6];
    yuyv_to_rgb8(&src, 4, 2, 1, &mut rgb).expect("clamp rgb");
    assert_eq!(&rgb[..3], &[74, 255, 20]);

    let mut black = [0xFFu8; 6];
    yuyv_to_rgb8(&[16, 128, 16, 128], 4, 2, 1, &mut black).expect("black");
    assert_eq!(black, [0u8; 6]);

    let mut white = [0u8; 6];
    yuyv_to_rgb8(&[235, 128, 235, 128], 4, 2, 1, &mut white).expect("white");
    assert_eq!(white, [255u8; 6]);
}

#[test]
fn yuyv_odd_width_uses_last_macropixel_chroma() {
    // 3x1: two macropixels; the second macropixel's Y1 byte (index 6) is the
    // unused 4th luma sample and must be ignored.
    let mut src = vec![128u8; yuyv_row_bytes(3)];
    src[6] = 0xAA; // unused luma of the last macropixel, must be ignored
    let mut rgb = [0u8; 9];
    yuyv_to_rgb8(&src, yuyv_row_bytes(3), 3, 1, &mut rgb).expect("odd width");
    assert_eq!(rgb, [130u8; 9]);
}

#[test]
fn yuyv_odd_width_honours_padded_stride() {
    // 3x2 with stride 12 (8 used + 4 padding per row).
    let stride = 12;
    let mut src = vec![0x5Au8; stride * 2];
    src[0..8].copy_from_slice(&[128, 128, 128, 128, 128, 128, 0xAA, 128]);
    src[stride..stride + 8].copy_from_slice(&[16, 128, 16, 128, 16, 128, 0xAA, 128]);

    let mut rgb = [0xFFu8; 18];
    yuyv_to_rgb8(&src, stride, 3, 2, &mut rgb).expect("odd stride");
    assert_eq!(&rgb[..9], &[130u8; 9]);
    assert_eq!(&rgb[9..], &[0u8; 9]);
}

#[test]
fn yuyv_stride_padding_is_skipped() {
    // 2x2, stride 12: 4 pixel bytes + 8 padding bytes per row.
    let stride = 12;
    let mut src = vec![0x99u8; stride * 2];
    src[0..4].copy_from_slice(&[128, 128, 128, 128]);
    src[stride..stride + 4].copy_from_slice(&[16, 128, 16, 128]);

    let mut dst = [0x7Fu8; 12];
    yuyv_to_rgb8(&src, stride, 2, 2, &mut dst).expect("strided 2x2");
    assert_eq!(&dst[..6], &[130u8; 6], "row 0 = neutral gray");
    assert_eq!(&dst[6..], &[0u8; 6], "row 1 = black");
}

#[test]
fn yuyv_packed_helpers_match_explicit_stride() {
    let width = 6;
    let height = 4;
    let src = gray_frame(width, height, 128);
    let mut explicit = vec![0u8; width * height * 3];
    let mut packed = vec![0u8; width * height * 3];
    yuyv_to_rgb8(&src, width * 2, width, height, &mut explicit).unwrap();
    yuyv_to_rgb8_packed(&src, width, height, &mut packed).unwrap();
    assert_eq!(explicit, packed);
    assert!(explicit.iter().all(|&b| b == 130));

    let mut bgr_explicit = vec![0u8; width * height * 3];
    let mut bgr_packed = vec![0u8; width * height * 3];
    yuyv_to_bgr8(&src, width * 2, width, height, &mut bgr_explicit).unwrap();
    yuyv_to_bgr8_packed(&src, width, height, &mut bgr_packed).unwrap();
    assert_eq!(bgr_explicit, bgr_packed);
}

#[test]
fn yuyv_rejects_truncated_source() {
    let src = [128u8; 3];
    let mut dst = [0u8; 6];
    let err = yuyv_to_rgb8(&src, 4, 2, 1, &mut dst).unwrap_err();
    assert!(
        matches!(err, CaptureError::BufferTooSmall { needed: 4, got: 3 }),
        "got {err:?}"
    );
}

#[test]
fn yuyv_rejects_short_destination() {
    let src = [128u8; 4];
    let mut dst = [0u8; 5];
    let err = yuyv_to_rgb8(&src, 4, 2, 1, &mut dst).unwrap_err();
    assert!(
        matches!(err, CaptureError::BufferTooSmall { needed: 6, got: 5 }),
        "got {err:?}"
    );
}

#[test]
fn yuyv_rejects_stride_shorter_than_a_row() {
    let src = [128u8; 8];
    let mut dst = [0u8; 6];
    let err = yuyv_to_rgb8(&src, 2, 2, 1, &mut dst).unwrap_err();
    assert!(
        matches!(
            err,
            CaptureError::InvalidGeometry {
                width: 2,
                height: 1,
                stride: 2
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn yuyv_full_frame_640x480_is_correct_size() {
    let (w, h) = (640usize, 480usize);
    let src = gray_frame(w, h, 128);
    assert_eq!(src.len(), 640 * 480 * 2);
    let mut dst = vec![0u8; w * h * 3];
    yuyv_to_rgb8(&src, w * 2, w, h, &mut dst).expect("full frame");
    assert_eq!(dst.len(), 921_600);
    let sum: u64 = dst.iter().map(|&b| u64::from(b)).sum();
    assert_eq!(sum, 921_600 * 130);
}

#[test]
fn yuyv_kernel_throughput_beats_60fps() {
    let (w, h) = (640usize, 480usize);
    let src = gray_frame(w, h, 128);
    let mut dst = vec![0u8; w * h * 3];
    let iterations = 200;
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        yuyv_to_bgr8(&src, w * 2, w, h, &mut dst).expect("throughput frame");
    }
    let elapsed = start.elapsed();
    let per_frame_ms = elapsed.as_secs_f64() * 1000.0 / f64::from(iterations);
    println!(
        "yuyv->bgr8 640x480: {per_frame_ms:.3} ms/frame = {:.0} fps, {:.0} MPix/s",
        1000.0 / per_frame_ms,
        (w * h) as f64 / (per_frame_ms / 1000.0) / 1e6
    );
    assert!(
        per_frame_ms < 16.0,
        "scalar kernel too slow: {per_frame_ms:.3} ms/frame"
    );
}

#[test]
fn mjpg_decodes_solid_red_to_rgb() {
    let mut dst = vec![0u8; RED_W * RED_H * 3];
    mjpg_to_rgb8(RED_JPG, RED_W, RED_H, &mut dst).expect("red jpeg");
    let center = ((RED_H / 2) * RED_W + RED_W / 2) * 3;
    let (r, g, b) = (dst[center], dst[center + 1], dst[center + 2]);
    println!("red jpeg center rgb = ({r}, {g}, {b})");
    assert!(r >= 250, "red channel {r}");
    assert!(g <= 4, "green channel {g}");
    assert!(b <= 4, "blue channel {b}");
}

#[test]
fn mjpg_decodes_solid_red_to_bgr() {
    let mut dst = vec![0u8; RED_W * RED_H * 3];
    mjpg_to_bgr8(RED_JPG, RED_W, RED_H, &mut dst).expect("red jpeg bgr");
    let center = ((RED_H / 2) * RED_W + RED_W / 2) * 3;
    let (b, g, r) = (dst[center], dst[center + 1], dst[center + 2]);
    println!("red jpeg center bgr = ({b}, {g}, {r})");
    assert!(b <= 4, "blue channel {b}");
    assert!(g <= 4, "green channel {g}");
    assert!(r >= 250, "red channel {r}");
}

#[test]
fn mjpg_decodes_gradient_of_other_geometry() {
    let (w, h) = (64usize, 48usize);
    let mut dst = vec![0u8; w * h * 3];
    mjpg_to_rgb8(GRAD_JPG, w, h, &mut dst).expect("gradient jpeg");
    // Row 0 of the encoded image is BGR(0,128,255) => RGB(255,128,0).
    let (r, g, b) = (dst[0], dst[1], dst[2]);
    println!("gradient top-left rgb = ({r}, {g}, {b})");
    assert!(r > 240 && b < 16, "top-left rgb = ({r}, {g}, {b})");
}

#[test]
fn mjpg_rejects_wrong_dimensions() {
    let mut dst = vec![0u8; 640 * 480 * 3];
    let err = mjpg_to_rgb8(RED_JPG, 640, 480, &mut dst).unwrap_err();
    assert!(
        matches!(
            err,
            CaptureError::DimensionMismatch {
                expected: (640, 480),
                got: (32, 24)
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn mjpg_truncated_payload_returns_error_not_panic() {
    let half = RED_JPG.len() / 2;
    let mut dst = vec![0u8; RED_W * RED_H * 3];
    let err = mjpg_to_rgb8(&RED_JPG[..half], RED_W, RED_H, &mut dst).unwrap_err();
    println!("truncated jpeg error: {err}");
    assert!(matches!(err, CaptureError::Decode(_)), "got {err:?}");

    // Cut inside the entropy-coded scan (60% of the file): still a clean error.
    let mid = RED_JPG.len() * 6 / 10;
    let err = mjpg_to_rgb8(&RED_JPG[..mid], RED_W, RED_H, &mut dst).unwrap_err();
    println!("mid-scan jpeg error: {err}");
    assert!(matches!(err, CaptureError::Decode(_)), "got {err:?}");

    // Cutting only the trailing EOI marker is tolerated by zune-jpeg and yields a
    // complete image; informational, not a contract we assert.
    let tail_cut = mjpg_to_rgb8(&RED_JPG[..RED_JPG.len() - 3], RED_W, RED_H, &mut dst);
    println!("tail-cut jpeg result: {tail_cut:?}");
}

#[test]
fn mjpg_rejects_non_jpeg_and_empty_payload() {
    let mut dst = vec![0u8; 4 * 4 * 3];
    assert!(matches!(
        mjpg_to_rgb8(b"definitely not a jpeg", 4, 4, &mut dst),
        Err(CaptureError::NotJpeg)
    ));
    assert!(matches!(
        mjpg_to_rgb8(&[], 4, 4, &mut dst),
        Err(CaptureError::NotJpeg)
    ));
    assert!(matches!(
        mjpg_to_rgb8(&[0xFF], 4, 4, &mut dst),
        Err(CaptureError::NotJpeg)
    ));
}

#[test]
fn mjpg_rejects_short_destination_before_decoding() {
    let mut dst = [0u8; 10];
    let err = mjpg_to_rgb8(RED_JPG, RED_W, RED_H, &mut dst).unwrap_err();
    assert!(
        matches!(
            err,
            CaptureError::BufferTooSmall {
                needed: 2304,
                got: 10
            }
        ),
        "got {err:?}"
    );
}

#[test]
fn mjpg_rejects_zero_geometry() {
    let mut dst = vec![0u8; 4];
    assert!(matches!(
        mjpg_to_rgb8(RED_JPG, 0, 0, &mut dst),
        Err(CaptureError::InvalidGeometry { .. })
    ));
}

#[test]
fn rgb8_to_bgr8_in_place_swaps_red_and_blue() {
    let mut buf = [1u8, 2, 3, 4, 5, 6];
    rgb8_to_bgr8_in_place(&mut buf).expect("swap");
    assert_eq!(buf, [3, 2, 1, 6, 5, 4]);

    let mut bad = [1u8, 2, 3, 4];
    let err = rgb8_to_bgr8_in_place(&mut bad).unwrap_err();
    assert!(
        matches!(
            err,
            CaptureError::MisalignedBuffer {
                len: 4,
                channels: 3
            }
        ),
        "got {err:?}"
    );
}
