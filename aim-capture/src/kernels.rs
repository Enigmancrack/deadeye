//! Pixel conversion kernels: YUYV → RGB8/BGR8 and MJPG → RGB8/BGR8.
//!
//! Every function is a pure function over byte slices — no device, no global
//! state, no allocation on the success path — so the whole crate is testable on
//! synthetic buffers without a camera.
//!
//! # Colour maths
//!
//! YUYV is BT.601 limited range (`Y` in 16..235, `U`/`V` in 16..240), which is
//! what UVC cameras emit and what OpenCV's `COLOR_YUV2BGR_YUYV` assumes. The
//! kernel uses the classic fixed-point form so results are bit-identical across
//! machines (no `f32` rounding differences):
//!
//! ```text
//! R = (298*(Y-16) + 409*(V-128) + 128) >> 8
//! G = (298*(Y-16) - 100*(U-128) - 208*(V-128) + 128) >> 8
//! B = (298*(Y-16) + 516*(U-128) + 128) >> 8
//! ```
//!
//! Clamping happens after the shift, so out-of-gamut primaries saturate exactly
//! like they do in `libyuv`.
//!
//! # Stride
//!
//! YUYV rows are frequently padded (`stride != width * 2`) because the driver
//! aligns rows to 16/32 bytes. The public kernels therefore take the row stride
//! explicitly and ignore the padding bytes; [`yuyv_to_rgb8_packed`] and
//! [`yuyv_to_bgr8_packed`] are the `stride = 2 * width` shortcuts.

use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use crate::error::CaptureError;

/// Bytes of one YUYV row that carry pixels for `width` pixels.
///
/// One macropixel is 4 bytes (`Y0 U Y1 V`) and covers two pixels, so an odd
/// width rounds up: the last macropixel's second luma sample is padding, but its
/// chroma still applies to the last pixel.
pub const fn yuyv_row_bytes(width: usize) -> usize {
    width.div_ceil(2) * 4
}

#[inline]
fn clamp_u8(value: i32) -> u8 {
    if value < 0 {
        0
    } else if value > 255 {
        255
    } else {
        value as u8
    }
}

/// One BT.601 limited-range YUV triple to RGB, fixed point.
#[inline]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let c = i32::from(y) - 16;
    let d = i32::from(u) - 128;
    let e = i32::from(v) - 128;
    let luma = 298 * c;
    let r = (luma + 409 * e + 128) >> 8;
    let g = (luma - 100 * d - 208 * e + 128) >> 8;
    let b = (luma + 516 * d + 128) >> 8;
    (clamp_u8(r), clamp_u8(g), clamp_u8(b))
}

#[inline]
fn store_px(px: &mut [u8], r: u8, g: u8, b: u8, swap: bool) {
    if swap {
        px[0] = b;
        px[1] = g;
        px[2] = r;
    } else {
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
}

/// Convert one YUYV row (or at least its first [`yuyv_row_bytes`] bytes) into
/// `width * 3` interleaved output bytes.
#[inline]
fn yuyv_row(row: &[u8], out: &mut [u8], width: usize, swap: bool) {
    let macropixels = width.div_ceil(2);
    let usable = &row[..macropixels * 4];
    for (pair, macro_px) in usable.chunks_exact(4).enumerate() {
        let (r0, g0, b0) = yuv_to_rgb(macro_px[0], macro_px[1], macro_px[3]);
        let (r1, g1, b1) = yuv_to_rgb(macro_px[2], macro_px[1], macro_px[3]);
        let x = pair * 2;
        let offset = x * 3;
        store_px(&mut out[offset..offset + 3], r0, g0, b0, swap);
        if x + 1 < width {
            store_px(&mut out[offset + 3..offset + 6], r1, g1, b1, swap);
        }
    }
}

/// Shared driver of both YUYV kernels.
fn yuyv_to_interleaved(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    swap: bool,
) -> Result<(), CaptureError> {
    let row_bytes = yuyv_row_bytes(width);
    if width == 0 || height == 0 || stride < row_bytes {
        return Err(CaptureError::InvalidGeometry {
            width,
            height,
            stride,
        });
    }
    let needed_src = (height - 1) * stride + row_bytes;
    if src.len() < needed_src {
        return Err(CaptureError::BufferTooSmall {
            needed: needed_src,
            got: src.len(),
        });
    }
    let needed_dst = width * height * 3;
    if dst.len() < needed_dst {
        return Err(CaptureError::BufferTooSmall {
            needed: needed_dst,
            got: dst.len(),
        });
    }

    for (row, out) in src
        .chunks(stride)
        .take(height)
        .zip(dst.chunks_mut(width * 3))
    {
        let pixels = row.get(..row_bytes).ok_or(CaptureError::BufferTooSmall {
            needed: row_bytes,
            got: row.len(),
        })?;
        yuyv_row(pixels, out, width, swap);
    }
    Ok(())
}

/// YUYV (packed 4:2:2) → interleaved RGB8, honouring a padded row stride.
///
/// `src` must hold at least `(height - 1) * stride + yuyv_row_bytes(width)` bytes,
/// `dst` at least `width * height * 3`. Padding bytes are never read.
pub fn yuyv_to_rgb8(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    yuyv_to_interleaved(src, stride, width, height, dst, false)
}

/// YUYV (packed 4:2:2) → interleaved BGR8, honouring a padded row stride.
///
/// Same preconditions as [`yuyv_to_rgb8`]; only the channel order differs.
pub fn yuyv_to_bgr8(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    yuyv_to_interleaved(src, stride, width, height, dst, true)
}

/// [`yuyv_to_rgb8`] with `stride == 2 * width` (no row padding).
pub fn yuyv_to_rgb8_packed(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    yuyv_to_rgb8(src, width * 2, width, height, dst)
}

/// [`yuyv_to_bgr8`] with `stride == 2 * width` (no row padding).
pub fn yuyv_to_bgr8_packed(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    yuyv_to_bgr8(src, width * 2, width, height, dst)
}

/// Swap R and B in place; `dst.len()` must be a multiple of 3.
pub fn rgb8_to_bgr8_in_place(dst: &mut [u8]) -> Result<(), CaptureError> {
    if dst.len() % 3 != 0 {
        return Err(CaptureError::MisalignedBuffer {
            len: dst.len(),
            channels: 3,
        });
    }
    for px in dst.chunks_exact_mut(3) {
        px.swap(0, 2);
    }
    Ok(())
}

/// Decode one MJPG frame into `dst`, optionally swapping to BGR8.
fn mjpg_to_interleaved(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
    swap: bool,
) -> Result<(), CaptureError> {
    if src.len() < 2 || src[0] != 0xFF || src[1] != 0xD8 {
        return Err(CaptureError::NotJpeg);
    }
    if width == 0 || height == 0 {
        return Err(CaptureError::InvalidGeometry {
            width,
            height,
            stride: 0,
        });
    }
    let needed = width * height * 3;
    if dst.len() < needed {
        return Err(CaptureError::BufferTooSmall {
            needed,
            got: dst.len(),
        });
    }
    let pixels = &mut dst[..needed];

    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(src), options);
    decoder
        .decode_headers()
        .map_err(|err| CaptureError::Decode(format!("{err:?}")))?;
    let (decoded_w, decoded_h) = decoder
        .dimensions()
        .ok_or_else(|| CaptureError::Decode("no dimensions after headers".to_string()))?;
    if decoded_w != width || decoded_h != height {
        return Err(CaptureError::DimensionMismatch {
            expected: (width as u32, height as u32),
            got: (decoded_w as u32, decoded_h as u32),
        });
    }
    decoder
        .decode_into(pixels)
        .map_err(|err| CaptureError::Decode(format!("{err:?}")))?;
    if swap {
        rgb8_to_bgr8_in_place(pixels)?;
    }
    Ok(())
}

/// One MJPG frame → interleaved RGB8.
///
/// The payload is a complete JPEG (V4L2 MJPG). Truncated or foreign payloads
/// return [`CaptureError::Decode`] / [`CaptureError::NotJpeg`]; the kernel never
/// panics on malformed input.
pub fn mjpg_to_rgb8(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    mjpg_to_interleaved(src, width, height, dst, false)
}

/// One MJPG frame → interleaved BGR8 (decode as RGB, then swap channels).
pub fn mjpg_to_bgr8(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CaptureError> {
    mjpg_to_interleaved(src, width, height, dst, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bytes_rounds_odd_widths_up() {
        assert_eq!(yuyv_row_bytes(0), 0);
        assert_eq!(yuyv_row_bytes(1), 4);
        assert_eq!(yuyv_row_bytes(2), 4);
        assert_eq!(yuyv_row_bytes(3), 8);
        assert_eq!(yuyv_row_bytes(640), 1280);
    }

    #[test]
    fn neutral_gray_maps_to_130() {
        assert_eq!(yuv_to_rgb(128, 128, 128), (130, 130, 130));
        assert_eq!(yuv_to_rgb(16, 128, 128), (0, 0, 0));
        assert_eq!(yuv_to_rgb(235, 128, 128), (255, 255, 255));
    }

    #[test]
    fn out_of_gamut_clamps() {
        assert_eq!(yuv_to_rgb(255, 0, 0), (74, 255, 20));
        assert_eq!(yuv_to_rgb(76, 85, 255), (255, 0, 0));
    }
}
