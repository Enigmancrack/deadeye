//! RAII wrapper for `MpImage`.
//!
//! An `MpImage` is a *view*: MediaPipe reads the pixels through the pointer we pass
//! to `MpImageCreateFromUint8Data`, so the pixel slice is borrowed for the lifetime
//! of the handle ([`MpImage<'a>`]). Nothing is copied and nothing is allocated on the
//! per-frame path. Dropping the handle calls `MpImageFree` exactly once.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::error::{MpError, MpResult};
use crate::ffi::IMAGE_FORMAT_SRGB;
use crate::loader::MpApi;

/// Pixel layout accepted by [`MpImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// 3 bytes per pixel, interleaved R,G,B.
    Srgb,
}

impl ImageFormat {
    /// ctypes value of this format (`MpImageFormat`).
    pub const fn as_c_int(self) -> i32 {
        match self {
            // MpImageFormat::kSRGB == 1
            ImageFormat::Srgb => IMAGE_FORMAT_SRGB,
        }
    }

    /// Bytes per pixel.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            ImageFormat::Srgb => 3,
        }
    }
}

/// Borrowed 8-bit image handle for the MediaPipe Tasks C API.
///
/// # Thread safety
///
/// `!Sync` (the C image is not safe to use concurrently), but `Send`: ownership can
/// move to the detect thread, which is how the pipeline hands frames over.
pub struct MpImage<'a> {
    api: Arc<MpApi>,
    ptr: *mut c_void,
    width: u32,
    height: u32,
    format: ImageFormat,
    _pixels: PhantomData<&'a [u8]>,
}

// SAFETY: the handle is exclusively owned by the value being moved; the C image is
// immutable after creation and freeing it from another thread is allowed.
unsafe impl Send for MpImage<'_> {}

impl std::fmt::Debug for MpImage<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MpImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("ptr", &self.ptr)
            .finish()
    }
}

impl<'a> MpImage<'a> {
    /// Wrap an interleaved RGB8 buffer (`width * height * 3` bytes).
    ///
    /// The buffer must outlive the returned handle.
    pub fn from_rgb8(
        api: &Arc<MpApi>,
        pixels: &'a [u8],
        width: u32,
        height: u32,
    ) -> MpResult<Self> {
        Self::new(api, pixels, width, height, ImageFormat::Srgb)
    }

    /// Wrap a BGR8 buffer: the channel swap is written into `scratch` (a caller-owned
    /// buffer, reallocated only when it changes size) and the returned handle borrows
    /// it, so `scratch` must outlive the handle.
    pub fn from_bgr8<'b>(
        api: &Arc<MpApi>,
        bgr: &[u8],
        scratch: &'b mut Vec<u8>,
        width: u32,
        height: u32,
    ) -> MpResult<MpImage<'b>> {
        let len = (width as usize) * (height as usize) * 3;
        if bgr.len() != len {
            return Err(MpError::invalid_argument(format!(
                "from_bgr8: buffer is {} bytes, expected {len} for {width}x{height} RGB8",
                bgr.len()
            )));
        }
        if scratch.len() != len {
            scratch.resize(len, 0);
        }
        for (dst, src) in scratch.chunks_exact_mut(3).zip(bgr.chunks_exact(3)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        MpImage::from_rgb8(api, scratch, width, height)
    }

    /// Raw constructor; validates the buffer length against the pixel format.
    pub fn new(
        api: &Arc<MpApi>,
        pixels: &'a [u8],
        width: u32,
        height: u32,
        format: ImageFormat,
    ) -> MpResult<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(format.bytes_per_pixel()))
            .ok_or_else(|| MpError::invalid_argument("image dimensions overflow usize"))?;
        if pixels.len() != expected {
            return Err(MpError::invalid_argument(format!(
                "image buffer is {} bytes, expected {expected} for {width}x{height} {format:?}",
                pixels.len()
            )));
        }
        let w = i32::try_from(width)
            .map_err(|_| MpError::invalid_argument(format!("width {width} does not fit i32")))?;
        let h = i32::try_from(height)
            .map_err(|_| MpError::invalid_argument(format!("height {height} does not fit i32")))?;
        let len = i32::try_from(expected).map_err(|_| {
            MpError::invalid_argument(format!("buffer {expected} bytes does not fit i32"))
        })?;

        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut err: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `pixels` is a valid readable buffer of exactly `len` bytes (checked
        // above) and stays borrowed by the returned handle.
        let status = unsafe {
            (api.image_create)(
                format.as_c_int(),
                w,
                h,
                pixels.as_ptr(),
                len,
                &mut ptr,
                &mut err,
            )
        };
        if status != 0 || ptr.is_null() {
            return Err(api.status_error(status, err));
        }
        Ok(Self {
            api: api.clone(),
            ptr,
            width,
            height,
            format,
            _pixels: PhantomData,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Pixel format.
    pub fn format(&self) -> ImageFormat {
        self.format
    }

    /// Raw `MpImage*` for direct FFI use.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for MpImage<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` came from MpImageCreateFromUint8Data and is freed once.
            unsafe { (self.api.image_free)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
