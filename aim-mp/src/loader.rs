//! `dlopen` of `libmediapipe.so` and symbol binding, done exactly once per process.
//!
//! The library is **never** unloaded: every fn pointer we hand out would dangle.
//! Symbols are copied out of [`libloading::Symbol`], the [`libloading::Library`]
//! stays alive inside the global [`MpApi`] for the process lifetime.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::error::{MpError, MpResult};
use crate::ffi::{
    CloseFn, CloseResultFn, CreateFn, DetectImageFn, DetectVideoFn, ErrorFreeFn, ImageCreateFn,
    ImageFreeFn,
};

/// Resolved MediaPipe C API: the loaded library plus every entry point we use.
pub struct MpApi {
    /// Keeps the `dlopen` handle alive for the process lifetime.
    _lib: Library,
    path: PathBuf,
    /// `MpFaceLandmarkerCreate`.
    pub(crate) create: CreateFn,
    /// `MpFaceLandmarkerDetectImage`.
    pub(crate) detect_image: DetectImageFn,
    /// `MpFaceLandmarkerDetectForVideo`.
    pub(crate) detect_video: DetectVideoFn,
    /// `MpFaceLandmarkerCloseResult`.
    pub(crate) close_result: CloseResultFn,
    /// `MpFaceLandmarkerClose`.
    pub(crate) close: CloseFn,
    /// `MpImageCreateFromUint8Data`.
    pub(crate) image_create: ImageCreateFn,
    /// `MpImageFree`.
    pub(crate) image_free: ImageFreeFn,
    /// `MpErrorFree`.
    pub(crate) error_free: ErrorFreeFn,
}

impl std::fmt::Debug for MpApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MpApi").field("path", &self.path).finish()
    }
}

impl MpApi {
    /// Absolute path of the loaded `libmediapipe.so`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Copy out and free a `char*` error string produced by a status function.
    ///
    /// MediaPipe allocates the message; `MpErrorFree` is its matching deallocator,
    /// so this is the only place a status error string is released.
    pub(crate) fn take_error(&self, err: *mut std::ffi::c_char) -> String {
        if err.is_null() {
            return String::new();
        }
        // SAFETY: a non-null `char**` out-parameter from a CStatusFunction points at
        // a NUL-terminated string owned by the caller until MpErrorFree.
        let message = unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: matching deallocator for the string above, called exactly once.
        unsafe { (self.error_free)(err) };
        message
    }

    /// Map a non-zero status + error string to [`MpError`].
    pub(crate) fn status_error(&self, status: i32, err: *mut std::ffi::c_char) -> MpError {
        let message = self.take_error(err);
        let message = if message.is_empty() {
            String::from("<no message>")
        } else {
            message
        };
        MpError::new(status, message)
    }

    /// Open the library at `path` and resolve every entry point.
    ///
    /// # Safety
    ///
    /// The caller asserts that `path` is a MediaPipe Tasks C-API build whose
    /// signatures match [`crate::ffi`]; a mismatched ABI would be undefined
    /// behaviour on the first call.
    pub unsafe fn open(path: &Path) -> MpResult<Self> {
        // SAFETY: forwarded from the caller's contract.
        let lib = unsafe { Library::new(path) }
            .map_err(|err| MpError::new(13, format!("dlopen {} failed: {err}", path.display())))?;

        // SAFETY: each name is resolved against the same `lib`; the declared fn
        // pointer type mirrors the wheel's ctypes signature for that symbol.
        unsafe {
            Ok(Self {
                create: load_symbol(&lib, b"MpFaceLandmarkerCreate\0")?,
                detect_image: load_symbol(&lib, b"MpFaceLandmarkerDetectImage\0")?,
                detect_video: load_symbol(&lib, b"MpFaceLandmarkerDetectForVideo\0")?,
                close_result: load_symbol(&lib, b"MpFaceLandmarkerCloseResult\0")?,
                close: load_symbol(&lib, b"MpFaceLandmarkerClose\0")?,
                image_create: load_symbol(&lib, b"MpImageCreateFromUint8Data\0")?,
                image_free: load_symbol(&lib, b"MpImageFree\0")?,
                error_free: load_symbol(&lib, b"MpErrorFree\0")?,
                _lib: lib,
                path: path.to_path_buf(),
            })
        }
    }
}

/// Resolve one symbol and copy the fn pointer out of the `Symbol` borrow.
///
/// # Safety
///
/// `T` must be the exact FFI type of the named symbol.
unsafe fn load_symbol<T: Copy>(lib: &Library, name: &[u8]) -> MpResult<T> {
    // SAFETY: forwarded from the caller's contract.
    let symbol = unsafe { lib.get::<T>(name) }.map_err(|err| {
        let printable = String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]).into_owned();
        MpError::new(13, format!("symbol {printable} missing: {err}"))
    })?;
    Ok(*symbol)
}

static API: OnceLock<Result<Arc<MpApi>, MpError>> = OnceLock::new();

/// The process-wide [`MpApi`], loading the library on first use.
///
/// A failed load is cached too, so a missing `.so` produces the full searched-path
/// list once instead of re-walking the filesystem on every call.
pub fn api() -> MpResult<Arc<MpApi>> {
    API.get_or_init(load).clone()
}

fn load() -> MpResult<Arc<MpApi>> {
    let path = crate::discovery::find_library()?;
    // SAFETY: `find_library` only returns a file that exists; the MediaPipe Tasks C
    // API is the documented producer of these symbols (see crate::ffi docs).
    let api = unsafe { MpApi::open(&path)? };
    Ok(Arc::new(api))
}

/// Path of the loaded library without forcing a load; `None` if not loaded yet.
pub fn loaded_library_path() -> Option<PathBuf> {
    match API.get() {
        Some(Ok(api)) => Some(api.path().to_path_buf()),
        _ => None,
    }
}
