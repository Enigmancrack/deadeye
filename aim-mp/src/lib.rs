//! aim-mp — safe RAII wrapper over the MediaPipe Tasks C API (face landmarker).
//!
//! Ported from the proven spike at `/home/enigma/projekty/aim-rs/spike-ffi`:
//! `dlopen` the wheel's `libmediapipe.so`, drive `MpFaceLandmarker*` with
//! `delegate = 0` (XNNPACK, 2x faster than delegate 1 here), and release every C
//! object on the Rust side.
//!
//! ```no_run
//! use aim_mp::{FaceLandmarker, FaceLandmarkerOptions, MpImage, RunningMode};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut landmarker = FaceLandmarker::create(FaceLandmarkerOptions {
//!     running_mode: RunningMode::Video,
//!     ..FaceLandmarkerOptions::default()
//! })?;
//! let rgb = vec![0u8; 320 * 240 * 3];
//! let image = MpImage::from_rgb8(&aim_mp::api()?, &rgb, 320, 240)?;
//! let result = landmarker.detect_for_video(&image, 33)?;
//! println!("faces: {}", result.len());
//! # Ok(())
//! # }
//! ```
//!
//! # Safety contract of the crate
//!
//! * `unsafe` lives only in this crate (wave-1 rule).
//! * Every C object has exactly one owner: [`MpImage`] frees the image on drop,
//!   [`FaceLandmarker`] closes the task on drop, and each detect call releases its
//!   result with `MpFaceLandmarkerCloseResult` before returning — including the
//!   error path, where the result is zero-initialized exactly like the Python
//!   binding's ctypes struct.
//! * The `dlopen` handle lives in a process-wide [`std::sync::OnceLock`] and is never
//!   unloaded, so no fn pointer can dangle.
//! * [`FaceLandmarker`] is `Send` but not `Sync`; [`MpImage`] is `Send` and `'a`-bound
//!   to the pixel buffer it borrows.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_debug_implementations)]

pub mod discovery;
pub mod error;
pub mod ffi;
pub mod image;
pub mod landmarker;
pub mod loader;

pub use discovery::{find_library, find_model, library_search_paths, model_search_paths};
pub use error::{MpError, MpResult};
pub use image::{ImageFormat, MpImage};
pub use landmarker::{
    Delegate, Face, FaceLandmarker, FaceLandmarkerOptions, FaceResult, RunningMode,
    BLENDSHAPE_NAMES,
};
pub use loader::{api, loaded_library_path, MpApi};

/// MediaPipe version this wrapper's ABI was verified against (the wheel in
/// `~/.aim_venv`: `mediapipe==1.0.1`).
pub const VERIFIED_MEDIAPIPE_VERSION: &str = "1.0.1";
