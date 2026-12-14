//! Raw MediaPipe Tasks C API surface, exactly as exported by the wheel's
//! `libmediapipe.so`, plus layout assertions.
//!
//! # Why these layouts and not upstream headers
//!
//! The authoritative ABI is the wheel's *own* ctypes binding
//! (`~/.aim_venv/lib/python3.14/site-packages/mediapipe/tasks/python/...`), not
//! `mediapipe/tasks/c/.../face_landmarker.h` from master: master is newer and adds
//! `cpu_use_xnnpack`, so a struct built from it would shift every following field.
//!
//! Verified against this wheel (sizes/offsets printed from ctypes):
//!
//! | type | size | fields (offset) |
//! |---|---|---|
//! | `MpBaseOptions` | 72 | `model_asset_buffer` 0, `model_asset_buffer_count` 8, `model_asset_path` 16, `file_descriptor` 24, `delegate` 28, `host_environment` 32, `host_system` 36, `host_version` 40, `ca_bundle_path` 48, `app_id` 56, `app_version` 64 |
//! | `MpFaceLandmarkerOptions` | 112 (see note) | base 0..72, `running_mode` 72, `num_faces` 76, `min_face_detection_confidence` 80, `min_face_presence_confidence` 84, `min_tracking_confidence` 88, `output_face_blendshapes` 92, `output_facial_transformation_matrixes` 93, `result_callback` 96, `result_callback_user_data` 104 |
//! | `MpFaceLandmarkerResult` | 48 | 3 × (`ptr`, `u32 count`) at 0/8, 16/24, 32/40 |
//! | `MpNormalizedLandmark` | 40 | `x` 0, `y` 4, `z` 8, `has_visibility` 12, `visibility` 16, `has_presence` 20, `presence` 24, `name` 32 |
//! | `MpNormalizedLandmarks` | 16 | `landmarks` 0, `landmarks_count` 8 |
//! | `MpCategory` | 24 | `index` 0, `score` 4, `category_name` 8, `display_name` 16 |
//! | `MpCategories` | 16 | `categories` 0, `categories_count` 8 |
//! | `MpMatrix` | 16 | `rows` 0, `cols` 4, `data` 8 — **column-major (Eigen)** |
//!
//! Note on `MpFaceLandmarkerOptions`: this wheel's ctypes class stops at
//! `result_callback` (offset 96, `sizeof == 104`). The spec's 112-byte layout keeps
//! the trailing `result_callback_user_data` slot of the newer C header. We use the
//! 112-byte superset — byte-identical through offset 96, and no C write past 104 can
//! land outside our allocation. The layout assertions below pin both facts.

use std::ffi::{c_char, c_int, c_void};

/// `MpStatus` — every status-returning C function returns this as an `int`, `0` == OK.
pub type MpStatus = c_int;

/// Success status (`MpStatus::MP_OK`).
pub const MP_OK: MpStatus = 0;

/// `MpRunningMode` as encoded by `mediapipe/tasks/python/vision/core/vision_task_running_mode.py`.
pub const RUNNING_MODE_IMAGE: c_int = 1;
/// Video mode (stateful tracker, monotonic timestamps required).
pub const RUNNING_MODE_VIDEO: c_int = 2;

/// `MpImageFormat::SRGB` — 3 bytes per pixel, interleaved R,G,B.
pub const IMAGE_FORMAT_SRGB: c_int = 1;

/// `MpBaseOptions` — 72 bytes on x86_64 for this wheel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpBaseOptions {
    /// In-memory model bytes, or null. Unused: we always pass a path.
    pub model_asset_buffer: *const u8,
    /// Length of `model_asset_buffer`.
    pub model_asset_buffer_count: u32,
    pub(crate) _pad0: u32,
    /// NUL-terminated UTF-8 model path.
    pub model_asset_path: *const c_char,
    /// File descriptor alternative to a path; `-1` when unused.
    pub file_descriptor: c_int,
    /// `MpDelegate`: 0 = DEFAULT (XNNPACK, fastest), 1 = CPU, 2 = GPU (broken here).
    pub delegate: c_int,
    /// Host environment enum; 0 = unknown.
    pub host_environment: c_int,
    /// Host system enum; 0 = unknown.
    pub host_system: c_int,
    /// Host version string or null.
    pub host_version: *const c_char,
    /// CA bundle path or null.
    pub ca_bundle_path: *const c_char,
    /// Application id or null.
    pub app_id: *const c_char,
    /// Application version or null.
    pub app_version: *const c_char,
}

/// `MpFaceLandmarkerOptions` — 112 bytes (104 bytes of real ctypes fields + the
/// newer header's trailing `result_callback_user_data` slot).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpFaceLandmarkerOptions {
    /// Common options; must be first.
    pub base_options: MpBaseOptions,
    /// `MpRunningMode` (1 = image, 2 = video, 3 = live stream).
    pub running_mode: c_int,
    /// Maximum number of faces.
    pub num_faces: c_int,
    /// Detector confidence.
    pub min_face_detection_confidence: f32,
    /// Presence confidence.
    pub min_face_presence_confidence: f32,
    /// Tracker confidence.
    pub min_tracking_confidence: f32,
    /// Emit blendshapes.
    pub output_face_blendshapes: bool,
    /// Emit the 4x4 facial transformation matrix.
    pub output_facial_transformation_matrixes: bool,
    pub(crate) _pad1: [u8; 2],
    /// Live-stream callback; null outside live-stream mode.
    pub result_callback: *mut c_void,
    /// Opaque user data for the callback; null for us.
    pub result_callback_user_data: *mut c_void,
}

/// `MpNormalizedLandmark` — 40 bytes, coordinates normalized to the input image.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpNormalizedLandmark {
    /// Normalized x.
    pub x: f32,
    /// Normalized y.
    pub y: f32,
    /// Relative depth.
    pub z: f32,
    /// Whether `visibility` is meaningful.
    pub has_visibility: bool,
    _p0: [u8; 3],
    /// Visibility score.
    pub visibility: f32,
    /// Whether `presence` is meaningful.
    pub has_presence: bool,
    _p1: [u8; 3],
    /// Presence score.
    pub presence: f32,
    _p2: [u8; 4],
    /// Optional landmark name (null for the face mesh).
    pub name: *const c_char,
}

/// `MpNormalizedLandmarks` — one face: pointer + count, 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpNormalizedLandmarks {
    /// Landmark array, owned by the result.
    pub landmarks: *const MpNormalizedLandmark,
    /// Number of landmarks (478 for the face mesh).
    pub landmarks_count: u32,
    _pad: u32,
}

/// `MpCategory` — one classification, 24 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpCategory {
    /// Class index.
    pub index: c_int,
    /// Class score.
    pub score: f32,
    /// Optional name pointer.
    pub category_name: *const c_char,
    /// Optional display name pointer.
    pub display_name: *const c_char,
}

/// `MpCategories` — one blendshape set, 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpCategories {
    /// Category array, owned by the result.
    pub categories: *const MpCategory,
    /// Number of categories (52 blendshapes).
    pub categories_count: u32,
    _pad: u32,
}

/// `MpMatrix` — 16 bytes; `data` points at `rows * cols` floats in **column-major**
/// (Eigen) order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpMatrix {
    /// Row count.
    pub rows: u32,
    /// Column count.
    pub cols: u32,
    /// Column-major element pointer.
    pub data: *const f32,
}

/// `MpFaceLandmarkerResult` — 48 bytes. Owned by the C library; releasing it is
/// `MpFaceLandmarkerCloseResult`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpFaceLandmarkerResult {
    /// Detected faces.
    pub face_landmarks: *const MpNormalizedLandmarks,
    /// Number of detected faces.
    pub face_landmarks_count: u32,
    _p0: u32,
    /// Blendshape sets, one per face.
    pub face_blendshapes: *const MpCategories,
    /// Number of blendshape sets.
    pub face_blendshapes_count: u32,
    _p1: u32,
    /// Facial transformation matrices, one per face.
    pub facial_transformation_matrixes: *const MpMatrix,
    /// Number of matrices.
    pub facial_transformation_matrixes_count: u32,
    _p2: u32,
}

impl Default for MpFaceLandmarkerResult {
    fn default() -> Self {
        Self {
            face_landmarks: std::ptr::null(),
            face_landmarks_count: 0,
            _p0: 0,
            face_blendshapes: std::ptr::null(),
            face_blendshapes_count: 0,
            _p1: 0,
            facial_transformation_matrixes: std::ptr::null(),
            facial_transformation_matrixes_count: 0,
            _p2: 0,
        }
    }
}

/// Opaque `MpImageProcessingOptions`; we only ever pass a null pointer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MpImageProcessingOptions {
    _private: [u8; 0],
}

// ---------------------------------------------------------------------------
// Function pointer types. Signatures are taken from the wheel's ctypes
// signatures: every `CStatusFunction` takes a trailing `char** error` and
// returns `MpStatus`.
// ---------------------------------------------------------------------------

/// `MpFaceLandmarkerCreate(options, &handle, &err)`.
pub type CreateFn = unsafe extern "C" fn(
    *const MpFaceLandmarkerOptions,
    *mut *mut c_void,
    *mut *mut c_char,
) -> MpStatus;
/// `MpFaceLandmarkerDetectImage(handle, image, img_opts, &result, &err)`.
pub type DetectImageFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const MpImageProcessingOptions,
    *mut MpFaceLandmarkerResult,
    *mut *mut c_char,
) -> MpStatus;
/// `MpFaceLandmarkerDetectForVideo(handle, image, img_opts, ts_ms, &result, &err)`.
pub type DetectVideoFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const MpImageProcessingOptions,
    i64,
    *mut MpFaceLandmarkerResult,
    *mut *mut c_char,
) -> MpStatus;
/// `MpFaceLandmarkerCloseResult(&result)` — void, no status.
pub type CloseResultFn = unsafe extern "C" fn(*mut MpFaceLandmarkerResult);
/// `MpFaceLandmarkerClose(handle, &err)`.
pub type CloseFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> MpStatus;
/// `MpImageCreateFromUint8Data(format, w, h, data, len, &image, &err)`.
pub type ImageCreateFn = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    *const u8,
    c_int,
    *mut *mut c_void,
    *mut *mut c_char,
) -> MpStatus;
/// `MpImageFree(image)`.
pub type ImageFreeFn = unsafe extern "C" fn(*mut c_void);
/// `MpErrorFree(err)` — frees a string produced by a `CStatusFunction`.
pub type ErrorFreeFn = unsafe extern "C" fn(*mut c_char);

// ---------------------------------------------------------------------------
// Compile-time ABI proof. A mismatch here is a build error, not a runtime crash.
// ---------------------------------------------------------------------------

const _: () = {
    use std::mem::offset_of;
    use std::mem::size_of;

    assert!(size_of::<MpBaseOptions>() == 72);
    assert!(offset_of!(MpBaseOptions, model_asset_buffer) == 0);
    assert!(offset_of!(MpBaseOptions, model_asset_buffer_count) == 8);
    assert!(offset_of!(MpBaseOptions, model_asset_path) == 16);
    assert!(offset_of!(MpBaseOptions, file_descriptor) == 24);
    assert!(offset_of!(MpBaseOptions, delegate) == 28);
    assert!(offset_of!(MpBaseOptions, host_environment) == 32);
    assert!(offset_of!(MpBaseOptions, host_system) == 36);
    assert!(offset_of!(MpBaseOptions, host_version) == 40);
    assert!(offset_of!(MpBaseOptions, ca_bundle_path) == 48);
    assert!(offset_of!(MpBaseOptions, app_id) == 56);
    assert!(offset_of!(MpBaseOptions, app_version) == 64);

    assert!(size_of::<MpFaceLandmarkerOptions>() == 112);
    assert!(offset_of!(MpFaceLandmarkerOptions, base_options) == 0);
    assert!(offset_of!(MpFaceLandmarkerOptions, running_mode) == 72);
    assert!(offset_of!(MpFaceLandmarkerOptions, num_faces) == 76);
    assert!(offset_of!(MpFaceLandmarkerOptions, min_face_detection_confidence) == 80);
    assert!(offset_of!(MpFaceLandmarkerOptions, min_face_presence_confidence) == 84);
    assert!(offset_of!(MpFaceLandmarkerOptions, min_tracking_confidence) == 88);
    assert!(offset_of!(MpFaceLandmarkerOptions, output_face_blendshapes) == 92);
    assert!(
        offset_of!(
            MpFaceLandmarkerOptions,
            output_facial_transformation_matrixes
        ) == 93
    );
    assert!(offset_of!(MpFaceLandmarkerOptions, result_callback) == 96);
    assert!(offset_of!(MpFaceLandmarkerOptions, result_callback_user_data) == 104);

    assert!(size_of::<MpFaceLandmarkerResult>() == 48);
    assert!(offset_of!(MpFaceLandmarkerResult, face_landmarks_count) == 8);
    assert!(offset_of!(MpFaceLandmarkerResult, face_blendshapes) == 16);
    assert!(offset_of!(MpFaceLandmarkerResult, face_blendshapes_count) == 24);
    assert!(offset_of!(MpFaceLandmarkerResult, facial_transformation_matrixes) == 32);
    assert!(offset_of!(MpFaceLandmarkerResult, facial_transformation_matrixes_count) == 40);

    assert!(size_of::<MpNormalizedLandmark>() == 40);
    assert!(offset_of!(MpNormalizedLandmark, x) == 0);
    assert!(offset_of!(MpNormalizedLandmark, z) == 8);
    assert!(offset_of!(MpNormalizedLandmark, has_visibility) == 12);
    assert!(offset_of!(MpNormalizedLandmark, visibility) == 16);
    assert!(offset_of!(MpNormalizedLandmark, has_presence) == 20);
    assert!(offset_of!(MpNormalizedLandmark, presence) == 24);
    assert!(offset_of!(MpNormalizedLandmark, name) == 32);

    assert!(size_of::<MpNormalizedLandmarks>() == 16);
    assert!(offset_of!(MpNormalizedLandmarks, landmarks_count) == 8);
    assert!(size_of::<MpCategory>() == 24);
    assert!(size_of::<MpCategories>() == 16);
    assert!(size_of::<MpMatrix>() == 16);
    assert!(offset_of!(MpMatrix, cols) == 4);
    assert!(offset_of!(MpMatrix, data) == 8);
};
