//! Safe RAII wrapper for `MpFaceLandmarker`.
//!
//! Lifecycle, exactly as the wheel's Python binding does it:
//!
//! ```text
//! MpFaceLandmarkerCreate(&opts, &handle, &err)
//!   loop:
//!     MpImageCreateFromUint8Data(...)  -> MpImage (RAII)
//!     MpFaceLandmarkerDetectForVideo(handle, img, NULL, ts_ms, &result, &err)
//!     copy result fields
//!     MpFaceLandmarkerCloseResult(&result)   // always, even on error
//!     drop(MpImage)                          -> MpImageFree
//!   drop(FaceLandmarker)                     -> MpFaceLandmarkerClose
//! ```
//!
//! Delegate is always `0` (DEFAULT == XNNPACK): the measured spike result on this
//! machine is p50 11.82 ms vs 22.11 ms for `delegate = 1` (CPU) and `delegate = 2`
//! (GPU) returns no faces at all.

use std::ffi::{c_char, c_void, CString};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aim_core::{
    Blendshape, Blendshapes, Landmark, LandmarkSet, Matrix4, MAX_FACES, NUM_BLENDSHAPES,
    NUM_LANDMARKS,
};

use crate::error::{MpError, MpResult};
use crate::ffi::{
    MpBaseOptions, MpCategories, MpFaceLandmarkerOptions, MpFaceLandmarkerResult, MpMatrix,
    MpNormalizedLandmarks, RUNNING_MODE_IMAGE, RUNNING_MODE_VIDEO,
};
use crate::image::MpImage;
use crate::loader::{api, MpApi};

/// Which delegate the task uses. Always [`Delegate::Default`] in this project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Delegate {
    /// `0` — default: XNNPACK on CPU. Fastest here (p50 11.82 ms @320x240).
    #[default]
    Default,
    /// `1` — plain CPU kernels. 2x slower, kept for A/B diagnosis only.
    Cpu,
    /// `2` — GPU. Returns no faces on this machine; never use.
    Gpu,
}

impl Delegate {
    /// Raw `MpDelegate` value.
    pub const fn as_c_int(self) -> i32 {
        match self {
            Delegate::Default => 0,
            Delegate::Cpu => 1,
            Delegate::Gpu => 2,
        }
    }
}

/// Task running mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunningMode {
    /// Stateless: every call is independent, no tracker state.
    #[default]
    Image,
    /// Stateful: the landmarker tracks across calls; timestamps must increase.
    Video,
}

impl RunningMode {
    /// Raw `MpRunningMode` value.
    pub const fn as_c_int(self) -> i32 {
        match self {
            RunningMode::Image => RUNNING_MODE_IMAGE,
            RunningMode::Video => RUNNING_MODE_VIDEO,
        }
    }
}

/// Options for [`FaceLandmarker::create`]. Defaults replicate the v8 app.
#[derive(Debug, Clone)]
pub struct FaceLandmarkerOptions {
    /// Model path; `None` triggers discovery (see [`crate::discovery::find_model`]).
    pub model_path: Option<PathBuf>,
    /// Running mode.
    pub running_mode: RunningMode,
    /// Maximum number of faces.
    pub num_faces: u32,
    /// Face detector confidence.
    pub min_face_detection_confidence: f32,
    /// Face presence confidence.
    pub min_face_presence_confidence: f32,
    /// Tracker confidence.
    pub min_tracking_confidence: f32,
    /// Emit the 52 blendshapes per face.
    pub output_face_blendshapes: bool,
    /// Emit the 4x4 facial transformation matrix per face.
    pub output_facial_transformation_matrixes: bool,
    /// Delegate; keep [`Delegate::Default`].
    pub delegate: Delegate,
}

impl Default for FaceLandmarkerOptions {
    fn default() -> Self {
        Self {
            model_path: None,
            running_mode: RunningMode::Video,
            num_faces: MAX_FACES as u32,
            // v8 `build_landmarker()` / tools/record_fixtures.py values.
            min_face_detection_confidence: 0.35,
            min_face_presence_confidence: 0.4,
            min_tracking_confidence: 0.5,
            output_face_blendshapes: true,
            output_facial_transformation_matrixes: true,
            delegate: Delegate::Default,
        }
    }
}

impl FaceLandmarkerOptions {
    /// v8 defaults with an explicit model path.
    pub fn with_model_path(path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: Some(path.into()),
            ..Self::default()
        }
    }

    /// v8 defaults in stateless image mode (used by the parity harness).
    pub fn image_mode() -> Self {
        Self {
            running_mode: RunningMode::Image,
            ..Self::default()
        }
    }
}

/// Canonical blendshape names in model output order (index == `Blendshape::index`).
pub const BLENDSHAPE_NAMES: [&str; NUM_BLENDSHAPES] = [
    "neutral",
    "brow_down_left",
    "brow_down_right",
    "brow_inner_up",
    "brow_outer_up_left",
    "brow_outer_up_right",
    "cheek_puff",
    "cheek_squint_left",
    "cheek_squint_right",
    "eye_blink_left",
    "eye_blink_right",
    "eye_look_down_left",
    "eye_look_down_right",
    "eye_look_in_left",
    "eye_look_in_right",
    "eye_look_out_left",
    "eye_look_out_right",
    "eye_look_up_left",
    "eye_look_up_right",
    "eye_squint_left",
    "eye_squint_right",
    "eye_wide_left",
    "eye_wide_right",
    "jaw_forward",
    "jaw_left",
    "jaw_open",
    "jaw_right",
    "mouth_close",
    "mouth_dimple_left",
    "mouth_dimple_right",
    "mouth_frown_left",
    "mouth_frown_right",
    "mouth_funnel",
    "mouth_left",
    "mouth_lower_down_left",
    "mouth_lower_down_right",
    "mouth_press_left",
    "mouth_press_right",
    "mouth_pucker",
    "mouth_right",
    "mouth_roll_lower",
    "mouth_roll_upper",
    "mouth_shrug_lower",
    "mouth_shrug_upper",
    "mouth_smile_left",
    "mouth_smile_right",
    "mouth_stretch_left",
    "mouth_stretch_right",
    "mouth_upper_up_left",
    "mouth_upper_up_right",
    "nose_sneer_left",
    "nose_sneer_right",
];

/// One detected face.
#[derive(Debug, Clone)]
pub struct Face {
    /// All 478 landmarks (normalized to the input image); unused slots are zeroed.
    pub landmarks: LandmarkSet,
    /// Number of landmarks the model actually returned (478 for the face mesh).
    pub landmark_count: usize,
    /// 52 blendshape scores, model order.
    pub blendshapes: Blendshapes,
    /// Facial transformation matrix in row-major form, when requested.
    pub matrix: Option<Matrix4>,
}

impl Default for Face {
    fn default() -> Self {
        Self::new()
    }
}

impl Face {
    /// Empty face.
    pub fn new() -> Self {
        Self {
            landmarks: LandmarkSet::new(),
            landmark_count: 0,
            blendshapes: Blendshapes::new(),
            matrix: None,
        }
    }

    /// Blendshape name by output index, if known.
    pub fn blendshape_name(index: usize) -> Option<&'static str> {
        BLENDSHAPE_NAMES.get(index).copied()
    }
}

/// Up to [`MAX_FACES`] faces, stored inline so detection allocates nothing.
#[derive(Debug, Clone)]
pub struct FaceResult {
    faces: [Face; MAX_FACES],
    len: usize,
}

impl Default for FaceResult {
    fn default() -> Self {
        Self::new()
    }
}

impl FaceResult {
    /// Empty result.
    pub fn new() -> Self {
        Self {
            faces: std::array::from_fn(|_| Face::new()),
            len: 0,
        }
    }

    /// Detected faces (at most [`MAX_FACES`]).
    pub fn faces(&self) -> &[Face] {
        &self.faces[..self.len]
    }

    /// Mutable access to the detected faces.
    pub fn faces_mut(&mut self) -> &mut [Face] {
        &mut self.faces[..self.len]
    }

    /// First face, if any.
    pub fn first(&self) -> Option<&Face> {
        self.faces().first()
    }

    /// Number of detected faces.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no face was found.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reset to "no faces" while keeping the inline storage.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// Safe handle to a created `MpFaceLandmarker`.
///
/// # Thread safety
///
/// `Send` (ownership can move to the detect thread) but `!Sync`: the task object is
/// not safe for concurrent calls. The detect thread is the only owner.
pub struct FaceLandmarker {
    api: Arc<MpApi>,
    handle: *mut c_void,
    options: FaceLandmarkerOptions,
    model_path: PathBuf,
    result: FaceResult,
    last_timestamp_ms: i64,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: the handle is exclusively owned; MediaPipe tasks may be used from any one
// thread at a time, and moving ownership between threads does not alias it.
unsafe impl Send for FaceLandmarker {}

impl std::fmt::Debug for FaceLandmarker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceLandmarker")
            .field("model_path", &self.model_path)
            .field("running_mode", &self.options.running_mode)
            .field("delegate", &self.options.delegate)
            .finish()
    }
}

impl FaceLandmarker {
    /// Create the landmarker, resolving the model path if it was not given.
    pub fn create(options: FaceLandmarkerOptions) -> MpResult<Self> {
        let model_path = match &options.model_path {
            Some(path) => {
                if !path.is_file() {
                    let mut searched = vec![path.clone()];
                    searched.extend(crate::discovery::model_search_paths());
                    return Err(MpError::not_found(
                        "face landmarker model face_landmarker.task",
                        &searched,
                    ));
                }
                path.clone()
            }
            None => crate::discovery::find_model()?,
        };
        let api = api()?;
        let c_path = CString::new(model_path.to_string_lossy().as_bytes()).map_err(|_| {
            MpError::invalid_argument(format!(
                "model path contains a NUL byte: {}",
                model_path.display()
            ))
        })?;

        let c_options = MpFaceLandmarkerOptions {
            base_options: MpBaseOptions {
                model_asset_buffer: std::ptr::null(),
                model_asset_buffer_count: 0,
                _pad0: 0,
                model_asset_path: c_path.as_ptr(),
                file_descriptor: -1,
                delegate: options.delegate.as_c_int(),
                host_environment: 0,
                host_system: 0,
                host_version: std::ptr::null(),
                ca_bundle_path: std::ptr::null(),
                app_id: std::ptr::null(),
                app_version: std::ptr::null(),
            },
            running_mode: options.running_mode.as_c_int(),
            num_faces: i32::try_from(options.num_faces).unwrap_or(i32::MAX),
            min_face_detection_confidence: options.min_face_detection_confidence,
            min_face_presence_confidence: options.min_face_presence_confidence,
            min_tracking_confidence: options.min_tracking_confidence,
            output_face_blendshapes: options.output_face_blendshapes,
            output_facial_transformation_matrixes: options.output_facial_transformation_matrixes,
            _pad1: [0; 2],
            result_callback: std::ptr::null_mut(),
            result_callback_user_data: std::ptr::null_mut(),
        };

        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        // SAFETY: `c_options` is fully initialized, `c_path` outlives the call, and
        // the handle out-parameter is a valid stack slot.
        let status = unsafe { (api.create)(&c_options, &mut handle, &mut err) };
        if status != 0 || handle.is_null() {
            return Err(api.status_error(status, err));
        }
        // `c_options`/`c_path` may be dropped now: the task copied what it needs.
        drop(c_path);

        Ok(Self {
            api,
            handle,
            options,
            model_path,
            result: FaceResult::new(),
            last_timestamp_ms: i64::MIN,
            _not_sync: PhantomData,
        })
    }

    /// Model file actually used.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Path of the `libmediapipe.so` backing this landmarker.
    pub fn library_path(&self) -> &Path {
        self.api.path()
    }

    /// Options this landmarker was created with.
    pub fn options(&self) -> &FaceLandmarkerOptions {
        &self.options
    }

    /// Running mode.
    pub fn running_mode(&self) -> RunningMode {
        self.options.running_mode
    }

    /// Run one stateless detection. Requires [`RunningMode::Image`].
    pub fn detect_image(&mut self, image: &MpImage<'_>) -> MpResult<&FaceResult> {
        if self.options.running_mode != RunningMode::Image {
            return Err(MpError::invalid_argument(
                "detect_image needs a landmarker created with RunningMode::Image",
            ));
        }
        self.result.clear();
        let mut raw = MpFaceLandmarkerResult::default();
        let mut err: *mut c_char = std::ptr::null_mut();
        // SAFETY: handle is live, image outlives the call, `raw` is a valid out slot.
        let status = unsafe {
            (self.api.detect_image)(
                self.handle,
                image.as_ptr(),
                std::ptr::null(),
                &mut raw,
                &mut err,
            )
        };
        self.finish_detection(status, err, &mut raw)
    }

    /// Run one tracking detection at `timestamp_ms` (monotonically increasing).
    /// Requires [`RunningMode::Video`].
    pub fn detect_for_video(
        &mut self,
        image: &MpImage<'_>,
        timestamp_ms: i64,
    ) -> MpResult<&FaceResult> {
        if self.options.running_mode != RunningMode::Video {
            return Err(MpError::invalid_argument(
                "detect_for_video needs a landmarker created with RunningMode::Video",
            ));
        }
        if timestamp_ms <= self.last_timestamp_ms {
            return Err(MpError::invalid_argument(format!(
                "timestamp must strictly increase: {timestamp_ms} <= {}",
                self.last_timestamp_ms
            )));
        }
        self.result.clear();
        let mut raw = MpFaceLandmarkerResult::default();
        let mut err: *mut c_char = std::ptr::null_mut();
        // SAFETY: handle is live, image outlives the call, `raw` is a valid out slot.
        let status = unsafe {
            (self.api.detect_video)(
                self.handle,
                image.as_ptr(),
                std::ptr::null(),
                timestamp_ms,
                &mut raw,
                &mut err,
            )
        };
        self.last_timestamp_ms = timestamp_ms;
        self.finish_detection(status, err, &mut raw)
    }

    /// Last detection result (owned by the landmarker, valid until the next call).
    pub fn last_result(&self) -> &FaceResult {
        &self.result
    }

    /// Timestamp of the last video-mode call, or `None` before the first one.
    pub fn last_timestamp_ms(&self) -> Option<i64> {
        if self.last_timestamp_ms == i64::MIN {
            None
        } else {
            Some(self.last_timestamp_ms)
        }
    }

    /// Copy `raw` into the reusable [`FaceResult`] and always release the C result.
    fn finish_detection(
        &mut self,
        status: i32,
        err: *mut c_char,
        raw: &mut MpFaceLandmarkerResult,
    ) -> MpResult<&FaceResult> {
        if status != 0 {
            let error = self.api.status_error(status, err);
            // The C result is zero-initialized (as in the Python binding), so
            // CloseResult on it is a no-op free of null pointers.
            // SAFETY: `raw` is a valid, zero-initialized result slot.
            unsafe { (self.api.close_result)(raw) };
            return Err(error);
        }
        // SAFETY: a successful detect filled `raw` with pointers into memory owned by
        // the task, valid until CloseResult.
        let parsed = unsafe { parse_result(raw, &self.options) };
        // SAFETY: single CloseResult per successful detect call.
        unsafe { (self.api.close_result)(raw) };
        self.result = parsed;
        Ok(&self.result)
    }

    /// Raw handle for diagnostics; do not free.
    pub fn as_handle(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for FaceLandmarker {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        let mut err: *mut c_char = std::ptr::null_mut();
        // SAFETY: `handle` came from MpFaceLandmarkerCreate and is closed exactly once.
        let status = unsafe { (self.api.close)(self.handle, &mut err) };
        let message = self.api.take_error(err);
        if status != 0 {
            // No return value available in Drop; surface it on stderr instead of
            // silently swallowing a leak/failure.
            eprintln!("aim-mp: MpFaceLandmarkerClose failed ({status}): {message}");
        }
        self.handle = std::ptr::null_mut();
    }
}

/// Copy every field of a landed result before the C buffers are released.
///
/// # Safety
///
/// `raw` must be a result filled by a successful detect call and not yet closed.
unsafe fn parse_result(
    raw: &MpFaceLandmarkerResult,
    options: &FaceLandmarkerOptions,
) -> FaceResult {
    let mut out = FaceResult::new();
    let n = (raw.face_landmarks_count as usize).min(MAX_FACES);
    if n == 0 || raw.face_landmarks.is_null() {
        return out;
    }
    // SAFETY: the C library guarantees `face_landmarks_count` consecutive entries.
    let faces = unsafe { std::slice::from_raw_parts(raw.face_landmarks, n) };
    for (index, (slot, face)) in out.faces.iter_mut().take(n).zip(faces.iter()).enumerate() {
        // SAFETY: `face` is one live entry of the array above, `index` is its slot.
        unsafe { copy_face(slot, face, raw, index, options) };
        out.len += 1;
    }
    out
}

/// Fill one [`Face`] from the C structs. `index` is the face slot (landmarks,
/// blendshapes and matrix arrays are parallel).
///
/// # Safety
///
/// `lms` and the blendshape/matrix arrays referenced by `raw` must be live.
unsafe fn copy_face(
    dst: &mut Face,
    lms: &MpNormalizedLandmarks,
    raw: &MpFaceLandmarkerResult,
    index: usize,
    options: &FaceLandmarkerOptions,
) {
    let count = (lms.landmarks_count as usize).min(NUM_LANDMARKS);
    if !lms.landmarks.is_null() && count > 0 {
        // SAFETY: `landmarks_count` consecutive normalized landmarks follow the ptr.
        let src = unsafe { std::slice::from_raw_parts(lms.landmarks, count) };
        for (index, landmark) in src.iter().enumerate() {
            dst.landmarks[index] = Landmark {
                x: landmark.x,
                y: landmark.y,
                z: landmark.z,
                has_visibility: landmark.has_visibility,
                visibility: landmark.visibility,
                has_presence: landmark.has_presence,
                presence: landmark.presence,
            };
        }
        for index in count..NUM_LANDMARKS {
            dst.landmarks[index] = Landmark::default();
        }
    }
    dst.landmark_count = count;

    if options.output_face_blendshapes
        && !raw.face_blendshapes.is_null()
        && raw.face_blendshapes_count > 0
    {
        // SAFETY: one categories set per face, same order as face_landmarks.
        let sets = unsafe {
            std::slice::from_raw_parts(raw.face_blendshapes, raw.face_blendshapes_count as usize)
        };
        if let Some(set) = sets.get(index) {
            // SAFETY: `set` is a live categories entry.
            unsafe { copy_blendshapes(&mut dst.blendshapes, set) };
        }
    }

    if options.output_facial_transformation_matrixes
        && !raw.facial_transformation_matrixes.is_null()
        && raw.facial_transformation_matrixes_count > 0
    {
        // SAFETY: one matrix per face, same order as face_landmarks.
        let matrices = unsafe {
            std::slice::from_raw_parts(
                raw.facial_transformation_matrixes,
                raw.facial_transformation_matrixes_count as usize,
            )
        };
        if let Some(matrix) = matrices.get(index) {
            // SAFETY: `matrix` is live until CloseResult.
            dst.matrix = unsafe { copy_matrix(matrix) };
        }
    }
}

/// # Safety
///
/// `set.categories` must point at `set.categories_count` live categories.
unsafe fn copy_blendshapes(dst: &mut Blendshapes, set: &MpCategories) {
    let n = (set.categories_count as usize).min(NUM_BLENDSHAPES);
    if set.categories.is_null() || n == 0 {
        return;
    }
    // SAFETY: `categories_count` consecutive categories follow the pointer.
    let src = unsafe { std::slice::from_raw_parts(set.categories, n) };
    let mut scratch = [Blendshape::default(); NUM_BLENDSHAPES];
    for (slot, category) in scratch.iter_mut().zip(src.iter()) {
        *slot = Blendshape {
            index: category.index,
            score: category.score,
        };
    }
    dst.copy_from(&scratch);
}

/// # Safety
///
/// `matrix.data` must point at `rows * cols` live f32 values (column-major).
unsafe fn copy_matrix(matrix: &MpMatrix) -> Option<Matrix4> {
    let n = (matrix.rows as usize).checked_mul(matrix.cols as usize)?;
    if matrix.data.is_null() || n < 16 {
        return None;
    }
    // SAFETY: `rows * cols` consecutive floats follow the pointer, column-major.
    let src = unsafe { std::slice::from_raw_parts(matrix.data, n) };
    let mut buf = [0.0f32; 16];
    buf.copy_from_slice(&src[..16]);
    Some(Matrix4::from_column_major(&buf))
}
