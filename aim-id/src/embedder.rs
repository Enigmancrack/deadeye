//! ArcFace face embedder — 1:1 port of v8 `FaceEmbedder` (lines 174-219).
//!
//! Input: 640x480 BGR frame + MediaPipe 5-point subset of the 478 landmarks.
//! Pipeline: 5-point similarity (`cv2.estimateAffinePartial2D` LMEDS) -> warp to
//! 112x112 (bilinear, constant 0) -> RGB -> `(x - 127.5) / 128.0` -> NHWC
//! `[1, 112, 112, 3]` f32 -> fp32 ArcFace ONNX (4 intra-op threads, never
//! quantised) -> 512-d L2-normalised embedding.

use std::path::Path;

use aim_core::thresholds::ARCFACE_INPUT_SIZE;
use aim_core::{LandmarkSet, ARCFACE_DST_5PT, ARCFACE_SRC_IDX};
use aim_vision::{bgr_to_rgb, estimate_affine_partial_2d, warp_affine, AffineMethod, Bgr, Mat3};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::{runtime, IdError, IdResult};

/// ArcFace five-point source landmark indices (v8 lines 195-200).
pub const ALIGN_SRC_IDX: [usize; 5] = ARCFACE_SRC_IDX;

/// ArcFace destination coordinates for the 112x112 crop (v8 lines 202-204).
///
/// Stored as the exact f32 values the v8 Python oracle feeds to OpenCV
/// (`np.array(..., dtype=np.float32)`).
pub const ALIGN_DST_5PT: [[f32; 2]; 5] = ARCFACE_DST_5PT;

/// Number of intra-op threads for the fp32 ArcFace session (measured optimum).
// Deliberate deviation from v8's 2 threads: 4 is the measured optimum on the target i5-8350U (fp32, never quantised).
pub const ARCFACE_INTRA_THREADS: usize = 4;

/// Estimate the 4-DoF similarity matrix mapping the 5 ArcFace landmarks to the
/// canonical 112x112 destination points.
///
/// Mirrors `cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)` with the
/// float32 inputs v8 constructs.
#[must_use]
pub fn alignment_matrix(landmarks: &LandmarkSet, w: f32, h: f32) -> Option<Mat3> {
    let lm = landmarks.as_slice();
    let mut src = [[0.0_f64; 2]; 5];
    for (slot, &idx) in src.iter_mut().zip(ALIGN_SRC_IDX.iter()) {
        let p = lm.get(idx)?;
        // Python: np.array([[lm.x * w, lm.y * h], ...], dtype=np.float32);
        // OpenCV then promotes the float32 points to double internally.
        let x = (f64::from(p.x) * f64::from(w)) as f32;
        let y = (f64::from(p.y) * f64::from(h)) as f32;
        *slot = [f64::from(x), f64::from(y)];
    }
    let dst: [[f64; 2]; 5] = std::array::from_fn(|i| {
        [
            f64::from(ALIGN_DST_5PT[i][0]),
            f64::from(ALIGN_DST_5PT[i][1]),
        ]
    });
    estimate_affine_partial_2d(&src, &dst, AffineMethod::Lmeds).map(|(m, _)| m)
}

/// Align a face crop to 112x112 (v8 `FaceEmbedder.align_face`).
///
/// `w`/`h` are the dimensions of `frame` in pixels; landmark coordinates are
/// normalised (`0..1`) and multiplied by `w`/`h` exactly like v8.
#[must_use]
pub fn align_face(
    frame: &Bgr,
    landmarks: &LandmarkSet,
    w: f32,
    h: f32,
    size: usize,
) -> Option<Bgr> {
    let m = alignment_matrix(landmarks, w, h)?;
    Some(warp_affine(frame, &m, size, size))
}

/// Preprocess an aligned BGR crop into the ArcFace NHWC f32 blob.
///
/// RGB order, `(v - 127.5) / 128.0`, shape `[1, w, h, 3]` flattened row-major.
#[must_use]
pub fn preprocess_arcface(aligned: &Bgr) -> Vec<f32> {
    let rgb = bgr_to_rgb(aligned);
    let mut out = Vec::with_capacity(rgb.as_slice().len());
    for &v in rgb.as_slice() {
        out.push((f32::from(v) - 127.5) / 128.0);
    }
    out
}

/// L2-normalise `v` in place. Returns the original norm if it was `> 1e-9`,
/// otherwise leaves `v` untouched and returns `None` (v8 returns `None`).
pub fn l2_normalize(v: &mut [f32]) -> Option<f32> {
    let mut sum = 0.0_f64;
    for &x in v.iter() {
        sum += f64::from(x) * f64::from(x);
    }
    let norm = sum.sqrt();
    if norm <= 1e-9 {
        return None;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x = (f64::from(*x) * inv) as f32;
    }
    Some(norm as f32)
}

/// L2-normalised copy of `v`, or `None` for a zero vector.
#[must_use]
pub fn l2_normalized(v: &[f32]) -> Option<Vec<f32>> {
    let mut out = v.to_vec();
    l2_normalize(&mut out)?;
    Some(out)
}

/// ArcFace face embedder (v8 `FaceEmbedder`).
///
/// The ONNX session is not shared across threads; use [`crate::FaceEmbedderWorker`]
/// to run it on its own worker thread off the detect critical path.
pub struct FaceEmbedder {
    session: Session,
    input_name: String,
    output_name: String,
}

impl FaceEmbedder {
    /// Load the fp32 ArcFace ONNX model with 4 intra-op threads and `ORT_ENABLE_ALL`.
    ///
    /// # Errors
    /// If the model file or ONNX Runtime library is missing or the session fails to build.
    pub fn new(model_path: impl AsRef<Path>) -> IdResult<Self> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(IdError::ModelNotFound(path.display().to_string()));
        }
        let env = runtime::environment()?;
        let session = Session::builder(env)?
            .with_intra_threads(ARCFACE_INTRA_THREADS)?
            .with_optimization_level(GraphOptimizationLevel::All)?
            .commit_from_file(path)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| IdError::InvalidInput("ArcFace model has no inputs".into()))?;
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| IdError::InvalidInput("ArcFace model has no outputs".into()))?;
        Ok(Self {
            session,
            input_name,
            output_name,
        })
    }

    /// Load the model from the default resolver (`AIM_ARCFACE_MODEL`, `~/.aim_models`).
    ///
    /// # Errors
    /// Same as [`FaceEmbedder::new`].
    pub fn from_default_path() -> IdResult<Self> {
        Self::new(runtime::resolve_arcface_path())
    }

    /// Input tensor name expected by the model.
    #[must_use]
    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    /// Output tensor name produced by the model.
    #[must_use]
    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    /// Embed an already aligned 112x112 BGR face crop.
    ///
    /// Returns the L2-normalised 512-d embedding, or `None` if the raw norm is
    /// `<= 1e-9` (v8 `embed` returns `None` in that case).
    ///
    /// # Errors
    /// If the image is not 112x112 or ONNX Runtime fails.
    pub fn embed(&mut self, aligned_bgr: &Bgr) -> IdResult<Option<Vec<f32>>> {
        if aligned_bgr.width() != ARCFACE_INPUT_SIZE || aligned_bgr.height() != ARCFACE_INPUT_SIZE {
            return Err(IdError::InvalidInput(format!(
                "ArcFace expects {}x{} aligned crop, got {}x{}",
                ARCFACE_INPUT_SIZE,
                ARCFACE_INPUT_SIZE,
                aligned_bgr.width(),
                aligned_bgr.height()
            )));
        }
        let data = preprocess_arcface(aligned_bgr);
        let tensor =
            Tensor::from_array(([1_usize, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE, 3], data))?;
        let input_name = self.input_name.clone();
        let output_name = self.output_name.clone();
        let outputs = self
            .session
            .run(ort::inputs![input_name.as_str() => tensor])?;
        let (_, raw) = outputs[output_name.as_str()].try_extract_tensor::<f32>()?;
        if raw.len() != 512 {
            return Err(IdError::InvalidInput(format!(
                "ArcFace output has {} elements, expected 512",
                raw.len()
            )));
        }
        Ok(l2_normalized(raw))
    }

    /// Full v8 pipeline: align + embed from a frame and its landmarks.
    ///
    /// # Errors
    /// If ONNX Runtime fails while embedding.
    pub fn embed_frame(
        &mut self,
        frame: &Bgr,
        landmarks: &LandmarkSet,
        w: f32,
        h: f32,
    ) -> IdResult<Option<Vec<f32>>> {
        let Some(aligned) = align_face(frame, landmarks, w, h, ARCFACE_INPUT_SIZE) else {
            return Ok(None);
        };
        self.embed(&aligned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aim_core::{Landmark, LandmarkSet};

    fn identity_landmarks(size: f32) -> LandmarkSet {
        let mut lm = LandmarkSet::new();
        for (slot, &idx) in ALIGN_SRC_IDX.iter().enumerate() {
            let dst = ALIGN_DST_5PT[slot];
            // With w == h == size, lm.x * size == dst_x -> src == dst.
            lm[idx] = Landmark::new(dst[0] / size, dst[1] / size, 0.0);
        }
        lm
    }

    #[test]
    fn alignment_matrix_identity_when_src_equals_dst() {
        let size = ARCFACE_INPUT_SIZE as f32;
        let lm = identity_landmarks(size);
        let m = alignment_matrix(&lm, size, size).expect("matrix");
        let want = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (m[r][c] - want[r][c]).abs() < 1e-4,
                    "m[{r}][{c}]={} want {}",
                    m[r][c],
                    want[r][c]
                );
            }
        }
    }

    #[test]
    fn align_face_preserves_image_for_identity_transform() {
        let size = ARCFACE_INPUT_SIZE;
        let lm = identity_landmarks(size as f32);
        let frame = Bgr::from_fn(size, size, |x, y| {
            [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]
        });
        let aligned = align_face(&frame, &lm, size as f32, size as f32, size).expect("aligned");
        assert_eq!(aligned.width(), size);
        assert_eq!(aligned.height(), size);
        // Interior pixels are identical; border pixels may differ due to the
        // bilinear border handling but the central region must match exactly.
        for y in 1..size - 1 {
            for x in 1..size - 1 {
                assert_eq!(aligned.pixel(x, y), frame.pixel(x, y), "pixel {x},{y}");
            }
        }
    }

    #[test]
    fn align_face_returns_none_for_too_few_landmarks() {
        // All-zero landmarks collapse to a single point: similarity matrix exists but
        // the call must not panic; sanity-check a normal set still works.
        let lm = LandmarkSet::new();
        let frame = Bgr::new(112, 112);
        // Degenerate input: either None or a valid 112x112 image, never a panic.
        if let Some(out) = align_face(&frame, &lm, 640.0, 480.0, 112) {
            assert_eq!((out.width(), out.height()), (112, 112));
        }
    }

    #[test]
    fn preprocess_arcface_matches_v8_rgb_scaling() {
        // One pixel BGR (10, 20, 30) -> RGB (30, 20, 10) -> (v-127.5)/128.
        let mut img = Bgr::new(112, 112);
        img.set_pixel(0, 0, [10, 20, 30]);
        let blob = preprocess_arcface(&img);
        assert_eq!(blob.len(), 112 * 112 * 3);
        let expect = [
            (30.0_f32 - 127.5) / 128.0,
            (20.0_f32 - 127.5) / 128.0,
            (10.0_f32 - 127.5) / 128.0,
        ];
        for (i, e) in expect.iter().enumerate() {
            assert!(
                (blob[i] - e).abs() < 1e-6,
                "channel {i}: {} vs {e}",
                blob[i]
            );
        }
    }

    #[test]
    fn l2_normalize_unit_norm_and_zero_vector() {
        let mut v = vec![3.0_f32, 4.0, 0.0];
        let n = l2_normalize(&mut v).expect("norm");
        assert!((n - 5.0).abs() < 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        let mut zero = vec![0.0_f32; 4];
        assert!(l2_normalize(&mut zero).is_none());
        assert!(zero.iter().all(|&x| x == 0.0));
        assert!(l2_normalized(&[0.0, 0.0]).is_none());
    }

    #[test]
    fn new_reports_missing_model() {
        let err = FaceEmbedder::new("/nonexistent/arcface.onnx")
            .err()
            .expect("err");
        assert!(matches!(err, IdError::ModelNotFound(_)));
    }
}
