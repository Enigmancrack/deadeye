//! MiniFASNet v2 passive liveness — 1:1 port of v8 `PADNeural` (lines 221-261).
//!
//! Input: 640x480 BGR frame + all 478 landmarks. The landmark bounding box is
//! expanded by 2.7x (minimum 20 px), cropped, resized to 80x80 with
//! `INTER_AREA`, divided by 255 in BGR order, transposed to CHW
//! `[1, 3, 80, 80]`, and passed through the fp32 ONNX session. The 3 logits are
//! softmaxed with a `1e-9` denominator epsilon.

use std::path::Path;

use aim_core::LandmarkSet;
use aim_vision::{resize, Bgr, Interp};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::{runtime, IdError, IdResult};

/// Landmark bbox expansion factor (v8 line 248).
pub const PAD_CROP_SCALE: f32 = aim_core::thresholds::PAD_CROP_SCALE;
/// Minimum crop side in pixels (v8 line 251).
pub const PAD_MIN_CROP_PX: i32 = aim_core::thresholds::PAD_MIN_CROP_PX;
/// PAD input side length (v8 line 253).
pub const PAD_INPUT_SIZE: usize = aim_core::thresholds::PAD_INPUT_SIZE;
/// PAD session intra-op threads (v8 line 230).
pub const PAD_INTRA_THREADS: usize = 1;

/// Pixel crop rectangle `[x0, y0, x1, y1]` (half-open) for the PAD model.
///
/// Mirrors v8 lines 243-251 using Python `int()` truncation toward zero; since
/// every value is clamped to `>= 0` or `<= min(w, ...)`, `as i32` is exact.
#[must_use]
pub fn crop_region(
    landmarks: &LandmarkSet,
    w: f32,
    h: f32,
) -> Option<(usize, usize, usize, usize)> {
    let lm = landmarks.as_slice();
    if lm.is_empty() {
        return None;
    }
    let wf = f64::from(w);
    let hf = f64::from(h);
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in lm {
        let x = f64::from(p.x) * wf;
        let y = f64::from(p.y) * hf;
        if x < x0 {
            x0 = x;
        }
        if x > x1 {
            x1 = x;
        }
        if y < y0 {
            y0 = y;
        }
        if y > y1 {
            y1 = y;
        }
    }
    let cx = (x0 + x1) / 2.0;
    let cy = (y0 + y1) / 2.0;
    // v8 line 248 uses the Python float literal `2.7` (IEEE-754 f64), not the
    // f32 rounded constant; the distinction changes int() truncation by 1 px.
    let bw = (x1 - x0) * 2.7_f64;
    let bh = (y1 - y0) * 2.7_f64;
    let xi0 = (0.0_f64).max(cx - bw / 2.0) as i32;
    let xi1 = wf.min(cx + bw / 2.0) as i32;
    let yi0 = (0.0_f64).max(cy - bh / 2.0) as i32;
    let yi1 = hf.min(cy + bh / 2.0) as i32;
    if xi1 - xi0 < PAD_MIN_CROP_PX || yi1 - yi0 < PAD_MIN_CROP_PX {
        return None;
    }
    // Also guard against a malformed frame that is smaller than the clamp bounds.
    let x0u = usize::try_from(xi0).ok()?;
    let x1u = usize::try_from(xi1).ok()?;
    let y0u = usize::try_from(yi0).ok()?;
    let y1u = usize::try_from(yi1).ok()?;
    if x1u <= x0u || y1u <= y0u {
        return None;
    }
    Some((x0u, y0u, x1u, y1u))
}

/// Crop `frame` to the PAD region and resize to 80x80 with `INTER_AREA`.
#[must_use]
pub fn pad_crop(frame: &Bgr, landmarks: &LandmarkSet, w: f32, h: f32) -> Option<Bgr> {
    let (x0, y0, x1, y1) = crop_region(landmarks, w, h)?;
    if x1 > frame.width() || y1 > frame.height() {
        return None;
    }
    let cw = x1 - x0;
    let ch = y1 - y0;
    let src = frame.as_slice();
    let stride = frame.width() * 3;
    let mut buf = Vec::with_capacity(cw * ch * 3);
    for y in y0..y1 {
        let start = y * stride + x0 * 3;
        buf.extend_from_slice(&src[start..start + cw * 3]);
    }
    let crop = Bgr::from_vec(cw, ch, buf).ok()?;
    Some(resize(&crop, PAD_INPUT_SIZE, PAD_INPUT_SIZE, Interp::Area))
}

/// Convert an 80x80 BGR crop into the CHW `[1, 3, 80, 80]` f32 blob (BGR/255).
#[must_use]
pub fn pad_preprocess_chw(crop: &Bgr) -> Vec<f32> {
    let w = crop.width();
    let h = crop.height();
    let src = crop.as_slice();
    let plane = w * h;
    let mut out = vec![0.0_f32; 3 * plane];
    for i in 0..plane {
        let b = src[i * 3];
        let g = src[i * 3 + 1];
        let r = src[i * 3 + 2];
        out[i] = f32::from(b) / 255.0;
        out[plane + i] = f32::from(g) / 255.0;
        out[2 * plane + i] = f32::from(r) / 255.0;
    }
    out
}

/// Softmax over the 3 PAD logits with v8's `1e-9` denominator epsilon.
#[must_use]
pub fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let max = logits[0].max(logits[1]).max(logits[2]);
    let e = [
        (logits[0] - max).exp(),
        (logits[1] - max).exp(),
        (logits[2] - max).exp(),
    ];
    let denom = e[0] + e[1] + e[2] + 1e-9_f32;
    [e[0] / denom, e[1] / denom, e[2] / denom]
}

/// Passive liveness neural network (v8 `PADNeural`).
///
/// Runs on the detect thread (every Nth frame); it is cheap (~2.8 ms p50).
pub struct PADNeural {
    session: Session,
    input_name: String,
    output_name: String,
}

impl PADNeural {
    /// Load `minifasnet_v2.onnx` with 1 intra-op thread and `ORT_ENABLE_ALL`.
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
            .with_intra_threads(PAD_INTRA_THREADS)?
            .with_optimization_level(GraphOptimizationLevel::All)?
            .commit_from_file(path)?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| IdError::InvalidInput("PAD model has no inputs".into()))?;
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| IdError::InvalidInput("PAD model has no outputs".into()))?;
        Ok(Self {
            session,
            input_name,
            output_name,
        })
    }

    /// Load the model from the default resolver (`AIM_MINIFASNET_MODEL`, `~/.aim_models`).
    ///
    /// # Errors
    /// Same as [`PADNeural::new`].
    pub fn from_default_path() -> IdResult<Self> {
        Self::new(runtime::resolve_minifasnet_path())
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

    /// Score a frame; returns `[live, print, replay]` probabilities or `None`
    /// when the expanded landmark bbox is smaller than 20x20 px.
    ///
    /// # Errors
    /// If ONNX Runtime fails or the model output is malformed.
    pub fn score(
        &mut self,
        frame: &Bgr,
        landmarks: &LandmarkSet,
        w: f32,
        h: f32,
    ) -> IdResult<Option<[f32; 3]>> {
        let Some(crop) = pad_crop(frame, landmarks, w, h) else {
            return Ok(None);
        };
        let data = pad_preprocess_chw(&crop);
        let tensor = Tensor::from_array(([1_usize, 3, PAD_INPUT_SIZE, PAD_INPUT_SIZE], data))?;
        let input_name = self.input_name.clone();
        let output_name = self.output_name.clone();
        let outputs = self
            .session
            .run(ort::inputs![input_name.as_str() => tensor])?;
        let (_, raw) = outputs[output_name.as_str()].try_extract_tensor::<f32>()?;
        if raw.len() < 3 {
            return Err(IdError::InvalidInput(format!(
                "PAD output has {} elements, expected at least 3",
                raw.len()
            )));
        }
        Ok(Some(softmax3([raw[0], raw[1], raw[2]])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aim_core::{Landmark, LandmarkSet};

    #[test]
    fn crop_region_expands_bbox_by_2_7_and_truncates() {
        // Two landmarks at normalized (0.25, 0.25) and (0.5, 0.5) on 640x480:
        // x span 320..160? No: x = 160..320 (span 160), y = 120..240 (span 120).
        // cx=240, cy=180; bw=432, bh=324 -> x0=int(24)=24, x1=int(456)=456,
        // y0=int(18)=18, y1=int(342)=342.
        let mut lm = LandmarkSet::new();
        for i in 0..lm.as_slice().len() {
            lm[i] = if i == 0 {
                Landmark::new(0.25, 0.25, 0.0)
            } else {
                Landmark::new(0.5, 0.5, 0.0)
            };
        }
        let r = crop_region(&lm, 640.0, 480.0).expect("region");
        assert_eq!(r, (24, 18, 456, 342));
    }

    #[test]
    fn crop_region_rejects_tiny_bbox() {
        let mut lm = LandmarkSet::new();
        for i in 0..lm.as_slice().len() {
            lm[i] = Landmark::new(0.5, 0.5, 0.0);
        }
        // All points identical: bbox 0x0 -> None.
        assert!(crop_region(&lm, 640.0, 480.0).is_none());
    }

    #[test]
    fn crop_region_clamps_to_frame_and_min_size() {
        // bbox spans full frame: 2.7 expansion clamps to 0..640, 0..480.
        let mut full = LandmarkSet::new();
        for i in 0..full.as_slice().len() {
            full[i] = if i == 0 {
                Landmark::new(0.0, 0.0, 0.0)
            } else if i == 1 {
                Landmark::new(1.0, 1.0, 0.0)
            } else {
                Landmark::new(0.5, 0.5, 0.0)
            };
        }
        let r = crop_region(&full, 640.0, 480.0).expect("region");
        assert_eq!(r, (0, 0, 640, 480));
        // 0.01 normalized x span = 6.4 px -> 17.28 px expanded < 20.
        let mut tiny = LandmarkSet::new();
        for i in 0..tiny.as_slice().len() {
            tiny[i] = if i == 0 {
                Landmark::new(0.41, 0.41, 0.0)
            } else {
                Landmark::new(0.4, 0.4, 0.0)
            };
        }
        assert!(crop_region(&tiny, 640.0, 480.0).is_none());
    }

    #[test]
    fn pad_preprocess_chw_is_bgr_over_255() {
        let mut img = Bgr::new(80, 80);
        img.set_pixel(0, 0, [255, 0, 51]);
        let blob = pad_preprocess_chw(&img);
        assert_eq!(blob.len(), 3 * 80 * 80);
        assert!((blob[0] - 1.0).abs() < 1e-6);
        assert!((blob[80 * 80] - 0.0).abs() < 1e-6);
        assert!((blob[2 * 80 * 80] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn softmax3_sums_to_one_and_preserves_order() {
        let p = softmax3([1.0, 2.0, 3.0]);
        let sum = p[0] + p[1] + p[2];
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
        let equal = softmax3([0.0, 0.0, 0.0]);
        for &v in &equal {
            assert!((v - 1.0 / 3.0).abs() < 1e-6);
        }
        let extreme = softmax3([-1000.0, 1000.0, 0.0]);
        assert!((extreme[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn new_reports_missing_model() {
        let err = PADNeural::new("/nonexistent/minifasnet_v2.onnx")
            .err()
            .expect("err");
        assert!(matches!(err, IdError::ModelNotFound(_)));
    }
}
