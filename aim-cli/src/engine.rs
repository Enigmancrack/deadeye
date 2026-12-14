//! Detection engine: aim-capture BGR -> aim-vision resize/convert -> aim-mp
//! landmarker, plus preset rebuilds and MediaPipe matrix pose extraction.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aim_core::{Cfg, Preset, QualityManager};
use aim_mp::{FaceLandmarker, FaceLandmarkerOptions, MpApi, MpImage};
use aim_vision::{bgr_to_rgb, euler_from_matrix, resize, Image, Interp, Mat3};

/// Owned subset of the first MediaPipe face needed by HUD/status/CSV.
#[derive(Debug, Clone, Default)]
pub struct FaceSummary {
    /// 478 normalized `(x, y)` landmarks (0..1 in the processed frame).
    pub landmarks: Vec<(f32, f32)>,
    /// Canonical head pose in degrees from the facial transformation matrix.
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

/// Result of one MediaPipe detect call.
#[derive(Debug, Clone)]
pub struct Detection {
    pub faces: usize,
    pub first: Option<FaceSummary>,
}

/// Owns the MediaPipe landmarker and the current config/quality state.
pub struct Engine {
    pub cfg: Cfg,
    pub model: PathBuf,
    pub quality: QualityManager,
    api: Arc<MpApi>,
    landmarker: FaceLandmarker,
}

impl Engine {
    /// Create the landmarker (Video mode, v8 thresholds) and run 3 warmup
    /// dummy frames at ts 0/33/66 ms.
    pub fn new(cfg: Cfg, model: PathBuf) -> Result<Self, String> {
        let quality = QualityManager::for_preset(cfg.preset().unwrap_or(Preset::Fortress));
        let api = aim_mp::api().map_err(|e| e.to_string())?;
        let landmarker = Self::make_landmarker(&cfg, &model)?;
        let mut eng = Self {
            cfg,
            model,
            quality,
            api,
            landmarker,
        };
        eng.warmup()?;
        Ok(eng)
    }

    fn make_landmarker(cfg: &Cfg, model: &Path) -> Result<FaceLandmarker, String> {
        let opts = FaceLandmarkerOptions {
            model_path: Some(model.to_path_buf()),
            num_faces: cfg.num_faces,
            output_face_blendshapes: cfg.use_blendshapes,
            output_facial_transformation_matrixes: true,
            ..FaceLandmarkerOptions::default()
        };
        FaceLandmarker::create(opts).map_err(|e| e.to_string())
    }

    fn warmup(&mut self) -> Result<(), String> {
        let (w, h) = (self.cfg.proc_w as usize, self.cfg.proc_h as usize);
        let zeros = vec![0u8; w * h * 3];
        for ts in [0_i64, 33, 66] {
            let img = MpImage::from_rgb8(&self.api, &zeros, w as u32, h as u32)
                .map_err(|e| e.to_string())?;
            self.landmarker
                .detect_for_video(&img, ts)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// v8 preset hotkey: update config/quality and rebuild the landmarker.
    pub fn set_preset(&mut self, preset: Preset) -> Result<(), String> {
        let mut next = self.cfg;
        next.apply_preset(preset);
        let landmarker = Self::make_landmarker(&next, &self.model)?;
        self.cfg = next;
        self.quality = QualityManager::for_preset(preset);
        self.landmarker = landmarker;
        self.warmup()
    }

    /// Detect on an RGB8 frame already at `proc_w x proc_h`.
    pub fn detect_rgb(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        ts_ms: i64,
    ) -> Result<Detection, String> {
        let expect = width * height * 3;
        if width == 0 || height == 0 || rgb.len() != expect {
            return Err(format!(
                "rgb buffer mismatch: {} bytes for {width}x{height}",
                rgb.len()
            ));
        }
        let img = MpImage::from_rgb8(&self.api, rgb, width as u32, height as u32)
            .map_err(|e| e.to_string())?;
        let result = self
            .landmarker
            .detect_for_video(&img, ts_ms)
            .map_err(|e| e.to_string())?;
        Ok(extract(result))
    }

    /// Detect on a camera BGR8 frame: INTER_AREA resize to proc size, BGR->RGB.
    pub fn detect_bgr(
        &mut self,
        bgr: &[u8],
        width: u32,
        height: u32,
        ts_ms: i64,
    ) -> Result<Detection, String> {
        let (w, h) = (width as usize, height as usize);
        if w == 0 || h == 0 || bgr.len() != w * h * 3 {
            return Err(format!(
                "bgr buffer mismatch: {} bytes for {width}x{height}",
                bgr.len()
            ));
        }
        let src = Image::<3>::from_vec(w, h, bgr.to_vec()).map_err(|e| e.to_string())?;
        let (pw, ph) = (self.cfg.proc_w as usize, self.cfg.proc_h as usize);
        let scaled = resize(&src, pw, ph, Interp::Area);
        let rgb = bgr_to_rgb(&scaled);
        self.detect_rgb(rgb.as_slice(), pw, ph, ts_ms)
    }
}

fn extract(result: &aim_mp::FaceResult) -> Detection {
    let faces = result.faces();
    let first = faces.first().map(|face| {
        let landmarks: Vec<(f32, f32)> = face
            .landmarks
            .as_slice()
            .iter()
            .map(|lm| (lm.x, lm.y))
            .collect();
        let (pitch, yaw, roll) = match face.matrix.as_ref() {
            Some(m) => {
                let r: Mat3 = [
                    [
                        f64::from(m.rows[0][0]),
                        f64::from(m.rows[0][1]),
                        f64::from(m.rows[0][2]),
                    ],
                    [
                        f64::from(m.rows[1][0]),
                        f64::from(m.rows[1][1]),
                        f64::from(m.rows[1][2]),
                    ],
                    [
                        f64::from(m.rows[2][0]),
                        f64::from(m.rows[2][1]),
                        f64::from(m.rows[2][2]),
                    ],
                ];
                let (p, y, r) = euler_from_matrix(&r);
                (
                    (p.to_degrees()) as f32,
                    (y.to_degrees()) as f32,
                    (r.to_degrees()) as f32,
                )
            }
            None => (0.0, 0.0, 0.0),
        };
        FaceSummary {
            landmarks,
            pitch,
            yaw,
            roll,
        }
    });
    Detection {
        faces: faces.len(),
        first,
    }
}
