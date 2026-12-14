//! Every module-level and class-level threshold of `head_predict_fortress_v8.py`.
//!
//! Values are copied verbatim (the v8 line is named on each constant) so that the rest of the
//! workspace never re-types a magic number. Runtime-tunable ones live in [`crate::Cfg`];
//! this module holds the ones v8 declares as constants or class attributes.

// ---------------------------------------------------------------- identity / PAD

/// `ARCFACE_MATCH_THR` (v8 line 47) — minimum cosine to accept an identity match.
pub const ARCFACE_MATCH_THR: f32 = 0.55;
/// `ARCFACE_MERGE_THR` (v8 line 48) — cosine above which two identities are merged.
pub const ARCFACE_MERGE_THR: f32 = 0.92;
/// `PAD_LIVE_THR` (v8 line 49) — minimum neural liveness score.
pub const PAD_LIVE_THR: f32 = 0.60;
/// `IdentityDB.SAVE_INTERVAL` (v8 line 264), seconds between dirty DB flushes.
pub const IDENTITY_SAVE_INTERVAL_S: f32 = 3.0;

/// ArcFace input side (v8 `align_face(..., size=112)`).
pub const ARCFACE_INPUT_SIZE: usize = 112;
/// PAD crop expansion of the landmark bbox (v8 line 248: `* 2.7`).
pub const PAD_CROP_SCALE: f32 = 2.7;
/// Minimum PAD crop side in pixels (v8 line 251: `if x1 - x0 < 20`).
pub const PAD_MIN_CROP_PX: i32 = 20;
/// PAD network input side (v8 line 253: `cv2.resize(crop, (80, 80))`).
pub const PAD_INPUT_SIZE: usize = 80;

// ---------------------------------------------------------------- quality manager

/// `QualityManager.update` EMA weight of the newest FPS sample (v8 line 432: `0.12*fps`).
pub const QUALITY_FPS_EMA_ALPHA: f32 = 0.12;
/// Dwell time before a level change is allowed (v8 line 433), seconds.
pub const QUALITY_DWELL_S: f32 = 2.0;
/// Hard downgrade below this EMA (v8 line 434).
pub const QUALITY_DOWN_FPS_HARD: f32 = 14.0;
/// Soft downgrade below this EMA (v8 line 435).
pub const QUALITY_DOWN_FPS_SOFT: f32 = 22.0;
/// Upgrade above this EMA (v8 line 436).
pub const QUALITY_UP_FPS: f32 = 28.0;
/// `QualityManager.name()` table (v8 line 438), index = level 0..=3.
pub const QUALITY_LEVEL_NAMES: [&str; 4] = ["LOW", "MID", "HIGH", "MAX"];
/// `Session.auto_dg_deadline = t0 + 8.0` (v8 line 1315).
pub const AUTO_DG_DEADLINE_S: f32 = 8.0;
/// Auto-downgrade trigger `qm.fps_ema < 10.0` (v8 line 1657).
pub const AUTO_DG_FPS: f32 = 10.0;
/// Initial EMA seed (v8 line 429: `fps_ema=30.0`).
pub const QUALITY_FPS_EMA_SEED: f32 = 30.0;

// ---------------------------------------------------------------- marker / parallax

/// `PinnedMarker.LEAD_S` (v8 line 751), seconds.
pub const MARKER_LEAD_S: f32 = 0.045;
/// `PinnedMarker.LEAD_CAP` (v8 line 752), seconds.
pub const MARKER_LEAD_CAP: f32 = 0.08;
/// `ParallaxLiveness.ROT_THR` (v8 line 813), degrees.
pub const PARALLAX_ROT_THR_DEG: f32 = 18.0;
/// `ParallaxLiveness.MIN_PCT` (v8 line 813), percent.
pub const PARALLAX_MIN_PCT: f32 = 3.0;
/// `ParallaxLiveness.REF_FRAMES` (v8 line 813).
pub const PARALLAX_REF_FRAMES: usize = 8;
/// Calibration only collects planes while `rot_mag < 10` (v8 line 821), degrees.
pub const PARALLAX_CALIB_ROT_DEG: f32 = 10.0;
/// Minimum number of rotated samples before the 3-D verdict (v8 line 836).
pub const PARALLAX_MIN_SAMPLES: usize = 15;

// ---------------------------------------------------------------- extra liveness

/// `ExtraLiveness.NO_BLINK_S` (v8 line 852), seconds.
pub const EXTRA_NO_BLINK_S: f32 = 10.0;
/// `ExtraLiveness.STATIC_S` (v8 line 852), seconds.
pub const EXTRA_STATIC_S: f32 = 6.0;
/// `ExtraLiveness.STATIC_EAR` (v8 line 853).
pub const EXTRA_STATIC_EAR: f32 = 0.04;
/// `ExtraLiveness.STATIC_MAR` (v8 line 853).
pub const EXTRA_STATIC_MAR: f32 = 0.015;
/// `ExtraLiveness.STATIC_BROW` (v8 line 853).
pub const EXTRA_STATIC_BROW: f32 = 0.006;
/// `ExtraLiveness.RIGID_THR` (v8 line 854).
pub const RIGID_NORM_THR: f32 = 0.35;
/// `ExtraLiveness.RIGID_MOVE` (v8 line 854), pixels.
pub const RIGID_MOVE_PX: f32 = 2.0;
/// `len(self.rig) >= 40` (v8 line 937).
pub const RIGID_MIN_SAMPLES: usize = 40;

// ---------------------------------------------------------------- spoof / challenge

/// `SpoofSensor.HARD` — reasons that hard-fail liveness (v8 line 570).
pub const SPOOF_HARD_FLAGS: [&str; 4] = ["SCREEN", "MOIRE", "FLAT_DEPTH", "NEURAL_SPOOF"];
/// `LivenessChallenge.ACTIONS` (v8 line 656).
pub const CHALLENGE_ACTIONS: [&str; 5] = [
    "BLINK_TWICE",
    "TURN_LEFT",
    "TURN_RIGHT",
    "NOD",
    "OPEN_MOUTH",
];

// ---------------------------------------------------------------- pipeline shape

/// Faces the model emits before `max_tracks` clamps them (v8 presets cap at 5).
pub const MAX_PIPELINE_FACES: u32 = 5;
/// Frames of pre-roll the capture path flushes on open (v8 `open_camera`: `range(3)`).
pub const CAPTURE_WARMUP_FRAMES: usize = 3;
/// Ring-buffer depth of the capture stage (spec: "ring buffer of 3 frames").
pub const CAPTURE_RING_SLOTS: usize = 3;
/// HUD redraw rate required by the spec.
pub const HUD_REDRAW_HZ: f32 = 60.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_and_pad_thresholds_match_v8() {
        assert!((ARCFACE_MATCH_THR - 0.55).abs() < f32::EPSILON);
        assert!((ARCFACE_MERGE_THR - 0.92).abs() < f32::EPSILON);
        assert!((PAD_LIVE_THR - 0.60).abs() < 1e-6);
        assert!((IDENTITY_SAVE_INTERVAL_S - 3.0).abs() < f32::EPSILON);
        assert!((PAD_CROP_SCALE - 2.7).abs() < 1e-6);
        assert_eq!(PAD_MIN_CROP_PX, 20);
        assert_eq!(PAD_INPUT_SIZE, 80);
        assert_eq!(ARCFACE_INPUT_SIZE, 112);
    }

    #[test]
    fn quality_and_liveness_thresholds_match_v8() {
        assert!((QUALITY_FPS_EMA_ALPHA - 0.12).abs() < 1e-6);
        assert!((QUALITY_DWELL_S - 2.0).abs() < f32::EPSILON);
        assert!((QUALITY_DOWN_FPS_HARD - 14.0).abs() < f32::EPSILON);
        assert!((QUALITY_DOWN_FPS_SOFT - 22.0).abs() < f32::EPSILON);
        assert!((QUALITY_UP_FPS - 28.0).abs() < f32::EPSILON);
        assert_eq!(QUALITY_LEVEL_NAMES, ["LOW", "MID", "HIGH", "MAX"]);
        assert!((AUTO_DG_FPS - 10.0).abs() < f32::EPSILON);
        assert!((AUTO_DG_DEADLINE_S - 8.0).abs() < f32::EPSILON);
        assert!((PARALLAX_ROT_THR_DEG - 18.0).abs() < f32::EPSILON);
        assert_eq!(PARALLAX_REF_FRAMES, 8);
        assert_eq!(PARALLAX_MIN_SAMPLES, 15);
        assert!((RIGID_NORM_THR - 0.35).abs() < 1e-6);
        assert!((RIGID_MOVE_PX - 2.0).abs() < f32::EPSILON);
        assert_eq!(RIGID_MIN_SAMPLES, 40);
        assert_eq!(SPOOF_HARD_FLAGS.len(), 4);
        assert_eq!(CHALLENGE_ACTIONS.len(), 5);
    }
}
