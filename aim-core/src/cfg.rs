//! `Cfg` — 1:1 field-for-field port of the v8 `Cfg` dataclass (lines 78-160).
//!
//! Everything that is a number, index, flag or fixed string is here. Filesystem paths
//! (`script_dir`, model resolution, `~/.aim_identities.json`) belong to the CLI, so [`Cfg`]
//! stays `Copy` and allocation-free.

use crate::landmark::{FOREHEAD_IDX, LEFT_EYE_IDX, NOSE_IDX, RIGHT_EYE_IDX};
use crate::preset::{Preset, PresetParams, PRESETS};

/// Runtime configuration. Defaults are the literal v8 dataclass defaults; the v8 `main()` then
/// applies a preset, which is what [`Cfg::for_preset`] does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg {
    /// Landmark model file name (v8 `model_name`).
    pub model_name: &'static str,
    /// Window title (v8 `window_name`).
    pub window_title: &'static str,
    /// V4L2 camera index (v8 `camera_idx`).
    pub camera_idx: u32,
    /// Processing width handed to the landmarker.
    pub proc_w: u32,
    /// Processing height handed to the landmarker.
    pub proc_h: u32,
    /// Capture width requested from V4L2.
    pub cap_w: u32,
    /// Capture height requested from V4L2.
    pub cap_h: u32,
    /// Capture frame rate requested from V4L2.
    pub cap_fps: u32,
    /// Faces requested from the model.
    pub num_faces: u32,
    /// Faces the tracker keeps alive.
    pub max_tracks: u32,
    /// Track association distance in processing pixels.
    pub track_match_dist: f32,
    /// Track expiry in seconds.
    pub track_timeout: f32,
    /// Feed blendshapes.
    pub use_blendshapes: bool,
    /// Texture/detail liveness.
    pub use_texture: bool,
    /// Screen-quad detector.
    pub use_screen: bool,
    /// Expression classifier.
    pub use_expression: bool,
    /// Yawn detector.
    pub use_yawn: bool,
    /// Focus tracker.
    pub use_focus: bool,
    /// Remote photoplethysmography.
    pub use_rppg: bool,
    /// Moire detector.
    pub use_moire: bool,
    /// Micro-tremor detector.
    pub use_micro: bool,
    /// Gaze tracking.
    pub use_gaze: bool,
    /// Depth consistency.
    pub use_depth: bool,
    /// Boundary sharpness.
    pub use_boundary: bool,
    /// 3-D mesh overlay.
    pub use_mesh: bool,
    /// ArcFace identity embedding.
    pub use_arcface: bool,
    /// Neural PAD (MiniFASNet).
    pub use_neural_pad: bool,
    /// Nose landmark index.
    pub nose: usize,
    /// Left-eye landmark index.
    pub leye: usize,
    /// Right-eye landmark index.
    pub reye: usize,
    /// Forehead landmark index.
    pub forehead: usize,
    /// Adaptive Kalman minimum process noise.
    pub kf_pmin: f32,
    /// Adaptive Kalman maximum process noise.
    pub kf_pmax: f32,
    /// Adaptive Kalman measurement noise.
    pub kf_mn: f32,
    /// Adaptive Kalman speed scale.
    pub kf_scale: f32,
    /// Position EMA weight.
    pub ema_alpha: f32,
    /// Angular velocity EMA weight.
    pub omega_alpha: f32,
    /// Minimum prediction lead in milliseconds.
    pub lead_min_ms: f32,
    /// Maximum prediction lead in milliseconds.
    pub lead_max_ms: f32,
    /// Speed at which the lead reaches its maximum, px/frame.
    pub lead_speed_ref: f32,
    /// Prediction horizons in frames.
    pub horizon_frames: [u32; 3],
    /// Window for spoof statistics, seconds.
    pub spoof_window: f32,
    /// Static-scene std threshold.
    pub static_std: f32,
    /// Static-scene range threshold.
    pub static_range: f32,
    /// Seconds without a blink before a warning.
    pub blink_timeout: f32,
    /// Micro-tremor variance threshold.
    pub micro_var_thr: f32,
    /// Texture variance threshold.
    pub tex_var_thr: f32,
    /// Specular highlight fraction threshold.
    pub highlight_thr: f32,
    /// Boundary sharpness threshold.
    pub boundary_sharp_thr: f32,
    /// Eye-aspect-ratio blink threshold.
    pub blink_thr: f32,
    /// Shortest plausible blink, seconds.
    pub blink_min_s: f32,
    /// Longest plausible blink, seconds.
    pub blink_max_s: f32,
    /// PERCLOS sliding window, seconds.
    pub perclos_window_s: f32,
    /// PERCLOS warning fraction.
    pub perclos_warn: f32,
    /// PERCLOS alarm fraction.
    pub perclos_alarm: f32,
    /// Jaw-open ratio that counts as a yawn.
    pub yawn_jaw_thr: f32,
    /// Minimum yawn duration, seconds.
    pub yawn_min_s: f32,
    /// Yawn counting window, seconds.
    pub yawn_window_s: f32,
    /// Focus yaw limit, degrees.
    pub focus_yaw_lim: f32,
    /// Focus pitch limit, degrees.
    pub focus_pitch_lim: f32,
    /// Focus averaging window, seconds.
    pub focus_window_s: f32,
    /// rPPG window length, seconds.
    pub rppg_window_s: f32,
    /// rPPG sampling rate, Hz.
    pub rppg_fs: f32,
    /// Lowest rPPG band, bpm.
    pub rppg_min_bpm: f32,
    /// Highest rPPG band, bpm.
    pub rppg_max_bpm: f32,
    /// Minimum rPPG signal quality.
    pub rppg_min_quality: f32,
    /// Seconds between rPPG estimates.
    pub rppg_update_interval: f32,
    /// Moire peak threshold.
    pub moire_peak_thr: f32,
    /// Tremor amplitude threshold.
    pub tremor_amp_thr: f32,
    /// Gesture window, frames.
    pub gest_window: u32,
    /// Minimum gesture velocity.
    pub gest_min_vel: f32,
    /// Gesture cooldown, seconds.
    pub gest_cooldown: f32,
    /// Direction flips needed for a gesture.
    pub gest_min_flips: u32,
    /// Trail length, frames.
    pub trail_len: u32,
    /// Liveness challenge cadence, seconds.
    pub challenge_interval: f32,
    /// Liveness challenge timeout, seconds.
    pub challenge_timeout: f32,
    /// ArcFace cadence, frames.
    pub arcface_every_n: u32,
    /// PAD cadence, frames.
    pub pad_every_n: u32,
    /// Print the terminal status line.
    pub terminal_live: bool,
    /// Terminal status line cadence, frames.
    pub terminal_every_n: u32,
}

impl Cfg {
    /// The literal v8 dataclass defaults (proc 448x336, every feature on) — before a preset.
    pub const fn v8_default() -> Self {
        Cfg {
            model_name: "face_landmarker.task",
            window_title: "HeadPose FORTRESS v8.0",
            camera_idx: 0,
            proc_w: 448,
            proc_h: 336,
            cap_w: 640,
            cap_h: 480,
            cap_fps: 30,
            num_faces: 5,
            max_tracks: 5,
            track_match_dist: 90.0,
            track_timeout: 0.7,
            use_blendshapes: true,
            use_texture: true,
            use_screen: true,
            use_expression: true,
            use_yawn: true,
            use_focus: true,
            use_rppg: true,
            use_moire: true,
            use_micro: true,
            use_gaze: true,
            use_depth: true,
            use_boundary: true,
            use_mesh: true,
            use_arcface: true,
            use_neural_pad: true,
            nose: NOSE_IDX,
            leye: LEFT_EYE_IDX,
            reye: RIGHT_EYE_IDX,
            forehead: FOREHEAD_IDX,
            kf_pmin: 5e-4,
            kf_pmax: 8e-2,
            kf_mn: 3e-2,
            kf_scale: 12.0,
            ema_alpha: 0.45,
            omega_alpha: 0.35,
            lead_min_ms: 80.0,
            lead_max_ms: 220.0,
            lead_speed_ref: 15.0,
            horizon_frames: [2, 5, 10],
            spoof_window: 2.5,
            static_std: 1.5,
            static_range: 4.0,
            blink_timeout: 6.0,
            micro_var_thr: 1.5e-3,
            tex_var_thr: 35.0,
            highlight_thr: 0.05,
            boundary_sharp_thr: 180.0,
            blink_thr: 0.45,
            blink_min_s: 0.04,
            blink_max_s: 0.45,
            perclos_window_s: 60.0,
            perclos_warn: 0.30,
            perclos_alarm: 0.45,
            yawn_jaw_thr: 0.55,
            yawn_min_s: 1.2,
            yawn_window_s: 120.0,
            focus_yaw_lim: 20.0,
            focus_pitch_lim: 20.0,
            focus_window_s: 30.0,
            rppg_window_s: 8.0,
            rppg_fs: 30.0,
            rppg_min_bpm: 45.0,
            rppg_max_bpm: 180.0,
            rppg_min_quality: 0.35,
            rppg_update_interval: 1.5,
            moire_peak_thr: 0.18,
            tremor_amp_thr: 0.15,
            gest_window: 24,
            gest_min_vel: 2.0,
            gest_cooldown: 0.9,
            gest_min_flips: 2,
            trail_len: 24,
            challenge_interval: 45.0,
            challenge_timeout: 6.0,
            arcface_every_n: 5,
            pad_every_n: 3,
            terminal_live: true,
            terminal_every_n: 10,
        }
    }

    /// Overwrite the preset-controlled fields, exactly like v8 `apply_preset(cfg, name)`.
    pub fn apply_preset(&mut self, preset: Preset) {
        let params = preset.params();
        self.proc_w = params.proc_w;
        self.proc_h = params.proc_h;
        self.num_faces = params.num_faces;
        self.max_tracks = params.max_tracks;
        self.use_blendshapes = params.use_blendshapes;
        self.use_texture = params.use_texture;
        self.use_screen = params.use_screen;
        self.use_expression = params.use_expression;
        self.use_yawn = params.use_yawn;
        self.use_focus = params.use_focus;
        self.use_rppg = params.use_rppg;
        self.use_moire = params.use_moire;
        self.use_micro = params.use_micro;
        self.use_gaze = params.use_gaze;
        self.use_depth = params.use_depth;
        self.use_boundary = params.use_boundary;
        self.use_mesh = params.use_mesh;
        self.use_arcface = params.use_arcface;
        self.use_neural_pad = params.use_neural_pad;
    }

    /// v8 `Cfg()` + `apply_preset(cfg, preset)`.
    pub fn for_preset(preset: Preset) -> Self {
        let mut cfg = Cfg::v8_default();
        cfg.apply_preset(preset);
        cfg
    }

    /// The preset-controlled fields as a table row.
    pub fn preset_params(&self) -> PresetParams {
        PresetParams {
            proc_w: self.proc_w,
            proc_h: self.proc_h,
            num_faces: self.num_faces,
            max_tracks: self.max_tracks,
            use_blendshapes: self.use_blendshapes,
            use_texture: self.use_texture,
            use_screen: self.use_screen,
            use_expression: self.use_expression,
            use_yawn: self.use_yawn,
            use_focus: self.use_focus,
            use_rppg: self.use_rppg,
            use_moire: self.use_moire,
            use_micro: self.use_micro,
            use_gaze: self.use_gaze,
            use_depth: self.use_depth,
            use_boundary: self.use_boundary,
            use_mesh: self.use_mesh,
            use_arcface: self.use_arcface,
            use_neural_pad: self.use_neural_pad,
        }
    }

    /// Which preset this configuration currently equals, if any.
    pub fn preset(&self) -> Option<Preset> {
        let params = self.preset_params();
        PRESETS
            .iter()
            .position(|row| *row == params)
            .map(|idx| Preset::ALL[idx])
    }

    /// `(proc_w, proc_h)`.
    pub const fn proc_size(&self) -> (u32, u32) {
        (self.proc_w, self.proc_h)
    }

    /// `(cap_w, cap_h)`.
    pub const fn cap_size(&self) -> (u32, u32) {
        (self.cap_w, self.cap_h)
    }

    /// Bytes of one processing frame (BGR8/RGB8, 3 channels).
    pub const fn proc_frame_bytes(&self) -> usize {
        (self.proc_w as usize) * (self.proc_h as usize) * 3
    }

    /// Bytes of one capture frame (BGR8/RGB8, 3 channels).
    pub const fn capture_frame_bytes(&self) -> usize {
        (self.cap_w as usize) * (self.cap_h as usize) * 3
    }
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg::v8_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_v8_dataclass() {
        let cfg = Cfg::default();
        assert_eq!((cfg.proc_w, cfg.proc_h), (448, 336));
        assert_eq!((cfg.cap_w, cfg.cap_h, cfg.cap_fps), (640, 480, 30));
        assert_eq!((cfg.num_faces, cfg.max_tracks), (5, 5));
        assert!((cfg.track_match_dist - 90.0).abs() < f32::EPSILON);
        assert!((cfg.track_timeout - 0.7).abs() < 1e-6);
        assert_eq!(
            (cfg.nose, cfg.leye, cfg.reye, cfg.forehead),
            (1, 33, 263, 151)
        );
        assert!((cfg.kf_pmin - 5e-4).abs() < 1e-9);
        assert!((cfg.kf_pmax - 8e-2).abs() < 1e-9);
        assert!((cfg.kf_mn - 3e-2).abs() < 1e-9);
        assert!((cfg.kf_scale - 12.0).abs() < f32::EPSILON);
        assert!((cfg.ema_alpha - 0.45).abs() < 1e-6);
        assert!((cfg.omega_alpha - 0.35).abs() < 1e-6);
        assert!((cfg.lead_min_ms - 80.0).abs() < f32::EPSILON);
        assert!((cfg.lead_max_ms - 220.0).abs() < f32::EPSILON);
        assert!((cfg.lead_speed_ref - 15.0).abs() < f32::EPSILON);
        assert_eq!(cfg.horizon_frames, [2, 5, 10]);
        assert!((cfg.spoof_window - 2.5).abs() < f32::EPSILON);
        assert!((cfg.static_std - 1.5).abs() < f32::EPSILON);
        assert!((cfg.static_range - 4.0).abs() < f32::EPSILON);
        assert!((cfg.blink_timeout - 6.0).abs() < f32::EPSILON);
        assert!((cfg.micro_var_thr - 1.5e-3).abs() < 1e-9);
        assert!((cfg.tex_var_thr - 35.0).abs() < f32::EPSILON);
        assert!((cfg.highlight_thr - 0.05).abs() < 1e-6);
        assert!((cfg.boundary_sharp_thr - 180.0).abs() < f32::EPSILON);
        assert!((cfg.blink_thr - 0.45).abs() < 1e-6);
        assert!((cfg.blink_min_s - 0.04).abs() < 1e-6);
        assert!((cfg.blink_max_s - 0.45).abs() < 1e-6);
        assert!((cfg.perclos_window_s - 60.0).abs() < f32::EPSILON);
        assert!((cfg.perclos_warn - 0.30).abs() < 1e-6);
        assert!((cfg.perclos_alarm - 0.45).abs() < 1e-6);
        assert!((cfg.yawn_jaw_thr - 0.55).abs() < 1e-6);
        assert!((cfg.yawn_min_s - 1.2).abs() < 1e-6);
        assert!((cfg.yawn_window_s - 120.0).abs() < f32::EPSILON);
        assert!((cfg.focus_yaw_lim - 20.0).abs() < f32::EPSILON);
        assert!((cfg.focus_pitch_lim - 20.0).abs() < f32::EPSILON);
        assert!((cfg.focus_window_s - 30.0).abs() < f32::EPSILON);
        assert!((cfg.rppg_window_s - 8.0).abs() < f32::EPSILON);
        assert!((cfg.rppg_fs - 30.0).abs() < f32::EPSILON);
        assert!((cfg.rppg_min_bpm - 45.0).abs() < f32::EPSILON);
        assert!((cfg.rppg_max_bpm - 180.0).abs() < f32::EPSILON);
        assert!((cfg.rppg_min_quality - 0.35).abs() < 1e-6);
        assert!((cfg.rppg_update_interval - 1.5).abs() < 1e-6);
        assert!((cfg.moire_peak_thr - 0.18).abs() < 1e-6);
        assert!((cfg.tremor_amp_thr - 0.15).abs() < 1e-6);
        assert_eq!(cfg.gest_window, 24);
        assert!((cfg.gest_min_vel - 2.0).abs() < f32::EPSILON);
        assert!((cfg.gest_cooldown - 0.9).abs() < 1e-6);
        assert_eq!(cfg.gest_min_flips, 2);
        assert_eq!(cfg.trail_len, 24);
        assert!((cfg.challenge_interval - 45.0).abs() < f32::EPSILON);
        assert!((cfg.challenge_timeout - 6.0).abs() < f32::EPSILON);
        assert_eq!(cfg.arcface_every_n, 5);
        assert_eq!(cfg.pad_every_n, 3);
        assert!(cfg.terminal_live);
        assert_eq!(cfg.terminal_every_n, 10);
    }

    #[test]
    fn for_preset_equals_defaults_plus_table_row() {
        for preset in Preset::ALL {
            let cfg = Cfg::for_preset(preset);
            assert_eq!(cfg.preset_params(), preset.params(), "{}", preset.name());
            assert_eq!(cfg.preset(), Some(preset));
            assert_eq!(
                cfg.proc_size(),
                (preset.params().proc_w, preset.params().proc_h)
            );
        }
    }

    #[test]
    fn preset_does_not_touch_unlisted_fields() {
        let base = Cfg::v8_default();
        let cfg = Cfg::for_preset(Preset::Fast);
        assert_eq!(cfg.track_match_dist, base.track_match_dist);
        assert_eq!(cfg.kf_pmin, base.kf_pmin);
        assert_eq!(cfg.arcface_every_n, base.arcface_every_n);
        assert_eq!(cfg.terminal_every_n, base.terminal_every_n);
    }

    #[test]
    fn frame_sizes() {
        let cfg = Cfg::for_preset(Preset::Fortress);
        assert_eq!(cfg.proc_frame_bytes(), 320 * 240 * 3);
        assert_eq!(cfg.capture_frame_bytes(), 640 * 480 * 3);
        assert_eq!(cfg.cap_size(), (640, 480));
    }
}
