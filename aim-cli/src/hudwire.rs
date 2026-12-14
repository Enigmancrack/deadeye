//! Builds the `aim_hud::HudState` snapshot from engine config/detections.

use std::collections::VecDeque;

use aim_core::Cfg;
use aim_hud::{FrameSnapshot, HudState, TrackView, TRACK_COLORS};

use crate::engine::{Detection, Engine};

/// Maximum aim trail length shown by the HUD.
pub const TRAIL_LEN: usize = 30;

/// Base snapshot from the current config/quality state.
#[must_use]
pub fn base_hud_state(cfg: &Cfg, engine: &Engine, log_on: bool) -> HudState {
    let mut hud = HudState {
        preset: cfg.preset().unwrap_or(aim_core::Preset::Fortress),
        quality: engine.quality.level_name().to_owned(),
        auto_dg: false,
        auto_dg_done: false,
        proc_w: cfg.proc_w,
        proc_h: cfg.proc_h,
        cap_w: cfg.cap_w,
        cap_h: cfg.cap_h,
        max_faces: cfg.num_faces,
        use_arcface: cfg.use_arcface,
        use_pad: cfg.use_neural_pad,
        use_screen: cfg.use_screen,
        log_on,
        lead_on: true,
        ..HudState::default()
    };
    hud.overlays = aim_hud::Overlays::default();
    hud
}

/// Refresh fields that change when a preset rebuild finishes.
pub fn sync_preset(hud: &mut HudState, engine: &Engine) {
    let cfg = &engine.cfg;
    hud.preset = cfg.preset().unwrap_or(aim_core::Preset::Fortress);
    hud.quality = engine.quality.level_name().to_owned();
    hud.proc_w = cfg.proc_w;
    hud.proc_h = cfg.proc_h;
    hud.max_faces = cfg.num_faces;
    hud.use_arcface = cfg.use_arcface;
    hud.use_pad = cfg.use_neural_pad;
    hud.use_screen = cfg.use_screen;
}

/// Update FPS/quality counters on the snapshot.
pub fn sync_counters(hud: &mut HudState, engine: &Engine, fps: f32) {
    hud.fps_raw = fps;
    hud.fps_ema = engine.quality.fps_ema;
    hud.quality = engine.quality.level_name().to_owned();
    hud.down = engine.quality.down_count();
    hud.up = engine.quality.up_count();
}

/// Attach a camera/synthetic BGR frame to the snapshot.
pub fn set_frame(hud: &mut HudState, pixels: std::sync::Arc<Vec<u8>>, width: u32, height: u32) {
    hud.frame = Some(FrameSnapshot {
        pixels,
        width,
        height,
    });
}

/// Refresh the HUD track list from one detection result.
pub fn apply_detection(
    hud: &mut HudState,
    cfg: &Cfg,
    det: &Detection,
    trail: &mut VecDeque<(f32, f32)>,
) {
    hud.faces = det.faces;
    let Some(face) = &det.first else {
        hud.tracks.clear();
        hud.track_count = 0;
        return;
    };
    let (cw, ch) = (hud.cap_w as f32, hud.cap_h as f32);
    let idx = cfg.nose.min(face.landmarks.len().saturating_sub(1));
    let (nx, ny) = face.landmarks.get(idx).copied().unwrap_or((0.5, 0.5));
    let (x, y) = (nx * cw, ny * ch);
    if trail.len() >= TRAIL_LEN {
        trail.pop_front();
    }
    trail.push_back((x, y));

    let landmarks = if hud.overlays.mesh {
        face.landmarks
            .iter()
            .map(|&(lx, ly)| (lx * cw, ly * ch))
            .collect()
    } else {
        Vec::new()
    };
    let track = TrackView {
        id: 1,
        label: String::new(),
        trust: 0.0,
        x,
        y,
        pitch: face.pitch,
        yaw: face.yaw,
        roll: face.roll,
        speed: 0.0,
        expression: String::new(),
        drowsy: false,
        pad_score: 0.0,
        pad_hard: 0.0,
        pad_reasons: String::new(),
        blink_count: 0,
        perclos: 0.0,
        focus: 0.0,
        yawn: 0,
        moire: None,
        tremor: None,
        depth: None,
        gaze: None,
        trail: trail.iter().copied().collect(),
        pred: None,
        landmarks,
        color: TRACK_COLORS[0],
    };
    hud.tracks = vec![track];
    hud.track_count = 1;
}
