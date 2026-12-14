//! Latest-state snapshot shared between the pipeline and the HUD thread.
//!
//! Chosen pattern: `Arc<Mutex<HudState>>` where the pipeline replaces the whole
//! snapshot under a very short lock (no I/O inside) and the HUD thread only
//! `try_lock`s at 60 Hz. If the lock is contended the HUD keeps drawing the
//! previous frame instead of blocking, so a slow HUD/frame can never stall
//! capture or inference. Frame pixels are an `Arc<Vec<u8>>`, so cloning a
//! snapshot for rendering copies only the metadata, never the image.

use std::sync::{Arc, Mutex, PoisonError};

use aim_core::Preset;

/// One rendered track, already in capture-window pixel coordinates.
#[derive(Debug, Clone, Default)]
pub struct TrackView {
    pub id: u32,
    pub label: String,
    pub trust: f32,
    pub x: f32,
    pub y: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub speed: f32,
    pub expression: String,
    pub drowsy: bool,
    pub pad_score: f32,
    pub pad_hard: f32,
    pub pad_reasons: String,
    pub blink_count: u32,
    pub perclos: f32,
    pub focus: f32,
    pub yawn: u32,
    /// Optional passive-spoof metrics (normalized 0..1 in the v8 overlay).
    pub moire: Option<f32>,
    pub tremor: Option<f32>,
    pub depth: Option<f32>,
    pub gaze: Option<f32>,
    /// Recent aim points, oldest first.
    pub trail: Vec<(f32, f32)>,
    /// Optional lead marker: `(x, y, label)`.
    pub pred: Option<(f32, f32, String)>,
    /// Optional face-mesh points in display coordinates.
    pub landmarks: Vec<(f32, f32)>,
    pub color: [u8; 3],
}

/// Toggleable overlay layers (v8 key map `H A T D E M I P`).
#[derive(Debug, Clone, Copy)]
pub struct Overlays {
    pub hud: bool,
    pub aim: bool,
    pub trail: bool,
    pub debug: bool,
    pub lead: bool,
    pub mesh: bool,
    pub identity: bool,
    pub pad: bool,
}

impl Default for Overlays {
    fn default() -> Self {
        Self {
            hud: true,
            aim: true,
            trail: true,
            debug: false,
            lead: true,
            mesh: false,
            identity: true,
            pad: true,
        }
    }
}

/// Camera frame snapshot: BGR8 pixels behind a cheap `Arc`.
#[derive(Debug, Clone)]
pub struct FrameSnapshot {
    pub pixels: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
}

/// Everything the HUD needs for one redraw.
#[derive(Debug, Clone)]
pub struct HudState {
    pub preset: Preset,
    pub quality: String,
    pub auto_dg: bool,
    pub auto_dg_done: bool,
    pub fps_raw: f32,
    pub fps_ema: f32,
    pub proc_w: u32,
    pub proc_h: u32,
    pub cap_w: u32,
    pub cap_h: u32,
    pub faces: usize,
    pub max_faces: u32,
    pub use_arcface: bool,
    pub use_pad: bool,
    pub use_screen: bool,
    pub ids: usize,
    pub log_on: bool,
    pub down: u32,
    pub up: u32,
    pub lead_on: bool,
    pub overlays: Overlays,
    pub help_until: Option<std::time::Instant>,
    pub track_count: usize,
    pub tracks: Vec<TrackView>,
    pub liveness: Option<(String, [u8; 3])>,
    pub screen_quad: Option<[(f32, f32); 4]>,
    pub frame: Option<FrameSnapshot>,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            preset: Preset::Fortress,
            quality: "MAX".to_owned(),
            auto_dg: false,
            auto_dg_done: false,
            fps_raw: 0.0,
            fps_ema: 0.0,
            proc_w: 320,
            proc_h: 240,
            cap_w: 640,
            cap_h: 480,
            faces: 0,
            max_faces: 5,
            use_arcface: true,
            use_pad: true,
            use_screen: true,
            ids: 0,
            log_on: false,
            down: 0,
            up: 0,
            lead_on: true,
            overlays: Overlays::default(),
            help_until: None,
            track_count: 0,
            tracks: Vec::new(),
            liveness: None,
            screen_quad: None,
            frame: None,
        }
    }
}

/// Shared handle handed to the HUD thread and the pipeline.
pub type SharedState = Arc<Mutex<HudState>>;

/// Create an empty shared snapshot.
#[must_use]
pub fn shared_state() -> SharedState {
    Arc::new(Mutex::new(HudState::default()))
}

/// Replace the latest snapshot. The swap is O(1); the old snapshot is dropped
/// after the lock is released so no destructor runs while holding it.
pub fn publish(shared: &SharedState, next: HudState) {
    let old = {
        let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *guard, next)
    };
    drop(old);
}

/// Clone the latest snapshot if the lock is free right now.
///
/// Returns `None` under contention: the HUD then skips one 16 ms tick instead
/// of ever delaying the producer.
#[must_use]
pub fn try_snapshot(shared: &SharedState) -> Option<HudState> {
    match shared.try_lock() {
        Ok(guard) => Some(guard.clone()),
        Err(std::sync::TryLockError::WouldBlock) => None,
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner().clone()),
    }
}

/// Clone the latest snapshot, waiting for the lock (used by tests/probe).
#[must_use]
pub fn snapshot(shared: &SharedState) -> HudState {
    shared
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Events emitted by the HUD window, consumed by the CLI loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudEvent {
    Quit,
    ToggleHud,
    ToggleAim,
    ToggleTrail,
    ToggleDebug,
    ToggleLead,
    ToggleMesh,
    ToggleIdentity,
    TogglePad,
    Calibrate,
    Freeze,
    ToggleLog,
    Help,
    Enroll,
    Liveness,
    Reset,
    Snapshot,
    Preset(Preset),
}

/// Map a raw minifb key to a HUD event, mirroring the v8 hotkey map.
#[must_use]
pub fn map_key(key: minifb::Key) -> Option<HudEvent> {
    use minifb::Key;
    let ev = match key {
        Key::Q | Key::Escape => HudEvent::Quit,
        Key::H => HudEvent::ToggleHud,
        Key::A => HudEvent::ToggleAim,
        Key::T => HudEvent::ToggleTrail,
        Key::D => HudEvent::ToggleDebug,
        Key::E => HudEvent::ToggleLead,
        Key::M => HudEvent::ToggleMesh,
        Key::I => HudEvent::ToggleIdentity,
        Key::P => HudEvent::TogglePad,
        Key::C => HudEvent::Calibrate,
        Key::F => HudEvent::Freeze,
        Key::L => HudEvent::ToggleLog,
        Key::Slash => HudEvent::Help,
        Key::N => HudEvent::Enroll,
        Key::V => HudEvent::Liveness,
        Key::R => HudEvent::Reset,
        Key::S => HudEvent::Snapshot,
        Key::Key1 => HudEvent::Preset(Preset::Fast),
        Key::Key2 => HudEvent::Preset(Preset::Balanced),
        Key::Key3 => HudEvent::Preset(Preset::Quality),
        Key::Key4 => HudEvent::Preset(Preset::Fortress),
        _ => return None,
    };
    Some(ev)
}

/// Apply an overlay toggle in place (helper shared by CLI and tests).
pub fn apply_overlay_toggle(overlays: &mut Overlays, ev: HudEvent) -> bool {
    match ev {
        HudEvent::ToggleHud => overlays.hud = !overlays.hud,
        HudEvent::ToggleAim => overlays.aim = !overlays.aim,
        HudEvent::ToggleTrail => overlays.trail = !overlays.trail,
        HudEvent::ToggleDebug => overlays.debug = !overlays.debug,
        HudEvent::ToggleLead => overlays.lead = !overlays.lead,
        HudEvent::ToggleMesh => overlays.mesh = !overlays.mesh,
        HudEvent::ToggleIdentity => overlays.identity = !overlays.identity,
        HudEvent::TogglePad => overlays.pad = !overlays.pad,
        _ => return false,
    }
    true
}
