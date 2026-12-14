//! Headless render smoke tests for aim-hud (no window / display needed).

use std::collections::VecDeque;

use aim_core::{Cfg, Preset};
use aim_hud::{apply_overlay_toggle, map_key, publish, shared_state, snapshot, try_snapshot};
use aim_hud::{HudEvent, HudState, Overlays, Renderer, TrackView, TRACK_COLORS};

fn sample_state() -> HudState {
    let mut s = HudState {
        preset: Preset::Fortress,
        quality: "MAX".to_owned(),
        fps_raw: 60.0,
        fps_ema: 59.5,
        cap_w: 640,
        cap_h: 480,
        faces: 1,
        max_faces: 5,
        ids: 0,
        log_on: false,
        ..HudState::default()
    };
    let mut trail: VecDeque<(f32, f32)> = VecDeque::new();
    trail.push_back((310.0, 230.0));
    trail.push_back((320.0, 240.0));
    s.track_count = 1;
    s.tracks.push(TrackView {
        id: 1,
        x: 320.0,
        y: 240.0,
        pitch: -2.0,
        yaw: 8.0,
        roll: 1.0,
        trail: trail.into_iter().collect(),
        landmarks: vec![(300.0, 200.0), (320.0, 240.0), (340.0, 280.0)],
        color: TRACK_COLORS[0],
        ..TrackView::default()
    });
    s
}

#[test]
fn renders_overlay_without_display() {
    let renderer = Renderer::new();
    let state = sample_state();
    let buf = renderer.render(&state, 640, 480);
    assert_eq!(buf.len(), 640 * 480);
    // Panel pixels (8,8) differ from the black background and are opaque.
    let panel = buf[8 * 640 + 8];
    assert_ne!(panel, 0, "panel area must be drawn");
}

#[test]
fn snapshot_is_latest_value() {
    let shared = shared_state();
    let mut s = nada();
    s.fps_raw = 12.0;
    publish(&shared, s.clone());
    s.fps_raw = 34.0;
    publish(&shared, s);
    let got = snapshot(&shared);
    assert_eq!(got.fps_raw, 34.0);
    let got2 = try_snapshot(&shared).expect("uncontended");
    assert_eq!(got2.fps_raw, 34.0);
}

fn nada() -> HudState {
    HudState::default()
}

#[test]
fn hotkeys_map_presets_and_toggles() {
    use minifb::Key;
    assert_eq!(map_key(Key::Key1), Some(HudEvent::Preset(Preset::Fast)));
    assert_eq!(map_key(Key::Key2), Some(HudEvent::Preset(Preset::Balanced)));
    assert_eq!(map_key(Key::Key3), Some(HudEvent::Preset(Preset::Quality)));
    assert_eq!(map_key(Key::Key4), Some(HudEvent::Preset(Preset::Fortress)));
    assert_eq!(map_key(Key::Q), Some(HudEvent::Quit));
    assert_eq!(map_key(Key::Escape), Some(HudEvent::Quit));
    assert_eq!(map_key(Key::H), Some(HudEvent::ToggleHud));
    assert_eq!(map_key(Key::Slash), Some(HudEvent::Help));
    assert_eq!(map_key(Key::Z), None);

    let mut ov = Overlays::default();
    assert!(ov.hud && ov.aim);
    assert!(apply_overlay_toggle(&mut ov, HudEvent::ToggleHud));
    assert!(!ov.hud);
    assert!(!apply_overlay_toggle(&mut ov, HudEvent::Quit));
}

#[test]
fn cfg_preset_names_match_hud_labels() {
    let cfg = Cfg::for_preset(Preset::Balanced);
    assert_eq!(cfg.preset(), Some(Preset::Balanced));
    assert_eq!(Preset::Fast.name(), "FAST");
    assert_eq!(Preset::Fortress.name(), "FORTRESS");
}
