//! Public-API contract tests for `aim-core`: the v8 preset table, the Cfg defaults,
//! the timing stats and the frame-path arena must all be reachable from outside the crate.

use aim_core::{
    thresholds, Arena, Cfg, F32Arena, Landmark, LandmarkSet, Preset, PresetParams, QualityLevel,
    QualityManager, Stage, StageTimers, TimingStats, NUM_LANDMARKS,
};

/// `(proc_w, proc_h, num_faces, max_tracks)` per preset — v8 `PRESETS`.
const EXPECTED_SHAPE: [(Preset, u32, u32, u32, u32); 4] = [
    (Preset::Fast, 256, 192, 1, 1),
    (Preset::Balanced, 320, 240, 3, 3),
    (Preset::Quality, 320, 240, 4, 4),
    (Preset::Fortress, 320, 240, 5, 5),
];

/// `(blendshapes, texture, screen, expression, yawn, focus, rppg, moire, micro, gaze, depth,
/// boundary, mesh, arcface, neural_pad)` per preset — v8 flag rows.
const EXPECTED_FLAGS: [(Preset, [bool; 15]); 4] = [
    (
        Preset::Fast,
        [
            false, false, false, false, false, false, false, false, true, false, false, false,
            false, false, false,
        ],
    ),
    (
        Preset::Balanced,
        [
            true, true, true, true, true, true, false, false, true, false, false, false, true,
            true, true,
        ],
    ),
    (Preset::Quality, [true; 15]),
    (Preset::Fortress, [true; 15]),
];

fn flags(params: &PresetParams) -> [bool; 15] {
    [
        params.use_blendshapes,
        params.use_texture,
        params.use_screen,
        params.use_expression,
        params.use_yawn,
        params.use_focus,
        params.use_rppg,
        params.use_moire,
        params.use_micro,
        params.use_gaze,
        params.use_depth,
        params.use_boundary,
        params.use_mesh,
        params.use_arcface,
        params.use_neural_pad,
    ]
}

#[test]
fn preset_table_matches_v8() {
    assert_eq!(PRESETS_ORDER, Preset::ALL);
    for (preset, w, h, faces, tracks) in EXPECTED_SHAPE {
        let p = preset.params();
        assert_eq!(
            (p.proc_w, p.proc_h, p.num_faces, p.max_tracks),
            (w, h, faces, tracks)
        );
        assert_eq!(
            Cfg::for_preset(preset).proc_size(),
            (w, h),
            "{} proc size",
            preset.name()
        );
    }
    for (preset, expected) in EXPECTED_FLAGS {
        assert_eq!(flags(&preset.params()), expected, "{} flags", preset.name());
    }
}

/// `Preset::ALL` in table order (re-exported check).
const PRESETS_ORDER: [Preset; 4] = [
    Preset::Fast,
    Preset::Balanced,
    Preset::Quality,
    Preset::Fortress,
];

#[test]
fn preset_aliases_and_hotkeys() {
    assert_eq!(Preset::parse("fort"), Some(Preset::Fortress));
    assert_eq!(Preset::parse("BAL"), Some(Preset::Balanced));
    assert_eq!("quality".parse::<Preset>(), Ok(Preset::Quality));
    assert_eq!(Preset::default(), Preset::Fortress);
    assert_eq!(Preset::Fortress.hotkey(), '4');
    assert_eq!(Preset::from_hotkey('1'), Some(Preset::Fast));
    assert_eq!(
        Cfg::for_preset(Preset::Quality).preset(),
        Some(Preset::Quality)
    );
}

#[test]
fn cfg_defaults_are_v8_dataclass() {
    let cfg = Cfg::default();
    assert_eq!(cfg.proc_size(), (448, 336));
    assert_eq!(cfg.cap_size(), (640, 480));
    assert!(cfg.terminal_live);
    assert_eq!(cfg.horizon_frames, [2, 5, 10]);
    assert_eq!(
        cfg.preset(),
        None,
        "the 448x336 default is not a preset row"
    );
}

#[test]
fn thresholds_are_exposed() {
    assert!((thresholds::PAD_LIVE_THR - 0.60).abs() < 1e-6);
    assert!((thresholds::ARCFACE_MATCH_THR - 0.55).abs() < 1e-6);
    assert_eq!(thresholds::CAPTURE_RING_SLOTS, 3);
    assert_eq!(thresholds::QUALITY_LEVEL_NAMES[3], "MAX");
}

#[test]
fn quality_manager_and_timing_are_wired() {
    let mut qm = QualityManager::for_preset(Preset::Fortress);
    assert_eq!(qm.level(), QualityLevel::Max);
    let mut timers = StageTimers::new();
    for i in 0..10 {
        let fps = 30.0;
        qm.update(fps, 0.033);
        timers.record(Stage::Landmarks, 10.0 + i as f32);
    }
    assert_eq!(qm.frames(), 10);
    assert!(!timers.stats(Stage::Landmarks).is_empty());
    assert!(timers.stats(Stage::Landmarks).p95() >= timers.stats(Stage::Landmarks).p50());
    assert!(TimingStats::new().is_empty());
}

#[test]
fn frame_path_buffers_do_not_allocate() {
    let mut arena = F32Arena::new(320 * 240 * 3);
    let mut bytes = Arena::new(64 * 1024);
    let mut set = LandmarkSet::new();
    let src = [Landmark::new(0.5, 0.5, 0.0); NUM_LANDMARKS];
    for _ in 0..60 {
        arena.reset();
        bytes.reset();
        assert!(arena.alloc(320 * 240).is_some());
        assert!(bytes.alloc_zeroed(1024, 64).is_some());
        assert_eq!(set.copy_from(&src), NUM_LANDMARKS);
    }
    assert_eq!(set.as_slice().len(), NUM_LANDMARKS);
    let bbox = set.bbox_px(320.0, 240.0);
    assert!((bbox.x0 - 160.0).abs() < 1e-3);
    assert!((bbox.y0 - 120.0).abs() < 1e-3);
}
