//! Headless safety tests for the V4L2 backend.
//!
//! Nothing here needs a working camera: a missing device node must produce
//! [`CaptureError::DeviceMissing`] instead of a panic, and the enumeration helper
//! must work on a box with no `/dev/video*` at all. The real capture smoke test
//! only runs when `AIM_CAPTURE_HW=1`, so `cargo test` stays green on CI/headless.

#![cfg(feature = "camera")]

use aim_capture::{devices, Camera, CameraConfig, CaptureError};
use aim_core::Cfg;
use std::path::PathBuf;

#[test]
fn missing_device_node_is_a_clean_error() {
    let config = CameraConfig::new(250, 640, 480, 30);
    let err = Camera::open(&config).expect_err("index 250 must not exist");
    println!("open(index=250) -> {err}");
    assert!(
        matches!(
            &err,
            CaptureError::DeviceMissing {
                index: 250,
                path
            } if path == "/dev/video250"
        ),
        "got {err:?}"
    );
}

#[test]
fn config_defaults_follow_cfg() {
    let cfg = Cfg::v8_default();
    let config = CameraConfig::default();
    assert_eq!(config, CameraConfig::from_cfg(&cfg));
    assert_eq!((config.width, config.height, config.fps), (640, 480, 30));
    assert_eq!(config.path(), PathBuf::from("/dev/video0"));
}

#[test]
fn device_enumeration_is_sorted_and_filtered() {
    let found = devices();
    println!("devices() = {found:?}");
    for path in &found {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        assert!(name.starts_with("video"), "unexpected node {path:?}");
        assert_eq!(path.parent(), Some(std::path::Path::new("/dev")));
    }
    let mut sorted = found.clone();
    sorted.sort();
    assert_eq!(found, sorted, "devices() must be sorted");
}

#[test]
fn headless_box_reports_no_camera() {
    if devices().is_empty() {
        // No /dev/video* at all: opening index 0 must fail cleanly.
        let err = Camera::open(&CameraConfig::new(0, 640, 480, 30))
            .expect_err("no device nodes available");
        println!("headless open(0) -> {err}");
        assert!(matches!(
            err,
            CaptureError::DeviceMissing { .. } | CaptureError::Backend(_)
        ));
    } else {
        println!("skipped: /dev/video* present, see missing_device_node_is_a_clean_error");
    }
}

/// Real-hardware smoke test. Opt in with `AIM_CAPTURE_HW=1 cargo test --release -p aim-capture`.
#[test]
fn hardware_smoke_when_enabled() {
    if std::env::var("AIM_CAPTURE_HW").ok().as_deref() != Some("1") {
        println!("skipped: set AIM_CAPTURE_HW=1 to stream from /dev/video0");
        return;
    }
    let config = CameraConfig::new(0, 640, 480, 30);
    let camera = Camera::open(&config).expect("open /dev/video0");
    println!(
        "negotiated {:?} from {} ({} buffers)",
        camera.negotiated(),
        camera.path().display(),
        camera.buffers()
    );
    let mut ring = camera.ring();
    let mut session = camera.session().expect("start stream");
    for _ in 0..5 {
        let seq = session.grab_into(&mut ring).expect("grab");
        let frame = ring.get(seq).expect("published frame");
        println!(
            "seq {seq} {}x{} {} bytes ts={}ns",
            frame.meta().width,
            frame.meta().height,
            frame.data().len(),
            frame.meta().ts_ns
        );
        assert_eq!(frame.data().len(), 640 * 480 * 3);
        assert!(
            frame.data().iter().any(|&b| b != 0),
            "converted frame must not be all zero"
        );
    }
    assert_eq!(ring.latest().map(|f| f.seq()), Some(4));
}
