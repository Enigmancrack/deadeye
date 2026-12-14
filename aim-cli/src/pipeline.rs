//! Live session pipeline: capture thread -> FrameRing -> main tracking loop
//! (`aim-app` Session: detect, track, identity/PAD workers, CSV logger, v8
//! terminal line) -> 60 Hz HUD thread fed from the published snapshot.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use aim_app::{Session, SessionConfig};
use aim_capture::{Camera, CameraConfig, FrameRing};
use aim_core::{Cfg, Preset};
use aim_hud::{publish, shared_state, HudHandle};
use aim_vision::Bgr;

struct LatestFrame {
    seq: u64,
    data: Arc<Vec<u8>>,
    width: u32,
    height: u32,
}

struct CaptureShared {
    latest: Mutex<Option<LatestFrame>>,
    error: Mutex<Option<String>>,
    stop: AtomicBool,
}

fn spawn_capture(cfg: Cfg, shared: Arc<CaptureShared>) -> Result<thread::JoinHandle<()>, String> {
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
    let handle = thread::Builder::new()
        .name("aim-capture".to_owned())
        .spawn(move || {
            let camera = match Camera::open(&CameraConfig::from_cfg(&cfg)) {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("camera {}: {e}", cfg.camera_idx)));
                    return;
                }
            };
            let mut session = match camera.session() {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("camera stream: {e}")));
                    return;
                }
            };
            let mut ring = FrameRing::for_capture(&cfg);
            if ready_tx.send(Ok(())).is_err() {
                return;
            }
            while !shared.stop.load(Ordering::Relaxed) {
                let seq = match session.grab_into(&mut ring) {
                    Ok(s) => s,
                    Err(e) => {
                        if let Ok(mut g) = shared.error.lock() {
                            *g = Some(format!("grab: {e}"));
                        }
                        break;
                    }
                };
                if let Some(frame) = ring.latest() {
                    if let Some(bgr) = frame.as_bgr() {
                        let meta = frame.meta();
                        let item = LatestFrame {
                            seq,
                            data: Arc::new(bgr.to_vec()),
                            width: meta.width,
                            height: meta.height,
                        };
                        if let Ok(mut g) = shared.latest.lock() {
                            *g = Some(item);
                        }
                    }
                }
                ring.mark_consumed(seq);
            }
        })
        .map_err(|e| format!("capture thread: {e}"))?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(msg)) => {
            let _ = handle.join();
            Err(msg)
        }
        Err(_) => {
            let _ = handle.join();
            Err("capture thread exited during init".to_owned())
        }
    }
}

/// Run the live camera pipeline; returns the process exit code.
#[allow(clippy::too_many_arguments)]
pub fn run(
    cfg: Cfg,
    model: PathBuf,
    headless: bool,
    duration: f64,
    log_requested: bool,
    enroll: Option<String>,
) -> i32 {
    let preset = cfg.preset().unwrap_or(Preset::Fortress);
    let mut sc = SessionConfig::for_preset(preset);
    sc.cfg = cfg;
    sc.preset = preset;
    sc.model_path = Some(model);
    sc.pending_enroll = enroll;
    let mut session = match Session::new(sc) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[aim] session: {e}");
            return 2;
        }
    };

    let log_on = log_requested || std::env::var("AIM_AUTOLOG").is_ok_and(|v| v == "1");
    if log_on {
        if let Err(e) = session.logger.start() {
            eprintln!("[log] nelze otevrit: {e}");
        }
    }

    let state = shared_state();
    publish(&state, session.snapshot_with_pixels(None));

    let shared = Arc::new(CaptureShared {
        latest: Mutex::new(None),
        error: Mutex::new(None),
        stop: AtomicBool::new(false),
    });
    let capture = match spawn_capture(cfg, Arc::clone(&shared)) {
        Ok(h) => h,
        Err(msg) => {
            eprintln!("[aim] {msg}");
            session.logger.stop();
            return 3;
        }
    };

    // Runtime display check: never touch minifb/X11 in headless or without DISPLAY.
    let mut hud: Option<HudHandle> = if headless {
        None
    } else if !aim_hud::display_available() {
        println!("[hud] no display (DISPLAY/WAYLAND_DISPLAY unset), continuing headless");
        None
    } else {
        match aim_hud::spawn(
            aim_hud::HUD_TITLE,
            cfg.cap_w as usize,
            cfg.cap_h as usize,
            Arc::clone(&state),
        ) {
            Ok(h) => Some(h),
            Err(e) => {
                println!("[hud] {e}, continuing headless");
                None
            }
        }
    };

    let t0 = Instant::now();
    let deadline = if duration > 0.0 {
        Some(t0 + Duration::from_secs_f64(duration))
    } else {
        None
    };
    let mut last_seq: Option<u64> = None;
    let mut quitting = false;

    loop {
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
        }
        let now = t0.elapsed().as_secs_f64();
        if let Some(h) = hud.as_ref() {
            while let Ok(ev) = h.events.try_recv() {
                if !session.handle_event(ev, now) {
                    quitting = true;
                }
            }
        }
        if quitting {
            break;
        }
        if let Ok(mut g) = shared.error.lock() {
            if let Some(e) = g.take() {
                eprintln!("[aim] {e}");
                break;
            }
        }
        let item = {
            let mut g = shared.latest.lock().unwrap_or_else(|p| p.into_inner());
            match g.take() {
                Some(it) if Some(it.seq) != last_seq => {
                    last_seq = Some(it.seq);
                    Some(it)
                }
                other => {
                    *g = other;
                    None
                }
            }
        };
        let Some(item) = item else {
            thread::sleep(Duration::from_millis(1));
            continue;
        };
        let frame: Arc<Bgr> = match Bgr::from_vec(
            item.width as usize,
            item.height as usize,
            item.data.as_ref().clone(),
        ) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                eprintln!("[aim] frame: {e}");
                continue;
            }
        };
        let now = t0.elapsed().as_secs_f64();
        let _ = session.process_frame(&frame, now);
        publish(
            &state,
            session.snapshot_with_pixels(Some(Arc::clone(&item.data))),
        );
    }

    shared.stop.store(true, Ordering::Relaxed);
    let _ = capture.join();
    if let Some(h) = hud.take() {
        h.close();
    }
    let _ = session.flush_workers(Duration::from_secs(2));
    session.logger.stop();
    println!("[aim] cistě ukončeno");
    0
}
