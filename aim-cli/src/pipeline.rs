//! Live pipeline: V4L2 capture -> MediaPipe detection -> terminal status line,
//! CSV log and the optional 60 Hz HUD window (runtime display check).

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aim_capture::{Camera, CameraConfig, FrameRing};
use aim_core::{Cfg, FpsMeter, Preset, Stopwatch};
use aim_hud::{apply_overlay_toggle, publish, shared_state, HudEvent, HudHandle};

use crate::clock;
use crate::engine::{Detection, Engine};
use crate::hudwire;
use crate::logger::CsvLogger;
use crate::status::{format_status, StatusSample, StatusThrottle};

fn emit_status(line: &str) {
    println!("{line}");
    let _ = std::io::stdout().flush();
}

fn switch_preset(engine: &mut Engine, p: Preset, hud_work: &mut aim_hud::HudState) -> bool {
    if engine.cfg.preset() == Some(p) {
        return false;
    }
    println!("[preset] {} - rebuild...", p.name());
    match engine.set_preset(p) {
        Ok(()) => {
            hudwire::sync_preset(hud_work, engine);
            println!("[preset] ready");
            true
        }
        Err(e) => {
            println!("[preset] rebuild failed: {e}");
            false
        }
    }
}

fn csv_row(elapsed: f64, det: &Detection) -> String {
    let (pitch, yaw, roll) = det
        .first
        .as_ref()
        .map_or((0.0, 0.0, 0.0), |f| (f.pitch, f.yaw, f.roll));
    let fields: [String; 24] = [
        format!("{elapsed:.3}"),
        "1".to_owned(),
        String::new(),
        "0".to_owned(),
        format!("{pitch:.2}"),
        format!("{yaw:.2}"),
        format!("{roll:.2}"),
        "0.00".to_owned(),
        "0.00".to_owned(),
        String::new(),
        "0.00".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0.00".to_owned(),
        "0.00".to_owned(),
        String::new(),
        String::new(),
        String::new(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
    ];
    fields.join(",")
}

fn save_snapshot(bgr: &[u8], w: u32, h: u32) -> std::io::Result<PathBuf> {
    let path = PathBuf::from(format!("snap_{}.ppm", clock::stamp()));
    let mut out = Vec::with_capacity(bgr.len() + 32);
    out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
    for px in bgr.chunks_exact(3) {
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
    }
    std::fs::write(&path, out)?;
    Ok(path)
}

fn enroll_no_embedding(label: Option<&str>) {
    match label {
        Some(lab) => println!("[id] enroll: zatim bez embeddingu, zkus znovu ({lab})"),
        None => println!("[id] enroll: zatim bez embeddingu, zkus znovu"),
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
    let camera = match Camera::open(&CameraConfig::from_cfg(&cfg)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[aim] camera {}: {e}", cfg.camera_idx);
            return 3;
        }
    };
    let neg = camera.negotiated();
    let mut session = match camera.session() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[aim] camera stream: {e}");
            return 3;
        }
    };
    let mut ring = FrameRing::for_capture(&cfg);

    let mut engine = match Engine::new(cfg, model) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[aim] engine: {e}");
            return 2;
        }
    };

    let log_on = log_requested || std::env::var("AIM_AUTOLOG").is_ok_and(|v| v == "1");
    let mut logger = CsvLogger::new("logs");
    if log_on {
        if let Err(e) = logger.start() {
            eprintln!("[log] nelze otevrit: {e}");
        }
    }

    let state = shared_state();
    let mut hud_work = hudwire::base_hud_state(&engine.cfg, &engine, logger.is_active());
    publish(&state, hud_work.clone());

    // Runtime display check: never touch minifb/X11 in headless or without DISPLAY.
    let mut hud: Option<HudHandle> = if headless {
        None
    } else if !aim_hud::display_available() {
        println!("[hud] no display (DISPLAY/WAYLAND_DISPLAY unset), continuing headless");
        None
    } else {
        match aim_hud::spawn(
            aim_hud::HUD_TITLE,
            neg.width as usize,
            neg.height as usize,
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
    let mut frame_idx = 0_u64;
    let mut ts_ms = 100_i64;
    let mut fps_meter = FpsMeter::new();
    let mut sw = Stopwatch::start();
    let mut throttle = StatusThrottle::new();
    let mut trail: VecDeque<(f32, f32)> = VecDeque::new();
    let mut frozen = false;
    let mut pending_enroll = enroll;
    let mut auto_dg_done = false;
    let mut last_fps;
    let mut last_ema;
    let mut last_latency_ms;
    let mut last_det: Option<Detection>;
    let mut last_bgr: Vec<u8>;
    let mut last_dims: (u32, u32);
    let mut quitting = false;

    loop {
        if let Some(d) = deadline {
            if Instant::now() >= d {
                break;
            }
        }
        let seq = match session.grab_into(&mut ring) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[aim] grab: {e}");
                break;
            }
        };
        let (bgr, fw, fh) = {
            let Some(frame) = ring.latest() else {
                continue;
            };
            let meta = frame.meta();
            let Some(data) = frame.as_bgr() else {
                ring.mark_consumed(seq);
                continue;
            };
            (data.to_vec(), meta.width, meta.height)
        };
        ring.mark_consumed(seq);

        sw.restart();
        let det = match engine.detect_bgr(&bgr, fw, fh, ts_ms) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[aim] detect: {e}");
                break;
            }
        };
        last_latency_ms = sw.elapsed_ms();
        ts_ms = ts_ms.max(0) + 33;
        frame_idx += 1;
        let elapsed = t0.elapsed().as_secs_f64();
        last_fps = fps_meter.tick(elapsed);
        let dt_s = if last_fps > 0.0 { 1.0 / last_fps } else { 0.0 };
        engine.quality.update(last_fps, dt_s);
        last_ema = engine.quality.fps_ema;
        last_bgr = bgr;
        last_dims = (fw, fh);

        if let Some(label) = pending_enroll.take() {
            enroll_no_embedding(Some(&label));
        }
        // v8 auto-downgrade: FORTRESS -> QUALITY after 8 s when fps_ema < 10.
        if !auto_dg_done
            && engine.cfg.preset() == Some(Preset::Fortress)
            && elapsed > 8.0
            && engine.quality.fps_ema < 10.0
        {
            auto_dg_done = true;
            hud_work.auto_dg = true;
            println!(
                "[auto] FORTRESS -> QUALITY (fps_ema {:.1})",
                engine.quality.fps_ema
            );
            if switch_preset(&mut engine, Preset::Quality, &mut hud_work) {
                hud_work.auto_dg = true;
                hud_work.auto_dg_done = true;
            }
        }
        last_det = Some(det);

        if let Some(h) = hud.as_ref() {
            while let Ok(ev) = h.events.try_recv() {
                match ev {
                    HudEvent::Quit => {
                        quitting = true;
                    }
                    HudEvent::Preset(p) => {
                        switch_preset(&mut engine, p, &mut hud_work);
                    }
                    HudEvent::ToggleLog => {
                        logger.toggle();
                        hud_work.log_on = logger.is_active();
                    }
                    HudEvent::Help => {
                        hud_work.help_until = Some(Instant::now() + Duration::from_secs(6));
                    }
                    HudEvent::Calibrate => {
                        println!("[calib] kalibrace obrazovky neni v wave 1");
                    }
                    HudEvent::Freeze => {
                        frozen = !frozen;
                        println!("[freeze] {}", if frozen { "on" } else { "off" });
                    }
                    HudEvent::Enroll => enroll_no_embedding(None),
                    HudEvent::Liveness => println!("[liveness] vyzva neni v wave 1"),
                    HudEvent::Reset => {
                        trail.clear();
                        println!("[reset]");
                    }
                    HudEvent::Snapshot => {
                        match save_snapshot(&last_bgr, last_dims.0, last_dims.1) {
                            Ok(p) => println!("[snap] {}", p.display()),
                            Err(e) => eprintln!("[snap] {e}"),
                        }
                    }
                    other => {
                        apply_overlay_toggle(&mut hud_work.overlays, other);
                    }
                }
            }
        }
        if quitting {
            break;
        }

        if logger.is_active() {
            if let Some(det) = last_det.as_ref() {
                if det.faces > 0 {
                    logger.write_row(&csv_row(elapsed, det));
                }
            }
            logger.flush();
        }

        if hud.is_some() {
            if !frozen {
                hudwire::sync_preset(&mut hud_work, &engine);
                hudwire::sync_counters(&mut hud_work, &engine, last_fps);
                if let Some(det) = last_det.as_ref() {
                    hudwire::apply_detection(&mut hud_work, &engine.cfg, det, &mut trail);
                }
            }
            hudwire::set_frame(
                &mut hud_work,
                Arc::new(last_bgr.clone()),
                last_dims.0,
                last_dims.1,
            );
            publish(&state, hud_work.clone());
        }

        if throttle.due(elapsed) {
            if let Some(det) = last_det.as_ref() {
                let (faces, pitch, yaw, roll) = match det.first.as_ref() {
                    Some(f) => (det.faces, f.pitch, f.yaw, f.roll),
                    None => (0, 0.0, 0.0, 0.0),
                };
                let sample = StatusSample {
                    elapsed_s: elapsed,
                    frame: frame_idx,
                    fps: last_fps,
                    fps_ema: last_ema,
                    latency_ms: last_latency_ms,
                    preset: engine.cfg.preset().unwrap_or(Preset::Fortress).name(),
                    faces,
                    pitch,
                    yaw,
                    roll,
                };
                emit_status(&format_status(&sample));
            }
        }
    }

    if let Some(h) = hud.take() {
        h.close();
    }
    logger.stop();
    println!("[aim] cistě ukončeno");
    0
}
