//! `--selftest`: synthetic circle-on-noise frames through the MediaPipe path.
//!
//! Without `--duration` it runs the v8 12-frame quick check. With
//! `--duration N` it runs a timed loop that also exercises the headless status
//! line / HUD snapshot path and stops cleanly at the deadline.

use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aim_core::{Cfg, FpsMeter, Preset, Stopwatch};
use aim_hud::{apply_overlay_toggle, publish, shared_state, HudEvent};

use crate::engine::{Detection, Engine};
use crate::hudwire;
use crate::status::{format_status, StatusSample, StatusThrottle};

/// Frames in the v8 quick selftest.
pub const QUICK_FRAMES: usize = 12;
/// Deterministic RNG seed from v8.
pub const RNG_SEED: u64 = 7;

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Synthetic BGR frame: uniform random pixels plus a filled circle radius 40
/// (BGR 200,180,160) at `(w/2 + (idx%5)*4, h/2)` — the v8 selftest image.
#[must_use]
pub fn synthetic_bgr(w: usize, h: usize, seed: &mut u64, idx: usize) -> Vec<u8> {
    let mut frame = vec![0_u8; w * h * 3];
    for b in &mut frame {
        *b = (next_u64(seed) >> 56) as u8;
    }
    let cx = (w / 2 + (idx % 5) * 4) as i32;
    let cy = (h / 2) as i32;
    const R: i32 = 40;
    for dy in -R..=R {
        let y = cy + dy;
        if y < 0 || y >= h as i32 {
            continue;
        }
        for dx in -R..=R {
            if dx * dx + dy * dy > R * R {
                continue;
            }
            let x = cx + dx;
            if x < 0 || x >= w as i32 {
                continue;
            }
            let i = (y as usize * w + x as usize) * 3;
            frame[i] = 200;
            frame[i + 1] = 180;
            frame[i + 2] = 160;
        }
    }
    frame
}

fn bgr_to_rgb_vec(bgr: &[u8]) -> Vec<u8> {
    let mut rgb = vec![0_u8; bgr.len()];
    for (dst, src) in rgb.chunks_exact_mut(3).zip(bgr.chunks_exact(3)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
    }
    rgb
}

fn emit_status(line: &str) {
    println!("{line}");
    let _ = std::io::stdout().flush();
}

fn basename(p: &Path) -> String {
    p.file_name().map_or_else(
        || p.display().to_string(),
        |s| s.to_string_lossy().into_owned(),
    )
}

/// Run selftest; returns process exit code (0 PASS / 1 FAIL).
pub fn run(cfg: &Cfg, model: &Path, duration: f64, headless: bool) -> i32 {
    if duration > 0.0 {
        run_timed(cfg, model, duration, headless)
    } else {
        run_quick(cfg, model)
    }
}

fn run_quick(cfg: &Cfg, model: &Path) -> i32 {
    let mut engine = match Engine::new(*cfg, model.to_path_buf()) {
        Ok(e) => e,
        Err(e) => {
            println!("[selftest] FAIL: {e}");
            return 1;
        }
    };
    let (w, h) = (engine.cfg.proc_w as usize, engine.cfg.proc_h as usize);
    let mut seed = RNG_SEED;
    let sw = Stopwatch::start();
    for i in 0..QUICK_FRAMES {
        let bgr = synthetic_bgr(w, h, &mut seed, i);
        let rgb = bgr_to_rgb_vec(&bgr);
        if let Err(e) = engine.detect_rgb(&rgb, w, h, 100 + (i as i64) * 33) {
            println!("[selftest] FAIL: {e}");
            return 1;
        }
    }
    let dt_s = (sw.elapsed_ms() / 1000.0).max(1e-6);
    let rate = QUICK_FRAMES as f64 / f64::from(dt_s);
    println!(
        "[selftest] PASS: {QUICK_FRAMES} framů, {rate:.1}/s, model {}",
        basename(model)
    );
    0
}

fn run_timed(cfg: &Cfg, model: &Path, duration: f64, headless: bool) -> i32 {
    let mut engine = match Engine::new(*cfg, model.to_path_buf()) {
        Ok(e) => e,
        Err(e) => {
            println!("[selftest] FAIL: {e}");
            return 1;
        }
    };
    let (pw, ph) = (engine.cfg.proc_w as usize, engine.cfg.proc_h as usize);
    let state = shared_state();
    let mut hud_work = hudwire::base_hud_state(&engine.cfg, &engine, false);
    publish(&state, hud_work.clone());

    let mut hud = if headless {
        None
    } else {
        match aim_hud::spawn(
            aim_hud::HUD_TITLE,
            engine.cfg.cap_w as usize,
            engine.cfg.cap_h as usize,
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
    let deadline = t0 + Duration::from_secs_f64(duration);
    let mut seed = RNG_SEED;
    let mut frame_idx = 0_u64;
    let mut ts_ms = 100_i64;
    let mut fps_meter = FpsMeter::new();
    let mut sw = Stopwatch::start();
    let mut throttle = StatusThrottle::new();
    let mut trail: VecDeque<(f32, f32)> = VecDeque::new();
    let mut last_fps;
    let mut last_ema;
    let mut last_latency_ms;
    let mut last_det: Option<Detection>;
    let mut forced_quit = false;

    while Instant::now() < deadline {
        let bgr = synthetic_bgr(pw, ph, &mut seed, frame_idx as usize);
        let rgb = bgr_to_rgb_vec(&bgr);
        let det = match engine.detect_rgb(&rgb, pw, ph, ts_ms) {
            Ok(d) => d,
            Err(e) => {
                println!("[selftest] FAIL: {e}");
                return 1;
            }
        };
        last_latency_ms = sw.elapsed_ms();
        sw.restart();
        ts_ms += 33;
        frame_idx += 1;

        let elapsed = t0.elapsed().as_secs_f64();
        last_fps = fps_meter.tick(elapsed);
        let dt_s = if last_fps > 0.0 { 1.0 / last_fps } else { 0.0 };
        engine.quality.update(last_fps, dt_s);
        last_ema = engine.quality.fps_ema;
        last_det = Some(det);

        if let Some(h) = hud.as_ref() {
            while let Ok(ev) = h.events.try_recv() {
                match ev {
                    HudEvent::Quit => forced_quit = true,
                    HudEvent::Preset(p) => switch_preset(&mut engine, p, &mut hud_work),
                    HudEvent::Help => {
                        hud_work.help_until = Some(Instant::now() + Duration::from_secs(6));
                    }
                    other => {
                        apply_overlay_toggle(&mut hud_work.overlays, other);
                    }
                }
            }
        }
        if forced_quit {
            break;
        }

        if hud.is_some() {
            hudwire::sync_preset(&mut hud_work, &engine);
            hudwire::sync_counters(&mut hud_work, &engine, last_fps);
            if let Some(det) = last_det.as_ref() {
                hudwire::apply_detection(&mut hud_work, &engine.cfg, det, &mut trail);
            }
            hudwire::set_frame(
                &mut hud_work,
                Arc::new(bgr),
                engine.cfg.cap_w,
                engine.cfg.cap_h,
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
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let rate = frame_idx as f64 / elapsed;
    println!(
        "[selftest] PASS: {frame_idx} framů, {rate:.1}/s, model {}",
        basename(model)
    );
    0
}

fn switch_preset(engine: &mut Engine, p: Preset, hud_work: &mut aim_hud::HudState) {
    if engine.cfg.preset() == Some(p) {
        return;
    }
    println!("[preset] {} - rebuild...", p.name());
    match engine.set_preset(p) {
        Ok(()) => {
            hudwire::sync_preset(hud_work, engine);
            println!("[preset] ready");
        }
        Err(e) => println!("[preset] rebuild failed: {e}"),
    }
}
