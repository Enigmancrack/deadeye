//! minifb window thread: 60 Hz redraw from the latest snapshot, hotkey events
//! forwarded to the pipeline over an mpsc channel. Only created at runtime when
//! a display is present and the CLI is not in `--headless` mode.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use minifb::{KeyRepeat, Window, WindowOptions};

use crate::render::Renderer;
use crate::state::{map_key, try_snapshot, HudEvent, SharedState};

/// Errors from the runtime window path (headless never hits this).
#[derive(Debug)]
pub enum HudError {
    NoDisplay,
    Window(String),
}

impl std::fmt::Display for HudError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HudError::NoDisplay => write!(f, "no DISPLAY/WAYLAND_DISPLAY in environment"),
            HudError::Window(msg) => write!(f, "HUD window error: {msg}"),
        }
    }
}

impl std::error::Error for HudError {}

/// Runtime display check: true only when X11 or Wayland is advertised.
#[must_use]
pub fn display_available() -> bool {
    let has = |k: &str| std::env::var(k).is_ok_and(|v| !v.trim().is_empty());
    has("DISPLAY") || has("WAYLAND_DISPLAY")
}

/// Handle to the running HUD thread.
pub struct HudHandle {
    pub events: Receiver<HudEvent>,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HudHandle {
    /// Ask the HUD thread to stop and wait for it. Safe to call once.
    pub fn close(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }

    /// Non-blocking stop request without joining (used from signal/teardown).
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for HudHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

const FRAME_TIME: Duration = Duration::from_nanos(16_666_667);

/// Open the HUD window on the current thread and run the 60 Hz loop in a
/// background thread. Fails fast with [`HudError`] when no display exists or
/// minifb cannot create the window, so the caller can fall back to headless.
pub fn spawn(
    title: &str,
    width: usize,
    height: usize,
    state: SharedState,
) -> Result<HudHandle, HudError> {
    if !display_available() {
        return Err(HudError::NoDisplay);
    }
    if width == 0 || height == 0 {
        return Err(HudError::Window(format!(
            "invalid window size {width}x{height}"
        )));
    }
    let (tx, rx): (Sender<HudEvent>, Receiver<HudEvent>) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let title_owned = title.to_owned();
    // minifb::Window is !Send on X11/Wayland: create and own it inside the HUD
    // thread, and report the create result back synchronously for fallback.
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let join = thread::Builder::new()
        .name("aim-hud".to_owned())
        .spawn(move || {
            let mut window = match Window::new(
                &title_owned,
                width,
                height,
                WindowOptions {
                    resize: false,
                    scale: minifb::Scale::X1,
                    ..WindowOptions::default()
                },
            ) {
                Ok(w) => w,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            window.set_target_fps(60);
            if ready_tx.send(Ok(())).is_err() {
                return;
            }
            let renderer = Renderer::new();
            let default_buf = vec![0u32; width * height];
            let mut buffer = default_buf;
            let mut next_tick = Instant::now();

            while !stop_thread.load(Ordering::Relaxed) && window.is_open() {
                // Hotkeys: newly pressed keys only; send never blocks the window.
                for key in window.get_keys_pressed(KeyRepeat::No) {
                    if let Some(ev) = map_key(key) {
                        let quit = matches!(ev, HudEvent::Quit);
                        let _ = tx.send(ev);
                        if quit {
                            stop_thread.store(true, Ordering::Relaxed);
                        }
                    }
                }

                // Lossy latest-state snapshot: try_lock only, fall back to the
                // previous rendered buffer when the pipeline holds the lock.
                if let Some(snap) = try_snapshot(&state) {
                    let rendered = renderer.render(&snap, width, height);
                    if rendered.len() == width * height {
                        buffer = rendered;
                    }
                }
                if window.update_with_buffer(&buffer, width, height).is_err() {
                    break;
                }

                // Pace the redraw at ~60 Hz; update_with_buffer may also block.
                next_tick += FRAME_TIME;
                let now = Instant::now();
                if next_tick > now {
                    thread::sleep(next_tick - now);
                } else if now.duration_since(next_tick) > Duration::from_millis(100) {
                    next_tick = now;
                }
            }
        })
        .map_err(|e| HudError::Window(e.to_string()))?;

    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(msg)) => {
            let _ = join.join();
            return Err(HudError::Window(msg));
        }
        Err(_) => {
            let _ = join.join();
            return Err(HudError::Window("HUD thread exited during init".to_owned()));
        }
    }

    Ok(HudHandle {
        events: rx,
        stop,
        join: Some(join),
    })
}
