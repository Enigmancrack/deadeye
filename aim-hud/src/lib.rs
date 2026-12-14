//! aim-hud — minifb window + tiny-skia drawing + fontdue text.
//!
//! # State-sharing pattern
//!
//! `Arc<Mutex<HudState>>` latest-state snapshot: the pipeline calls
//! [`publish`] with a fresh snapshot (O(1) swap, no I/O under the lock; frame
//! pixels are `Arc<Vec<u8>>` so the clone is cheap) and the HUD thread calls
//! [`try_snapshot`] at 60 Hz. Under lock contention the HUD keeps the previous
//! buffer instead of blocking, so capture/inference never waits on the window.
//! Hotkeys travel back over a non-blocking `std::sync::mpsc` channel.

#![forbid(unsafe_code)]

pub mod render;
pub mod state;
pub mod window;

pub use render::{quality_color, Renderer, TRACK_COLORS};
pub use state::{
    apply_overlay_toggle, map_key, publish, shared_state, snapshot, try_snapshot, FrameSnapshot,
    HudEvent, HudState, Overlays, SharedState, TrackView,
};
pub use window::{display_available, spawn, HudError, HudHandle};

/// Version banner shared with the CLI (`[diag]` line).
pub const HUD_TITLE: &str = "HEADPOSE FORTRESS v8.0";
