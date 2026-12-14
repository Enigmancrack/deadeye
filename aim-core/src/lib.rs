//! aim-core — the numeric and type contract of the aim-rs port.
//!
//! Wave-1 scope (see `/tmp/opencode/aim-rs-spec.md`):
//!
//! * [`Cfg`] — a 1:1 field-for-field port of the v8 `Cfg` dataclass
//!   (`head_predict_fortress_v8.py` lines 78-160), only the string paths are left to the CLI.
//! * [`Preset`] / [`PresetParams`] — the v8 `PRESETS` table (lines 51-76) including all 15
//!   feature flags and the per-preset resolution / face budget.
//! * [`thresholds`] — every module-level and class-level threshold constant of v8.
//! * Fixed-size landmark types ([`Landmark`], [`LandmarkSet`], [`Blendshapes`], [`Matrix4`])
//!   so the hot path can work without allocation.
//! * [`TimingStats`] / [`StageTimers`] — ring-buffer percentiles for the performance gate.
//! * [`Arena`] / [`F32Arena`] — bump arenas for per-frame scratch buffers.
//! * [`QualityManager`] — the v8 FPS-EMA auto-quality controller.
//!
//! The crate is dependency-free and `unsafe`-free on purpose: everything that needs FFI or
//! SIMD lives in `aim-mp` / `aim-capture`.

#![forbid(unsafe_code)]
#![deny(clippy::all)]
#![warn(missing_docs)]

pub mod arena;
pub mod cfg;
pub mod landmark;
pub mod preset;
pub mod quality;
pub mod thresholds;
pub mod timing;

pub use arena::{Arena, F32Arena, SliceArena};
pub use cfg::Cfg;
pub use landmark::{
    BBox, Blendshape, Blendshapes, EulerAngles, Landmark, LandmarkSet, Matrix4, Point2,
    ARCFACE_DST_5PT, ARCFACE_SRC_IDX, EAR_LEFT_IDX, EAR_RIGHT_IDX, FACE_SIG_IDX, MAX_FACES,
    NUM_BLENDSHAPES, NUM_LANDMARKS,
};
pub use preset::{Preset, PresetParams, PRESETS};
pub use quality::{QualityLevel, QualityManager};
pub use timing::{FpsMeter, Stage, StageTimers, Stopwatch, TimingStats, TIMING_WINDOW};
