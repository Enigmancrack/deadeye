//! aim-rs wave 3 — session integration.
//!
//! * [`track::FaceTrack`] — 1:1 port of the v8 `FaceTrack` class (lines 1136-1180).
//! * [`session::Session`] — 1:1 port of the v8 `Session` pipeline (lines 1307-1704):
//!   detection, track association, per-track update, identity/PAD worker queues,
//!   enrollment, hotkeys, HUD snapshot and terminal status line.
//!
//! Identity (ArcFace) and neural PAD run on their own worker threads owned by the
//! crate (`aim-id-arcface` from `aim-id`, `aim-id-pad` local to `aim-app`) so the
//! detect/tracking call never blocks on ONNX inference.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod session;
pub mod track;

pub use session::{
    AimAppError, CsvLogger, Detection, DrawItem, PadResult, ProcessResult, Session, SessionConfig,
    TrackStep,
};
pub use track::{next_track_id, reset_track_ids, FaceTrack, FOREHEAD_IDX, V8_TRACK_COLORS};
