//! aim-rs liveness crate: port of the aim-fortress v8 liveness heuristics.
//!
//! Every unit mirrors the corresponding v8 Python implementation with identical
//! state layout and update semantics, using `aim-vision` kernels for image math
//! and `rustfft` for spectral analysis.

#![forbid(unsafe_code)]

pub mod basics;
pub mod challenge;
pub mod expression;
pub mod extra_liveness;
pub mod marker;
pub mod moire;
pub mod parallax;
pub mod rppg;
pub mod screen_quad;
pub mod spoof;
pub mod trackers;
pub mod tremor;
pub mod util;

pub use basics::{
    boundary_sharpness, boundary_sharpness_with, depth_consistency, euler_from_matrix4,
    face_gray_roi, face_gray_roi_with, face_sig, face_sig_fixed, BoundaryScratch, FaceRoiScratch,
    GazeTracker, SIG_IDX,
};
pub use challenge::{ChallengeTrack, LivenessChallenge, ACTIONS};
pub use expression::{expression_scores, expression_scores_fixed, ExpressionSmoother};
pub use extra_liveness::{ExtraLiveness, EAR_L, EAR_R, RIGID_IDX};
pub use marker::{homography, norm_t, PinnedMarker};
pub use moire::{moire_score, moire_score_with, MoireScratch};
pub use parallax::ParallaxLiveness;
pub use rppg::{skin_mask, Rppg};
pub use screen_quad::detect_screen_quad;
pub use spoof::{
    is_hard_reason, reason_weight, SpoofInput, SpoofSensor, XlSource, W_BLOWN, W_BORDER_RECT,
    W_FLAT_DEPTH, W_FLAT_TEX, W_GAZE_STUCK, W_LOW_TREMOR, W_MOIRE, W_NEURAL_SPOOF, W_NO_BLINK,
    W_NO_MICRO, W_NO_RPPG, W_RIGID_SHEET, W_SCREEN, W_SHARP_EDGE, W_STATIC, W_STATIC_FACE,
};
pub use trackers::{
    AngularTracker, BlinkDetector, Ema, FocusTracker, GestureDetector, YawnDetector,
};
pub use tremor::MicroTremor;
