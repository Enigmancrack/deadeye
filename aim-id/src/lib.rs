//! aim-rs identity crate: ArcFace embedder, PAD neural, and IdentityDB.
//!
//! 1:1 port of the identity-related pieces of
//! `/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py` (read-only reference):
//!
//! | module | v8 source |
//! |---|---|
//! | [`embedder`] | `FaceEmbedder` (lines 174-219) |
//! | [`pad`] | `PADNeural` (lines 221-261) |
//! | [`identity`] | `IdentityDB` (lines 263-364) |
//! | [`worker`] | dedicated-thread ArcFace runner (off the detect critical path) |
//! | [`runtime`] | ONNX Runtime dynamic library loading (`ORT_DYLIB_PATH`) |
//!
//! `CsvLogger` (v8 line 1180) and `QualityManager` (v8 line 427) are already ported in
//! `aim-cli::logger` and `aim-core::quality`; they are deliberately not duplicated here.
//! `build_landmarker`/`warmup` belong to `aim-mp` and are out of scope for this crate.

#![forbid(unsafe_code)]

pub mod embedder;
pub mod identity;
pub mod pad;
pub mod runtime;
pub mod worker;

pub use embedder::{
    align_face, alignment_matrix, l2_normalize, preprocess_arcface, FaceEmbedder, ALIGN_DST_5PT,
    ALIGN_SRC_IDX,
};
pub use identity::{
    default_identities_path, resolve_identities_path, IdentityDB, IdentityEntry, IdentityMatch,
    IdentityRecord, ARCFACE_MATCH_THR, ARCFACE_MERGE_THR, SAVE_INTERVAL_S,
};
pub use pad::{
    crop_region, pad_crop, pad_preprocess_chw, softmax3, PADNeural, PAD_CROP_SCALE, PAD_INPUT_SIZE,
    PAD_MIN_CROP_PX,
};
pub use runtime::{
    environment, resolve_arcface_path, resolve_minifasnet_path, DEFAULT_ORT_LIB_PATH,
};
pub use worker::{EmbedRequest, EmbedResult, FaceEmbedderWorker};

use std::fmt;

/// Error type for identity operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdError {
    /// Model file (or ONNX Runtime dylib) was not found.
    ModelNotFound(String),
    /// ONNX Runtime call failed.
    Ort(String),
    /// Filesystem / JSON error.
    Io(String),
    /// Invalid input (wrong shape, empty tensor, ...).
    InvalidInput(String),
}

impl fmt::Display for IdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IdError::ModelNotFound(m) => write!(f, "model/library not found: {m}"),
            IdError::Ort(m) => write!(f, "onnxruntime error: {m}"),
            IdError::Io(m) => write!(f, "io error: {m}"),
            IdError::InvalidInput(m) => write!(f, "invalid input: {m}"),
        }
    }
}

impl std::error::Error for IdError {}

impl<R> From<ort::Error<R>> for IdError {
    fn from(e: ort::Error<R>) -> Self {
        IdError::Ort(e.to_string())
    }
}

impl From<std::io::Error> for IdError {
    fn from(e: std::io::Error) -> Self {
        IdError::Io(e.to_string())
    }
}

impl From<serde_json::Error> for IdError {
    fn from(e: serde_json::Error) -> Self {
        IdError::Io(e.to_string())
    }
}

/// Convenience result alias.
pub type IdResult<T> = Result<T, IdError>;
