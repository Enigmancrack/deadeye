//! Error type shared by the whole wrapper.

use std::fmt;

use crate::ffi::MpStatus;

/// An error returned by a MediaPipe Tasks C API call, or by discovery of a
/// required file (library / model).
///
/// Carries the raw `MpStatus` (so callers can distinguish NOT_FOUND from
/// INVALID_ARGUMENT) and the human-readable message produced by the library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MpError {
    status: MpStatus,
    message: String,
}

impl MpError {
    /// Build an error from a status code and message.
    pub fn new(status: MpStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    /// A locally detected failure that MediaPipe never saw (bad argument,
    /// wrong running mode, missing file). Uses `MP_INVALID_ARGUMENT` (3).
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(3, message)
    }

    /// A required file was not found; `searched` is listed verbatim in the message.
    pub fn not_found(what: &str, searched: &[std::path::PathBuf]) -> Self {
        let mut message = format!("{what} not found; searched (in order):");
        for path in searched {
            message.push_str("\n  ");
            message.push_str(&path.display().to_string());
        }
        Self::new(5, message)
    }

    /// Raw status code (`0` == OK, never returned in an error value otherwise).
    pub fn status(&self) -> MpStatus {
        self.status
    }

    /// Human-readable message, including the searched paths for discovery errors.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Symbolic status name, e.g. `MP_NOT_FOUND`.
    pub fn status_name(&self) -> &'static str {
        match self.status {
            1 => "MP_CANCELLED",
            2 => "MP_UNKNOWN",
            3 => "MP_INVALID_ARGUMENT",
            4 => "MP_DEADLINE_EXCEEDED",
            5 => "MP_NOT_FOUND",
            6 => "MP_ALREADY_EXISTS",
            7 => "MP_PERMISSION_DENIED",
            8 => "MP_RESOURCE_EXHAUSTED",
            9 => "MP_FAILED_PRECONDITION",
            10 => "MP_ABORTED",
            11 => "MP_OUT_OF_RANGE",
            12 => "MP_UNIMPLEMENTED",
            13 => "MP_INTERNAL",
            14 => "MP_UNAVAILABLE",
            15 => "MP_DATA_LOSS",
            16 => "MP_UNAUTHENTICATED",
            _ => "MP_UNSPECIFIED",
        }
    }
}

impl fmt::Display for MpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.status_name(),
            self.status,
            self.message
        )
    }
}

impl std::error::Error for MpError {}

/// Convenience alias used across the crate.
pub type MpResult<T> = Result<T, MpError>;
