//! ONNX Runtime dynamic loading and model path resolution.
//!
//! `ort` is compiled with `load-dynamic` (no link-time dependency on onnxruntime).
//! A non-empty `ORT_DYLIB_PATH` is authoritative: if that path is missing or fails
//! to load, initialization returns `IdError::Ort` naming the path and cause and
//! never falls back to a system library. Only when `ORT_DYLIB_PATH` is unset or
//! empty do we try the verified system library
//! `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2` (and its soname links).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;

use crate::{IdError, IdResult};

/// Verified system ONNX Runtime 1.23.2 shared library on Kali.
pub const DEFAULT_ORT_LIB_PATH: &str = "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2";

const FALLBACK_ORT_LIB_PATHS: [&str; 3] = [
    DEFAULT_ORT_LIB_PATH,
    "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1",
    "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
];

/// Only a successfully built environment is cached, so a failed init can be retried.
static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
/// Serializes initialization so ORT's one-Environment-per-process rule holds even
/// when several threads race on the first successful init.
static ENVIRONMENT_INIT: Mutex<()> = Mutex::new(());

/// Choose the candidate shared libraries.
///
/// A non-empty `ORT_DYLIB_PATH` produces exactly that path (strict, no fallback).
/// An unset or empty override falls back to existing system library paths.
fn candidate_paths(override_path: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return vec![p.to_path_buf()];
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for fallback in FALLBACK_ORT_LIB_PATHS {
        let p = PathBuf::from(fallback);
        if p.exists() && !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    candidates
}

fn init_environment() -> Result<Environment, String> {
    let override_path = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from);
    let candidates = candidate_paths(override_path.as_deref());
    if candidates.is_empty() {
        return Err(format!(
            "no ONNX Runtime shared library: set ORT_DYLIB_PATH or install {DEFAULT_ORT_LIB_PATH}"
        ));
    }

    let mut errors = Vec::new();
    for path in candidates {
        if !path.exists() {
            errors.push(format!("{}: not found", path.display()));
            continue;
        }
        match ort::init_from(&path) {
            Ok(builder) => match builder.with_telemetry(false).build() {
                Ok(env) => return Ok(env),
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            },
            Err(e) => errors.push(format!("{}: {e}", path.display())),
        }
    }
    Err(errors.join("; "))
}

/// Process-wide ONNX Runtime environment (one per process, as required by ORT).
///
/// Successful initialization is cached for the process lifetime. A failed call
/// returns `Err` without caching the failure, so a later call may retry (for
/// example after the library appears on disk). Concurrent calls are serialized.
///
/// # Errors
/// If the dynamic library cannot be loaded or the environment cannot be built.
pub fn environment() -> IdResult<&'static Environment> {
    if let Some(env) = ENVIRONMENT.get() {
        return Ok(env);
    }
    let _guard = ENVIRONMENT_INIT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(env) = ENVIRONMENT.get() {
        return Ok(env);
    }
    let env = init_environment().map_err(IdError::Ort)?;
    if ENVIRONMENT.set(env).is_err() {
        return Err(IdError::Ort(
            "ONNX Runtime environment initialized concurrently".into(),
        ));
    }
    ENVIRONMENT
        .get()
        .ok_or_else(|| IdError::Ort("ONNX Runtime environment missing after init".into()))
}

fn first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.exists()).cloned()
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn model_candidates(file_name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(home) = home_dir() {
        out.push(home.join(".aim_models").join(file_name));
    }
    out.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("models")
            .join(file_name),
    );
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.join("models").join(file_name));
    }
    out
}

fn resolve_model(env_key: &str, file_name: &str) -> PathBuf {
    if let Some(p) = std::env::var_os(env_key) {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let candidates = model_candidates(file_name);
    first_existing(&candidates).unwrap_or_else(|| candidates[0].clone())
}

/// Resolve the fp32 ArcFace model path (`AIM_ARCFACE_MODEL`, `~/.aim_models`, `models/`).
///
/// v8 prefers an int8-quantised model when present; that is explicitly forbidden by the
/// aim-rs parity contract, so this resolver only ever returns the fp32 `arcface.onnx`.
#[must_use]
pub fn resolve_arcface_path() -> PathBuf {
    resolve_model("AIM_ARCFACE_MODEL", "arcface.onnx")
}

/// Resolve the MiniFASNet v2 PAD model path (`AIM_MINIFASNET_MODEL`, `~/.aim_models`, `models/`).
#[must_use]
pub fn resolve_minifasnet_path() -> PathBuf {
    resolve_model("AIM_MINIFASNET_MODEL", "minifasnet_v2.onnx")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_loads_dynamic_ort() {
        assert!(Path::new(DEFAULT_ORT_LIB_PATH).exists());
        let env = environment().expect("ORT environment");
        // Second call returns the same cached environment (no second CreateEnv).
        let env2 = environment().expect("cached ORT environment");
        assert!(std::ptr::eq(env, env2));
    }

    #[test]
    fn model_resolvers_pick_fp32_models() {
        let arc = resolve_arcface_path();
        assert_eq!(
            arc.file_name().and_then(|s| s.to_str()),
            Some("arcface.onnx")
        );
        assert!(arc.exists(), "missing {arc:?}");
        let pad = resolve_minifasnet_path();
        assert_eq!(
            pad.file_name().and_then(|s| s.to_str()),
            Some("minifasnet_v2.onnx")
        );
        assert!(pad.exists(), "missing {pad:?}");
    }

    #[test]
    fn first_existing_returns_none_for_empty_missing() {
        assert!(first_existing(&[]).is_none());
        assert!(first_existing(&[PathBuf::from("/nonexistent/x")]).is_none());
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert_eq!(
            first_existing(&[PathBuf::from("/nonexistent/y"), p.clone()]),
            Some(p)
        );
    }

    #[test]
    fn candidate_paths_non_empty_override_is_strict() {
        let missing = Path::new("/nonexistent/custom/libonnxruntime.so");
        assert_eq!(candidate_paths(Some(missing)), vec![missing.to_path_buf()]);
        // Even an existing non-default override must be the only candidate.
        let existing = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert_eq!(candidate_paths(Some(&existing)), vec![existing]);
    }

    #[test]
    fn candidate_paths_empty_or_unset_uses_system_fallbacks() {
        let unset = candidate_paths(None);
        let empty = candidate_paths(Some(Path::new("")));
        assert_eq!(empty, unset);
        assert!(unset.iter().all(|p| p.exists()));
        assert!(unset
            .iter()
            .all(|p| FALLBACK_ORT_LIB_PATHS.iter().any(|f| Path::new(f) == p)));
        if Path::new(DEFAULT_ORT_LIB_PATH).exists() {
            assert_eq!(unset.first(), Some(&PathBuf::from(DEFAULT_ORT_LIB_PATH)));
        }
    }
}
