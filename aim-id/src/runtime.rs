//! ONNX Runtime dynamic loading and model path resolution.
//!
//! `ort` is compiled with `load-dynamic` (no link-time dependency on onnxruntime).
//! The shared library is loaded once per process from `ORT_DYLIB_PATH`; if that
//! variable is unset/empty we fall back to the verified system library
//! `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;

use crate::{IdError, IdResult};

/// Verified system ONNX Runtime 1.23.2 shared library on Kali.
pub const DEFAULT_ORT_LIB_PATH: &str = "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2";

static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

fn init_environment() -> Result<Environment, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        if !p.is_empty() {
            candidates.push(PathBuf::from(p));
        }
    }
    for fallback in [
        DEFAULT_ORT_LIB_PATH,
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
    ] {
        let p = PathBuf::from(fallback);
        if p.exists() && !candidates.iter().any(|c| c == &p) {
            candidates.push(p);
        }
    }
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
/// # Errors
/// If the dynamic library cannot be loaded or the environment cannot be built.
pub fn environment() -> IdResult<&'static Environment> {
    let slot = ENVIRONMENT.get_or_init(init_environment);
    match slot {
        Ok(env) => Ok(env),
        Err(msg) => Err(IdError::Ort(msg.clone())),
    }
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
}
