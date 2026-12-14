//! Where the MediaPipe shared library and the face-landmarker model live.
//!
//! Both are discovered at runtime, in a fixed order, and every failure lists all
//! paths that were tried — a missing `.so` or `.task` must never be a silent skip.

use std::path::{Path, PathBuf};

use crate::error::{MpError, MpResult};

/// Env var overriding the `libmediapipe.so` path.
pub const LIB_ENV: &str = "AIM_MP_LIB";
/// Env var pointing at a directory that contains `libmediapipe.so`.
pub const LIB_DIR_ENV: &str = "AIM_MP_DIR";
/// Env var overriding the `face_landmarker.task` path.
pub const MODEL_ENV: &str = "AIM_MP_MODEL";
/// Env var pointing at a model directory (the Python app's `~/.aim_models`).
pub const MODEL_DIR_ENV: &str = "AIM_MODELS";

const LIB_NAME: &str = "libmediapipe.so";
const MODEL_NAME: &str = "face_landmarker.task";

/// Every `libmediapipe.so` location we try, in order, deduplicated.
///
/// Order: explicit env override → build-time discovery → the repo-local wheel
/// install → any `~/.aim_venv/lib/python*/site-packages` wheel → system dist-packages.
pub fn library_search_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();

    if let Some(p) = non_empty_env(LIB_ENV) {
        out.push(PathBuf::from(p));
    }
    if let Some(dir) = non_empty_env(LIB_DIR_ENV) {
        out.push(Path::new(&dir).join(LIB_NAME));
    }
    if let Some(built) = option_env!("AIM_MP_BUILD_LIB") {
        if !built.is_empty() {
            out.push(PathBuf::from(built));
        }
    }
    if let Some(home) = home_dir() {
        out.push(
            home.join(".aim_venv/lib/python3.14/site-packages/mediapipe/tasks/c")
                .join(LIB_NAME),
        );
        // Any other Python version present in the venv.
        if let Ok(entries) = std::fs::read_dir(home.join(".aim_venv/lib")) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("python"))
                })
                .collect();
            dirs.sort();
            for dir in dirs {
                out.push(dir.join("site-packages/mediapipe/tasks/c").join(LIB_NAME));
            }
        }
        out.push(home.join(".local/lib").join(LIB_NAME));
    }
    for root in [
        "/usr/lib/python3/dist-packages",
        "/usr/local/lib/python3/dist-packages",
        "/usr/lib",
        "/usr/local/lib",
    ] {
        let base = Path::new(root);
        out.push(base.join("mediapipe/tasks/c").join(LIB_NAME));
        out.push(base.join(LIB_NAME));
    }

    dedup(out)
}

/// First existing `libmediapipe.so`, or an [`MpError`] that lists every attempt.
pub fn find_library() -> MpResult<PathBuf> {
    let searched = library_search_paths();
    if let Some(found) = searched.iter().find(|path| path.is_file()) {
        return Ok(found.clone());
    }
    Err(MpError::not_found(
        "MediaPipe shared library libmediapipe.so",
        &searched,
    ))
}

/// Every `face_landmarker.task` location we try, in order, deduplicated.
pub fn model_search_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();

    if let Some(p) = non_empty_env(MODEL_ENV) {
        out.push(PathBuf::from(p));
    }
    if let Some(dir) = non_empty_env(MODEL_DIR_ENV) {
        out.push(Path::new(&dir).join(MODEL_NAME));
    }
    // Repo-local symlink: <workspace>/models/face_landmarker.task.
    if let Some(dir) = option_env!("CARGO_MANIFEST_DIR") {
        out.push(
            Path::new(dir)
                .parent()
                .map_or_else(|| PathBuf::from(dir), Path::to_path_buf)
                .join("models")
                .join(MODEL_NAME),
        );
    }
    if let Some(home) = home_dir() {
        out.push(home.join(".aim_models").join(MODEL_NAME));
        out.push(home.join("Archiv/modely").join(MODEL_NAME));
    }
    dedup(out)
}

/// First existing `face_landmarker.task`, or an [`MpError`] listing every attempt.
pub fn find_model() -> MpResult<PathBuf> {
    let searched = model_search_paths();
    if let Some(found) = searched.iter().find(|path| path.is_file()) {
        return Ok(found.clone());
    }
    Err(MpError::not_found(
        "face landmarker model face_landmarker.task",
        &searched,
    ))
}

fn non_empty_env(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(value) if !value.trim().is_empty() => Some(value),
        _ => None,
    }
}

fn home_dir() -> Option<PathBuf> {
    non_empty_env("HOME").map(PathBuf::from)
}

fn dedup(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::with_capacity(paths.len());
    for path in paths {
        if !out.contains(&path) {
            out.push(path);
        }
    }
    out
}
