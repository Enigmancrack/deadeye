//! Build script for `aim-mp`.
//!
//! The crate never links against MediaPipe; it `dlopen`s `libmediapipe.so` at runtime
//! (see `src/discovery.rs`). This script only *records* where the build found the
//! library, so the runtime search path can prefer the exact file that was present
//! when the crate was compiled, and so a move/upgrade retriggers the build.
//!
//! Nothing here can fail the build: a missing library is a runtime error with the
//! full list of searched paths, never a compile error.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=AIM_MP_LIB");
    println!("cargo:rerun-if-env-changed=AIM_MP_DIR");

    if let Some(path) = find_libmediapipe() {
        println!("cargo:rustc-env=AIM_MP_BUILD_LIB={}", path.display());
        println!("cargo:rerun-if-changed={}", path.display());
        // Ship the directory too: the loader needs it if we ever add RPATH-style hints.
        if let Some(dir) = path.parent() {
            println!("cargo:rustc-env=AIM_MP_BUILD_LIB_DIR={}", dir.display());
        }
    }
}

fn find_libmediapipe() -> Option<PathBuf> {
    candidate_paths().into_iter().find(|path| path.is_file())
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Ok(value) = std::env::var("AIM_MP_LIB") {
        if !value.is_empty() {
            out.push(PathBuf::from(value));
        }
    }
    if let Ok(dir) = std::env::var("AIM_MP_DIR") {
        if !dir.is_empty() {
            out.push(Path::new(&dir).join("libmediapipe.so"));
        }
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if let Some(home) = &home {
        out.push(
            home.join(".aim_venv/lib/python3.14/site-packages/mediapipe/tasks/c/libmediapipe.so"),
        );
        out.push(home.join(".aim_venv/lib/libmediapipe.so"));
        if let Ok(entries) = std::fs::read_dir(home.join(".aim_venv/lib")) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("python"))
                })
                .collect();
            dirs.sort();
            for d in dirs {
                out.push(d.join("site-packages/mediapipe/tasks/c/libmediapipe.so"));
            }
        }
    }
    for root in [
        "/usr/lib/python3/dist-packages",
        "/usr/local/lib/python3/dist-packages",
    ] {
        out.push(Path::new(root).join("mediapipe/tasks/c/libmediapipe.so"));
    }
    out
}
