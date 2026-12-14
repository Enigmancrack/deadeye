//! `--probe`: environment, model, identity DB and camera diagnostics (v8 port).

use std::path::PathBuf;

use aim_capture::{Camera, CameraConfig, FrameRing};
use aim_core::Cfg;

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn find_named(name: &str, env_var: &str) -> Option<PathBuf> {
    if let Some(p) = env_path(env_var) {
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(home) = env_path("HOME") {
        dirs.push(home.join(".aim_models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            dirs.push(anc.join("models"));
        }
    }
    for d in dirs {
        let p = d.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Identity DB path: `AIM_IDENTITIES_DB` or `~/.aim_identities.json`.
#[must_use]
pub fn identities_path() -> PathBuf {
    env_path("AIM_IDENTITIES_DB").unwrap_or_else(|| {
        env_path("HOME")
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".aim_identities.json")
    })
}

/// Count top-level objects inside `"identities": [ ... ]` without a JSON crate.
#[must_use]
pub fn count_identities(json: &str) -> usize {
    let Some(key) = json.find("\"identities\"") else {
        return 0;
    };
    let rest = &json[key..];
    let Some(start) = rest.find('[') else {
        return 0;
    };
    let mut depth = 0_i32;
    let mut in_str = false;
    let mut escape = false;
    let mut count = 0_usize;
    for ch in rest[start + 1..].chars() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '[' => depth += 1,
            ']' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            '{' => {
                if depth == 0 {
                    count += 1;
                }
                depth += 1;
            }
            '}' => depth -= 1,
            _ => {}
        }
    }
    count
}

/// Run the probe; returns process exit code (0 PASS / 1 FAIL).
#[must_use]
pub fn run(cfg: &Cfg) -> i32 {
    let mut pass = true;
    println!(
        "[probe] aim-rs {} (MediaPipe ABI {})",
        env!("CARGO_PKG_VERSION"),
        aim_mp::VERIFIED_MEDIAPIPE_VERSION
    );

    match aim_mp::find_library() {
        Ok(p) => println!("[probe] mediapipe lib: OK {}", p.display()),
        Err(e) => {
            pass = false;
            println!("[probe] mediapipe lib: FAIL ({e})");
        }
    }
    match aim_mp::find_model() {
        Ok(p) => println!("[probe] model: OK {}", p.display()),
        Err(e) => {
            pass = false;
            println!("[probe] model: FAIL ({e})");
        }
    }
    for (name, var) in [
        ("arcface.onnx", "AIM_ARCFACE_MODEL"),
        ("minifasnet_v2.onnx", "AIM_MINIFASNET_MODEL"),
    ] {
        match find_named(name, var) {
            Some(p) => println!("[probe] {name}: OK {}", p.display()),
            None => println!("[probe] {name}: CHYBI"),
        }
    }

    let db = identities_path();
    let n = std::fs::read_to_string(&db)
        .map(|s| count_identities(&s))
        .unwrap_or(0);
    println!("[probe] identity DB: {} ({n} identit)", db.display());

    let cam_cfg = CameraConfig::from_cfg(cfg);
    let camera = match Camera::open(&cam_cfg) {
        Ok(c) => {
            let neg = c.negotiated();
            println!(
                "[probe] camera {}: OK {}x{} @{} fps",
                cfg.camera_idx, neg.width, neg.height, neg.fps
            );
            Some(c)
        }
        Err(e) => {
            pass = false;
            println!("[probe] camera {}: FAIL ({e})", cfg.camera_idx);
            None
        }
    };

    let mut frame_ok = false;
    if let Some(camera) = camera {
        let mut ring = FrameRing::for_capture(cfg);
        match camera.session() {
            Ok(mut session) => match session.grab_into(&mut ring) {
                Ok(seq) => {
                    if let Some(frame) = ring.latest() {
                        let meta = frame.meta();
                        println!(
                            "[probe] frame read: OK seq={seq} {}x{}",
                            meta.width, meta.height
                        );
                        frame_ok = true;
                    }
                }
                Err(e) => println!("[probe] frame read: FAIL ({e})"),
            },
            Err(e) => println!("[probe] frame read: FAIL ({e})"),
        }
    }
    if !frame_ok {
        pass = false;
        println!("[probe] frame read: FAIL");
    }

    if pass {
        println!("[probe] PASS");
        0
    } else {
        println!("[probe] FAIL");
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_identity_objects() {
        assert_eq!(count_identities("{\"version\":1,\"identities\":[]}"), 0);
        let one = r#"{"version":1,"identities":[{"label":"a","embedding":[1,2]}]}"#;
        assert_eq!(count_identities(one), 1);
        let two = r#"{"identities":[{"label":"a"},{"label":"b","x":[{}]}]}"#;
        assert_eq!(count_identities(two), 2);
    }
}
