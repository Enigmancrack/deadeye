//! Subprocess tests for ONNX Runtime library path selection and retry policy.
//!
//! `ORT_DYLIB_PATH` and the process-wide `OnceLock` environment are process-global,
//! so every scenario runs in a freshly spawned child of this test binary. This
//! keeps the tests independent of each other and safe under parallel execution.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const CHILD_MODE: &str = "AIM_ID_RUNTIME_POLICY_CHILD";
const TEST_PATH: &str = "AIM_ID_TEST_PATH";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = if Path::new("/tmp/opencode").is_dir() {
            PathBuf::from("/tmp/opencode")
        } else {
            std::env::temp_dir()
        };
        let dir = root.join(format!(
            "aim-id-runtime-policy-{}-{tag}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spawn_child(
    mode: &str,
    ort_dylib: Option<&OsStr>,
    test_path: Option<&Path>,
) -> Output {
    let exe = std::env::current_exe().expect("current test executable");
    let mut cmd = Command::new(exe);
    cmd.arg("child_entry")
        .arg("--exact")
        .arg("--nocapture")
        .env(CHILD_MODE, mode);
    match ort_dylib {
        Some(path) => {
            cmd.env("ORT_DYLIB_PATH", path);
        }
        None => {
            cmd.env_remove("ORT_DYLIB_PATH");
        }
    }
    match test_path {
        Some(path) => {
            cmd.env(TEST_PATH, path);
        }
        None => {
            cmd.env_remove(TEST_PATH);
        }
    }
    cmd.output().expect("spawn child test process")
}

fn assert_child_ok(output: Output) {
    assert!(
        output.status.success(),
        "child failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Child-process body: only active when spawned by one of the parent tests below.
#[test]
fn child_entry() {
    let Ok(mode) = std::env::var(CHILD_MODE) else {
        return;
    };
    let test_path = std::env::var_os(TEST_PATH).map(PathBuf::from);

    match mode.as_str() {
        "strict_missing" => {
            let path = test_path.expect("test path");
            assert!(
                Path::new(aim_id::DEFAULT_ORT_LIB_PATH).exists(),
                "system fallback must exist to prove no fallback is used"
            );
            let err = aim_id::environment().expect_err("strict override must fail");
            assert!(
                matches!(err, aim_id::IdError::Ort(_)),
                "expected IdError::Ort, got {err:?}"
            );
            let msg = err.to_string();
            let prefix = format!("{}: ", path.display());
            let idx = msg
                .find(&prefix)
                .unwrap_or_else(|| panic!("error must name override path {prefix:?}: {msg}"));
            let cause = &msg[idx + prefix.len()..];
            assert!(
                cause.contains("not found"),
                "error must name cause: {msg}"
            );
        }
        "strict_corrupt" => {
            let path = test_path.expect("test path");
            assert!(path.exists(), "corrupt test file must exist");
            assert!(
                Path::new(aim_id::DEFAULT_ORT_LIB_PATH).exists(),
                "system fallback must exist to prove no fallback is used"
            );
            let err = aim_id::environment().expect_err("corrupt override must fail");
            assert!(
                matches!(err, aim_id::IdError::Ort(_)),
                "expected IdError::Ort, got {err:?}"
            );
            let msg = err.to_string();
            let prefix = format!("{}: ", path.display());
            let idx = msg
                .find(&prefix)
                .unwrap_or_else(|| panic!("error must name override path {prefix:?}: {msg}"));
            let cause = &msg[idx + prefix.len()..];
            assert!(!cause.is_empty(), "error must name cause: {msg}");
            assert!(
                !cause.contains("not found"),
                "existing corrupt path must fail to load, not be reported missing: {msg}"
            );
        }
        "strict_valid" => {
            let env = aim_id::environment().expect("valid override must load");
            let again = aim_id::environment().expect("cached environment");
            assert!(std::ptr::eq(env, again), "success must be cached");
        }
        "fallback_unset" | "fallback_empty" => {
            let env = aim_id::environment().expect("fallback library must load");
            let again = aim_id::environment().expect("cached environment");
            assert!(std::ptr::eq(env, again), "success must be cached");
        }
        "retry_missing" => {
            let path = test_path.expect("test path");
            assert!(!path.exists(), "retry path must start missing");
            let err = aim_id::environment().expect_err("first call must fail");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("{}: not found", path.display())),
                "error must name missing path: {msg}"
            );
            symlink(aim_id::DEFAULT_ORT_LIB_PATH, &path).expect("symlink system library");
            let env = aim_id::environment().expect("retry must succeed once library appears");
            let again = aim_id::environment().expect("cached after retry");
            assert!(std::ptr::eq(env, again), "success after retry must be cached");
        }
        "retry_corrupt" => {
            let path = test_path.expect("test path");
            assert!(path.exists(), "corrupt test file must exist");
            let err = aim_id::environment().expect_err("first call must fail");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("{}: ", path.display())),
                "error must name corrupt path: {msg}"
            );
            fs::remove_file(&path).expect("remove corrupt file");
            symlink(aim_id::DEFAULT_ORT_LIB_PATH, &path).expect("symlink system library");
            let env = aim_id::environment().expect("retry must succeed once library is valid");
            let again = aim_id::environment().expect("cached after retry");
            assert!(std::ptr::eq(env, again), "success after retry must be cached");
        }
        other => panic!("unknown child mode: {other}"),
    }
}

#[test]
fn strict_override_missing_path_errors_without_fallback() {
    let dir = TempDir::new("missing");
    let missing = dir.path().join("does-not-exist.so");
    let output = spawn_child(
        "strict_missing",
        Some(missing.as_os_str()),
        Some(&missing),
    );
    assert_child_ok(output);
}

#[test]
fn strict_override_corrupt_file_errors_without_fallback() {
    let dir = TempDir::new("corrupt");
    let corrupt = dir.path().join("not-a-library.so");
    fs::write(&corrupt, b"this is not an ELF shared library").expect("write corrupt file");
    let output = spawn_child(
        "strict_corrupt",
        Some(corrupt.as_os_str()),
        Some(&corrupt),
    );
    assert_child_ok(output);
}

#[test]
fn strict_override_valid_path_loads() {
    let output = spawn_child(
        "strict_valid",
        Some(OsStr::new(aim_id::DEFAULT_ORT_LIB_PATH)),
        None,
    );
    assert_child_ok(output);
}

#[test]
fn empty_and_unset_override_use_system_fallback() {
    let unset = spawn_child("fallback_unset", None, None);
    assert_child_ok(unset);
    let empty = spawn_child("fallback_empty", Some(OsStr::new("")), None);
    assert_child_ok(empty);
}

#[test]
fn failed_init_is_retried_after_library_appears() {
    let dir = TempDir::new("retry-missing");
    let late = dir.path().join("late.so");
    let output = spawn_child("retry_missing", Some(late.as_os_str()), Some(&late));
    assert_child_ok(output);
}

#[test]
fn failed_load_is_retried_after_corrupt_file_is_replaced() {
    let dir = TempDir::new("retry-corrupt");
    let path = dir.path().join("replace-me.so");
    fs::write(&path, b"corrupt").expect("write corrupt file");
    let output = spawn_child("retry_corrupt", Some(path.as_os_str()), Some(&path));
    assert_child_ok(output);
}
