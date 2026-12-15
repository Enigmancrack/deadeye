//! Guard tests: zero crates.io dependencies and `#![forbid(unsafe_code)]`.

use std::fs;
use std::path::{Path, PathBuf};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read src dir");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn cargo_toml_has_zero_dependencies_and_no_workspace_key() {
    let manifest = include_str!("../Cargo.toml");
    let mut in_deps = false;
    let mut dep_lines = 0usize;
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_deps = line == "[dependencies]"
                || line == "[dev-dependencies]"
                || line == "[build-dependencies]";
            continue;
        }
        if in_deps && !line.is_empty() && !line.starts_with('#') {
            dep_lines += 1;
        }
    }
    assert_eq!(dep_lines, 0, "aim-predict must remain zero-dependency");
    assert!(
        !manifest.lines().any(|l| l.trim() == "[workspace]"),
        "aim-predict/Cargo.toml must not declare a [workspace] key"
    );
    assert!(manifest.contains("edition = \"2021\""));
}

#[test]
fn lib_forbids_unsafe_and_sources_contain_no_unsafe_blocks() {
    let lib = include_str!("../src/lib.rs");
    assert!(
        lib.contains("#![forbid(unsafe_code)]"),
        "src/lib.rs must forbid unsafe code"
    );
    let mut files = Vec::new();
    collect_rs(&manifest_dir().join("src"), &mut files);
    assert!(!files.is_empty());
    for file in files {
        let text = fs::read_to_string(&file).expect("read source");
        // Allow the `unsafe_code` lint name in the forbid attribute, but no
        // `unsafe` keyword anywhere else (blocks/fns/traits/impls).
        let stripped = text.replace("unsafe_code", "");
        assert!(
            !stripped
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .any(|w| w == "unsafe"),
            "unsafe keyword found in {}",
            file.display()
        );
    }
}
