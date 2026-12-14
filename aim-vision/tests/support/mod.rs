#![allow(dead_code)]

use aim_vision::{Gray, Image};
use std::path::PathBuf;

pub fn data_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(name)
}

/// Load a `tests/data/*.txt` dump: header `h w c`, then `h` rows of `w*c` samples.
pub fn load_raw(name: &str) -> (usize, usize, usize, Vec<u8>) {
    let text =
        std::fs::read_to_string(data_path(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
    let mut it = text.split_whitespace();
    let h: usize = it.next().expect("header h").parse().expect("h");
    let w: usize = it.next().expect("header w").parse().expect("w");
    let c: usize = it.next().expect("header c").parse().expect("c");
    let data: Vec<u8> = it.map(|t| t.parse::<u8>().expect("sample")).collect();
    assert_eq!(data.len(), h * w * c, "{name}: payload size");
    (w, h, c, data)
}

pub fn load_gray(name: &str) -> Gray {
    let (w, h, c, data) = load_raw(name);
    assert_eq!(c, 1, "{name}: expected single channel");
    Gray::from_vec(w, h, data).expect("gray shape")
}

pub fn load_c3(name: &str) -> Image<3> {
    let (w, h, c, data) = load_raw(name);
    assert_eq!(c, 3, "{name}: expected three channels");
    Image::<3>::from_vec(w, h, data).expect("c3 shape")
}

/// `(max abs difference, number of differing samples)`.
pub fn max_diff(a: &[u8], b: &[u8]) -> (u8, usize) {
    assert_eq!(a.len(), b.len(), "length mismatch in diff");
    let mut max = 0u8;
    let mut count = 0;
    for (x, y) in a.iter().zip(b) {
        let d = x.abs_diff(*y);
        if d != 0 {
            count += 1;
        }
        max = max.max(d);
    }
    (max, count)
}
