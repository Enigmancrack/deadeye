//! Fixture parity tests for aim-id against the Python v8 oracle.
//!
//! For f00..f05: decompress the 640x480 BGR frame, parse the JSON fixture, run
//! the exact v8 align/embed/PAD pipeline and assert:
//! * ArcFace embedding cosine vs fixture embedding >= 0.999
//! * PAD softmax max absolute delta vs fixture pad_softmax <= 0.02
//! * Alignment matrix / PAD crop bbox vs `tests/data/id_goldens.json` (OpenCV 5.0.0 oracle)

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use aim_core::{Landmark, LandmarkSet};
use aim_id::identity::cosine;
use aim_id::{
    align_face, crop_region, resolve_arcface_path, resolve_minifasnet_path, FaceEmbedder, PADNeural,
};
use aim_vision::{Bgr, Mat3};
use flate2::read::GzDecoder;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    kind: String,
    w: u32,
    h: u32,
    faces: Vec<Face>,
}

#[derive(Deserialize)]
struct Face {
    landmarks: Vec<LmJson>,
    embedding: Vec<f32>,
    pad_softmax: Vec<f32>,
}

#[derive(Deserialize)]
struct LmJson {
    x: f64,
    y: f64,
    z: f64,
}

#[derive(Deserialize)]
struct Goldens {
    fixtures: std::collections::BTreeMap<String, Golden>,
}

#[derive(Deserialize)]
struct Golden {
    #[allow(dead_code)]
    kind: String,
    align_matrix: Vec<Vec<f64>>,
    aligned_pixels_bgr: Vec<[u8; 3]>,
    pad_bbox: Vec<i32>,
    pad_crop_pixels_bgr: Vec<[u8; 3]>,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
}

fn load_fixture(id: &str) -> (Fixture, Bgr) {
    let dir = fixtures_dir();
    let meta = std::fs::read_to_string(dir.join(format!("{id}.json"))).expect("fixture json");
    let fx: Fixture = serde_json::from_str(&meta).expect("parse fixture");
    let gz = File::open(dir.join(format!("{id}.bgr.gz"))).expect("fixture gz");
    let mut raw = Vec::new();
    GzDecoder::new(gz)
        .read_to_end(&mut raw)
        .expect("decompress");
    let w = fx.w as usize;
    let h = fx.h as usize;
    assert_eq!(raw.len(), w * h * 3, "{id}: raw frame size");
    let frame = Bgr::from_vec(w, h, raw).expect("frame");
    (fx, frame)
}

fn to_landmark_set(points: &[LmJson]) -> LandmarkSet {
    let lms: Vec<Landmark> = points
        .iter()
        .map(|p| Landmark::new(p.x as f32, p.y as f32, p.z as f32))
        .collect();
    let mut set = LandmarkSet::new();
    assert_eq!(set.copy_from(&lms), 478, "all 478 landmarks present");
    set
}

fn max_abs_matrix_diff(a: &Mat3, b: &[Vec<f64>]) -> f64 {
    // cv2.estimateAffinePartial2D returns a 2x3 matrix; aim-vision returns 3x3
    // with the homogeneous bottom row [0, 0, 1].
    let mut max = 0.0_f64;
    for r in 0..3 {
        for c in 0..3 {
            let want = if r < b.len() {
                b[r][c]
            } else if r == 2 {
                if c == 2 {
                    1.0
                } else {
                    0.0
                }
            } else {
                return f64::INFINITY;
            };
            max = max.max((a[r][c] - want).abs());
        }
    }
    max
}

#[test]
fn fixture_parity_arcface_and_pad() {
    let goldens: Goldens =
        serde_json::from_str(include_str!("data/id_goldens.json")).expect("goldens");
    let arcface_path = resolve_arcface_path();
    let pad_path = resolve_minifasnet_path();
    assert!(
        arcface_path.exists(),
        "missing ArcFace model {arcface_path:?}"
    );
    assert!(pad_path.exists(), "missing PAD model {pad_path:?}");
    let mut embedder = FaceEmbedder::new(&arcface_path).expect("load ArcFace");
    let mut pad = PADNeural::new(&pad_path).expect("load PAD");

    for fid in ["f00", "f01", "f02", "f03", "f04", "f05"] {
        let (fx, frame) = load_fixture(fid);
        let golden = goldens.fixtures.get(fid).expect("golden entry");
        assert_eq!(fx.kind, golden.kind, "{fid}: kind");
        let face = &fx.faces[0];
        let lm = to_landmark_set(&face.landmarks);
        let w = fx.w as f32;
        let h = fx.h as f32;

        // Golden alignment matrix (OpenCV LMEDS on float32 points).
        let m = aim_id::alignment_matrix(&lm, w, h).expect("align matrix");
        let dm = max_abs_matrix_diff(&m, &golden.align_matrix);
        assert!(dm < 1e-3, "{fid}: align matrix delta {dm}");

        // Golden aligned pixel samples (interior points).
        let aligned = align_face(&frame, &lm, w, h, 112).expect("aligned");
        // Goldens in the committed file carry the sample coordinates in the generator;
        // keep the same ordering as gen_goldens.py SAMPLE_PIXELS.
        let sample_xy = [[56usize, 56], [40, 60], [70, 40], [20, 90], [90, 20]];
        assert_eq!(sample_xy.len(), golden.aligned_pixels_bgr.len());
        let mut max_px_delta = 0i32;
        for (i, &[x, y]) in sample_xy.iter().enumerate() {
            let got = aligned.pixel(x, y);
            let want = golden.aligned_pixels_bgr[i];
            for c in 0..3 {
                max_px_delta = max_px_delta.max((i32::from(got[c]) - i32::from(want[c])).abs());
            }
        }
        assert!(
            max_px_delta <= 2,
            "{fid}: aligned sample pixel delta {max_px_delta}"
        );

        // Golden PAD bbox.
        let bbox = crop_region(&lm, w, h).expect("pad bbox");
        let got_bbox = [bbox.0 as i32, bbox.1 as i32, bbox.2 as i32, bbox.3 as i32];
        assert_eq!(got_bbox, golden.pad_bbox.as_slice(), "{fid}: pad bbox");

        // Golden PAD resized crop samples (allow +-2 gray levels for INTER_AREA rounding).
        let crop = aim_id::pad_crop(&frame, &lm, w, h).expect("pad crop");
        let crop_xy = [[0usize, 0], [40, 40], [79, 79]];
        let mut max_crop_delta = 0i32;
        for (i, &[x, y]) in crop_xy.iter().enumerate() {
            let got = crop.pixel(x, y);
            let want = golden.pad_crop_pixels_bgr[i];
            for c in 0..3 {
                max_crop_delta = max_crop_delta.max((i32::from(got[c]) - i32::from(want[c])).abs());
            }
        }
        assert!(
            max_crop_delta <= 2,
            "{fid}: pad crop sample delta {max_crop_delta}"
        );

        // ArcFace fixture embedding cosine >= 0.999.
        let emb = embedder
            .embed_frame(&frame, &lm, w, h)
            .expect("arcface run")
            .expect("embedding");
        assert_eq!(emb.len(), 512);
        let cos = cosine(&emb, &face.embedding);
        assert!(cos >= 0.999, "{fid}: arcface cosine {cos} < 0.999");

        // PAD softmax max abs delta <= 0.02.
        let got_pad = pad
            .score(&frame, &lm, w, h)
            .expect("pad run")
            .expect("pad score");
        let max_delta = (0..3)
            .map(|i| (got_pad[i] - face.pad_softmax[i]).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_delta <= 0.02, "{fid}: pad max_delta {max_delta} > 0.02");
        assert_eq!(face.pad_softmax.len(), 3);

        println!(
            "{fid} arcface cosine={cos:.6} pad max_delta={max_delta:.6} align_dm={dm:.2e} aligned_px={max_px_delta} pad_crop_px={max_crop_delta}"
        );
    }
}

#[test]
fn worker_thread_matches_direct_embedding() {
    use aim_id::{EmbedRequest, FaceEmbedderWorker};
    use std::sync::Arc;
    use std::time::Duration;

    let (fx, frame) = load_fixture("f00");
    let lm = Arc::new(to_landmark_set(&fx.faces[0].landmarks));
    let frame = Arc::new(frame);
    let w = fx.w as f32;
    let h = fx.h as f32;

    let mut direct = FaceEmbedder::new(resolve_arcface_path()).expect("load ArcFace");
    let direct_emb = direct
        .embed_frame(&frame, &lm, w, h)
        .expect("direct run")
        .expect("direct embedding");

    let worker = FaceEmbedderWorker::spawn(resolve_arcface_path()).expect("spawn worker");
    assert!(!worker.submit(EmbedRequest::new(
        7,
        Arc::clone(&frame),
        Arc::clone(&lm),
        w,
        h
    )));
    // Latest-wins: overwriting an unstarted request must not fail.
    let _ = worker.submit(EmbedRequest::new(
        8,
        Arc::clone(&frame),
        Arc::clone(&lm),
        w,
        h,
    ));
    let res = worker
        .recv_timeout(Duration::from_secs(10))
        .expect("worker result");
    assert!(res.error.is_none(), "worker error: {:?}", res.error);
    let emb = res.embedding.expect("worker embedding");
    assert!(res.seq == 7 || res.seq == 8);
    let cos = cosine(&emb, &direct_emb);
    assert!(cos >= 0.9999, "worker vs direct cosine {cos}");
    worker.shutdown();
}
