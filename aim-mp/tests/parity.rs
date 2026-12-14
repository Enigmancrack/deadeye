//! Landmark parity gate: Rust `aim-mp` vs the Python v8 fixture.
//!
//! The fixture pair was produced by `tools/record_fixtures.py` on this machine:
//!
//! * `fixtures/f00.bgr.gz` — raw 640x480 BGR bytes, gzip.
//! * `fixtures/f00.json`   — the landmarks the *Python* FaceLandmarker returned for
//!   that frame, plus blendshapes, matrix and the timestamp used.
//!
//! Recording path that must be reproduced bit-for-bit in spirit (the video-mode
//! landmarker is stateful, so the frame *sequence* matters):
//!
//! 1. `cv2.resize(frame, (320, 240), INTER_AREA)` then `cv2.cvtColor(BGR2RGB)`;
//! 2. three black 320x240 warm-up frames at ts 0 / 33 / 66;
//! 3. the fixture frame at `fixtures/f00.json["ts_ms"]` (= 71);
//! 4. `detect_for_video`, num_faces=5, blendshapes+matrix on, confidences
//!    0.35 / 0.4 / 0.5, delegate 0 (DEFAULT/XNNPACK).
//!
//! Gate: mean landmark error <= 0.5 px **and** max <= 2 px.

use std::path::{Path, PathBuf};

use aim_mp::{FaceLandmarker, FaceLandmarkerOptions, MpImage, RunningMode};

const PROC_W: usize = 320;
const PROC_H: usize = 240;
const SRC_W: usize = 640;
const SRC_H: usize = 480;

fn fixtures_dir() -> PathBuf {
    let candidates = [
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures"),
        PathBuf::from("/home/enigma/projekty/aim-rs/fixtures"),
    ];
    for candidate in &candidates {
        if candidate.join("f00.bgr.gz").is_file() && candidate.join("f00.json").is_file() {
            return candidate.clone();
        }
    }
    panic!(
        "parity fixture missing; searched:\n{}",
        candidates
            .iter()
            .map(|p| format!("  {}", p.display()))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Gunzip `path` and require exactly `SRC_W * SRC_H * 3` BGR bytes.
fn load_bgr_frame(path: &Path) -> Vec<u8> {
    use flate2::read::GzDecoder;
    use std::io::Read;

    let compressed = std::fs::read(path).unwrap_or_else(|e| {
        panic!("cannot read fixture {}: {e}", path.display());
    });
    let mut raw = Vec::with_capacity(SRC_W * SRC_H * 3);
    GzDecoder::new(&compressed[..])
        .read_to_end(&mut raw)
        .unwrap_or_else(|e| panic!("cannot gunzip {}: {e}", path.display()));
    assert_eq!(
        raw.len(),
        SRC_W * SRC_H * 3,
        "fixture {} is not a 640x480 BGR frame",
        path.display()
    );
    raw
}

/// 640x480 BGR -> 320x240 RGB: exact 2x2 box average (== `cv2.INTER_AREA` for an
/// integer factor of 2, which rounds), then the BGR/RGB channel swap.
fn to_proc_rgb(bgr: &[u8]) -> Vec<u8> {
    assert_eq!(bgr.len(), SRC_W * SRC_H * 3);
    let mut rgb = vec![0u8; PROC_W * PROC_H * 3];
    for y in 0..PROC_H {
        for x in 0..PROC_W {
            for c in 0..3 {
                let mut acc = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sy = y * 2 + dy;
                        let sx = x * 2 + dx;
                        acc += u32::from(bgr[(sy * SRC_W + sx) * 3 + (2 - c)]);
                    }
                }
                // (sum + 2) / 4 rounds half up, like cvRound for positive values.
                rgb[(y * PROC_W + x) * 3 + c] = ((acc + 2) / 4) as u8;
            }
        }
    }
    rgb
}

struct Fixture {
    kind: String,
    ts_ms: i64,
    /// `(x, y, z)` normalized to the 320x240 processing frame.
    landmarks: Vec<[f64; 3]>,
    blendshape_scores: Vec<f64>,
    /// 4x4, row-major (the recorder transposes MediaPipe's column-major buffer).
    matrix: Option<[[f64; 4]; 4]>,
}

fn load_fixture(path: &Path) -> Fixture {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    let json: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("cannot parse fixture {}: {e}", path.display()));
    let face = &json["faces"][0];
    let landmarks = face["landmarks"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: faces[0].landmarks missing", path.display()))
        .iter()
        .map(|p| {
            [
                p["x"].as_f64().expect("landmark x"),
                p["y"].as_f64().expect("landmark y"),
                p["z"].as_f64().unwrap_or(0.0),
            ]
        })
        .collect();
    let blendshape_scores = face["blendshapes"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|b| b["score"].as_f64().unwrap_or(0.0))
                .collect()
        })
        .unwrap_or_default();
    let matrix = face["matrix"].as_array().map(|rows| {
        let mut m = [[0.0f64; 4]; 4];
        for (r, row) in rows.iter().take(4).enumerate() {
            let Some(cells) = row.as_array() else {
                continue;
            };
            for (c, value) in cells.iter().take(4).enumerate() {
                m[r][c] = value.as_f64().unwrap_or(0.0);
            }
        }
        m
    });
    Fixture {
        kind: json["kind"].as_str().unwrap_or("?").to_string(),
        ts_ms: json["ts_ms"].as_i64().unwrap_or(71),
        landmarks,
        blendshape_scores,
        matrix,
    }
}

/// Measured error of one landmark set against the fixture, in pixels.
#[derive(Debug, Clone, Copy)]
struct ParityError {
    n: usize,
    mean_px: f64,
    max_px: f64,
    max_index: usize,
}

fn measure(rust: &[[f32; 3]], expected: &[[f64; 3]]) -> ParityError {
    let n = rust.len().min(expected.len());
    let mut sum = 0.0f64;
    let mut max = 0.0f64;
    let mut max_index = 0;
    for (i, (actual, want)) in rust.iter().zip(expected.iter()).enumerate() {
        let dx = (f64::from(actual[0]) - want[0]) * PROC_W as f64;
        let dy = (f64::from(actual[1]) - want[1]) * PROC_H as f64;
        let distance = (dx * dx + dy * dy).sqrt();
        sum += distance;
        if distance > max {
            max = distance;
            max_index = i;
        }
    }
    ParityError {
        n,
        mean_px: sum / n.max(1) as f64,
        max_px: max,
        max_index,
    }
}

/// The parity gate itself: mean <= 0.5 px and max <= 2 px.
#[test]
fn landmark_parity_f00_video_sequence() {
    let dir = fixtures_dir();
    let bgr = load_bgr_frame(&dir.join("f00.bgr.gz"));
    let fixture = load_fixture(&dir.join("f00.json"));
    assert_eq!(
        fixture.landmarks.len(),
        478,
        "fixture must hold 478 landmarks"
    );

    let rgb = to_proc_rgb(&bgr);

    let mut landmarker = FaceLandmarker::create(FaceLandmarkerOptions::default())
        .unwrap_or_else(|e| panic!("cannot create the face landmarker:\n{e}"));
    assert_eq!(landmarker.running_mode(), RunningMode::Video);

    // 1) Three black warm-up frames, exactly like tools/record_fixtures.py.
    let black = vec![0u8; PROC_W * PROC_H * 3];
    for ts in [0i64, 33, 66] {
        let image = MpImage::from_rgb8(
            &aim_mp::api().unwrap(),
            &black,
            PROC_W as u32,
            PROC_H as u32,
        )
        .unwrap();
        landmarker.detect_for_video(&image, ts).unwrap();
    }

    let model_path_display = landmarker.model_path().display().to_string();
    let library_path_display = landmarker.library_path().display().to_string();

    // 2) The fixture frame at the timestamp the recorder used.
    let image =
        MpImage::from_rgb8(&aim_mp::api().unwrap(), &rgb, PROC_W as u32, PROC_H as u32).unwrap();
    let result = landmarker
        .detect_for_video(&image, fixture.ts_ms)
        .unwrap_or_else(|e| panic!("detect_for_video failed:\n{e}"));

    println!(
        "\n[aim-mp parity] fixture=f00 (kind={}) {}x{} -> {}x{}",
        fixture.kind, SRC_W, SRC_H, PROC_W, PROC_H
    );
    println!(
        "[aim-mp parity] model={} lib={}",
        model_path_display, library_path_display
    );
    println!(
        "[aim-mp parity] faces={} ts_ms={}",
        result.len(),
        fixture.ts_ms
    );
    assert_eq!(result.len(), 1, "expected exactly one face in f00");

    let face = result.first().expect("one face");
    println!(
        "[aim-mp parity] landmarks={} blendshapes={} matrix={}",
        face.landmark_count,
        face.blendshapes.len(),
        if face.matrix.is_some() { "yes" } else { "no" }
    );

    let rust: Vec<[f32; 3]> = face
        .landmarks
        .as_slice()
        .iter()
        .take(face.landmark_count)
        .map(|l| [l.x, l.y, l.z])
        .collect();
    let err = measure(&rust, &fixture.landmarks);

    println!(
        "[aim-mp parity] MEAN ERROR = {:.4} px   MAX ERROR = {:.4} px   (n={}, worst idx {})",
        err.mean_px, err.max_px, err.n, err.max_index
    );
    println!(
        "[aim-mp parity] MEAN ERROR = {:.6e} px   MAX ERROR = {:.6e} px",
        err.mean_px, err.max_px
    );
    println!(
        "[aim-mp parity] sample: rust[0]=({:.6},{:.6},{:.6}) python[0]=({:.6},{:.6},{:.6})",
        rust[0][0],
        rust[0][1],
        rust[0][2],
        fixture.landmarks[0][0],
        fixture.landmarks[0][1],
        fixture.landmarks[0][2]
    );
    // Metric self-check: the same comparison must report exactly 1 px for a 1 px
    // offset, otherwise a degenerate "compare with itself" could pass the gate.
    let shifted: Vec<[f32; 3]> = rust
        .iter()
        .map(|p| [p[0] + 1.0 / PROC_W as f32, p[1], p[2]])
        .collect();
    let control = measure(&shifted, &fixture.landmarks);
    println!(
        "[aim-mp parity] metric self-check: rust+1px -> mean {:.4} px, max {:.4} px (expect 1.0000)",
        control.mean_px, control.max_px
    );
    assert!(
        (control.mean_px - 1.0).abs() < 1e-3 && (control.max_px - 1.0).abs() < 1e-3,
        "the parity metric is broken: a 1 px offset measured as {} px",
        control.mean_px
    );
    println!(
        "[aim-mp parity] gate: mean {:.4} <= 0.50 -> {}   max {:.4} <= 2.00 -> {}",
        err.mean_px,
        if err.mean_px <= 0.5 { "PASS" } else { "FAIL" },
        err.max_px,
        if err.max_px <= 2.0 { "PASS" } else { "FAIL" }
    );

    // Extra, informational: blendshape scores and the pose matrix.
    if !fixture.blendshape_scores.is_empty() {
        let mut worst = 0.0f64;
        for (i, score) in face.blendshapes.as_slice().iter().enumerate() {
            if let Some(expected) = fixture.blendshape_scores.get(i) {
                worst = worst.max((f64::from(score.score) - expected).abs());
            }
        }
        println!("[aim-mp parity] blendshape max|delta| = {worst:.3e}");
    }
    if let (Some(rust_matrix), Some(expected)) = (face.matrix, fixture.matrix) {
        let mut worst = 0.0f64;
        for (r, row) in rust_matrix.rows.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                worst = worst.max((f64::from(*value) - expected[r][c]).abs());
            }
        }
        println!("[aim-mp parity] matrix max|delta| = {worst:.3e} (row-major, fixture order)");
    }

    assert_eq!(err.n, 478, "landmark count");
    assert!(
        err.mean_px <= 0.5,
        "landmark parity mean error {:.4} px exceeds 0.50 px",
        err.mean_px
    );
    assert!(
        err.max_px <= 2.0,
        "landmark parity max error {:.4} px exceeds 2.00 px",
        err.max_px
    );

    // Durable evidence for runs where libtest captures stdout (`cargo test` without
    // `--nocapture` shows nothing from a passing test).
    let report = format!(
        "aim-mp parity f00 (video sequence, delegate 0)\n\
         model={model_path_display}\n\
         lib={library_path_display}\n\
         landmarks={n} mean={mean:.6e} px max={max:.6e} px (worst idx {worst}) \
         gate=mean<=0.5,max<=2 -> PASS\n",
        n = err.n,
        mean = err.mean_px,
        max = err.max_px,
        worst = err.max_index,
    );
    let report_path = "/tmp/opencode/aim-mp-parity-latest.txt";
    if std::fs::write(report_path, &report).is_ok() {
        println!("[aim-mp parity] report written to {report_path}");
    }
}

/// Stateless cross-check: the same frame through `RunningMode::Image`.
///
/// Not the recorded path (the fixture came from a video-mode sequence), so the gate
/// is the same 0.5 / 2.0 px pair — a stateless run must land just as close.
#[test]
fn landmark_parity_f00_image_mode() {
    let dir = fixtures_dir();
    let bgr = load_bgr_frame(&dir.join("f00.bgr.gz"));
    let fixture = load_fixture(&dir.join("f00.json"));
    let rgb = to_proc_rgb(&bgr);

    let mut landmarker = FaceLandmarker::create(FaceLandmarkerOptions::image_mode())
        .unwrap_or_else(|e| panic!("cannot create the face landmarker:\n{e}"));
    let image =
        MpImage::from_rgb8(&aim_mp::api().unwrap(), &rgb, PROC_W as u32, PROC_H as u32).unwrap();
    let result = landmarker
        .detect_image(&image)
        .unwrap_or_else(|e| panic!("detect_image failed:\n{e}"));

    let face = result.first().expect("one face in image mode");
    let rust: Vec<[f32; 3]> = face
        .landmarks
        .as_slice()
        .iter()
        .take(face.landmark_count)
        .map(|l| [l.x, l.y, l.z])
        .collect();
    let err = measure(&rust, &fixture.landmarks);
    println!(
        "[aim-mp parity] IMAGE MODE: MEAN ERROR = {:.4} px   MAX ERROR = {:.4} px   (n={})",
        err.mean_px, err.max_px, err.n
    );
    assert_eq!(err.n, 478, "landmark count");
    assert!(
        err.mean_px <= 0.5,
        "image-mode parity mean error {:.4} px exceeds 0.50 px",
        err.mean_px
    );
    assert!(
        err.max_px <= 2.0,
        "image-mode parity max error {:.4} px exceeds 2.00 px",
        err.max_px
    );
}

/// The ABI the wrapper is compiled against, printed and checked at runtime.
#[test]
fn struct_layouts_match_the_wheel() {
    use aim_mp::ffi::*;
    use std::mem::{offset_of, size_of};

    let rows = [
        ("MpBaseOptions", size_of::<MpBaseOptions>(), 72usize),
        (
            "MpFaceLandmarkerOptions",
            size_of::<MpFaceLandmarkerOptions>(),
            112,
        ),
        (
            "MpFaceLandmarkerResult",
            size_of::<MpFaceLandmarkerResult>(),
            48,
        ),
        (
            "MpNormalizedLandmark",
            size_of::<MpNormalizedLandmark>(),
            40,
        ),
        (
            "MpNormalizedLandmarks",
            size_of::<MpNormalizedLandmarks>(),
            16,
        ),
        ("MpCategory", size_of::<MpCategory>(), 24),
        ("MpCategories", size_of::<MpCategories>(), 16),
        ("MpMatrix", size_of::<MpMatrix>(), 16),
    ];
    for (name, actual, expected) in rows {
        println!("[aim-mp abi] sizeof({name}) = {actual} (expected {expected})");
        assert_eq!(actual, expected, "{name} layout");
    }
    println!(
        "[aim-mp abi] offsets: base.delegate={} fl.running_mode={} fl.num_faces={} fl.result_callback={} res.face_blendshapes={} lm.visibility={} lm.name={}",
        offset_of!(MpBaseOptions, delegate),
        offset_of!(MpFaceLandmarkerOptions, running_mode),
        offset_of!(MpFaceLandmarkerOptions, num_faces),
        offset_of!(MpFaceLandmarkerOptions, result_callback),
        offset_of!(MpFaceLandmarkerResult, face_blendshapes),
        offset_of!(MpNormalizedLandmark, visibility),
        offset_of!(MpNormalizedLandmark, name),
    );
}

/// Discovery must fail loudly, listing every path it tried.
#[test]
fn missing_model_lists_searched_paths() {
    let err = FaceLandmarker::create(FaceLandmarkerOptions::with_model_path(
        "/nonexistent/aim-rs/face_landmarker.task",
    ))
    .expect_err("creating a landmarker from a missing model must fail");
    let message = err.message();
    println!("[aim-mp discovery] error: {err}");
    assert!(
        message.contains("/nonexistent/aim-rs/face_landmarker.task"),
        "error must name the requested path, got: {message}"
    );
    assert!(
        message.contains("searched"),
        "error must list the searched paths, got: {message}"
    );
    assert!(err.status() != 0);
}

/// Discovery resolves the real files on this machine.
#[test]
fn discovery_finds_library_and_model() {
    let lib = aim_mp::find_library().expect("libmediapipe.so must be discoverable");
    let model = aim_mp::find_model().expect("face_landmarker.task must be discoverable");
    println!("[aim-mp discovery] lib  = {}", lib.display());
    println!("[aim-mp discovery] model= {}", model.display());
    assert!(lib.is_file());
    assert!(model.is_file());
    let api = aim_mp::api().expect("library must load");
    println!("[aim-mp discovery] loaded={}", api.path().display());
}

/// create -> detect -> drop, twice: proves no double free and no leak of the task.
#[test]
fn lifecycle_create_detect_drop_twice() {
    let dir = fixtures_dir();
    let bgr = load_bgr_frame(&dir.join("f00.bgr.gz"));
    let rgb = to_proc_rgb(&bgr);
    for round in 0..2 {
        let mut landmarker =
            FaceLandmarker::create(FaceLandmarkerOptions::image_mode()).expect("create");
        {
            let image =
                MpImage::from_rgb8(&aim_mp::api().unwrap(), &rgb, PROC_W as u32, PROC_H as u32)
                    .unwrap();
            let result = landmarker.detect_image(&image).expect("detect");
            println!(
                "[aim-mp lifecycle] round {round}: faces={} landmarks={}",
                result.len(),
                result.first().map_or(0, |f| f.landmark_count)
            );
            assert_eq!(result.len(), 1);
        }
        drop(landmarker);
    }
}

/// Timestamp monotonicity is enforced for video mode.
#[test]
fn video_mode_rejects_non_increasing_timestamps() {
    let mut landmarker = FaceLandmarker::create(FaceLandmarkerOptions::default()).expect("create");
    let rgb = vec![0u8; PROC_W * PROC_H * 3];
    let image =
        MpImage::from_rgb8(&aim_mp::api().unwrap(), &rgb, PROC_W as u32, PROC_H as u32).unwrap();
    landmarker.detect_for_video(&image, 10).expect("first call");
    let err = landmarker
        .detect_for_video(&image, 10)
        .expect_err("same timestamp must be rejected");
    println!("[aim-mp lifecycle] ts guard: {err}");
    assert!(err.message().contains("increase"));
    assert_eq!(landmarker.last_timestamp_ms(), Some(10));
}

/// Wrong mode for the chosen entry point is rejected before touching the C API.
#[test]
fn wrong_running_mode_is_rejected() {
    let mut landmarker =
        FaceLandmarker::create(FaceLandmarkerOptions::image_mode()).expect("create");
    let rgb = vec![0u8; PROC_W * PROC_H * 3];
    let image =
        MpImage::from_rgb8(&aim_mp::api().unwrap(), &rgb, PROC_W as u32, PROC_H as u32).unwrap();
    let err = landmarker
        .detect_for_video(&image, 1)
        .expect_err("image-mode landmarker must reject detect_for_video");
    println!("[aim-mp lifecycle] mode guard: {err}");
    assert!(err.message().contains("RunningMode::Video"));
}
