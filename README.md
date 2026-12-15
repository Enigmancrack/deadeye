# DEADEYE — real-time face tracking, liveness & aim prediction in Rust

*Formerly published as `aim-rs`.*

Rust port of **aim-fortress v8** (`head_predict_fortress_v8.py`: real-time face landmarking,
head-pose tracking, ArcFace identity, neural PAD, liveness heuristics, aim-cursor prediction and
HUD). Same models, same thresholds, same behaviour — bit-exact where it matters.

## Crates

| crate | what it does |
|---|---|
| `aim-core` | `Cfg`, presets (FAST / BALANCED / QUALITY / FORTRESS), landmark types, timing stats, `QualityManager` |
| `aim-capture` | V4L2 MMAP capture (YUYV / MJPG → RGB8/BGR8), 3-slot frame ring |
| `aim-mp` | safe wrapper over the MediaPipe Tasks C API (`libmediapipe.so`, `dlopen`), XNNPACK delegate |
| `aim-vision` | OpenCV-free kernels: resize (area/linear), cvtColor, Canny, contours, homography DLT, LMeDS affine, EPnP, AdaptiveKalman |
| `aim-id` | ArcFace fp32 (`ort`, 4 threads, own worker thread), MiniFASNet PAD, `IdentityDB` (v8 JSON schema) |
| `aim-live` | 18 liveness units ported 1:1 (rPPG/FFT, moiré, micro-tremor, depth, boundary, gaze, spoof aggregator, screen quad, challenge, parallax, blink/yawn/focus/gesture, expressions) |
| `aim-predict` | zero-dependency smoothing + motion prediction: `V8Kalman`, `OneEuro`, `AlphaBeta`, `AlphaBetaGamma`, `WeightedLsq`, `ConstAccelKalman`, `DampedVelocity`, `AnglePredictor`, `SelfTuning` (online σ/activity adaptation, C1-continuous `predict_at`) |
| `aim-app` | `Session` / `FaceTrack`: detect → associate → track → identity/PAD workers → liveness → HUD snapshot, terminal log, CSV log, auto-downgrade |
| `aim-hud` | `minifb` window, `tiny-skia` overlay, `fontdue` text, 60 Hz redraw from latest-state snapshot |
| `aim-cli` | binary `deadeye`: live loop, `replay`, `bench-replay`, `--probe`, `--selftest`, `--enroll`, `--log` |

## Requirements (this machine)

* camera `/dev/video0` (640×480 YUYV)
* MediaPipe wheel lib: `~/.aim_venv/lib/python3.14/site-packages/mediapipe/tasks/c/libmediapipe.so`
  (override with `AIM_MP_LIB`)
* ONNX Runtime: `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2` (override with `ORT_DYLIB_PATH`,
  a non-empty override is authoritative)
* models in `models/`: `face_landmarker.task` (symlink), `arcface.onnx` (fp32, never quantised),
  `minifasnet_v2.onnx`; identities DB `~/.aim_identities.json` (`AIM_IDENTITIES_DB` override)

## Build & run

```bash
export PATH=~/.cargo/bin:$PATH
cargo build --release
./target/release/deadeye                      # live HUD, FORTRESS preset
./target/release/deadeye --headless --duration 5
./target/release/deadeye --probe              # devices / libs / models / identities
./target/release/deadeye --selftest           # landmarker smoke
./target/release/deadeye replay fixtures/f00.bgr.gz --json   # full pipeline on one fixture
./target/release/deadeye bench-replay --frames 200           # latency percentiles, FPS, VmHWM
AIM_BENCH_WORKERS=1 ./target/release/deadeye bench-replay --frames 200   # include ArcFace/PAD workers
```

Keys: `1-4` presets, `Q`/`ESC` quit, `H` help, `A` angles, `C` csv log, `R` reset, `S` spoof,
`L` trail, `V` liveness panel, `F` mesh, `T` texture, `D` debug, `E` lead, `M` mesh 3D, `I` identity,
`P` PAD, `N` enroll, `?` help overlay.

## Verified parity (fixtures f00..f05, Lena + augmentations)

| stage | result |
|---|---|
| MediaPipe landmarks | mean 0.0000 px / max 0.0000 px (bit-exact) |
| blendshapes | max Δ 2.8e-17 |
| transformation matrix | max Δ 1.1e-16 |
| ArcFace cosine | 1.000000 |
| PAD softmax | max Δ 0.000000 |
| full replay f00 | cos 0.9999999996, LM 8.5e-16 px, PAD Δ 1.2e-7 |
| capture | live 640×480 YUYV@30 verified; YUYV→BGR8 2.35 ms |
| predict (bench, FORTRESS SelfTuning vs V8) | Pred80 0.781, jitter 0.585, overshoot 0.914, C1 violations 0 |

## Measured performance

Python v8 baseline: **12.2 FPS** (landmarker 16.7 ms, ArcFace 61.8 ms, PAD 2.8 ms per frame,
single thread). Rust, `bench-replay --frames 200`, FORTRESS, i5-8350U (15 W, run-to-run ±15 %):

* critical path (detect+track): total p50 ≈ 23.5 ms → **40 FPS**
* with async ArcFace/PAD workers: total p50 ≈ 25 ms → **38 FPS**, at 30 FPS camera 30/30 frames kept
* landmarker stage p50 ≈ 15.5 ms (MediaPipe FFI p95 33–35 ms — the hard floor)
* tracking 16.8 ms → **0.8 ms**; RSS 84 MB without identity workers, 406–437 MB with ArcFace fp32 (136 MB weights + ORT arena)
* ArcFace int8 quantisation is a regression on this CPU (272 ms vs 42 ms fp32) — do not quantise

## Tests

`cargo test --release` (40 test binaries), `cargo clippy --release --all-targets -- -D warnings`,
`cargo fmt --check` — all clean. Fixtures and liveness goldens live in `fixtures/` and
`*/tests/data/`.

## Not done / known limits

* interactive X11 HUD + hotkeys not verified in this session (no display attached)
* `find_contours` returns outer borders only (cv2 also inner) — screen-quad path kept parity on goldens
* p95 frame ≤ 25 ms and RSS ≤ 400 MB targets missed for the reasons above
* predictors use the tuned FORTRESS `predict.toml` profile for all presets
