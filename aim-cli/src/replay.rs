//! `aim replay` and `aim bench-replay`: deterministic fixture pipeline runs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aim_app::{Session, SessionConfig};
use aim_core::Preset;
use aim_vision::{Bgr, Image}; // Bgr alias references Image<3>
use serde_json::{json, Value};

const FIXTURE_W: u32 = 640;
const FIXTURE_H: u32 = 480;
const EXPECTED_LEN: usize = (FIXTURE_W as usize) * (FIXTURE_H as usize) * 3;

struct Fixture {
    raw: Vec<u8>,
    ts_ms: f64,
    landmarks: Vec<[f64; 3]>,
    embedding: Vec<f64>,
    pad_softmax: [f64; 3],
}

fn load_bgr_gz(path: &Path) -> Result<Vec<u8>, String> {
    use flate2::read::GzDecoder;
    use std::io::Read;

    let compressed =
        std::fs::read(path).map_err(|e| format!("cannot read fixture {}: {e}", path.display()))?;
    let mut raw = Vec::with_capacity(EXPECTED_LEN);
    GzDecoder::new(&compressed[..])
        .read_to_end(&mut raw)
        .map_err(|e| format!("gunzip {}: {e}", path.display()))?;
    if raw.len() != EXPECTED_LEN {
        return Err(format!(
            "fixture {} is {} bytes, expected 640x480 BGR ({EXPECTED_LEN})",
            path.display(),
            raw.len()
        ));
    }
    Ok(raw)
}

/// Map `fixtures/f00.bgr.gz` to `fixtures/f00.json`.
fn companion_json(fixture: &Path) -> PathBuf {
    let name = fixture.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let stem = name
        .strip_suffix(".bgr.gz")
        .or_else(|| name.strip_suffix(".gz"))
        .unwrap_or(name);
    fixture.with_file_name(format!("{stem}.json"))
}

fn load_fixture(path: &Path) -> Result<Fixture, String> {
    let raw = load_bgr_gz(path)?;
    let jpath = companion_json(path);
    let text = std::fs::read_to_string(&jpath)
        .map_err(|e| format!("cannot read fixture json {}: {e}", jpath.display()))?;
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| format!("cannot parse fixture json {}: {e}", jpath.display()))?;
    let ts_ms = v["ts_ms"].as_f64().unwrap_or(71.0);
    let face = v["faces"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or_else(|| format!("fixture {} has no faces[0]", jpath.display()))?;
    let landmarks: Vec<[f64; 3]> = face["landmarks"]
        .as_array()
        .ok_or_else(|| format!("fixture {} lacks landmarks", jpath.display()))?
        .iter()
        .map(|p| {
            [
                p["x"].as_f64().unwrap_or(0.0),
                p["y"].as_f64().unwrap_or(0.0),
                p["z"].as_f64().unwrap_or(0.0),
            ]
        })
        .collect();
    let embedding: Vec<f64> = face["embedding"]
        .as_array()
        .ok_or_else(|| format!("fixture {} lacks embedding", jpath.display()))?
        .iter()
        .map(|x| x.as_f64().unwrap_or(0.0))
        .collect();
    let pad: Vec<f64> = face["pad_softmax"]
        .as_array()
        .ok_or_else(|| format!("fixture {} lacks pad_softmax", jpath.display()))?
        .iter()
        .map(|x| x.as_f64().unwrap_or(0.0))
        .collect();
    if pad.len() != 3 {
        return Err(format!(
            "fixture {} pad_softmax has {} entries",
            jpath.display(),
            pad.len()
        ));
    }
    Ok(Fixture {
        raw,
        ts_ms,
        landmarks,
        embedding,
        pad_softmax: [pad[0], pad[1], pad[2]],
    })
}

fn temp_db_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("aim_{tag}_{}_{nanos}.json", std::process::id()))
}

/// Removes the temporary identity DB on drop.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn make_session(
    model: PathBuf,
    db: &TempFile,
    terminal_live: bool,
    workers: bool,
) -> Result<Session, String> {
    let preset = Preset::Fortress;
    let mut sc = SessionConfig::for_preset(preset);
    sc.cfg.terminal_live = terminal_live;
    sc.model_path = Some(model);
    sc.identities_path = Some(db.0.clone());
    sc.logger_dir = std::env::temp_dir().join("aim_replay_logs");
    sc.pending_enroll = None;
    // bench / selftest measure the detect+track critical path; replay parity keeps workers on
    sc.enable_arcface = workers;
    sc.enable_pad = workers;
    Session::new(sc).map_err(|e| format!("session: {e}"))
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::NAN;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), *y);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        f64::NAN
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

struct ReplayMetrics {
    faces: usize,
    tracks: usize,
    landmarks_count: usize,
    landmarks_mean_px: f64,
    pad_softmax: [f64; 3],
    pad_expected: [f64; 3],
    pad_max_abs_diff: f64,
    identity_label: String,
    identity_match_conf: f64,
    identity_cosine: f64,
    embedding_len: usize,
    flushed: bool,
    pitch: f64,
    yaw: f64,
    roll: f64,
}

fn replay_metrics(
    fixture: &Fixture,
    model: PathBuf,
    db: &TempFile,
) -> Result<ReplayMetrics, String> {
    if fixture.embedding.len() != 512 {
        return Err(format!(
            "fixture embedding has {} entries, expected 512",
            fixture.embedding.len()
        ));
    }
    let frame: Arc<Bgr> = Arc::new(
        Image::<3>::from_vec(FIXTURE_W as usize, FIXTURE_H as usize, fixture.raw.clone())
            .map_err(|e| format!("fixture frame: {e}"))?,
    );
    let mut sess = make_session(model, db, false, true)?;
    let emb32: Vec<f32> = fixture.embedding.iter().map(|&x| x as f32).collect();
    let _ = sess.id_db.add_or_merge(Some(&emb32), "fixture");

    let now = fixture.ts_ms / 1000.0;
    let dets = sess
        .detect(frame.as_ref(), now)
        .map_err(|e| format!("detect: {e}"))?;
    let faces = dets.len();
    let dets = sess.associate(dets, now);
    let (w, h) = (f64::from(FIXTURE_W), f64::from(FIXTURE_H));
    for d in &dets {
        let _ = sess.update_track(d, &frame, now, w, h);
    }
    let flushed = sess.flush_workers(Duration::from_secs(20));
    let Some(tr) = sess.tracks.first() else {
        return Err("replay produced no track".to_owned());
    };

    let landmarks_mean_px = match &tr.lm {
        Some(lm) => {
            let lms = lm.as_slice();
            let n = lms.len().min(fixture.landmarks.len());
            if n == 0 {
                f64::NAN
            } else {
                let sum: f64 = (0..n)
                    .map(|i| {
                        let dx = (f64::from(lms[i].x) - fixture.landmarks[i][0]) * w;
                        let dy = (f64::from(lms[i].y) - fixture.landmarks[i][1]) * h;
                        dx.hypot(dy)
                    })
                    .sum();
                sum / n as f64
            }
        }
        None => f64::NAN,
    };
    let pad_softmax = [
        tr.spoof.neural_live,
        tr.spoof.neural_print,
        tr.spoof.neural_replay,
    ];
    let pad_max_abs_diff = (0..3)
        .map(|i| (pad_softmax[i] - fixture.pad_softmax[i]).abs())
        .fold(0.0f64, f64::max);
    let embedding_len = tr.embedding.as_ref().map_or(0, Vec::len);
    let identity_cosine = match tr.embedding.as_deref() {
        Some(emb) => cosine(emb, &fixture.embedding),
        None => f64::NAN,
    };
    Ok(ReplayMetrics {
        faces,
        tracks: sess.tracks.len(),
        landmarks_count: fixture.landmarks.len(),
        landmarks_mean_px,
        pad_softmax,
        pad_expected: fixture.pad_softmax,
        pad_max_abs_diff,
        identity_label: tr.identity_label.clone().unwrap_or_default(),
        identity_match_conf: tr.match_conf,
        identity_cosine,
        embedding_len,
        flushed,
        pitch: tr.pitch,
        yaw: tr.yaw,
        roll: tr.roll,
    })
}

/// `aim replay <fixture.bgr.gz> [--json]`.
pub fn run_replay(fixture_path: &Path, json_out: bool) -> i32 {
    match replay_inner(fixture_path, json_out) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[replay] {e}");
            1
        }
    }
}

fn replay_inner(fixture_path: &Path, json_out: bool) -> Result<(), String> {
    let fixture = load_fixture(fixture_path)?;
    let model = aim_mp::find_model().map_err(|e| format!("model: {e}"))?;
    let db = TempFile(temp_db_path("replay"));
    let m = replay_metrics(&fixture, model, &db)?;
    if json_out {
        let out = json!({
            "fixture": fixture_path.display().to_string(),
            "preset": "FORTRESS",
            "faces": m.faces,
            "tracks": m.tracks,
            "landmarks_count": m.landmarks_count,
            "landmarks_mean_px": m.landmarks_mean_px,
            "pad_softmax": m.pad_softmax,
            "pad_expected": m.pad_expected,
            "pad_max_abs_diff": m.pad_max_abs_diff,
            "identity_label": m.identity_label,
            "identity_match_conf": m.identity_match_conf,
            "identity_cosine": m.identity_cosine,
            "embedding_len": m.embedding_len,
            "flushed": m.flushed,
            "head_pose": {"pitch": m.pitch, "yaw": m.yaw, "roll": m.roll},
        });
        let text = serde_json::to_string(&out).map_err(|e| format!("json: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "[replay] {} faces={} tracks={} landmarks_mean={:.4}px",
            fixture_path.display(),
            m.faces,
            m.tracks,
            m.landmarks_mean_px
        );
        println!(
            "[replay] pad_softmax=[{:.6}, {:.6}, {:.6}] expected=[{:.6}, {:.6}, {:.6}] max_diff={:.6}",
            m.pad_softmax[0],
            m.pad_softmax[1],
            m.pad_softmax[2],
            m.pad_expected[0],
            m.pad_expected[1],
            m.pad_expected[2],
            m.pad_max_abs_diff
        );
        println!(
            "[replay] identity label={:?} match_conf={:.6} cosine={:.6} emb_len={} flushed={}",
            m.identity_label, m.identity_match_conf, m.identity_cosine, m.embedding_len, m.flushed
        );
        println!(
            "[replay] pose pitch={:+.2} yaw={:+.2} roll={:+.2}",
            m.pitch, m.yaw, m.roll
        );
    }
    Ok(())
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (q * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

fn p50_p95(mut values: Vec<f64>) -> (f64, f64) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (percentile(&values, 0.50), percentile(&values, 0.95))
}

fn vm_hwm() -> Option<(String, String)> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let mut parts = rest.split_whitespace();
            let value = parts.next()?.to_owned();
            let unit = parts.next().unwrap_or("kB").to_owned();
            return Some((value, unit));
        }
    }
    None
}

fn default_fixture() -> PathBuf {
    let local = PathBuf::from("fixtures/f00.bgr.gz");
    if local.is_file() {
        return local;
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
        .join("f00.bgr.gz")
}

/// `aim bench-replay [--frames N]`.
pub fn run_bench(frames: usize) -> i32 {
    match bench_inner(frames.max(1)) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[bench] {e}");
            1
        }
    }
}

fn bench_inner(frames: usize) -> Result<(), String> {
    let path = default_fixture();
    let raw = load_bgr_gz(&path)?;
    let model = aim_mp::find_model().map_err(|e| format!("model: {e}"))?;
    let db = TempFile(temp_db_path("bench"));
    let bench_workers = std::env::var_os("AIM_BENCH_WORKERS").is_some();
    let mut sess = make_session(model, &db, false, bench_workers)?;
    let frame: Arc<Bgr> = Arc::new(
        Image::<3>::from_vec(FIXTURE_W as usize, FIXTURE_H as usize, raw)
            .map_err(|e| format!("fixture frame: {e}"))?,
    );
    let (w, h) = (f64::from(FIXTURE_W), f64::from(FIXTURE_H));
    let base_now = 0.071;

    let mut dets = Vec::with_capacity(4);
    // Warm up ONNX workers and landmarker state; not measured.
    for i in 0..5_u64 {
        let now = base_now + i as f64 / 30.0;
        sess.frame_idx += 1;
        sess.detect_into(frame.as_ref(), now, &mut dets)
            .map_err(|e| format!("detect: {e}"))?;
        sess.associate_in_place(&mut dets, now);
        for d in &dets {
            let _ = sess.update_track(d, &frame, now, w, h);
        }
        sess.drain_workers();
    }

    let mut detect_ms = Vec::with_capacity(frames);
    let mut track_ms = Vec::with_capacity(frames);
    let mut total_ms = Vec::with_capacity(frames);
    let wall = Instant::now();
    for i in 0..frames as u64 {
        let now = base_now + (i + 5) as f64 / 30.0;
        sess.frame_idx += 1;
        let t0 = Instant::now();
        sess.detect_into(frame.as_ref(), now, &mut dets)
            .map_err(|e| format!("detect: {e}"))?;
        let d_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        sess.associate_in_place(&mut dets, now);
        for d in &dets {
            let _ = sess.update_track(d, &frame, now, w, h);
        }
        sess.drain_workers();
        let tr_ms = t1.elapsed().as_secs_f64() * 1000.0;
        detect_ms.push(d_ms);
        track_ms.push(tr_ms);
        total_ms.push(d_ms + tr_ms);
    }
    let wall_s = wall.elapsed().as_secs_f64().max(1e-9);
    let flushed = sess.flush_workers(Duration::from_secs(20));
    let (dp50, dp95) = p50_p95(detect_ms);
    let (tp50, tp95) = p50_p95(track_ms);
    let (fp50, fp95) = p50_p95(total_ms);
    println!(
        "[bench] fixture={} frames={frames} preset={} tracks={} flushed={flushed}",
        path.display(),
        sess.preset.name(),
        sess.tracks.len()
    );
    println!("[bench] detect p50={dp50:.2}ms p95={dp95:.2}ms");
    println!("[bench] track  p50={tp50:.2}ms p95={tp95:.2}ms");
    println!("[bench] total  p50={fp50:.2}ms p95={fp95:.2}ms");
    println!(
        "[bench] FPS={:.1} ({frames} frames in {:.3}s)",
        frames as f64 / wall_s,
        wall_s
    );
    match vm_hwm() {
        Some((value, unit)) => println!("[bench] VmHWM={value} {unit}"),
        None => println!("[bench] VmHWM=n/a"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_json_maps_fixture_name() {
        assert_eq!(
            companion_json(Path::new("fixtures/f00.bgr.gz")),
            PathBuf::from("fixtures/f00.json")
        );
    }

    #[test]
    fn percentiles_use_nearest_rank() {
        let mut v: Vec<f64> = (1..=100).map(f64::from).collect();
        v.sort_by(|a, b| a.partial_cmp(b).expect("cmp"));
        assert_eq!(percentile(&v, 0.50), 50.0);
        assert_eq!(percentile(&v, 0.95), 95.0);
        assert_eq!(percentile(&[], 0.5), 0.0);
    }

    #[test]
    fn replay_fixture_parity() {
        let path = default_fixture();
        if !path.is_file() {
            eprintln!("skip: fixture {} missing", path.display());
            return;
        }
        let Ok(model) = aim_mp::find_model() else {
            eprintln!("skip: face_landmarker.task model not found");
            return;
        };
        let fixture = load_fixture(&path).expect("load fixture");
        let db = TempFile(temp_db_path("test"));
        let Ok(m) = replay_metrics(&fixture, model, &db) else {
            eprintln!("skip: runtime unavailable (ORT/MediaPipe)");
            return;
        };
        assert!(m.flushed, "identity/PAD workers did not flush");
        assert_eq!(m.tracks, 1, "expected one tracked face");
        assert!(
            m.landmarks_mean_px <= 0.5,
            "landmarks mean error {:.4} px > 0.5",
            m.landmarks_mean_px
        );
        assert!(
            m.pad_max_abs_diff <= 0.02,
            "pad max diff {:.6} > 0.02",
            m.pad_max_abs_diff
        );
        assert!(
            m.identity_cosine >= 0.999,
            "identity cosine {:.6} < 0.999",
            m.identity_cosine
        );
    }
}
