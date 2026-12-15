//! `Session` port of `/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py`
//! lines 1307-1704: detect / associate / update_track / update_identity / enroll /
//! handle_key / snapshot / terminal_log / auto-downgrade.
//!
//! Threading: [`Session::detect`] is synchronous (run it on the tracking thread that
//! owns the MediaPipe `FaceLandmarker`); ArcFace (`aim-id` worker) and neural PAD
//! (`aim-id-pad` thread local to this module) run on their own worker threads via
//! non-blocking latest-wins queues, so the detect path never waits on ONNX.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static PROF_N: [std::sync::atomic::AtomicU64; 10] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static PROF_NS: [std::sync::atomic::AtomicU64; 10] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AIM_PROFILE").is_some())
}
fn prof_add(i: usize, t: Instant) {
    if prof_on() {
        PROF_N[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PROF_NS[i].fetch_add(
            t.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}
fn prof_dump() {
    if !prof_on() {
        return;
    }
    let names = [
        "resize",
        "rgb_mp",
        "ffi",
        "face_conv",
        "fg_roi",
        "boundary",
        "moire",
        "xl_incl_border",
        "rppg",
        "spoof",
    ];
    for (i, name) in names.iter().enumerate() {
        let n = PROF_N[i].load(std::sync::atomic::Ordering::Relaxed).max(1);
        let ns = PROF_NS[i].load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "[prof] {name}: {:.3} ms/call (n={n})",
            ns as f64 / n as f64 / 1e6
        );
    }
}

use aim_core::thresholds::{AUTO_DG_DEADLINE_S, AUTO_DG_FPS};
use aim_core::{Cfg, LandmarkSet, Preset, QualityManager};
use aim_hud::{FrameSnapshot, HudEvent, HudState, Overlays, TrackView};
use aim_id::{EmbedRequest, EmbedResult, FaceEmbedderWorker, IdentityDB, PADNeural};
use aim_live::{
    boundary_sharpness_with, depth_consistency, detect_screen_quad, expression_scores_fixed,
    face_gray_roi_with, face_sig_fixed, moire_score_with, ChallengeTrack, LivenessChallenge,
    SpoofInput, ACTIONS,
};
use aim_mp::{FaceLandmarker, FaceLandmarkerOptions, MpImage, RunningMode};
use aim_vision::{euler_from_matrix, luma, Bgr, Gray, Mat3};

use crate::track::{reset_track_ids, FaceTrack, FOREHEAD_IDX};

/// Verbatim v8 CSV header.
pub const CSV_HEADER: &str = "t,track_id,identity,trust,pitch,yaw,roll,speed,perclos,expression,focus,blink,yawn,drowsy,pad,hard_pad,reasons,bpm,rppg_q,moire,tremor,pad_live,pad_print,pad_replay";

/// Errors surfaced by [`Session`] construction and preset rebuilds.
#[derive(Debug)]
pub enum AimAppError {
    /// MediaPipe wrapper failed.
    Mp(String),
    /// Identity / ONNX Runtime failed.
    Id(String),
    /// Filesystem failure.
    Io(String),
    /// Invalid input.
    Invalid(String),
}

impl fmt::Display for AimAppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AimAppError::Mp(m) => write!(f, "aim-mp: {m}"),
            AimAppError::Id(m) => write!(f, "aim-id: {m}"),
            AimAppError::Io(m) => write!(f, "io: {m}"),
            AimAppError::Invalid(m) => write!(f, "invalid: {m}"),
        }
    }
}

impl std::error::Error for AimAppError {}

impl From<aim_mp::MpError> for AimAppError {
    fn from(e: aim_mp::MpError) -> Self {
        AimAppError::Mp(e.to_string())
    }
}

impl From<aim_id::IdError> for AimAppError {
    fn from(e: aim_id::IdError) -> Self {
        AimAppError::Id(e.to_string())
    }
}

impl From<std::io::Error> for AimAppError {
    fn from(e: std::io::Error) -> Self {
        AimAppError::Io(e.to_string())
    }
}

/// One detected face before association (v8 `dets[i]` dict).
#[derive(Clone, Debug)]
pub struct Detection {
    /// Forehead reference point `[x_px, y_px, z_px]` (mean over [`FOREHEAD_IDX`]).
    pub forehead: [f64; 3],
    /// Raw forehead landmark `[x_px, y_px, z_px]` (cfg.forehead index).
    pub fraw: [f64; 3],
    /// Face width in pixels (`ptp(x) * w`).
    pub fw: f64,
    /// Normalized face shape signature (45 values).
    pub sig: [f64; 45],
    /// Raw Euler angles `(pitch, yaw, roll)` in degrees.
    pub angles: (f64, f64, f64),
    /// Raw blendshape values indexed by model order.
    pub bd: [f64; 52],
    /// Whether blendshape values were present on this frame.
    pub bd_present: bool,
    /// Slot into the session 64x64 face-gray pool, when requested.
    pub fg_slot: Option<u8>,
    /// Face ROI box `(x0, y0, x1, y1)` in source pixels.
    pub roi_box: Option<(i32, i32, i32, i32)>,
    /// Depth consistency metric.
    pub depth: f64,
    /// Boundary sharpness metric.
    pub sharp: f64,
    /// Moire score.
    pub moire: f64,
    /// 478 landmarks (shared with the identity worker).
    pub lm: Arc<LandmarkSet>,
    /// 478 normalized `[x, y, z]` landmarks.
    pub lm_xyz: [[f64; 3]; 478],
    /// Associated track id, set by [`Session::associate`].
    pub track_id: Option<u32>,
}

fn area_taps(src_n: usize, dst_n: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = src_n as f64 / dst_n as f64;
    let mut out = Vec::with_capacity(dst_n);
    for d in 0..dst_n {
        let start = d as f64 * scale;
        let end = (d + 1) as f64 * scale;
        let mut taps = Vec::with_capacity(scale.ceil() as usize + 1);
        let first = start.floor() as isize;
        let last = end.ceil() as isize;
        for i in first..last {
            let lo = (i as f64).max(start);
            let hi = ((i + 1) as f64).min(end);
            if hi > lo && i >= 0 && (i as usize) < src_n {
                taps.push((i as usize, (hi - lo) / scale));
            }
        }
        out.push(taps);
    }
    out
}

fn round_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

#[derive(Debug, Default)]
struct ResizePlan {
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    xt: Vec<Vec<(usize, f64)>>,
    yt: Vec<Vec<(usize, f64)>>,
    mid: Vec<f64>,
}

impl ResizePlan {
    fn ensure(&mut self, sw: usize, sh: usize, dw: usize, dh: usize) {
        if self.sw == sw && self.sh == sh && self.dw == dw && self.dh == dh {
            return;
        }
        self.xt = area_taps(sw, dw);
        self.yt = area_taps(sh, dh);
        self.mid.resize(dw * sh * 3, 0.0);
        self.sw = sw;
        self.sh = sh;
        self.dw = dw;
        self.dh = dh;
    }

    fn resize_into(&mut self, src: &Bgr, dst: &mut Bgr) {
        let sw = self.sw;
        let sh = self.sh;
        let dw = self.dw;
        let data = src.as_slice();
        let out = dst.as_mut_slice();
        if sw == dw * 2 && sh == self.dh * 2 {
            let mid = &mut self.mid;
            for y in 0..sh {
                let row = y * sw * 3;
                for dx in 0..dw {
                    let b0 = row + dx * 6;
                    let mut acc = [0.0f64; 3];
                    for c in 0..3 {
                        acc[c] += f64::from(data[b0 + c]) * 0.5;
                        acc[c] += f64::from(data[b0 + 3 + c]) * 0.5;
                    }
                    let base = (y * dw + dx) * 3;
                    mid[base..base + 3].copy_from_slice(&acc);
                }
            }
            for dy in 0..self.dh {
                let y0 = dy * 2 * dw * 3;
                let y1 = (dy * 2 + 1) * dw * 3;
                for dx in 0..dw {
                    let a = y0 + dx * 3;
                    let b = y1 + dx * 3;
                    let mut acc = [0.0f64; 3];
                    for c in 0..3 {
                        acc[c] += mid[a + c] * 0.5;
                        acc[c] += mid[b + c] * 0.5;
                    }
                    let base = (dy * dw + dx) * 3;
                    for c in 0..3 {
                        out[base + c] = round_u8(acc[c]);
                    }
                }
            }
            return;
        }
        self.mid.fill(0.0);
        for y in 0..sh {
            for (dx, tap) in self.xt.iter().enumerate() {
                let mut acc = [0.0f64; 3];
                for &(sx, weight) in tap {
                    let base = (y * sw + sx) * 3;
                    let px = &data[base..base + 3];
                    for c in 0..3 {
                        acc[c] += f64::from(px[c]) * weight;
                    }
                }
                let base = (y * dw + dx) * 3;
                self.mid[base..base + 3].copy_from_slice(&acc);
            }
        }
        for (dy, tap) in self.yt.iter().enumerate() {
            for dx in 0..dw {
                let mut acc = [0.0f64; 3];
                for &(sy, weight) in tap {
                    let base = (sy * dw + dx) * 3;
                    for c in 0..3 {
                        acc[c] += self.mid[base + c] * weight;
                    }
                }
                let base = (dy * dw + dx) * 3;
                for c in 0..3 {
                    out[base + c] = round_u8(acc[c]);
                }
            }
        }
    }
}

struct DetectScratch {
    plan: ResizePlan,
    small: Bgr,
    rgb: Vec<u8>,
    fgf: Option<Gray>,
    lm_pool: Vec<Arc<LandmarkSet>>,
    fg_pool: Vec<Gray>,
    fg_scratch: aim_live::FaceRoiScratch,
    moire: aim_live::MoireScratch,
    boundary: aim_live::BoundaryScratch,
    lmxy: Vec<[f64; 2]>,
}

impl DetectScratch {
    fn new(cfg: &Cfg) -> Self {
        let pw = (cfg.proc_w as usize).max(1);
        let ph = (cfg.proc_h as usize).max(1);
        Self {
            plan: ResizePlan::default(),
            small: Bgr::new(pw, ph),
            rgb: vec![0u8; pw * ph * 3],
            fgf: None,
            lm_pool: (0..16).map(|_| Arc::new(LandmarkSet::new())).collect(),
            fg_pool: (0..5).map(|_| Gray::new(64, 64)).collect(),
            fg_scratch: aim_live::FaceRoiScratch::new(),
            moire: aim_live::MoireScratch::new(),
            boundary: aim_live::BoundaryScratch::new(),
            lmxy: vec![[0.0f64; 2]; 478],
        }
    }
}

/// v8 camelCase blendshape names in model index order.
const CAMEL_NAMES: [&str; 52] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
];

/// One entry of the v8 `_draw_queue` (`pred`, pinned `cx/cy`, track).
#[derive(Clone, Debug)]
pub struct DrawItem {
    /// Track id.
    pub track_id: u32,
    /// Lead prediction `(x, y)` in capture pixels.
    pub pred: (f64, f64),
    /// Pinned marker x in capture pixels.
    pub cx: f64,
    /// Pinned marker y in capture pixels.
    pub cy: f64,
}

/// Result of [`Session::update_track`].
#[derive(Clone, Copy, Debug)]
pub struct TrackStep {
    /// Lead prediction `(x, y)`.
    pub pred: (f64, f64),
    /// Pinned marker x.
    pub cx: f64,
    /// Pinned marker y.
    pub cy: f64,
}

/// Result of one [`Session::process_frame`] call.
#[derive(Clone, Copy, Debug)]
pub struct ProcessResult {
    /// Instantaneous FPS for this frame.
    pub raw_fps: f64,
    /// Monotonic frame counter (v8 `frame_idx`).
    pub frame_idx: u64,
    /// Tracks alive after expiry.
    pub tracks: usize,
    /// True when auto-downgrade triggered on this frame.
    pub auto_downgraded: bool,
}

/// Construction options for [`Session`].
#[derive(Clone, Debug)]
pub struct SessionConfig {
    /// Effective configuration (`Cfg::for_preset(preset)` plus overrides).
    pub cfg: Cfg,
    /// Preset name (used for auto-downgrade and HUD).
    pub preset: Preset,
    /// Explicit `face_landmarker.task` path; `None` uses `aim-mp` discovery.
    pub model_path: Option<PathBuf>,
    /// Explicit identity DB path; `None` uses `AIM_IDENTITIES_DB` / `~/.aim_identities.json`.
    pub identities_path: Option<PathBuf>,
    /// Directory for CSV logs (created on `L` / `start`).
    pub logger_dir: PathBuf,
    /// Allow spawning the ArcFace worker (still gated by `cfg.use_arcface`).
    pub enable_arcface: bool,
    /// Allow spawning the PAD worker (still gated by `cfg.use_neural_pad`).
    pub enable_pad: bool,
    /// Optional label for `--enroll`; consumed on the first tracked embedding.
    pub pending_enroll: Option<String>,
}

impl SessionConfig {
    /// v8 defaults for a preset: model discovery, default DB path, `./logs`.
    #[must_use]
    pub fn for_preset(preset: Preset) -> Self {
        Self {
            cfg: Cfg::for_preset(preset),
            preset,
            model_path: None,
            identities_path: None,
            logger_dir: PathBuf::from("logs"),
            enable_arcface: true,
            enable_pad: true,
            pending_enroll: None,
        }
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::for_preset(Preset::Fortress)
    }
}

/// `Session` — one run: detection pipeline, tracks, identity, keys, snapshot, log.
pub struct Session {
    /// Current configuration (updated by preset switches).
    pub cfg: Cfg,
    /// Current preset.
    pub preset: Preset,
    /// Landmarker model path (kept for preset rebuilds).
    pub model_path: PathBuf,
    landmarker: FaceLandmarker,
    /// Identity database.
    pub id_db: IdentityDB,
    /// Live tracks.
    pub tracks: Vec<FaceTrack>,
    /// CSV telemetry writer.
    pub logger: CsvLogger,
    /// Active liveness challenge scheduler.
    pub live: LivenessChallenge,
    /// FPS-EMA quality controller.
    pub qm: QualityManager,
    /// Latest screen quad in source pixels.
    pub screen_quad: Option<Vec<[i32; 2]>>,
    /// Last five screen-quad presence flags.
    pub screen_hist: VecDeque<u8>,
    /// Frame counter (incremented at the start of each processed frame).
    pub frame_idx: u64,
    /// Last MediaPipe video timestamp in ms.
    pub last_ts: i64,
    /// Session time origin (caller's `now` is relative to this; default 0.0).
    pub t0: f64,
    /// Timestamp of the previous frame.
    pub prev_tick_t: f64,
    /// Raw FPS of the last processed frame.
    pub last_raw_fps: f64,
    /// Timestamp of the last processed frame.
    pub last_now: f64,
    /// Auto-downgrade already performed.
    pub auto_dg_done: bool,
    /// Timestamp after which auto-downgrade may trigger (v8 `t0+8.0`).
    pub auto_dg_deadline: f64,
    /// HUD overlay toggles (v8 `H / A / T / D / M / I / P`).
    pub show_hud: bool,
    /// Aim crosshair toggle.
    pub do_aim: bool,
    /// Trail + prediction marker toggle.
    pub show_extras: bool,
    /// Debug overlay toggle.
    pub show_dbg: bool,
    /// 3-D mesh toggle.
    pub show_mesh: bool,
    /// Identity label toggle.
    pub show_identity: bool,
    /// PAD overlay toggle.
    pub show_pad: bool,
    /// Marker lead toggle (v8 `PinnedMarker.lead_on`).
    pub lead_on: bool,
    /// Help overlay deadline (seconds).
    pub help_until: f64,
    /// Help overlay deadline as an `Instant` for `HudState`.
    pub help_until_instant: Option<Instant>,
    /// Calibration requested for the next frame.
    pub calibrate_pending: bool,
    /// Freeze HUD stats.
    pub freeze_stats: bool,
    /// Pending `--enroll` label.
    pub pending_enroll: Option<String>,
    /// Last processed frame.
    pub last_frame: Option<Arc<Bgr>>,
    /// Per-frame draw queue (one item per updated track).
    pub draw_queue: Vec<DrawItem>,
    tick_started: bool,
    det_scratch: DetectScratch,
    det_buf: Vec<Detection>,
    identity_worker: Option<FaceEmbedderWorker>,
    identity_queue: VecDeque<IdentityJob>,
    identity_in_flight: Option<(u64, u32)>,
    identity_seq: u64,
    pad_worker: Option<PadWorker>,
    pad_queue: VecDeque<PadJob>,
    pad_in_flight: Option<(u64, u32)>,
    pad_seq: u64,
}

struct IdentityJob {
    track_id: u32,
    frame: Arc<Bgr>,
    lm: Arc<LandmarkSet>,
    w: f32,
    h: f32,
}

struct PadJob {
    track_id: u32,
    frame: Arc<Bgr>,
    lm: Arc<LandmarkSet>,
    w: f32,
    h: f32,
}

impl Session {
    /// Build a session: landmarker + warmup, identity DB, workers, logger.
    ///
    /// # Errors
    /// If the landmarker/model/library cannot be loaded.
    pub fn new(config: SessionConfig) -> Result<Self, AimAppError> {
        let cfg = config.cfg;
        let model_path = match config.model_path {
            Some(p) => p,
            None => aim_mp::find_model()?,
        };
        let mut landmarker = build_landmarker(&cfg, &model_path)?;
        warmup(&mut landmarker, &cfg)?;

        let identity_worker = if cfg.use_arcface && config.enable_arcface {
            match FaceEmbedderWorker::spawn_default() {
                Ok(w) => Some(w),
                Err(e) => {
                    println!("[id] arcface off: {e}");
                    None
                }
            }
        } else {
            None
        };
        let pad_worker = if cfg.use_neural_pad && config.enable_pad {
            match PADNeural::from_default_path() {
                Ok(neural) => Some(PadWorker::spawn_neural(neural)),
                Err(e) => {
                    println!("[pad] neural off: {e}");
                    None
                }
            }
        } else {
            None
        };
        let id_db = match config.identities_path {
            Some(p) => IdentityDB::new(p),
            None => IdentityDB::open_default(),
        };
        let mut live = LivenessChallenge::new();
        live.interval = f64::from(cfg.challenge_interval);
        live.timeout = f64::from(cfg.challenge_timeout);
        Ok(Self {
            cfg,
            preset: config.preset,
            model_path,
            landmarker,
            id_db,
            tracks: Vec::new(),
            logger: CsvLogger::new(config.logger_dir),
            live,
            qm: QualityManager::for_preset(config.preset),
            screen_quad: None,
            screen_hist: VecDeque::with_capacity(5),
            frame_idx: 0,
            last_ts: 70,
            t0: 0.0,
            prev_tick_t: 0.0,
            last_raw_fps: 0.0,
            last_now: 0.0,
            auto_dg_done: false,
            auto_dg_deadline: f64::from(AUTO_DG_DEADLINE_S),
            show_hud: true,
            do_aim: true,
            show_extras: false,
            show_dbg: false,
            show_mesh: false,
            show_identity: true,
            show_pad: true,
            lead_on: true,
            help_until: 0.0,
            help_until_instant: None,
            calibrate_pending: false,
            freeze_stats: false,
            pending_enroll: config.pending_enroll,
            last_frame: None,
            draw_queue: Vec::new(),
            tick_started: false,
            det_scratch: DetectScratch::new(&cfg),
            det_buf: Vec::with_capacity(cfg.num_faces as usize),
            identity_worker,
            identity_queue: VecDeque::new(),
            identity_in_flight: None,
            identity_seq: 0,
            pad_worker,
            pad_queue: VecDeque::new(),
            pad_in_flight: None,
            pad_seq: 0,
        })
    }

    /// Rebuild the MediaPipe landmarker after a config change (v8 `rebuild`).
    ///
    /// # Errors
    /// If the landmarker cannot be recreated or warmed up.
    pub fn rebuild(&mut self) -> Result<(), AimAppError> {
        let mut lm = build_landmarker(&self.cfg, &self.model_path)?;
        warmup(&mut lm, &self.cfg)?;
        self.landmarker = lm;
        self.det_scratch = DetectScratch::new(&self.cfg);
        Ok(())
    }

    /// Switch preset, print v8 lines and rebuild the landmarker.
    ///
    /// # Errors
    /// If the rebuild fails (the new preset stays selected, like v8).
    pub fn switch_preset(&mut self, preset: Preset) -> Result<bool, AimAppError> {
        if preset == self.preset {
            return Ok(false);
        }
        println!("[preset] {} - rebuild...", preset.name());
        self.preset = preset;
        self.cfg.apply_preset(preset);
        self.rebuild()?;
        println!("[preset] ready");
        Ok(true)
    }

    /// `true` when the ArcFace worker is running.
    #[must_use]
    pub fn identity_active(&self) -> bool {
        self.identity_worker.is_some()
    }

    /// `true` when the PAD worker is running.
    #[must_use]
    pub fn pad_active(&self) -> bool {
        self.pad_worker.is_some()
    }

    /// Number of identities stored in the DB.
    #[must_use]
    pub fn identities_len(&self) -> usize {
        self.id_db.list_all().len()
    }

    /// Last processed frame, if any.
    #[must_use]
    pub fn last_frame(&self) -> Option<&Arc<Bgr>> {
        self.last_frame.as_ref()
    }

    pub fn detect(&mut self, frame: &Bgr, now: f64) -> Result<Vec<Detection>, AimAppError> {
        let mut out = Vec::with_capacity(self.cfg.num_faces as usize);
        self.detect_into(frame, now, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation steady-state [`Self::detect`] writing into a reused buffer.
    ///
    /// # Errors
    /// If the MediaPipe video call fails.
    pub fn detect_into(
        &mut self,
        frame: &Bgr,
        now: f64,
        out: &mut Vec<Detection>,
    ) -> Result<(), AimAppError> {
        out.clear();
        let wf = frame.width() as f64;
        let hf = frame.height() as f64;
        if wf == 0.0 || hf == 0.0 {
            return Ok(());
        }
        let pw = self.cfg.proc_w as usize;
        let ph = self.cfg.proc_h as usize;
        if self.det_scratch.small.width() != pw || self.det_scratch.small.height() != ph {
            self.det_scratch = DetectScratch::new(&self.cfg);
        }
        let _pt = Instant::now();
        {
            let ds = &mut self.det_scratch;
            ds.plan.ensure(frame.width(), frame.height(), pw, ph);
            ds.plan.resize_into(frame, &mut ds.small);
        }
        prof_add(0, _pt);
        let _pt = Instant::now();
        {
            let ds = &mut self.det_scratch;
            let sm = ds.small.as_slice();
            let n = sm.len() / 3;
            for i in 0..n {
                let b = sm[i * 3];
                let g = sm[i * 3 + 1];
                let r = sm[i * 3 + 2];
                ds.rgb[i * 3] = r;
                ds.rgb[i * 3 + 1] = g;
                ds.rgb[i * 3 + 2] = b;
            }
        }
        prof_add(1, _pt);
        let api = aim_mp::api()?;
        let ts_ms = (((now - self.t0) * 1000.0) as i64).max(self.last_ts + 1);
        self.last_ts = ts_ms;
        let cfg = self.cfg;
        let qm_every4 = self.qm.every(4);
        if cfg.use_boundary {
            let fw = frame.width();
            let fh = frame.height();
            let need = match &self.det_scratch.fgf {
                Some(g) => g.width() != fw || g.height() != fh,
                None => true,
            };
            if need {
                self.det_scratch.fgf = Some(Gray::new(fw, fh));
            }
            let g = self.det_scratch.fgf.as_mut().expect("fgf initialized");
            let data = frame.as_slice();
            let dst = g.as_mut_slice();
            for i in 0..fw * fh {
                let b = data[i * 3];
                let gg = data[i * 3 + 1];
                let r = data[i * 3 + 2];
                dst[i] = luma(b, gg, r);
            }
        } else {
            self.det_scratch.fgf = None;
        }

        let fpw = pw as u32;
        let fph = ph as u32;
        let DetectScratch {
            rgb,
            fgf,
            lm_pool,
            fg_pool,
            fg_scratch,
            moire,
            boundary,
            lmxy,
            ..
        } = &mut self.det_scratch;
        let img = MpImage::from_rgb8(&api, rgb.as_slice(), fpw, fph)?;
        let _pt = Instant::now();
        let result = self.landmarker.detect_for_video(&img, ts_ms)?;
        prof_add(2, _pt);
        let _pt = Instant::now();
        let mut fg_used = 0usize;
        for face in result.faces() {
            if face.landmark_count < 468 {
                continue;
            }
            let mut lm_xyz = [[0.0f64; 3]; 478];
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for (k, l) in face.landmarks.as_slice().iter().take(478).enumerate() {
                let x = f64::from(l.x);
                lm_xyz[k] = [x, f64::from(l.y), f64::from(l.z)];
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
            }
            let fw = (max_x - min_x) * wf;
            if fw < 30.0 {
                continue;
            }
            let pt = |idx: usize| -> [f64; 3] {
                let p = lm_xyz[idx];
                [p[0] * wf, p[1] * hf, p[2] * wf]
            };
            let nose = pt(cfg.nose);
            let fraw = pt(cfg.forehead);
            let mut acc = [0.0f64; 3];
            for &idx in &FOREHEAD_IDX {
                let p = lm_xyz[idx];
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
            }
            let n = FOREHEAD_IDX.len() as f64;
            let forehead = [acc[0] / n * wf, acc[1] / n * hf, acc[2] / n * wf];

            let angles = if let Some(m) = face.matrix.as_ref() {
                let r: Mat3 = [
                    [
                        f64::from(m.rows[0][0]),
                        f64::from(m.rows[0][1]),
                        f64::from(m.rows[0][2]),
                    ],
                    [
                        f64::from(m.rows[1][0]),
                        f64::from(m.rows[1][1]),
                        f64::from(m.rows[1][2]),
                    ],
                    [
                        f64::from(m.rows[2][0]),
                        f64::from(m.rows[2][1]),
                        f64::from(m.rows[2][2]),
                    ],
                ];
                euler_from_matrix(&r)
            } else {
                let leye = pt(cfg.leye);
                let reye = pt(cfg.reye);
                let dx = reye[0] - leye[0];
                let dy = reye[1] - leye[1];
                let rr = dy.atan2(dx).to_degrees();
                let dl = ((nose[0] - leye[0]).powi(2) + (nose[1] - leye[1]).powi(2)).sqrt();
                let dr = ((nose[0] - reye[0]).powi(2) + (nose[1] - reye[1]).powi(2)).sqrt();
                let yr = if dl + dr > 1e-6 {
                    90.0 * (dr - dl) / (dl + dr)
                } else {
                    0.0
                };
                (0.0, yr, rr)
            };

            let mut bd = [0.0f64; 52];
            let mut bd_present = false;
            if cfg.use_blendshapes && !face.blendshapes.is_empty() {
                bd_present = true;
                for b in face.blendshapes.as_slice() {
                    let idx = b.index.max(0) as usize;
                    if idx < 52 {
                        bd[idx] = f64::from(b.score);
                    }
                }
            }

            let _pt = Instant::now();
            let mut fg_slot = None;
            let mut roi_box = None;
            if (cfg.use_texture || cfg.use_moire || cfg.use_rppg) && fg_used < fg_pool.len() {
                let slot = fg_used;
                if let Some(b) =
                    face_gray_roi_with(frame, &lm_xyz, wf, hf, 64, fg_scratch, &mut fg_pool[slot])
                {
                    fg_slot = Some(slot as u8);
                    roi_box = Some(b);
                    fg_used += 1;
                }
            }
            prof_add(4, _pt);
            let dep = if cfg.use_depth {
                depth_consistency(&lm_xyz, wf, hf)
            } else {
                0.0
            };
            let _pt = Instant::now();
            let shp = if cfg.use_boundary {
                if let Some(g) = fgf.as_ref() {
                    for (k, p) in lm_xyz.iter().enumerate() {
                        lmxy[k] = [p[0], p[1]];
                    }
                    boundary_sharpness_with(g, lmxy, wf, hf, boundary)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            prof_add(5, _pt);
            let _pt = Instant::now();
            let moi = if cfg.use_moire && qm_every4 {
                fg_slot.map_or(0.0, |s| moire_score_with(&fg_pool[s as usize], moire))
            } else {
                0.0
            };
            prof_add(6, _pt);
            let sig = face_sig_fixed(&lm_xyz);
            let mut lm_arc = None;
            for slot in lm_pool.iter_mut() {
                if let Some(m) = Arc::get_mut(slot) {
                    m.copy_from(face.landmarks.as_slice());
                    lm_arc = Some(Arc::clone(slot));
                    break;
                }
            }
            let lm = match lm_arc {
                Some(a) => a,
                None => {
                    let a = Arc::new(face.landmarks.clone());
                    lm_pool.push(Arc::clone(&a));
                    a
                }
            };
            out.push(Detection {
                forehead,
                fraw,
                fw,
                sig,
                angles,
                bd,
                bd_present,
                fg_slot,
                roi_box,
                depth: dep,
                sharp: shp,
                moire: moi,
                lm,
                lm_xyz,
                track_id: None,
            });
        }
        prof_add(3, _pt);
        Ok(())
    }

    /// v8 `associate`: greedy nearest-track matching using Kalman prediction and
    /// face signature distance, then create/reuse tracks up to `cfg.max_tracks`.
    pub fn associate(&mut self, mut dets: Vec<Detection>, now: f64) -> Vec<Detection> {
        self.associate_in_place(&mut dets, now);
        dets
    }

    /// Zero-allocation steady-state [`Self::associate`] mutating `dets` in place.
    pub fn associate_in_place(&mut self, dets: &mut Vec<Detection>, now: f64) {
        let mut cands = [(0.0f64, 0usize, 0usize); 256];
        let mut c_len = 0usize;
        for (j, d) in dets.iter().enumerate() {
            for (ti, tr) in self.tracks.iter().enumerate() {
                if tr.last_xy.is_none() {
                    continue;
                }
                let Some((px, py)) = tr.pred_xy(now) else {
                    continue;
                };
                let cs = match &tr.sig {
                    None => 0.0,
                    Some(sig) => {
                        let n = sig.len().min(d.sig.len());
                        if n == 0 {
                            0.0
                        } else {
                            let mean = sig[..n]
                                .iter()
                                .zip(d.sig[..n].iter())
                                .map(|(a, b)| (a - b).abs())
                                .sum::<f64>()
                                / n as f64;
                            1.5 * mean
                        }
                    }
                };
                let dist = ((px - d.forehead[0]).powi(2) + (py - d.forehead[1]).powi(2)).sqrt()
                    / d.fw.max(40.0)
                    + cs;
                if c_len < cands.len() {
                    cands[c_len] = (dist, j, ti);
                    c_len += 1;
                }
            }
        }
        for i in 1..c_len {
            let key = cands[i];
            let mut j = i;
            while j > 0
                && matches!(
                    key.0.partial_cmp(&cands[j - 1].0),
                    Some(std::cmp::Ordering::Less)
                )
            {
                cands[j] = cands[j - 1];
                j -= 1;
            }
            cands[j] = key;
        }
        let mut used_j = [false; 64];
        let mut used_t = [false; 64];
        for &(dist, j, ti) in &cands[..c_len] {
            if used_j[j] || used_t[ti] {
                continue;
            }
            let Some(tr) = self.tracks.get(ti) else {
                continue;
            };
            let thr = 1.0 + 1.5 * (now - tr.last_seen).clamp(0.0, 1.0);
            if dist > thr {
                continue;
            }
            used_j[j] = true;
            used_t[ti] = true;
            dets[j].track_id = Some(tr.id);
        }
        for d in dets.iter_mut() {
            if d.track_id.is_some() {
                continue;
            }
            let tid = if self.tracks.len() < self.cfg.max_tracks as usize {
                let mut tr = FaceTrack::new(&self.cfg, now);
                tr.marker.lead_on = self.lead_on;
                let id = tr.id;
                let idx = self.tracks.len();
                self.tracks.push(tr);
                if idx < used_t.len() {
                    used_t[idx] = true;
                }
                id
            } else {
                let mut free: Option<usize> = None;
                let mut free_seen = f64::INFINITY;
                for (ti, t) in self.tracks.iter().enumerate() {
                    if ti < used_t.len() && used_t[ti] {
                        continue;
                    }
                    if free.is_none() || t.last_seen < free_seen {
                        free = Some(ti);
                        free_seen = t.last_seen;
                    }
                }
                match free {
                    Some(ti) => {
                        self.tracks[ti].reset();
                        if ti < used_t.len() {
                            used_t[ti] = true;
                        }
                        self.tracks[ti].id
                    }
                    None => continue,
                }
            };
            d.track_id = Some(tid);
        }
        dets.retain(|d| d.track_id.is_some());
        for d in dets.iter_mut() {
            let tid = d.track_id.unwrap_or(0);
            if let Some(tr) = self.tracks.iter_mut().find(|t| t.id == tid) {
                tr.last_seen = now;
                tr.last_xy = Some((d.forehead[0], d.forehead[1]));
                match tr.sig.as_mut() {
                    None => tr.sig = Some(d.sig.to_vec()),
                    Some(s) => {
                        let n = s.len().min(d.sig.len());
                        for i in 0..n {
                            s[i] = 0.9 * s[i] + 0.1 * d.sig[i];
                        }
                        if s.len() > n {
                            s.truncate(n);
                        } else if s.len() < d.sig.len() {
                            s.extend_from_slice(&d.sig[s.len()..]);
                        }
                    }
                }
                tr.lm = Some(Arc::clone(&d.lm));
            }
        }
    }

    /// v8 `update_track`: angles, parallax/extra liveness, Kalman, lead prediction,
    /// pinned marker, blink/yawn/expression/focus/gesture/tremor/rPPG/gaze, identity
    /// submission, trust and spoof fusion, logger and live challenge.
    pub fn update_track(
        &mut self,
        d: &Detection,
        frame: &Arc<Bgr>,
        now: f64,
        w: f64,
        h: f64,
    ) -> Option<TrackStep> {
        let tid = d.track_id?;
        let idx = self.tracks.iter().position(|t| t.id == tid)?;
        let cfg = self.cfg;
        let qm_every4 = self.qm.every(4);
        let qm_every6 = self.qm.every(6);
        let (pr, yr, rr) = d.angles;
        let quad_ok = {
            let q = &self.screen_quad;
            self.screen_hist.len() == 5
                && self.screen_hist.iter().filter(|&&v| v != 0).count() >= 4
                && q.as_ref().is_some_and(|q| {
                    q.len() == 4 && point_in_poly(q, d.forehead[0] as f32, d.forehead[1] as f32)
                })
        };
        let pred_pt;
        let cx;
        let cy;
        {
            let tr = &mut self.tracks[idx];
            if self.calibrate_pending {
                tr.calibrate();
            }
            let (p, y, r) = tr.angles.update(now, pr, yr, rr);
            tr.pitch = p - tr.baseline[0];
            tr.yaw = y - tr.baseline[1];
            tr.roll = r - tr.baseline[2];

            let lm_xyz = &d.lm_xyz;
            let pl = [
                [lm_xyz[33][0] * w, lm_xyz[33][1] * h],
                [lm_xyz[263][0] * w, lm_xyz[263][1] * h],
                [lm_xyz[61][0] * w, lm_xyz[61][1] * h],
                [lm_xyz[291][0] * w, lm_xyz[291][1] * h],
            ];
            let ns = [lm_xyz[1][0] * w, lm_xyz[1][1] * h];
            let rot = pr.abs() + yr.abs();
            let ioc = ((pl[0][0] - pl[1][0]).powi(2) + (pl[0][1] - pl[1][1]).powi(2)).sqrt() + 1e-6;
            tr.par.update(&pl, ns, rot, ioc);
            let _pt = Instant::now();
            tr.xl.update(lm_xyz, w, h, now, frame.as_ref(), d.fw, rot);
            prof_add(7, _pt);

            let (speed, vx, vy) = tr.kalman.update(d.forehead, now, f64::from(cfg.kf_scale));
            // online-adaptive predictor (aim-predict SelfTuning): drives pred_xy / 60 Hz lead
            tr.predictor
                .update(now, [d.forehead[0] as f32, d.forehead[1] as f32]);
            tr.pred_init = true;
            tr.speed = speed;
            tr.fw_last = d.fw;
            tr.push_trail(d.forehead[0], d.forehead[1]);
            tr.update_lead(&cfg);
            let ls = tr.lead_ms / 1000.0;
            let (pp, yp, rp) = tr.angles.predict(ls);
            tr.pitch_p = pp - tr.baseline[0];
            tr.yaw_p = yp - tr.baseline[1];
            tr.roll_p = rp - tr.baseline[2];
            // SelfTuning predictor drives the HUD aim marker: where the tracked forehead
            // point will be `lead_ms` ahead of the last detection (v8 used kalman.predict_dt).
            let pred_p = tr.predictor.predict_at(now + ls);
            let pred: (f64, f64) = (f64::from(pred_p[0]), f64::from(pred_p[1]));
            tr.aim_xy = Some(pred);
            let shown = tr.pinned([d.forehead[0], d.forehead[1]], now);
            tr.locked = tr.marker.locked;
            cx = shown[0];
            cy = shown[1];
            pred_pt = pred;

            if d.bd_present {
                if tr.bd_cache.is_empty() {
                    for &name in &CAMEL_NAMES {
                        tr.bd_cache.insert(name.to_string(), 0.0);
                    }
                }
                for (i, &name) in CAMEL_NAMES.iter().enumerate() {
                    if let Some(v) = tr.bd_cache.get_mut(name) {
                        *v = d.bd[i];
                    }
                }
            }
            let bd = &tr.bd_cache;
            let bl = bd.get("eyeBlinkLeft").copied().unwrap_or(0.0);
            let br = bd.get("eyeBlinkRight").copied().unwrap_or(0.0);
            let (_, perclos) = tr.blink.update(bl, br, now);
            tr.perclos = perclos;
            if cfg.use_yawn && d.bd_present {
                let jaw = bd.get("jawOpen").copied().unwrap_or(0.0);
                tr.yawn.update(jaw, now);
                tr.yawn_count = tr.yawn.count();
            }
            if cfg.use_expression && d.bd_present {
                let scores = expression_scores_fixed(&tr.bd_cache);
                {
                    let expr = &mut tr.expr;
                    let out = &mut tr.expression;
                    expr.update_fixed(scores, out);
                }
            }
            if cfg.use_focus {
                tr.focus_score = tr.focus.update(now, tr.yaw, tr.pitch);
            }
            let _ = tr.gest.update(vx, vy, now);
            tr.drowsy = tr.perclos > f64::from(cfg.perclos_alarm)
                || (tr.yawn_count >= 3 && tr.perclos > f64::from(cfg.perclos_warn));
            tr.sig_tremor = tr.tremor.update(d.fraw[0] as f32, d.fraw[1] as f32);
            if cfg.use_rppg {
                if let Some((x0, y0, x1, y1)) = d.roi_box {
                    let fx = frame.width() as i32;
                    let fy = frame.height() as i32;
                    let cx0 = x0.clamp(0, fx) as usize;
                    let cx1 = x1.clamp(0, fx) as usize;
                    let cy0 = y0.clamp(0, fy) as usize;
                    let cy1 = y1.clamp(0, fy) as usize;
                    if cx1 > cx0 && cy1 > cy0 {
                        let _pt = Instant::now();
                        tr.rppg.update_roi(now, frame.as_ref(), cx0, cy0, cx1, cy1);
                        prof_add(8, _pt);
                        tr.sig_bpm = tr.rppg.bpm;
                        tr.sig_rppg_q = tr.rppg.quality;
                    }
                }
            }
            tr.sig_moire = d.moire;
            tr.sig_depth = d.depth;
            tr.sig_sharp = d.sharp;
            if cfg.use_gaze {
                tr.sig_gaze = tr.gaze.update(lm_xyz, w, h);
            }
        }

        // Non-blocking identity/PAD request (v8 update_identity).
        self.update_identity(idx, &d.lm, frame, w, h);

        let mut csv_line: Option<String> = None;
        let mut need_enroll = false;
        {
            let tr = &mut self.tracks[idx];
            let pad_live = tr.spoof.neural_live;
            let live_ok = if now < tr.spoof.live_verified_until {
                1.0
            } else {
                0.0
            };
            let rppg_ok = if tr.sig_rppg_q > f64::from(cfg.rppg_min_quality) {
                1.0
            } else {
                0.0
            };
            tr.trust = (100.0
                * (0.4 * pad_live + 0.3 * tr.match_conf + 0.2 * live_ok + 0.1 * rppg_ok))
                .clamp(0.0, 100.0);
            let bd = &tr.bd_cache;
            let bl = bd.get("eyeBlinkLeft").copied().unwrap_or(0.0);
            let br = bd.get("eyeBlinkRight").copied().unwrap_or(0.0);
            let bv = [
                bd.get("mouthSmileLeft").copied().unwrap_or(0.0)
                    + bd.get("mouthSmileRight").copied().unwrap_or(0.0),
                bd.get("browInnerUp").copied().unwrap_or(0.0),
                bd.get("jawOpen").copied().unwrap_or(0.0),
                bl + br,
                bd.get("browDownLeft").copied().unwrap_or(0.0)
                    + bd.get("browDownRight").copied().unwrap_or(0.0),
            ];
            let jaw_open = bd.get("jawOpen").copied().unwrap_or(0.0);
            tr.sync_screen_quad(if quad_ok {
                self.screen_quad.as_ref()
            } else {
                None
            });
            tr.spoof.parallax_3d = tr.par.is_3d;
            let extra = tr.xl.flag_set(now);
            let fg_ref = d.fg_slot.map(|s| &self.det_scratch.fg_pool[s as usize]);
            let inp = SpoofInput {
                now,
                xy: [d.fraw[0], d.fraw[1]],
                bv: &bv,
                fg: fg_ref,
                blt: tr.blink.last_t,
                bpm: tr.sig_bpm,
                bq: tr.sig_rppg_q,
                moi: tr.sig_moire,
                trm: tr.sig_tremor,
                dep: tr.sig_depth,
                shp: tr.sig_sharp,
                gaze: [tr.sig_gaze.0, tr.sig_gaze.1],
                rtxt: cfg.use_texture && qm_every4,
                rmoi: cfg.use_moire && qm_every6,
                rrppg: cfg.use_rppg,
                use_neural: cfg.use_neural_pad,
            };
            let _pt = Instant::now();
            let (score, hard, reasons) = tr.spoof.update_flags(&inp, extra);
            prof_add(9, _pt);
            tr.pad_score = score;
            tr.hard_pad = hard;
            tr.set_pad_reasons(&reasons);

            if self.logger.is_active() {
                csv_line = Some(csv_row(now - self.t0, tr));
            }

            let mut ct = ChallengeTrack {
                blink_count: tr.blink.count,
                yaw: tr.yaw,
                pitch: tr.pitch,
                jaw_open,
                live_verified_until: tr.spoof.live_verified_until,
            };
            self.live.update(now, &mut ct);
            tr.spoof.live_verified_until = ct.live_verified_until;
            if self.pending_enroll.is_some() && tr.embedding.is_some() {
                need_enroll = true;
            }
        }
        if let Some(line) = csv_line {
            self.logger.write_row(&line);
        }
        if need_enroll {
            if let Some(label) = self.pending_enroll.take() {
                if label.is_empty() {
                    self.enroll(idx, None);
                } else {
                    self.enroll(idx, Some(&label));
                }
            }
        }
        Some(TrackStep {
            pred: pred_pt,
            cx,
            cy,
        })
    }

    /// v8 `update_identity`: submit ArcFace every `cfg.arcface_every_n` frames and
    /// PAD every `cfg.pad_every_n` frames to the worker queues (non-blocking).
    #[allow(clippy::too_many_arguments)]
    pub fn update_identity(
        &mut self,
        track_idx: usize,
        lm: &Arc<LandmarkSet>,
        frame: &Arc<Bgr>,
        w: f64,
        h: f64,
    ) {
        if self.identity_worker.is_none() {
            return;
        }
        let every = self.cfg.arcface_every_n.max(1) as u64;
        if self.frame_idx % every != 0 {
            return;
        }
        let Some(track_id) = self.tracks.get(track_idx).map(|t| t.id) else {
            return;
        };
        self.enqueue_identity(track_id, lm, frame, w, h);
        if self.pad_worker.is_some() {
            let pe = self.cfg.pad_every_n.max(1) as u64;
            if self.frame_idx % pe == 0 {
                self.enqueue_pad(track_id, lm, frame, w, h);
            }
        }
    }

    /// Queue Identity + PAD for this track ignoring frame cadence (replay/bench).
    #[allow(clippy::too_many_arguments)]
    pub fn update_identity_forced(
        &mut self,
        track_idx: usize,
        lm: &Arc<LandmarkSet>,
        frame: &Arc<Bgr>,
        w: f64,
        h: f64,
    ) {
        let Some(track_id) = self.tracks.get(track_idx).map(|t| t.id) else {
            return;
        };
        self.enqueue_identity(track_id, lm, frame, w, h);
        self.enqueue_pad(track_id, lm, frame, w, h);
    }

    fn enqueue_identity(
        &mut self,
        track_id: u32,
        lm: &Arc<LandmarkSet>,
        frame: &Arc<Bgr>,
        w: f64,
        h: f64,
    ) {
        if self.identity_worker.is_none() {
            return;
        }
        let job = IdentityJob {
            track_id,
            frame: Arc::clone(frame),
            lm: Arc::clone(lm),
            w: w as f32,
            h: h as f32,
        };
        if let Some(existing) = self
            .identity_queue
            .iter_mut()
            .find(|j| j.track_id == track_id)
        {
            *existing = job;
        } else {
            self.identity_queue.push_back(job);
        }
        self.pump_workers();
    }

    fn enqueue_pad(
        &mut self,
        track_id: u32,
        lm: &Arc<LandmarkSet>,
        frame: &Arc<Bgr>,
        w: f64,
        h: f64,
    ) {
        if self.pad_worker.is_none() {
            return;
        }
        let job = PadJob {
            track_id,
            frame: Arc::clone(frame),
            lm: Arc::clone(lm),
            w: w as f32,
            h: h as f32,
        };
        if let Some(existing) = self.pad_queue.iter_mut().find(|j| j.track_id == track_id) {
            *existing = job;
        } else {
            self.pad_queue.push_back(job);
        }
        self.pump_workers();
    }

    fn submit_next_identity(&mut self) {
        if self.identity_in_flight.is_some() {
            return;
        }
        let Some(job) = self.identity_queue.pop_front() else {
            return;
        };
        let Some(worker) = self.identity_worker.as_ref() else {
            return;
        };
        self.identity_seq += 1;
        let seq = self.identity_seq;
        worker.submit(EmbedRequest::new(seq, job.frame, job.lm, job.w, job.h));
        self.identity_in_flight = Some((seq, job.track_id));
    }

    fn submit_next_pad(&mut self) {
        if self.pad_in_flight.is_some() {
            return;
        }
        let Some(job) = self.pad_queue.pop_front() else {
            return;
        };
        let Some(worker) = self.pad_worker.as_ref() else {
            return;
        };
        self.pad_seq += 1;
        let seq = self.pad_seq;
        worker.submit(PadRequest {
            seq,
            track_id: job.track_id,
            frame: job.frame,
            lm: job.lm,
            w: job.w,
            h: job.h,
        });
        self.pad_in_flight = Some((seq, job.track_id));
    }

    /// Submit queued jobs when a worker is free.
    pub fn pump_workers(&mut self) {
        self.submit_next_identity();
        self.submit_next_pad();
    }

    fn workers_idle(&self) -> bool {
        self.identity_in_flight.is_none()
            && self.identity_queue.is_empty()
            && self.pad_in_flight.is_none()
            && self.pad_queue.is_empty()
    }

    /// Non-blocking: collect finished worker results and apply them to tracks.
    pub fn drain_workers(&mut self) {
        loop {
            let r = match self.identity_worker.as_ref() {
                Some(w) => w.try_recv(),
                None => None,
            };
            let Some(r) = r else {
                break;
            };
            let Some((seq, tid)) = self.identity_in_flight else {
                continue;
            };
            if r.seq != seq {
                continue;
            }
            self.identity_in_flight = None;
            self.apply_embedding(tid, &r);
        }
        loop {
            let r = match self.pad_worker.as_ref() {
                Some(w) => w.try_recv(),
                None => None,
            };
            let Some(r) = r else {
                break;
            };
            let Some((seq, _)) = self.pad_in_flight else {
                continue;
            };
            if r.seq != seq {
                continue;
            }
            self.pad_in_flight = None;
            self.apply_pad(r.track_id, &r);
        }
        self.pump_workers();
    }

    /// Block until all queued identity/PAD work has been applied, or `timeout`.
    ///
    /// Returns `true` when both queues drained.
    pub fn flush_workers(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            self.drain_workers();
            if self.workers_idle() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            if let Some((seq, _)) = self.identity_in_flight {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let res = self
                    .identity_worker
                    .as_ref()
                    .and_then(|w| w.recv_timeout(remaining.min(Duration::from_millis(20))));
                if let Some(r) = res {
                    if r.seq == seq {
                        if let Some((_, tid)) = self.identity_in_flight.take() {
                            self.apply_embedding(tid, &r);
                        }
                    }
                }
            } else if let Some((seq, _)) = self.pad_in_flight {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let res = self
                    .pad_worker
                    .as_ref()
                    .and_then(|w| w.recv_timeout(remaining.min(Duration::from_millis(20))));
                if let Some(r) = res {
                    if r.seq == seq {
                        self.pad_in_flight = None;
                        self.apply_pad(r.track_id, &r);
                    }
                }
            }
            self.pump_workers();
        }
    }

    fn apply_embedding(&mut self, track_id: u32, res: &EmbedResult) {
        if let Some(err) = &res.error {
            eprintln!("[id-err] {err}");
        }
        let Some(emb) = res.embedding.as_ref() else {
            return;
        };
        let found = self.id_db.find_match(emb);
        let mark_seen = found.is_some() && self.frame_idx % 30 == 0;
        let mark_id = if mark_seen {
            found.as_ref().map(|m| m.0.clone())
        } else {
            None
        };
        if let Some(tr) = self.tracks.iter_mut().find(|t| t.id == track_id) {
            match tr.embedding.as_mut() {
                Some(dst) => {
                    dst.clear();
                    dst.extend_from_slice(emb);
                }
                None => tr.embedding = Some(emb.clone()),
            }
            match found {
                Some((id, label, conf)) => {
                    tr.identity_id = Some(id);
                    tr.identity_label = Some(label);
                    tr.match_conf = conf;
                }
                None => {
                    tr.identity_id = None;
                    tr.identity_label = None;
                    tr.match_conf = 0.0;
                }
            }
        }
        if mark_seen {
            if let Some(id) = mark_id {
                self.id_db.mark_seen(&id);
            }
        }
    }

    fn apply_pad(&mut self, track_id: u32, res: &PadResult) {
        if let Some(err) = &res.error {
            eprintln!("[pad-err] {err}");
        }
        if let Some(p) = res.probs {
            if let Some(tr) = self.tracks.iter_mut().find(|t| t.id == track_id) {
                tr.spoof
                    .set_neural(Some(f64::from(p[0])), f64::from(p[1]), f64::from(p[2]));
            }
        }
    }

    /// v8 `enroll`: write the track's embedding into the identity DB.
    pub fn enroll(&mut self, track_idx: usize, label: Option<&str>) {
        let Some(tr) = self.tracks.get(track_idx) else {
            return;
        };
        let Some(emb) = tr.embedding.clone() else {
            println!("[id] enroll: zatim bez embeddingu, zkus znovu");
            return;
        };
        let lab = match label {
            Some(l) if !l.is_empty() => l.to_string(),
            _ => format!("p{:02}", tr.id),
        };
        let Some((new_id, lab)) = self.id_db.add_or_merge(Some(&emb), &lab) else {
            return;
        };
        if let Some(tr) = self.tracks.get_mut(track_idx) {
            tr.identity_id = Some(new_id.clone());
            tr.identity_label = Some(lab.clone());
            tr.match_conf = 1.0;
        }
        println!(
            "[id] zapsano {lab} ({new_id}) - celkem {} identit",
            self.id_db.list_all().len()
        );
    }

    /// Insert an embedding directly into the identity DB (replay/bench helpers).
    pub fn add_identity_embedding(&mut self, emb: &[f32], label: &str) -> Option<(String, String)> {
        let rec = self.id_db.add_or_merge(Some(emb), label);
        if let Some((id, lab)) = &rec {
            println!(
                "[id] zapsano {lab} ({id}) - celkem {} identit",
                self.id_db.list_all().len()
            );
        }
        rec
    }

    /// v8 `run` loop body for one frame: FPS/quality update, auto-downgrade,
    /// screen quad, detect → associate → update_track, track expiry, live
    /// auto-start, terminal log. HUD drawing/keys stay with the caller.
    pub fn process_frame(&mut self, frame: &Arc<Bgr>, now: f64) -> ProcessResult {
        self.last_now = now;
        let dt = if self.tick_started {
            (now - self.prev_tick_t).max(1e-6)
        } else {
            0.0
        };
        let raw_fps = if self.tick_started {
            1.0 / dt
        } else {
            f64::from(self.qm.fps_ema)
        };
        self.tick_started = true;
        self.qm.update(raw_fps as f32, dt as f32);
        self.frame_idx += 1;
        self.last_raw_fps = raw_fps;
        self.drain_workers();
        let auto_downgraded = self.maybe_auto_downgrade(now);

        let (w, h) = (frame.width() as f64, frame.height() as f64);
        if self.cfg.use_screen && self.qm.every(8) {
            self.screen_quad = detect_screen_quad(frame.as_ref());
        } else if !self.cfg.use_screen {
            self.screen_quad = None;
        }
        self.screen_hist
            .push_back(u8::from(self.screen_quad.is_some()));
        while self.screen_hist.len() > 5 {
            self.screen_hist.pop_front();
        }

        let mut dets = std::mem::take(&mut self.det_buf);
        if let Err(e) = self.detect_into(frame.as_ref(), now, &mut dets) {
            eprintln!("[detect] {e}");
            dets.clear();
        }
        self.associate_in_place(&mut dets, now);
        self.draw_queue.clear();
        for d in &dets {
            if let Some(step) = self.update_track(d, frame, now, w, h) {
                if let Some(tid) = d.track_id {
                    self.draw_queue.push(DrawItem {
                        track_id: tid,
                        pred: step.pred,
                        cx: step.cx,
                        cy: step.cy,
                    });
                }
            }
        }
        self.det_buf = dets;
        self.tracks
            .retain(|t| (now - t.last_seen) < f64::from(self.cfg.track_timeout));
        self.drain_workers();
        let bc = self.tracks.first().map(|t| t.blink.count);
        let choice = ACTIONS
            [(self.live.pass_count as usize + self.live.fail_count as usize) % ACTIONS.len()];
        self.live.maybe_auto_start_with_choice(now, bc, choice);
        self.last_frame = Some(Arc::clone(frame));
        self.terminal_log(now, raw_fps);
        self.calibrate_pending = false;
        self.prev_tick_t = now;
        ProcessResult {
            raw_fps,
            frame_idx: self.frame_idx,
            tracks: self.tracks.len(),
            auto_downgraded,
        }
    }

    /// v8 auto-downgrade: after 8 s in FORTRESS with FPS EMA < 10 switch to QUALITY.
    pub fn maybe_auto_downgrade(&mut self, now: f64) -> bool {
        if !self.auto_dg_done
            && self.preset == Preset::Fortress
            && now > self.auto_dg_deadline
            && self.qm.fps_ema < AUTO_DG_FPS
        {
            println!("[auto] FPS {:.1} -> downgrade", self.qm.fps_ema);
            self.preset = Preset::Quality;
            self.cfg.apply_preset(self.preset);
            if let Err(e) = self.rebuild() {
                println!("[preset] rebuild failed: {e}");
            }
            self.auto_dg_done = true;
            return true;
        }
        false
    }

    /// v8 `handle_key`: ASCII key byte → action; returns `false` on quit (`Q`/ESC).
    pub fn handle_key(&mut self, key: u8, now: f64) -> bool {
        match key.to_ascii_lowercase() {
            b'q' | 27 => return false,
            b'h' => self.show_hud = !self.show_hud,
            b'a' => self.do_aim = !self.do_aim,
            b't' => self.show_extras = !self.show_extras,
            b'd' => self.show_dbg = !self.show_dbg,
            b'e' => self.toggle_lead(),
            b'm' => self.show_mesh = !self.show_mesh,
            b'i' => self.show_identity = !self.show_identity,
            b'p' => self.show_pad = !self.show_pad,
            b'c' => self.calibrate_pending = true,
            b'f' => self.freeze_stats = !self.freeze_stats,
            b'l' => {
                self.logger.toggle();
            }
            b'?' => self.start_help(),
            b'n' => self.enroll_first(),
            b'v' => self.toggle_liveness(now),
            b'r' => self.reset_tracks(),
            b'1' => self.key_preset(Preset::Fast),
            b'2' => self.key_preset(Preset::Balanced),
            b'3' => self.key_preset(Preset::Quality),
            b'4' => self.key_preset(Preset::Fortress),
            b's' => self.save_last_snapshot(),
            _ => {}
        }
        true
    }

    /// Apply an `aim-hud` event (same semantics as [`Session::handle_key`]).
    pub fn handle_event(&mut self, ev: HudEvent, now: f64) -> bool {
        match ev {
            HudEvent::Quit => return false,
            HudEvent::ToggleHud => self.show_hud = !self.show_hud,
            HudEvent::ToggleAim => self.do_aim = !self.do_aim,
            HudEvent::ToggleTrail => self.show_extras = !self.show_extras,
            HudEvent::ToggleDebug => self.show_dbg = !self.show_dbg,
            HudEvent::ToggleLead => self.toggle_lead(),
            HudEvent::ToggleMesh => self.show_mesh = !self.show_mesh,
            HudEvent::ToggleIdentity => self.show_identity = !self.show_identity,
            HudEvent::TogglePad => self.show_pad = !self.show_pad,
            HudEvent::Calibrate => self.calibrate_pending = true,
            HudEvent::Freeze => self.freeze_stats = !self.freeze_stats,
            HudEvent::ToggleLog => {
                self.logger.toggle();
            }
            HudEvent::Help => self.start_help(),
            HudEvent::Enroll => self.enroll_first(),
            HudEvent::Liveness => self.toggle_liveness(now),
            HudEvent::Reset => self.reset_tracks(),
            HudEvent::Snapshot => self.save_last_snapshot(),
            HudEvent::Preset(p) => self.key_preset(p),
        }
        true
    }

    fn toggle_lead(&mut self) {
        self.lead_on = !self.lead_on;
        for tr in &mut self.tracks {
            tr.marker.lead_on = self.lead_on;
        }
    }

    fn start_help(&mut self) {
        self.help_until = self.last_now + 6.0;
        self.help_until_instant = Some(Instant::now() + Duration::from_secs(6));
    }

    fn enroll_first(&mut self) {
        if self.tracks.is_empty() {
            println!("[id] enroll: zadny oblicej");
        } else {
            self.enroll(0, None);
        }
    }

    fn toggle_liveness(&mut self, now: f64) {
        if self.tracks.is_empty() {
            return;
        }
        if self.live.active {
            self.live.cancel();
        } else {
            let action = ACTIONS
                [(self.live.pass_count as usize + self.live.fail_count as usize) % ACTIONS.len()];
            let blink = self.tracks[0].blink.count;
            self.live.start(now, blink, action);
        }
    }

    fn reset_tracks(&mut self) {
        for tr in &mut self.tracks {
            tr.reset();
        }
        reset_track_ids();
    }

    fn key_preset(&mut self, p: Preset) {
        if p != self.preset {
            if let Err(e) = self.switch_preset(p) {
                println!("[preset] rebuild failed: {e}");
            }
        }
    }

    fn save_last_snapshot(&mut self) {
        match self.last_frame.clone() {
            None => println!("[snap] zadny frame"),
            Some(f) => match self.save_snapshot(f.as_ref()) {
                Ok(p) => println!("[snap] {}", p.display()),
                Err(e) => eprintln!("[snap] {e}"),
            },
        }
    }

    /// Build the `aim-hud` snapshot from the current session state.
    #[must_use]
    pub fn snapshot(&self) -> HudState {
        let (cap_w, cap_h) = match &self.last_frame {
            Some(f) => (f.width() as u32, f.height() as u32),
            None => (self.cfg.cap_w, self.cfg.cap_h),
        };
        let now = self.last_now;
        let liveness = self.live.label(now).map(|l| {
            let col = if l.contains("OK") {
                [80, 220, 100]
            } else if l.contains("FAIL") {
                [80, 80, 240]
            } else {
                [255, 200, 0]
            };
            (l, col)
        });
        let cw = cap_w as f32;
        let ch = cap_h as f32;
        let tracks: Vec<TrackView> = self
            .tracks
            .iter()
            .map(|tr| {
                let pos = self
                    .draw_queue
                    .iter()
                    .find(|d| d.track_id == tr.id)
                    .map(|d| (d.cx as f32, d.cy as f32))
                    .or_else(|| tr.last_xy.map(|(x, y)| (x as f32, y as f32)))
                    .unwrap_or((0.0, 0.0));
                let landmarks = if self.show_mesh {
                    match &tr.lm {
                        Some(lm) => lm.as_slice().iter().map(|l| (l.x * cw, l.y * ch)).collect(),
                        None => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
                let pred = if self.show_extras && tr.speed >= 8.0 {
                    tr.aim_xy
                        .map(|(px, py)| (px as f32, py as f32, format!("+{}ms", tr.lead_ms as i32)))
                } else {
                    None
                };
                TrackView {
                    id: tr.id,
                    label: tr.identity_label.clone().unwrap_or_default(),
                    trust: tr.trust as f32,
                    x: pos.0,
                    y: pos.1,
                    pitch: tr.pitch as f32,
                    yaw: tr.yaw as f32,
                    roll: tr.roll as f32,
                    speed: tr.speed as f32,
                    expression: tr.expression.clone(),
                    drowsy: tr.drowsy,
                    pad_score: tr.pad_score as f32,
                    pad_hard: tr.hard_pad as f32,
                    pad_reasons: tr.pad_reasons.join("|"),
                    blink_count: tr.blink.count.max(0) as u32,
                    perclos: tr.perclos as f32,
                    focus: tr.focus_score as f32,
                    yawn: tr.yawn_count as u32,
                    moire: Some(tr.sig_moire as f32),
                    tremor: Some(tr.sig_tremor as f32),
                    depth: Some(tr.sig_depth as f32),
                    gaze: Some(tr.sig_gaze.0 as f32),
                    trail: tr
                        .trail
                        .iter()
                        .map(|&(x, y)| (x as f32, y as f32))
                        .collect(),
                    pred,
                    landmarks,
                    color: tr.color,
                }
            })
            .collect();
        let track_count = tracks.len();
        let screen_quad = self.screen_quad.as_ref().and_then(|q| {
            if q.len() == 4 {
                Some([
                    (q[0][0] as f32, q[0][1] as f32),
                    (q[1][0] as f32, q[1][1] as f32),
                    (q[2][0] as f32, q[2][1] as f32),
                    (q[3][0] as f32, q[3][1] as f32),
                ])
            } else {
                None
            }
        });
        HudState {
            preset: self.preset,
            quality: self.qm.level_name().to_owned(),
            auto_dg: self.auto_dg_done,
            auto_dg_done: self.auto_dg_done,
            fps_raw: self.last_raw_fps as f32,
            fps_ema: self.qm.fps_ema,
            proc_w: self.cfg.proc_w,
            proc_h: self.cfg.proc_h,
            cap_w,
            cap_h,
            faces: track_count,
            max_faces: self.cfg.max_tracks,
            use_arcface: self.identity_worker.is_some(),
            use_pad: self.pad_worker.is_some(),
            use_screen: self.cfg.use_screen,
            ids: self.id_db.list_all().len(),
            log_on: self.logger.is_active(),
            down: self.qm.down_count(),
            up: self.qm.up_count(),
            lead_on: self.lead_on,
            overlays: Overlays {
                hud: self.show_hud,
                aim: self.do_aim,
                trail: self.show_extras,
                debug: self.show_dbg,
                lead: self.lead_on,
                mesh: self.show_mesh,
                identity: self.show_identity,
                pad: self.show_pad,
            },
            help_until: self.help_until_instant,
            track_count,
            tracks,
            liveness,
            screen_quad,
            frame: None,
        }
    }

    /// Snapshot with the current frame pixels attached for the HUD thread.
    #[must_use]
    pub fn snapshot_with_pixels(&self, pixels: Option<Arc<Vec<u8>>>) -> HudState {
        let mut state = self.snapshot();
        if let Some(pixels) = pixels {
            let (cap_w, cap_h) = match &self.last_frame {
                Some(f) => (f.width() as u32, f.height() as u32),
                None => (self.cfg.cap_w, self.cfg.cap_h),
            };
            state.frame = Some(FrameSnapshot {
                pixels,
                width: cap_w,
                height: cap_h,
            });
        }
        state
    }

    /// v8 `snapshot(frame)`: write the current frame as `snapshots/snap_*.ppm`
    /// (no JPEG encoder crate in the workspace) and return the path.
    ///
    /// # Errors
    /// If the snapshots directory or file cannot be written.
    pub fn save_snapshot(&self, frame: &Bgr) -> std::io::Result<PathBuf> {
        let dir = Path::new("snapshots");
        fs::create_dir_all(dir)?;
        let mut meta = String::new();
        if let Some(t0t) = self.tracks.first() {
            meta = format!(
                "_{}_pad{:03}_tr{:02}",
                t0t.identity_label.as_deref().unwrap_or("unk"),
                t0t.pad_score as i32,
                t0t.trust as i32
            );
        }
        let path = dir.join(format!("snap_{}{}.ppm", local_stamp(), meta));
        let (w, h) = (frame.width(), frame.height());
        let mut out = Vec::with_capacity(frame.as_slice().len() + 32);
        out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
        for px in frame.as_slice().chunks_exact(3) {
            out.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        fs::write(&path, out)?;
        Ok(path)
    }

    /// v8 `terminal_log` — verbatim line format, printed every
    /// `cfg.terminal_every_n` frames when `cfg.terminal_live` is on.
    pub fn terminal_log(&self, now: f64, raw_fps: f64) {
        if !(self.cfg.terminal_live
            && self.frame_idx % self.cfg.terminal_every_n.max(1) as u64 == 0)
        {
            return;
        }
        let ts = local_hms();
        let mut line = format!(
            "[{ts}] t={:6.1}s f={:5} FPS={:3.0}",
            now - self.t0,
            self.frame_idx,
            raw_fps
        );
        if let Some(tr0) = self.tracks.first() {
            let label = tr0.identity_label.as_deref().unwrap_or("unk");
            let label10: String = label.chars().take(10).collect();
            line.push_str(&format!(
                " | P{:+5.1} Y{:+5.1} R{:+5.1} | PAD={:.2}/{:.2}/{:.2} | tr={:3.0} | id:{:<10} | blk={:3} | ps={:3.0}",
                tr0.pitch,
                tr0.yaw,
                tr0.roll,
                tr0.spoof.neural_live,
                tr0.spoof.neural_print,
                tr0.spoof.neural_replay,
                tr0.trust,
                label10,
                tr0.blink.count,
                tr0.pad_score
            ));
        } else {
            line.push_str(" | no-face");
        }
        println!("{line}");
        let _ = std::io::stdout().flush();
    }
}

/// CSV telemetry logger (same file layout/header as `aim-cli::logger`, which is
/// binary-private and cannot be imported by a library crate).
pub struct CsvLogger {
    dir: PathBuf,
    writer: Option<BufWriter<File>>,
}

impl CsvLogger {
    /// New logger writing into `dir`.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            writer: None,
        }
    }

    /// True while rows are being written.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.writer.is_some()
    }

    /// Start a new `log_<stamp>.csv`; prints `[log] <path>`.
    ///
    /// # Errors
    /// If the directory or file cannot be created.
    pub fn start(&mut self) -> std::io::Result<()> {
        self.stop_if_active();
        fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(format!("log_{}.csv", local_stamp()));
        let file = File::create(&path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{CSV_HEADER}")?;
        writer.flush()?;
        self.writer = Some(writer);
        println!("[log] {}", path.display());
        Ok(())
    }

    /// Close the current log; prints `[log] stop`.
    pub fn stop(&mut self) {
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
            println!("[log] stop");
        }
    }

    fn stop_if_active(&mut self) {
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
    }

    /// Toggle logging; returns the new active state.
    pub fn toggle(&mut self) -> bool {
        if self.is_active() {
            self.stop();
            false
        } else {
            if let Err(e) = self.start() {
                eprintln!("[log] nelze otevrit: {e}");
            }
            self.is_active()
        }
    }

    /// Append one pre-formatted CSV row.
    pub fn write_row(&mut self, line: &str) {
        let Some(w) = self.writer.as_mut() else {
            return;
        };
        if writeln!(w, "{line}").is_err() {
            eprintln!("[log] write failed");
        }
    }

    /// Flush buffered rows.
    pub fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }
}

impl Drop for CsvLogger {
    fn drop(&mut self) {
        self.stop_if_active();
    }
}

/// Result produced by the PAD worker thread.
#[derive(Debug, Clone)]
pub struct PadResult {
    /// Request sequence number.
    pub seq: u64,
    /// Track id the request belonged to.
    pub track_id: u32,
    /// `[live, print, replay]` softmax probabilities.
    pub probs: Option<[f32; 3]>,
    /// Error string when inference failed.
    pub error: Option<String>,
}

struct PadRequest {
    seq: u64,
    track_id: u32,
    frame: Arc<Bgr>,
    lm: Arc<LandmarkSet>,
    w: f32,
    h: f32,
}

struct PadState {
    pending: Option<PadRequest>,
    stop: bool,
}

type PadShared = Arc<(Mutex<PadState>, Condvar)>;

/// Dedicated-thread PAD scorer (latest-wins, non-blocking submit).
pub struct PadWorker {
    state: PadShared,
    results: Receiver<PadResult>,
    handle: Option<JoinHandle<()>>,
}

impl PadWorker {
    fn spawn_neural(mut neural: PADNeural) -> Self {
        let state: PadShared = Arc::new((
            Mutex::new(PadState {
                pending: None,
                stop: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel();
        let st = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("aim-id-pad".to_string())
            .spawn(move || {
                let (lock_m, cv) = &*st;
                loop {
                    let req = {
                        let mut guard = lock_m.lock().unwrap_or_else(PoisonError::into_inner);
                        loop {
                            if guard.stop {
                                return;
                            }
                            if let Some(req) = guard.pending.take() {
                                break req;
                            }
                            guard = cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    let res = match neural.score(&req.frame, &req.lm, req.w, req.h) {
                        Ok(probs) => PadResult {
                            seq: req.seq,
                            track_id: req.track_id,
                            probs,
                            error: None,
                        },
                        Err(e) => PadResult {
                            seq: req.seq,
                            track_id: req.track_id,
                            probs: None,
                            error: Some(e.to_string()),
                        },
                    };
                    if tx.send(res).is_err() {
                        return;
                    }
                }
            })
            .ok();
        Self {
            state,
            results: rx,
            handle,
        }
    }

    fn submit(&self, req: PadRequest) -> bool {
        let (lock_m, cv) = &*self.state;
        let mut guard = lock_m.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.stop {
            return false;
        }
        let replaced = guard.pending.is_some();
        guard.pending = Some(req);
        cv.notify_one();
        replaced
    }

    fn try_recv(&self) -> Option<PadResult> {
        self.results.try_recv().ok()
    }

    fn recv_timeout(&self, timeout: Duration) -> Option<PadResult> {
        self.results.recv_timeout(timeout).ok()
    }

    fn stop_and_join(&mut self) {
        {
            let (lock_m, cv) = &*self.state;
            let mut guard = lock_m.lock().unwrap_or_else(PoisonError::into_inner);
            guard.stop = true;
            guard.pending = None;
            cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PadWorker {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn build_landmarker(cfg: &Cfg, model_path: &Path) -> Result<FaceLandmarker, AimAppError> {
    let options = FaceLandmarkerOptions {
        model_path: Some(model_path.to_path_buf()),
        running_mode: RunningMode::Video,
        num_faces: cfg.num_faces,
        min_face_detection_confidence: 0.35,
        min_face_presence_confidence: 0.4,
        min_tracking_confidence: 0.5,
        output_face_blendshapes: cfg.use_blendshapes,
        output_facial_transformation_matrixes: true,
        ..FaceLandmarkerOptions::default()
    };
    Ok(FaceLandmarker::create(options)?)
}

fn warmup(lm: &mut FaceLandmarker, cfg: &Cfg) -> Result<(), AimAppError> {
    let (pw, ph) = (cfg.proc_w, cfg.proc_h);
    let zeros = vec![0u8; pw as usize * ph as usize * 3];
    let api = aim_mp::api()?;
    for i in 0..3 {
        let img = MpImage::from_rgb8(&api, &zeros, pw, ph)?;
        lm.detect_for_video(&img, i * 33)?;
    }
    Ok(())
}

#[cfg(test)]
fn v8_blendshape_name(snake: &str) -> String {
    if snake == "neutral" {
        return "_neutral".to_string();
    }
    let mut out = String::with_capacity(snake.len());
    for (i, part) in snake.split('_').enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            out.push_str(part);
        } else {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.extend(chars);
            }
        }
    }
    out
}

fn csv_row(t: f64, tr: &FaceTrack) -> String {
    format!(
        "{:.3},{},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.3},{},{:.3},{},{},{},{:.1},{:.1},{},{:.1},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
        t,
        tr.id,
        tr.identity_label.as_deref().unwrap_or(""),
        tr.trust,
        tr.pitch,
        tr.yaw,
        tr.roll,
        tr.speed,
        tr.perclos,
        tr.expression,
        tr.focus_score,
        tr.blink.count,
        tr.yawn_count,
        u8::from(tr.drowsy),
        tr.pad_score,
        tr.hard_pad,
        tr.pad_reasons.join("|"),
        tr.sig_bpm.unwrap_or(0.0),
        tr.sig_rppg_q,
        tr.sig_moire,
        tr.sig_tremor,
        tr.spoof.neural_live,
        tr.spoof.neural_print,
        tr.spoof.neural_replay,
    )
}

fn point_in_poly(poly: &[[i32; 2]], px: f32, py: f32) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let (x, y) = (f64::from(px), f64::from(py));
    let mut inside = false;
    for i in 0..n {
        let j = (i + n - 1) % n;
        let xi = f64::from(poly[i][0]);
        let yi = f64::from(poly[i][1]);
        let xj = f64::from(poly[j][0]);
        let yj = f64::from(poly[j][1]);
        let cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi);
        if cross.abs() < 1e-9
            && x >= xi.min(xj) - 1e-9
            && x <= xi.max(xj) + 1e-9
            && y >= yi.min(yj) - 1e-9
            && y <= yi.max(yj) + 1e-9
        {
            return true;
        }
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
    }
    inside
}

fn local_tm() -> libc::tm {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as libc::time_t);
    let mut tm: libc::tm = libc::tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    // SAFETY: `secs` and `tm` point to valid local values; `localtime_r` only
    // writes into `tm`.
    let ok = unsafe { !libc::localtime_r(&secs, &mut tm).is_null() };
    if ok {
        tm
    } else {
        tm.tm_sec = 0;
        tm.tm_min = 0;
        tm.tm_hour = 0;
        tm
    }
}

fn local_hms() -> String {
    let tm = local_tm();
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

fn local_stamp() -> String {
    let tm = local_tm();
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

impl Drop for Session {
    fn drop(&mut self) {
        prof_dump();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blendshape_names_match_v8_camel_case() {
        assert_eq!(v8_blendshape_name("neutral"), "_neutral");
        assert_eq!(v8_blendshape_name("eye_blink_left"), "eyeBlinkLeft");
        assert_eq!(v8_blendshape_name("jaw_open"), "jawOpen");
        assert_eq!(v8_blendshape_name("mouth_smile_left"), "mouthSmileLeft");
        assert_eq!(v8_blendshape_name("brow_inner_up"), "browInnerUp");
    }

    #[test]
    fn point_in_poly_inside_and_outside() {
        let quad = [[10, 10], [100, 10], [100, 100], [10, 100]];
        assert!(point_in_poly(&quad, 50.0, 50.0));
        assert!(point_in_poly(&quad, 10.0, 10.0));
        assert!(!point_in_poly(&quad, 5.0, 50.0));
        assert!(!point_in_poly(&quad, 150.0, 150.0));
    }
}
