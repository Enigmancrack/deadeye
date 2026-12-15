//! `FaceTrack` port of `/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py`
//! lines 1136-1180.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use aim_core::{Cfg, LandmarkSet};
use aim_hud::TRACK_COLORS;
use aim_live::{
    AngularTracker, BlinkDetector, ExpressionSmoother, ExtraLiveness, FocusTracker, GazeTracker,
    GestureDetector, MicroTremor, ParallaxLiveness, PinnedMarker, Rppg, SpoofSensor, YawnDetector,
};
use aim_vision::AdaptiveKalman;

/// Landmark indices averaged for the v8 `forehead` reference point (v8 line 706).
pub const FOREHEAD_IDX: [usize; 11] = [10, 151, 9, 109, 338, 108, 337, 67, 297, 69, 299];

/// Track colours in v8 order (re-exported from `aim-hud`).
pub const V8_TRACK_COLORS: [[u8; 3]; 8] = TRACK_COLORS;

static NEXT_TRACK_ID: AtomicU32 = AtomicU32::new(1);

/// Allocate the next track id (v8 `FaceTrack._next_id`).
#[must_use]
pub fn next_track_id() -> u32 {
    NEXT_TRACK_ID.fetch_add(1, Ordering::SeqCst)
}

/// Reset the global id counter to 1 (v8 key `R`: `FaceTrack._next_id=1`).
pub fn reset_track_ids() {
    NEXT_TRACK_ID.store(1, Ordering::SeqCst);
}

/// One tracked face — 1:1 field port of v8 `FaceTrack`.
pub struct FaceTrack {
    /// Track id (1-based, monotonic).
    pub id: u32,
    /// `TRACK_COLORS[(id-1) % 8]`.
    pub color: [u8; 3],
    /// Forehead-point Kalman filter.
    pub kalman: AdaptiveKalman,
    /// Online-adaptive predictor (aim-predict SelfTuning) for cursor lead/60 Hz render.
    pub predictor: Box<dyn aim_predict::Predictor>,
    /// True once the predictor received at least one detection since the last reset.
    pub pred_init: bool,
    /// Head-pose angular tracker.
    pub angles: AngularTracker,
    /// Blink / PERCLOS detector.
    pub blink: BlinkDetector,
    /// Yawn detector.
    pub yawn: YawnDetector,
    /// Focus tracker.
    pub focus: FocusTracker,
    /// Gesture detector.
    pub gest: GestureDetector,
    /// Expression smoother.
    pub expr: ExpressionSmoother,
    /// Spoof fusion sensor.
    pub spoof: SpoofSensor,
    /// rPPG estimator.
    pub rppg: Rppg,
    /// Micro-tremor estimator.
    pub tremor: MicroTremor,
    /// Gaze tracker.
    pub gaze: GazeTracker,
    /// 3-D parallax liveness.
    pub par: ParallaxLiveness,
    /// Pinned marker.
    pub marker: PinnedMarker,
    /// Extra liveness flags.
    pub xl: ExtraLiveness,
    /// Smoothed face shape signature (45 values).
    pub sig: Option<Vec<f64>>,
    /// Last face width in pixels (used by the marker). Starts at 150.0.
    pub fw_last: f64,
    /// Recent forehead points `(x, y)` truncated to ints, oldest first.
    pub trail: VecDeque<(i32, i32)>,
    /// Maximum trail length (v8 `deque(maxlen=CFG.trail_len)`).
    pub trail_len: usize,
    /// Calibration baseline `(pitch, yaw, roll)`.
    pub baseline: [f64; 3],
    /// Last measured forehead point.
    pub last_xy: Option<(f64, f64)>,
    /// Last timestamp the track was associated.
    pub last_seen: f64,
    /// Smoothed pitch/yaw/roll relative to the baseline.
    pub pitch: f64,
    /// Smoothed yaw relative to the baseline.
    pub yaw: f64,
    /// Smoothed roll relative to the baseline.
    pub roll: f64,
    /// Predicted pitch at the lead horizon.
    pub pitch_p: f64,
    /// Predicted yaw at the lead horizon.
    pub yaw_p: f64,
    /// Predicted roll at the lead horizon.
    pub roll_p: f64,
    /// Kalman speed in px/frame.
    pub speed: f64,
    /// Aim point `(x, y)` predicted `lead_ms` ahead.
    pub aim_xy: Option<(f64, f64)>,
    /// Adaptive lead horizon in milliseconds.
    pub lead_ms: f64,
    /// Marker locked state.
    pub locked: bool,
    /// PERCLOS fraction.
    pub perclos: f64,
    /// Smoothed expression label.
    pub expression: String,
    /// Focus score.
    pub focus_score: f64,
    /// Yawn count in the rolling window.
    pub yawn_count: usize,
    /// Drowsy flag.
    pub drowsy: bool,
    /// Spoof score `[0, 100]`.
    pub pad_score: f64,
    /// Hard spoof score `[0, 100]`.
    pub hard_pad: f64,
    /// Active spoof reasons.
    pub pad_reasons: Vec<String>,
    /// Last non-empty blendshape map.
    pub bd_cache: BTreeMap<String, f64>,
    /// rPPG heart rate in bpm.
    pub sig_bpm: Option<f64>,
    /// rPPG signal quality.
    pub sig_rppg_q: f64,
    /// Moire score.
    pub sig_moire: f64,
    /// Micro-tremor energy.
    pub sig_tremor: f64,
    /// Depth consistency metric.
    pub sig_depth: f64,
    /// Boundary sharpness metric.
    pub sig_sharp: f64,
    /// Normalized gaze `(gx, gy)`.
    pub sig_gaze: (f64, f64),
    /// Last landmarks for this track (shared with the identity worker).
    pub lm: Option<Arc<LandmarkSet>>,
    /// Last ArcFace embedding.
    pub embedding: Option<Vec<f32>>,
    /// Matched/assigned identity id.
    pub identity_id: Option<String>,
    /// Matched/assigned identity label.
    pub identity_label: Option<String>,
    /// Trust score `[0, 100]`.
    pub trust: f64,
    /// ArcFace match confidence (cosine).
    pub match_conf: f64,
    reason_pool: Vec<String>,
    screen_quad_buf: Vec<[i32; 2]>,
}

/// Tuneds Fortress config from `predict.toml` (aim-predict-lab round 2), SelfTuning variant.
fn new_predictor() -> Box<dyn aim_predict::Predictor> {
    let table =
        aim_predict::PresetTable::from_toml(include_str!("../predict.toml")).unwrap_or_default();
    if let Some(c) = table.get("fortress", aim_predict::AlgKind::SelfTuning) {
        return aim_predict::make_predictor(c);
    }
    let d = aim_predict::PredictCfg::for_kind(aim_predict::AlgKind::SelfTuning);
    aim_predict::make_predictor(&d)
}
impl FaceTrack {
    /// Allocate a new track with the v8 default state.
    ///
    /// `last_seen` is initialised to `now`; `trail_len` comes from `cfg.trail_len`.
    #[must_use]
    pub fn new(cfg: &Cfg, now: f64) -> Self {
        let id = next_track_id();
        let color = TRACK_COLORS[((id - 1) as usize) % TRACK_COLORS.len()];
        Self {
            id,
            color,
            kalman: AdaptiveKalman::new(),
            predictor: new_predictor(),
            pred_init: false,
            angles: AngularTracker::new(),
            blink: BlinkDetector::new(),
            yawn: YawnDetector::new(),
            focus: FocusTracker::new(),
            gest: GestureDetector::new(),
            expr: ExpressionSmoother::new(0.3),
            spoof: SpoofSensor::new(),
            rppg: Rppg::new(),
            tremor: MicroTremor::new(),
            gaze: GazeTracker::new(),
            par: ParallaxLiveness::new(),
            marker: PinnedMarker::new(),
            xl: ExtraLiveness::new(),
            sig: None,
            fw_last: 150.0,
            trail: VecDeque::with_capacity(cfg.trail_len.max(1) as usize),
            trail_len: cfg.trail_len.max(1) as usize,
            baseline: [0.0; 3],
            last_xy: None,
            last_seen: now,
            pitch: 0.0,
            yaw: 0.0,
            roll: 0.0,
            pitch_p: 0.0,
            yaw_p: 0.0,
            roll_p: 0.0,
            speed: 0.0,
            aim_xy: None,
            lead_ms: f64::from(cfg.lead_min_ms),
            locked: false,
            perclos: 0.0,
            expression: {
                let mut s = String::with_capacity(16);
                s.push_str("NEUTRAL");
                s
            },
            focus_score: 0.0,
            yawn_count: 0,
            drowsy: false,
            pad_score: 0.0,
            hard_pad: 0.0,
            pad_reasons: Vec::new(),
            bd_cache: BTreeMap::new(),
            sig_bpm: None,
            sig_rppg_q: 0.0,
            sig_moire: 0.0,
            sig_tremor: 0.0,
            sig_depth: 0.0,
            sig_sharp: 0.0,
            sig_gaze: (0.0, 0.0),
            lm: None,
            embedding: None,
            identity_id: None,
            identity_label: None,
            trust: 0.0,
            match_conf: 0.0,
            reason_pool: (0..20).map(|_| String::with_capacity(16)).collect(),
            screen_quad_buf: Vec::with_capacity(4),
        }
    }

    /// Update the spoof sensor's screen-quad copy without steady-state allocation.
    pub fn sync_screen_quad(&mut self, quad: Option<&Vec<[i32; 2]>>) {
        if let Some(q) = quad {
            if self.spoof.screen_quad.is_none() {
                let mut v = std::mem::take(&mut self.screen_quad_buf);
                v.clear();
                v.extend_from_slice(q);
                self.spoof.screen_quad = Some(v);
            } else if let Some(dst) = self.spoof.screen_quad.as_mut() {
                dst.clear();
                dst.extend_from_slice(q);
                if dst.capacity() < q.len() {
                    dst.reserve(q.len() - dst.capacity());
                }
            }
        } else if let Some(mut v) = self.spoof.screen_quad.take() {
            v.clear();
            self.screen_quad_buf = v;
        }
    }

    /// Replace active spoof reasons without steady-state heap allocation.
    pub fn set_pad_reasons(&mut self, reasons: &aim_live::util::ReasonSet) {
        while let Some(s) = self.pad_reasons.pop() {
            self.reason_pool.push(s);
        }
        for r in reasons.iter() {
            let mut s = self.reason_pool.pop().unwrap_or_default();
            s.clear();
            s.push_str(r);
            self.pad_reasons.push(s);
        }
    }

    /// Reset the per-track dynamic state (v8 `FaceTrack.reset`).
    ///
    /// The instance keeps `lead_on` from the previous marker; the id and colour are
    /// not re-rolled, exactly like v8.
    pub fn reset(&mut self) {
        self.predictor.reset();
        self.pred_init = false;
        self.kalman.reset();
        self.angles.reset();
        self.blink.reset();
        self.yawn.reset();
        self.focus.reset();
        self.gest.reset();
        self.expr.reset();
        self.spoof.reset();
        self.rppg.reset();
        self.tremor.reset();
        self.gaze.reset();
        let lead_on = self.marker.lead_on;
        self.par = ParallaxLiveness::new();
        self.marker = PinnedMarker::new();
        self.marker.lead_on = lead_on;
        self.xl = ExtraLiveness::new();
        self.sig = None;
        self.trail.clear();
        self.baseline = [0.0; 3];
        self.bd_cache.clear();
        self.lm = None;
        self.embedding = None;
        self.identity_id = None;
        self.identity_label = None;
        self.trust = 0.0;
        self.match_conf = 0.0;
    }

    /// Update the pinned marker from the measured point `p` at `now`.
    #[must_use]
    pub fn pinned(&mut self, p: [f64; 2], now: f64) -> [f64; 2] {
        let st = self.kalman.state();
        let v = [st[1][0], st[1][1]];
        let a = [st[2][0], st[2][1]];
        self.marker.update(p, v, now, Some(a), self.fw_last)
    }

    /// Kalman lead prediction at `now`; falls back to `last_xy` before the filter
    /// is initialised (v8 `FaceTrack.pred_xy`).
    #[must_use]
    pub fn pred_xy(&self, now: f64) -> Option<(f64, f64)> {
        if self.pred_init {
            let p = self.predictor.predict_at(now);
            return Some((f64::from(p[0]), f64::from(p[1])));
        }
        if !self.kalman.is_ready() {
            return self.last_xy;
        }
        let p = self.kalman.predict_dt(now - self.kalman.last_time());
        Some((p[0], p[1]))
    }

    /// Store the current smoothed angles as the calibration baseline and reset the
    /// angular tracker (v8 `FaceTrack.calibrate`).
    pub fn calibrate(&mut self) {
        if let (Some(p), Some(y), Some(r)) = (
            self.angles.p.value,
            self.angles.y.value,
            self.angles.r.value,
        ) {
            self.baseline = [p, y, r];
            self.angles.reset();
        }
    }

    /// Adaptive lead horizon in milliseconds for a given speed.
    ///
    /// `lead_min_ms + ts * (lead_max_ms - lead_min_ms)` with
    /// `ts = min(speed / lead_speed_ref, 1)` (v8 lines 1435-1436).
    #[must_use]
    pub fn lead_ms_for_speed(speed: f64, cfg: &Cfg) -> f64 {
        let ref_speed = f64::from(cfg.lead_speed_ref).max(f64::EPSILON);
        let ts = (speed / ref_speed).clamp(0.0, 1.0);
        f64::from(cfg.lead_min_ms) + ts * f64::from(cfg.lead_max_ms - cfg.lead_min_ms)
    }

    /// Recompute `lead_ms` from the current `speed`.
    pub fn update_lead(&mut self, cfg: &Cfg) {
        self.lead_ms = Self::lead_ms_for_speed(self.speed, cfg);
    }

    /// Push a forehead point into the bounded trail.
    pub fn push_trail(&mut self, x: f64, y: f64) {
        self.trail.push_back((x as i32, y as i32));
        while self.trail.len() > self.trail_len {
            self.trail.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aim_core::Preset;

    fn cfg() -> Cfg {
        Cfg::for_preset(Preset::Fortress)
    }

    #[test]
    fn lead_ms_ranges_and_clamps() {
        let c = cfg();
        assert_eq!(FaceTrack::lead_ms_for_speed(0.0, &c), 80.0);
        // Half the reference speed -> midpoint of [80, 220].
        assert_eq!(FaceTrack::lead_ms_for_speed(7.5, &c), 150.0);
        assert_eq!(FaceTrack::lead_ms_for_speed(15.0, &c), 220.0);
        // Above the reference speed clamps to lead_max_ms.
        assert_eq!(FaceTrack::lead_ms_for_speed(100.0, &c), 220.0);
        // Negative speed clamps to lead_min_ms.
        assert_eq!(FaceTrack::lead_ms_for_speed(-3.0, &c), 80.0);
    }

    #[test]
    fn update_lead_tracks_speed() {
        let c = cfg();
        let mut tr = FaceTrack::new(&c, 10.0);
        assert_eq!(tr.lead_ms, 80.0);
        tr.speed = 3.0; // 3/15 = 0.2 -> 80 + 0.2*140 = 108
        tr.update_lead(&c);
        assert!((tr.lead_ms - 108.0).abs() < 1e-9);
        tr.speed = 30.0;
        tr.update_lead(&c);
        assert!((tr.lead_ms - 220.0).abs() < 1e-9);
    }

    #[test]
    fn kalman_init_and_pred_xy() {
        let c = cfg();
        let mut tr = FaceTrack::new(&c, 1.0);
        assert!(!tr.kalman.is_ready());
        assert_eq!(tr.pred_xy(1.0), None);
        // Before the first Kalman update pred_xy falls back to last_xy.
        tr.last_xy = Some((42.0, 24.0));
        assert_eq!(tr.pred_xy(1.0), Some((42.0, 24.0)));

        let (speed, vx, vy) = tr
            .kalman
            .update([100.0, 50.0, 0.0], 1.0, f64::from(c.kf_scale));
        assert_eq!((speed, vx, vy), (0.0, 0.0, 0.0));
        assert!(tr.kalman.is_ready());
        assert_eq!(tr.kalman.state()[0], [100.0, 50.0, 0.0]);

        let (px, py) = tr.pred_xy(1.0).expect("prediction after init");
        assert!((px - 100.0).abs() < 1e-9);
        assert!((py - 50.0).abs() < 1e-9);
        // Prediction at the same timestamp as the last update is the current state.
        assert!((px - 100.0).abs() < 1e-9 && (py - 50.0).abs() < 1e-9);
    }

    #[test]
    fn kalman_tracks_moving_point() {
        let c = cfg();
        let mut tr = FaceTrack::new(&c, 0.0);
        let mut t = 0.0;
        let mut x = 100.0;
        for _ in 0..30 {
            t += 1.0 / 30.0;
            x += 4.0;
            tr.kalman.update([x, 50.0, 0.0], t, f64::from(c.kf_scale));
            tr.last_xy = Some((x, 50.0));
        }
        let (px, py) = tr.pred_xy(t).expect("prediction");
        assert!(px.is_finite() && py.is_finite());
        assert!(px > 150.0, "prediction should follow moving forehead: {px}");
    }

    #[test]
    fn trail_is_bounded_by_cfg() {
        let c = cfg();
        let mut tr = FaceTrack::new(&c, 0.0);
        for i in 0..100 {
            tr.push_trail(f64::from(i), 10.0);
        }
        assert_eq!(tr.trail.len(), c.trail_len as usize);
        assert_eq!(tr.trail.back().copied(), Some((99, 10)));
    }

    #[test]
    fn reset_clears_dynamic_state() {
        let c = cfg();
        let mut tr = FaceTrack::new(&c, 5.0);
        tr.last_xy = Some((1.0, 2.0));
        tr.sig = Some(vec![1.0; 45]);
        tr.embedding = Some(vec![0.5; 4]);
        tr.identity_label = Some("alice".to_string());
        tr.match_conf = 0.9;
        tr.trust = 50.0;
        tr.baseline = [1.0, 2.0, 3.0];
        tr.bd_cache.insert("jawOpen".to_string(), 0.4);
        tr.push_trail(5.0, 6.0);
        tr.kalman
            .update([10.0, 20.0, 0.0], 5.0, f64::from(c.kf_scale));
        let id_before = tr.id;

        tr.reset();
        assert_eq!(tr.id, id_before);
        assert!(!tr.kalman.is_ready());
        assert!(tr.sig.is_none());
        assert!(tr.trail.is_empty());
        assert_eq!(tr.baseline, [0.0; 3]);
        assert!(tr.bd_cache.is_empty());
        assert!(tr.embedding.is_none());
        assert!(tr.identity_label.is_none());
        assert_eq!(tr.match_conf, 0.0);
        assert_eq!(tr.trust, 0.0);
        assert_eq!(tr.expression, "NEUTRAL");
        assert_eq!(tr.fw_last, 150.0);
    }

    #[test]
    fn predictor_drives_pred_xy_when_updated() {
        let mut tr = FaceTrack::new(&cfg(), 0.0);
        tr.predictor.update(1.0, [100.0, 50.0]);
        tr.pred_init = true;
        let (px, py) = tr.pred_xy(1.05).expect("prediction");
        assert!((px - 100.0).abs() < 1.0 && (py - 50.0).abs() < 1.0);
        tr.reset();
        assert!(!tr.pred_init);
    }

    #[test]
    fn calibrate_captures_baseline_and_resets_angles() {
        let mut tr = FaceTrack::new(&cfg(), 0.0);
        tr.calibrate(); // no angles yet -> no-op
        assert_eq!(tr.baseline, [0.0; 3]);
        tr.angles.update(1.0, 10.0, -5.0, 2.0);
        tr.calibrate();
        assert_eq!(tr.baseline, [10.0, -5.0, 2.0]);
        assert!(tr.angles.p.value.is_none());
    }

    #[test]
    fn ids_and_colors_advance() {
        let c = cfg();
        let a = FaceTrack::new(&c, 0.0);
        let b = FaceTrack::new(&c, 0.0);
        assert!(b.id > a.id);
        assert_eq!(
            a.color,
            TRACK_COLORS[((a.id - 1) as usize) % TRACK_COLORS.len()]
        );
        assert_eq!(
            b.color,
            TRACK_COLORS[((b.id - 1) as usize) % TRACK_COLORS.len()]
        );
        reset_track_ids();
        assert!(next_track_id() >= 1);
    }
}
