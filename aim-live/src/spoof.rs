//! v8 `SpoofSensor`: fuses liveness signals into score/hard_score/reasons.

use aim_vision::Gray;
use std::collections::VecDeque;

use crate::extra_liveness::ExtraLiveness;
use crate::util::{intern_reason, laplacian_var_scratch, ReasonSet};

/// Flag weights (v8 `SpoofSensor.W`).
pub const W_STATIC: f64 = 30.0;
/// Weight NO_BLINK.
pub const W_NO_BLINK: f64 = 20.0;
/// Weight NO_MICRO.
pub const W_NO_MICRO: f64 = 15.0;
/// Weight FLAT_TEX.
pub const W_FLAT_TEX: f64 = 20.0;
/// Weight BLOWN.
pub const W_BLOWN: f64 = 15.0;
/// Weight SCREEN.
pub const W_SCREEN: f64 = 45.0;
/// Weight NO_RPPG.
pub const W_NO_RPPG: f64 = 15.0;
/// Weight MOIRE.
pub const W_MOIRE: f64 = 25.0;
/// Weight LOW_TREMOR.
pub const W_LOW_TREMOR: f64 = 10.0;
/// Weight FLAT_DEPTH.
pub const W_FLAT_DEPTH: f64 = 40.0;
/// Weight SHARP_EDGE.
pub const W_SHARP_EDGE: f64 = 20.0;
/// Weight GAZE_STUCK.
pub const W_GAZE_STUCK: f64 = 10.0;
/// Weight STATIC_FACE.
pub const W_STATIC_FACE: f64 = 20.0;
/// Weight RIGID_SHEET.
pub const W_RIGID_SHEET: f64 = 8.0;
/// Weight BORDER_RECT.
pub const W_BORDER_RECT: f64 = 10.0;
/// Weight NEURAL_SPOOF.
pub const W_NEURAL_SPOOF: f64 = 50.0;

/// Weight for a reason flag.
pub fn reason_weight(r: &str) -> f64 {
    match r {
        "STATIC" => W_STATIC,
        "NO_BLINK" => W_NO_BLINK,
        "NO_MICRO" => W_NO_MICRO,
        "FLAT_TEX" => W_FLAT_TEX,
        "BLOWN" => W_BLOWN,
        "SCREEN" => W_SCREEN,
        "NO_RPPG" => W_NO_RPPG,
        "MOIRE" => W_MOIRE,
        "LOW_TREMOR" => W_LOW_TREMOR,
        "FLAT_DEPTH" => W_FLAT_DEPTH,
        "SHARP_EDGE" => W_SHARP_EDGE,
        "GAZE_STUCK" => W_GAZE_STUCK,
        "STATIC_FACE" => W_STATIC_FACE,
        "RIGID_SHEET" => W_RIGID_SHEET,
        "BORDER_RECT" => W_BORDER_RECT,
        "NEURAL_SPOOF" => W_NEURAL_SPOOF,
        _ => 0.0,
    }
}

/// Whether a reason is a hard flag.
pub fn is_hard_reason(r: &str) -> bool {
    matches!(r, "SCREEN" | "MOIRE" | "FLAT_DEPTH" | "NEURAL_SPOOF")
}

/// Source of extra-liveness flags.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // Extra is large by design; Stub is test-only
pub enum XlSource {
    /// Real `ExtraLiveness`.
    Extra(ExtraLiveness),
    /// Test/stub constant flags.
    Stub(Vec<String>),
}

/// Per-frame inputs to [`SpoofSensor::update`].
#[derive(Clone, Debug)]
pub struct SpoofInput<'a> {
    /// Frame timestamp.
    pub now: f64,
    /// Normalized face center `(x, y)`.
    pub xy: [f64; 2],
    /// Six blendshape values.
    pub bv: &'a [f64],
    /// Grayscale face region, if available.
    pub fg: Option<&'a Gray>,
    /// Last blink timestamp.
    pub blt: Option<f64>,
    /// rPPG heart rate estimate.
    pub bpm: Option<f64>,
    /// rPPG quality `[0, 1]`.
    pub bq: f64,
    /// Moire score.
    pub moi: f64,
    /// Micro-tremor energy.
    pub trm: f64,
    /// Depth consistency metric.
    pub dep: f64,
    /// Boundary sharpness metric.
    pub shp: f64,
    /// Normalized gaze.
    pub gaze: [f64; 2],
    /// Whether texture checks are enabled.
    pub rtxt: bool,
    /// Whether moire checks are enabled.
    pub rmoi: bool,
    /// Whether rPPG checks are enabled.
    pub rrppg: bool,
    /// Whether neural PAD spoof check is enabled.
    pub use_neural: bool,
}

/// v8 `SpoofSensor`.
#[derive(Clone, Debug)]
pub struct SpoofSensor {
    /// Recent face positions `(now, x, y)`, 2.5 s window.
    pub pos: VecDeque<(f64, f64, f64)>,
    /// Raw blendshape arrays (v8 quirk: indexed `[0]` as timestamp when pruning).
    pub blend: VecDeque<Vec<f64>>,
    /// First frame timestamp.
    pub first_seen: Option<f64>,
    /// Soft spoof score.
    pub score: f64,
    /// Hard spoof score.
    pub hard_score: f64,
    /// Active reason flags.
    pub reasons: Vec<String>,
    /// Screen quad presence (not cleared by reset).
    pub screen_quad: Option<Vec<[i32; 2]>>,
    /// Verification deadline (not cleared by reset).
    pub live_verified_until: f64,
    /// Recent gaze history `(now, gx, gy)`, max 90.
    pub gaze_hist: VecDeque<(f64, f64, f64)>,
    /// Parallax 3D decision.
    pub parallax_3d: Option<bool>,
    /// Extra liveness source.
    pub xl: Option<XlSource>,
    /// Neural PAD live probability.
    pub neural_live: f64,
    /// Neural PAD print probability.
    pub neural_print: f64,
    /// Neural PAD replay probability.
    pub neural_replay: f64,
    blend_pool: Vec<Vec<f64>>,
    reason_pool: Vec<String>,
    lap_vals: Vec<f64>,
}

impl Default for SpoofSensor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpoofSensor {
    /// New sensor.
    pub fn new() -> Self {
        Self {
            pos: VecDeque::with_capacity(256),
            blend: VecDeque::with_capacity(256),
            first_seen: None,
            score: 0.0,
            hard_score: 0.0,
            reasons: Vec::with_capacity(20),
            screen_quad: None,
            live_verified_until: 0.0,
            gaze_hist: VecDeque::with_capacity(128),
            parallax_3d: None,
            xl: None,
            neural_live: 0.0,
            neural_print: 0.0,
            neural_replay: 0.0,
            blend_pool: (0..100).map(|_| Vec::with_capacity(8)).collect(),
            reason_pool: (0..20).map(|_| String::with_capacity(16)).collect(),
            lap_vals: Vec::with_capacity(64 * 64),
        }
    }

    fn recycle_reasons(&mut self) {
        while let Some(s) = self.reasons.pop() {
            self.reason_pool.push(s);
        }
    }

    fn recycle_blends(&mut self) {
        while let Some(mut b) = self.blend.pop_front() {
            b.clear();
            self.blend_pool.push(b);
        }
    }

    /// Reset dynamic state (keeps `screen_quad` and `live_verified_until`).
    pub fn reset(&mut self) {
        self.pos.clear();
        self.recycle_blends();
        self.first_seen = None;
        self.score = 0.0;
        self.hard_score = 0.0;
        self.recycle_reasons();
        self.gaze_hist.clear();
        self.parallax_3d = None;
        self.xl = None;
        self.neural_live = 0.0;
        self.neural_print = 0.0;
        self.neural_replay = 0.0;
    }

    /// Set neural PAD outputs; ignored when `live` is `None`.
    pub fn set_neural(&mut self, live: Option<f64>, print: f64, replay: f64) {
        if let Some(l) = live {
            self.neural_live = l;
            self.neural_print = print;
            self.neural_replay = replay;
        }
    }

    fn extra_from_xl(&mut self, now: f64) -> ReasonSet {
        match self.xl.as_mut() {
            Some(XlSource::Extra(e)) => e.flag_set(now),
            Some(XlSource::Stub(v)) => {
                let mut rs = ReasonSet::new();
                for s in v.iter() {
                    if let Some(r) = intern_reason(s) {
                        rs.push(r);
                    }
                }
                rs
            }
            None => ReasonSet::new(),
        }
    }

    /// Process one frame; returns `(score, hard_score, reasons)`.
    pub fn update(&mut self, inp: &SpoofInput<'_>) -> (f64, f64, Vec<String>) {
        let extra = self.extra_from_xl(inp.now);
        let (score, hard, flags) = self.update_flags(inp, extra);
        let out = flags.iter().map(str::to_string).collect();
        (score, hard, out)
    }

    /// Zero-allocation steady-state update; `extra` carries extra-liveness flags.
    pub fn update_flags(
        &mut self,
        inp: &SpoofInput<'_>,
        extra: ReasonSet,
    ) -> (f64, f64, ReasonSet) {
        let now = inp.now;
        if self.first_seen.is_none() {
            self.first_seen = Some(now);
        }
        while let Some(&(t, _, _)) = self.pos.front() {
            if now - t > 2.5 {
                self.pos.pop_front();
            } else {
                break;
            }
        }
        while let Some(b) = self.blend.front() {
            let t = b.first().copied().unwrap_or(0.0);
            if now - t > 2.5 {
                if let Some(mut old) = self.blend.pop_front() {
                    old.clear();
                    self.blend_pool.push(old);
                }
            } else {
                break;
            }
        }
        self.pos.push_back((now, inp.xy[0], inp.xy[1]));
        let mut bvec = self
            .blend_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(inp.bv.len().max(8)));
        bvec.clear();
        bvec.extend_from_slice(inp.bv);
        self.blend.push_back(bvec);
        self.gaze_hist.push_back((now, inp.gaze[0], inp.gaze[1]));
        while self.gaze_hist.len() > 90 {
            self.gaze_hist.pop_front();
        }
        let mut reasons = ReasonSet::new();
        let first = self.first_seen.unwrap_or(now);

        if self.pos.len() >= 15 {
            let n = self.pos.len() as f64;
            let mut sx = 0.0f64;
            let mut sy = 0.0f64;
            let mut xmin = f32::INFINITY;
            let mut xmax = f32::NEG_INFINITY;
            let mut ymin = f32::INFINITY;
            let mut ymax = f32::NEG_INFINITY;
            for p in &self.pos {
                let xv = p.1 as f32;
                let yv = p.2 as f32;
                sx += xv as f64;
                sy += yv as f64;
                xmin = xmin.min(xv);
                xmax = xmax.max(xv);
                ymin = ymin.min(yv);
                ymax = ymax.max(yv);
            }
            let mean_x = sx / n;
            let mean_y = sy / n;
            let mut vx = 0.0f64;
            let mut vy = 0.0f64;
            for p in &self.pos {
                let xv = p.1 as f32;
                let yv = p.2 as f32;
                vx += (xv as f64 - mean_x).powi(2);
                vy += (yv as f64 - mean_y).powi(2);
            }
            let var_x = vx / n;
            let var_y = vy / n;
            let std_max = var_x.sqrt().max(var_y.sqrt());
            let range_max = (xmax - xmin).max(ymax - ymin) as f64;
            if std_max < 1.5 && range_max < 4.0 {
                reasons.push("STATIC");
            }
        }
        if now - first > 6.0 {
            let ok = match inp.blt {
                None => true,
                Some(t) => now - t > 6.0,
            };
            if ok {
                reasons.push("NO_BLINK");
            }
        }
        if self.blend.len() >= 20 && inp.bv.iter().any(|&v| v != 0.0) {
            let dims = inp.bv.len();
            if dims > 0 {
                let n = self.blend.len() as f64;
                let mut max_var = 0.0f64;
                for d in 0..dims {
                    let sum = self
                        .blend
                        .iter()
                        .map(|r| r.get(d).copied().unwrap_or(0.0))
                        .sum::<f64>();
                    let mean = sum / n;
                    let var = self
                        .blend
                        .iter()
                        .map(|r| {
                            let v = r.get(d).copied().unwrap_or(0.0);
                            (v - mean) * (v - mean)
                        })
                        .sum::<f64>()
                        / n;
                    max_var = max_var.max(var);
                }
                if max_var < 1.5e-3 {
                    reasons.push("NO_MICRO");
                }
            }
        }
        if inp.rtxt {
            if let Some(fg) = inp.fg {
                if fg.width() > 0 && fg.height() > 0 {
                    if laplacian_var_scratch(fg, &mut self.lap_vals) < 35.0 {
                        reasons.push("FLAT_TEX");
                    }
                    let total = fg.as_slice().len();
                    let blown = fg.as_slice().iter().filter(|&&v| v > 235).count();
                    if total > 0 && blown as f64 / total as f64 > 0.05 {
                        reasons.push("BLOWN");
                    }
                }
            }
        }
        if self.screen_quad.is_some() {
            reasons.push("SCREEN");
        }
        if inp.rrppg && now - first > 8.0 {
            let ok = inp.bpm.is_none() || inp.bq < 0.35;
            if ok {
                reasons.push("NO_RPPG");
            }
        }
        if inp.rmoi && inp.moi > 0.18 {
            reasons.push("MOIRE");
        }
        if now - first > 2.0 && inp.trm < 0.15 && reasons.contains("STATIC") {
            reasons.push("LOW_TREMOR");
        }
        if self.parallax_3d == Some(false) {
            reasons.push("FLAT_DEPTH");
        }
        if inp.shp > 180.0 {
            if let Some(fg) = inp.fg {
                if fg.width() > 0 && fg.height() > 0 {
                    let slice = fg.as_slice();
                    let n = slice.len() as f64;
                    let m = slice.iter().map(|&v| v as f64).sum::<f64>() / n;
                    let var = slice.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n;
                    if var.sqrt() > 40.0 {
                        reasons.push("SHARP_EDGE");
                    }
                }
            }
        }
        if self.gaze_hist.len() >= 60 && now - first > 4.0 {
            let n = self.gaze_hist.len() as f64;
            let mut sx = 0.0f64;
            let mut sy = 0.0f64;
            for p in &self.gaze_hist {
                sx += (p.1 as f32) as f64;
                sy += (p.2 as f32) as f64;
            }
            let mx = sx / n;
            let my = sy / n;
            let mut vx = 0.0f64;
            let mut vy = 0.0f64;
            for p in &self.gaze_hist {
                let xv = p.1 as f32;
                let yv = p.2 as f32;
                vx += (xv as f64 - mx).powi(2);
                vy += (yv as f64 - my).powi(2);
            }
            let vr_x = vx / n;
            let vr_y = vy / n;
            if vr_x.sqrt().max(vr_y.sqrt()) < 0.02 {
                reasons.push("GAZE_STUCK");
            }
        }
        for r in extra.iter() {
            reasons.push(r);
        }
        if inp.use_neural && self.neural_live > 0.0 && self.neural_live < 0.60 {
            reasons.push("NEURAL_SPOOF");
        }
        let mut base = 0.0f64;
        let mut hs = 0.0f64;
        for r in reasons.iter() {
            let w = reason_weight(r);
            base += w;
            if is_hard_reason(r) {
                hs += w;
            }
        }
        if now < self.live_verified_until {
            base *= 0.4;
            hs *= 0.3;
        }
        self.score = base.min(100.0);
        self.hard_score = hs.min(100.0);
        self.recycle_reasons();
        for r in reasons.iter() {
            let mut s = self.reason_pool.pop().unwrap_or_default();
            s.clear();
            s.push_str(r);
            self.reasons.push(s);
        }
        (self.score, self.hard_score, reasons)
    }
}
