//! Timing statistics for the performance gate (p50/p95 per stage, no allocation).
//!
//! [`TimingStats`] is a fixed ring buffer of [`TIMING_WINDOW`] f32 milliseconds values;
//! percentiles use numpy's default linear interpolation so numbers are directly comparable
//! with the Python baseline in the spec.

use std::cmp::Ordering;
use std::time::Instant;

/// Number of samples kept per stage (≈ 4 s at 60 FPS, 8.5 s at 30 FPS).
pub const TIMING_WINDOW: usize = 256;

/// Ring buffer of stage durations in milliseconds.
#[derive(Clone, Debug)]
pub struct TimingStats {
    samples: [f32; TIMING_WINDOW],
    next: usize,
    len: usize,
}

impl TimingStats {
    /// Empty statistics.
    pub const fn new() -> Self {
        Self {
            samples: [0.0; TIMING_WINDOW],
            next: 0,
            len: 0,
        }
    }

    /// Record one measurement, overwriting the oldest sample once the window is full.
    pub fn push(&mut self, ms: f32) {
        self.samples[self.next] = ms;
        self.next = (self.next + 1) % TIMING_WINDOW;
        if self.len < TIMING_WINDOW {
            self.len += 1;
        }
    }

    /// Drop every sample.
    pub fn clear(&mut self) {
        self.next = 0;
        self.len = 0;
    }

    /// Number of samples currently held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when nothing was recorded yet.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Most recent sample, if any.
    pub fn latest(&self) -> Option<f32> {
        if self.len == 0 {
            None
        } else {
            Some(self.samples[(self.next + TIMING_WINDOW - 1) % TIMING_WINDOW])
        }
    }

    /// Arithmetic mean in milliseconds (`0.0` when empty).
    pub fn mean(&self) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let sum: f64 = self.samples[..self.len].iter().map(|v| f64::from(*v)).sum();
        (sum / self.len as f64) as f32
    }

    /// Smallest sample.
    pub fn min(&self) -> f32 {
        self.samples[..self.len]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
    }

    /// Largest sample.
    pub fn max(&self) -> f32 {
        self.samples[..self.len]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Percentile in `0..=100` with linear interpolation between neighbours.
    pub fn percentile(&self, percent: f32) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let mut scratch = [0.0f32; TIMING_WINDOW];
        scratch[..self.len].copy_from_slice(&self.samples[..self.len]);
        let sorted = &mut scratch[..self.len];
        sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        if self.len == 1 {
            return sorted[0];
        }
        let p = percent.clamp(0.0, 100.0) / 100.0;
        let rank = p * (self.len as f32 - 1.0);
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        if lo == hi {
            sorted[lo]
        } else {
            let frac = rank - lo as f32;
            sorted[lo] + (sorted[hi] - sorted[lo]) * frac
        }
    }

    /// Median (p50).
    pub fn p50(&self) -> f32 {
        self.percentile(50.0)
    }

    /// 95th percentile.
    pub fn p95(&self) -> f32 {
        self.percentile(95.0)
    }

    /// 99th percentile.
    pub fn p99(&self) -> f32 {
        self.percentile(99.0)
    }
}

impl Default for TimingStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Pipeline stage a duration belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// V4L2 dequeue + colour conversion.
    Capture = 0,
    /// Resize to processing resolution.
    Resize,
    /// BGR → RGB / gray / YCrCb.
    Color,
    /// MediaPipe detect_for_video.
    Landmarks,
    /// ArcFace embedding (off-thread, still measured).
    Identity,
    /// MiniFASNet PAD score.
    Pad,
    /// HUD render.
    Hud,
    /// Whole frame.
    Total,
}

impl Stage {
    /// All stages in index order.
    pub const ALL: [Stage; 8] = [
        Stage::Capture,
        Stage::Resize,
        Stage::Color,
        Stage::Landmarks,
        Stage::Identity,
        Stage::Pad,
        Stage::Hud,
        Stage::Total,
    ];

    /// Index into [`StageTimers`]'s array.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Short lowercase label for the terminal status line.
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Capture => "capture",
            Stage::Resize => "resize",
            Stage::Color => "color",
            Stage::Landmarks => "landmarks",
            Stage::Identity => "identity",
            Stage::Pad => "pad",
            Stage::Hud => "hud",
            Stage::Total => "total",
        }
    }
}

/// One [`TimingStats`] per [`Stage`].
#[derive(Clone, Debug, Default)]
pub struct StageTimers {
    stats: [TimingStats; 8],
}

impl StageTimers {
    /// Empty timers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a duration for one stage.
    pub fn record(&mut self, stage: Stage, ms: f32) {
        self.stats[stage.index()].push(ms);
    }

    /// Statistics for one stage.
    pub fn stats(&self, stage: Stage) -> &TimingStats {
        &self.stats[stage.index()]
    }

    /// Drop every sample of every stage.
    pub fn clear(&mut self) {
        for stats in &mut self.stats {
            stats.clear();
        }
    }
}

/// Wall-clock stopwatch for one measured block (`Stopwatch::start()` … `elapsed_ms()`).
#[derive(Clone, Debug)]
pub struct Stopwatch {
    start: Instant,
}

impl Stopwatch {
    /// Start the clock now.
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Milliseconds since start.
    pub fn elapsed_ms(&self) -> f32 {
        self.start.elapsed().as_secs_f32() * 1000.0
    }

    /// Reset the clock to now.
    pub fn restart(&mut self) {
        self.start = Instant::now();
    }
}

impl Default for Stopwatch {
    fn default() -> Self {
        Self::start()
    }
}

/// Raw FPS from consecutive frame timestamps, like v8 `raw_fps = 1/max(now-prev, 1e-6)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FpsMeter {
    last_s: Option<f64>,
}

impl FpsMeter {
    /// No previous tick.
    pub const fn new() -> Self {
        Self { last_s: None }
    }

    /// Forget the previous tick (call after a preset rebuild).
    pub fn reset(&mut self) {
        self.last_s = None;
    }

    /// Feed a monotonic timestamp in seconds; returns the instantaneous FPS (`0.0` on the first
    /// tick, matching v8's first-frame behaviour where no delta exists).
    pub fn tick(&mut self, now_s: f64) -> f32 {
        let fps = match self.last_s {
            Some(prev) => {
                let dt = (now_s - prev).max(1e-6);
                (1.0 / dt) as f32
            }
            None => 0.0,
        };
        self.last_s = Some(now_s);
        fps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stats_are_zero() {
        let stats = TimingStats::new();
        assert!(stats.is_empty());
        assert_eq!(stats.len(), 0);
        assert_eq!(stats.mean(), 0.0);
        assert_eq!(stats.p50(), 0.0);
        assert_eq!(stats.p95(), 0.0);
        assert_eq!(stats.latest(), None);
    }

    #[test]
    fn known_samples_match_numpy_percentile() {
        let mut stats = TimingStats::new();
        for v in 1..=100 {
            stats.push(v as f32);
        }
        assert_eq!(stats.len(), 100);
        assert!((stats.mean() - 50.5).abs() < 1e-4);
        assert!((stats.p50() - 50.5).abs() < 1e-4);
        assert!((stats.p95() - 95.05).abs() < 1e-3);
        assert!((stats.p99() - 99.01).abs() < 1e-3);
        assert!((stats.min() - 1.0).abs() < f32::EPSILON);
        assert!((stats.max() - 100.0).abs() < f32::EPSILON);
        assert_eq!(stats.latest(), Some(100.0));
    }

    #[test]
    fn ring_buffer_keeps_newest_window() {
        let mut stats = TimingStats::new();
        for v in 0..(TIMING_WINDOW + 50) {
            stats.push(v as f32);
        }
        assert_eq!(stats.len(), TIMING_WINDOW);
        assert_eq!(stats.latest(), Some((TIMING_WINDOW + 49) as f32));
        assert!((stats.min() - 50.0).abs() < f32::EPSILON);
        assert!((stats.max() - (TIMING_WINDOW + 49) as f32).abs() < f32::EPSILON);
        stats.clear();
        assert!(stats.is_empty());
    }

    #[test]
    fn stage_timers_route_samples() {
        let mut timers = StageTimers::new();
        timers.record(Stage::Landmarks, 11.5);
        timers.record(Stage::Landmarks, 12.0);
        timers.record(Stage::Hud, 0.4);
        assert_eq!(timers.stats(Stage::Landmarks).len(), 2);
        assert!((timers.stats(Stage::Landmarks).mean() - 11.75).abs() < 1e-4);
        assert!((timers.stats(Stage::Hud).p95() - 0.4).abs() < 1e-6);
        assert!(timers.stats(Stage::Capture).is_empty());
        for stage in Stage::ALL {
            assert_eq!(timers.stats(stage).len(), timers.stats(stage).len());
        }
        timers.clear();
        assert!(timers.stats(Stage::Hud).is_empty());
    }

    #[test]
    fn fps_meter_uses_delta() {
        let mut meter = FpsMeter::new();
        assert_eq!(meter.tick(10.0), 0.0);
        assert!((meter.tick(10.5) - 2.0).abs() < 1e-3);
        assert!(meter.tick(10.5) > 1000.0, "guarded against a zero delta");
        meter.reset();
        assert_eq!(meter.tick(20.0), 0.0);
    }

    #[test]
    fn stopwatch_monotonic() {
        let mut sw = Stopwatch::start();
        let first = sw.elapsed_ms();
        sw.restart();
        let second = sw.elapsed_ms();
        assert!(first >= 0.0);
        assert!(second <= first + 1e-3);
    }
}
