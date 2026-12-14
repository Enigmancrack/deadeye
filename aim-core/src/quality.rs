//! `QualityManager` — the v8 FPS-EMA auto-quality controller (lines 427-439).
//!
//! v8 reads `time.monotonic()`; here the caller passes the elapsed seconds since the previous
//! `update`, which keeps the controller deterministic and unit-testable.

use crate::preset::Preset;
use crate::thresholds::{
    QUALITY_DOWN_FPS_HARD, QUALITY_DOWN_FPS_SOFT, QUALITY_DWELL_S, QUALITY_FPS_EMA_ALPHA,
    QUALITY_FPS_EMA_SEED, QUALITY_LEVEL_NAMES, QUALITY_UP_FPS,
};

/// HUD quality level 0..=3 (`LOW`, `MID`, `HIGH`, `MAX`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QualityLevel {
    /// Level 0 — emergency downgrade.
    Low = 0,
    /// Level 1.
    Mid = 1,
    /// Level 2 — the BALANCED/QUALITY starting level.
    High = 2,
    /// Level 3 — the FORTRESS starting level.
    #[default]
    Max = 3,
}

impl QualityLevel {
    /// Clamp a raw level into `0..=3`.
    pub const fn from_u8(level: u8) -> Self {
        match level {
            0 => QualityLevel::Low,
            1 => QualityLevel::Mid,
            2 => QualityLevel::High,
            _ => QualityLevel::Max,
        }
    }

    /// Raw level.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// v8 `QualityManager.name()` string.
    pub const fn name(self) -> &'static str {
        QUALITY_LEVEL_NAMES[self as usize]
    }
}

/// FPS-EMA quality controller; owns the level and the EMA seen by the HUD.
#[derive(Clone, Copy, Debug)]
pub struct QualityManager {
    level: QualityLevel,
    /// Smoothed FPS (v8 `fps_ema`, seeded at 30).
    pub fps_ema: f32,
    frames: u64,
    since_change_s: f32,
    down: u32,
    up: u32,
}

impl QualityManager {
    /// v8 `QualityManager(level=...)`; the level is clamped to `0..=3`.
    pub fn new(level: u8) -> Self {
        Self {
            level: QualityLevel::from_u8(level),
            fps_ema: QUALITY_FPS_EMA_SEED,
            frames: 0,
            since_change_s: 0.0,
            down: 0,
            up: 0,
        }
    }

    /// v8 `Session.__init__`: level 3 for FORTRESS, level 2 otherwise.
    pub fn for_preset(preset: Preset) -> Self {
        Self::new(if preset == Preset::Fortress { 3 } else { 2 })
    }

    /// Current quality level.
    pub fn level(&self) -> QualityLevel {
        self.level
    }

    /// Current level name (`LOW`/`MID`/`HIGH`/`MAX`).
    pub fn level_name(&self) -> &'static str {
        self.level.name()
    }

    /// Frames fed through [`QualityManager::update`] so far (v8 `self.i`).
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Number of downgrades so far.
    pub fn down_count(&self) -> u32 {
        self.down
    }

    /// Number of upgrades so far.
    pub fn up_count(&self) -> u32 {
        self.up
    }

    /// v8 `QualityManager.update(fps)`: EMA, 2 s dwell, then hard/soft downgrade or upgrade.
    pub fn update(&mut self, fps: f32, dt_s: f32) {
        self.frames += 1;
        self.fps_ema = (1.0 - QUALITY_FPS_EMA_ALPHA) * self.fps_ema + QUALITY_FPS_EMA_ALPHA * fps;
        self.since_change_s += dt_s.max(0.0);
        if self.since_change_s < QUALITY_DWELL_S {
            return;
        }
        let hard = self.fps_ema < QUALITY_DOWN_FPS_HARD && self.level > QualityLevel::Low;
        let soft = self.fps_ema < QUALITY_DOWN_FPS_SOFT && self.level > QualityLevel::Mid;
        if hard || soft {
            self.level = QualityLevel::from_u8(self.level.as_u8() - 1);
            self.down += 1;
            self.since_change_s = 0.0;
        } else if self.fps_ema > QUALITY_UP_FPS && self.level < QualityLevel::Max {
            self.level = QualityLevel::from_u8(self.level.as_u8() + 1);
            self.up += 1;
            self.since_change_s = 0.0;
        }
    }

    /// v8 `QualityManager.every(n)`: true every `n`-th processed frame.
    pub fn every(&self, n: u32) -> bool {
        self.frames % u64::from(n.max(1)) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_start_levels_match_v8() {
        assert_eq!(
            QualityManager::for_preset(Preset::Fortress).level_name(),
            "MAX"
        );
        assert_eq!(
            QualityManager::for_preset(Preset::Quality).level_name(),
            "HIGH"
        );
        assert_eq!(
            QualityManager::for_preset(Preset::Fast).level_name(),
            "HIGH"
        );
        assert_eq!(QualityManager::new(9).level_name(), "MAX");
        assert_eq!(QualityManager::new(0).level_name(), "LOW");
    }

    #[test]
    fn ema_matches_v8_formula() {
        let mut qm = QualityManager::new(3);
        qm.update(10.0, 0.033);
        let expected = 0.88 * 30.0 + 0.12 * 10.0;
        assert!((qm.fps_ema - expected).abs() < 1e-4);
    }

    #[test]
    fn dwell_blocks_fast_changes() {
        let mut qm = QualityManager::new(3);
        qm.update(1.0, 0.5);
        assert_eq!(qm.level(), QualityLevel::Max);
        assert_eq!(qm.down_count(), 0);
        // EMA is 26.5 then 23.5: below the 22 soft floor only on the third sample.
        qm.update(1.0, 2.0);
        assert_eq!(qm.level(), QualityLevel::Max);
        qm.update(1.0, 2.0);
        assert_eq!(qm.level(), QualityLevel::High);
        assert_eq!(qm.down_count(), 1);
    }

    #[test]
    fn hard_and_soft_branches() {
        // EMA sits near the hard floor; level drops from 3 to 2 on the soft branch because
        // 0.88*30 + 0.12*1 = 26.52 > 22 is false → hard branch applies.
        let mut qm = QualityManager::new(3);
        for _ in 0..40 {
            qm.update(1.0, 0.2);
        }
        assert!(qm.level() < QualityLevel::Max);
        assert!(qm.down_count() >= 1);

        // Sustained high FPS must climb back up.
        let mut qm2 = QualityManager::new(0);
        for _ in 0..60 {
            qm2.update(60.0, 0.2);
        }
        assert_eq!(qm2.level(), QualityLevel::Max);
        assert!(qm2.up_count() >= 1);
    }

    #[test]
    fn every_n_frame_cadence() {
        let mut qm = QualityManager::new(3);
        for _ in 0..10 {
            qm.update(30.0, 0.0);
        }
        assert_eq!(qm.frames(), 10);
        assert!(qm.every(5));
        assert!(qm.every(10));
        assert!(qm.every(0), "n=0 is clamped to 1");
    }
}
