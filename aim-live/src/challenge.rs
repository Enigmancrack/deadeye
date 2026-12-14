//! v8 `LivenessChallenge`: periodic active liveness challenges.

/// Challenge action names (v8 `LivenessChallenge.ACTIONS`).
pub const ACTIONS: [&str; 5] = [
    "BLINK_TWICE",
    "TURN_LEFT",
    "TURN_RIGHT",
    "NOD",
    "OPEN_MOUTH",
];

/// Minimal track fields consumed/updated by the challenge.
#[derive(Clone, Debug, Default)]
pub struct ChallengeTrack {
    /// Cumulative blink count.
    pub blink_count: i64,
    /// Smoothed yaw degrees.
    pub yaw: f64,
    /// Smoothed pitch degrees.
    pub pitch: f64,
    /// Blendshape jawOpen.
    pub jaw_open: f64,
    /// Spoof liveness verification deadline.
    pub live_verified_until: f64,
}

/// v8 `LivenessChallenge`.
#[derive(Clone, Debug)]
pub struct LivenessChallenge {
    /// Whether a challenge is active.
    pub active: bool,
    /// Current action name.
    pub action: Option<String>,
    /// Challenge start timestamp.
    pub start_t: f64,
    /// Challenge timeout in seconds.
    pub timeout: f64,
    /// Blink count at challenge start.
    pub blink_start: i64,
    /// Last successful challenge time.
    pub last_ok_t: f64,
    /// Last failed challenge time.
    pub last_fail_t: f64,
    /// Last auto-start scheduling time.
    pub last_scheduled: f64,
    /// Success count.
    pub pass_count: i64,
    /// Failure count.
    pub fail_count: i64,
    /// Auto-start interval in seconds.
    pub interval: f64,
}

impl Default for LivenessChallenge {
    fn default() -> Self {
        Self::new()
    }
}

impl LivenessChallenge {
    /// New challenge scheduler.
    pub fn new() -> Self {
        Self {
            active: false,
            action: None,
            start_t: 0.0,
            timeout: 6.0,
            blink_start: 0,
            last_ok_t: 0.0,
            last_fail_t: 0.0,
            last_scheduled: 0.0,
            pass_count: 0,
            fail_count: 0,
            interval: 45.0,
        }
    }

    /// Begin a challenge with an explicit action.
    pub fn start(&mut self, now: f64, blink_count: i64, action: &str) {
        self.active = true;
        self.action = Some(action.to_string());
        self.start_t = now;
        self.blink_start = blink_count;
    }

    /// Attempt to auto-start a challenge. Deterministic action choice
    /// (v8 uses random choice; callers needing another choice use
    /// [`Self::maybe_auto_start_with_choice`]).
    pub fn maybe_auto_start(&mut self, now: f64, track_blink_count: Option<i64>) {
        self.maybe_auto_start_with_choice(now, track_blink_count, ACTIONS[0]);
    }

    /// Auto-start with an explicit action selection.
    pub fn maybe_auto_start_with_choice(
        &mut self,
        now: f64,
        track_blink_count: Option<i64>,
        action: &str,
    ) {
        let bc = match track_blink_count {
            Some(v) => v,
            None => return,
        };
        if self.active {
            return;
        }
        if now - self.last_scheduled < self.interval {
            return;
        }
        self.start(now, bc, action);
        self.last_scheduled = now;
    }

    /// Cancel any active challenge.
    pub fn cancel(&mut self) {
        self.active = false;
        self.action = None;
    }

    /// Evaluate an active challenge against the current track.
    pub fn update(&mut self, now: f64, tr: &mut ChallengeTrack) {
        if !self.active {
            return;
        }
        let action = match &self.action {
            Some(a) => a.clone(),
            None => return,
        };
        let el = now - self.start_t;
        let ok = match action.as_str() {
            "BLINK_TWICE" => tr.blink_count - self.blink_start >= 2,
            "TURN_LEFT" => tr.yaw > 22.0,
            "TURN_RIGHT" => tr.yaw < -22.0,
            "NOD" => tr.pitch.abs() > 15.0,
            "OPEN_MOUTH" => tr.jaw_open > 0.5,
            _ => false,
        };
        if ok {
            self.active = false;
            self.last_ok_t = now;
            self.pass_count += 1;
            tr.live_verified_until = now + 20.0;
        } else if el > self.timeout {
            self.active = false;
            self.last_fail_t = now;
            self.fail_count += 1;
        }
    }

    /// Current UI label, if any.
    pub fn label(&self, now: f64) -> Option<String> {
        if self.active {
            let remaining = self.timeout - (now - self.start_t);
            Some(format!(
                "VYZVA: {} ({:.1}s)",
                self.action.as_deref().unwrap_or(""),
                remaining
            ))
        } else if now - self.last_ok_t < 2.0 {
            Some("LIVE OK".to_string())
        } else if now - self.last_fail_t < 2.0 {
            Some("LIVE FAIL".to_string())
        } else {
            None
        }
    }
}
