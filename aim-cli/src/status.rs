//! Terminal status line (headless and windowed), fixed-interval emitter.

/// Fixed interval between terminal status lines in seconds.
pub const STATUS_INTERVAL_S: f64 = 0.5;

/// Time-based throttle: `due(elapsed)` is true once per `STATUS_INTERVAL_S`.
#[derive(Debug, Clone)]
pub struct StatusThrottle {
    next_s: f64,
}

impl Default for StatusThrottle {
    fn default() -> Self {
        Self::new()
    }
}

impl StatusThrottle {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_s: STATUS_INTERVAL_S,
        }
    }

    /// Consume one due window and return true when a line should print now.
    pub fn due(&mut self, elapsed_s: f64) -> bool {
        if elapsed_s >= self.next_s {
            while self.next_s <= elapsed_s {
                self.next_s += STATUS_INTERVAL_S;
            }
            true
        } else {
            false
        }
    }
}

/// Data shown on one status line.
#[derive(Debug, Clone)]
pub struct StatusSample<'a> {
    pub elapsed_s: f64,
    pub frame: u64,
    pub fps: f32,
    pub fps_ema: f32,
    pub latency_ms: f32,
    pub preset: &'a str,
    pub faces: usize,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

/// Format one v8-style terminal status line with fps/latency/preset.
#[must_use]
pub fn format_status(s: &StatusSample<'_>) -> String {
    let head = format!(
        "[{}] t={:6.1}s f={:5} FPS={:3.0} ema={:4.0} latency={:5.1}ms preset={}",
        crate::clock::hms(),
        s.elapsed_s,
        s.frame,
        s.fps,
        s.fps_ema,
        s.latency_ms,
        s.preset
    );
    if s.faces > 0 {
        format!("{head} | P{:+.0} Y{:+.0} R{:+.0}", s.pitch, s.yaw, s.roll)
    } else {
        format!("{head} | no-face")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_has_fps_latency_preset() {
        let s = StatusSample {
            elapsed_s: 1.5,
            frame: 42,
            fps: 30.0,
            fps_ema: 29.5,
            latency_ms: 12.3,
            preset: "FORTRESS",
            faces: 0,
            pitch: 0.0,
            yaw: 0.0,
            roll: 0.0,
        };
        let line = format_status(&s);
        assert!(line.contains("FPS= 30"), "{line}");
        assert!(line.contains("latency= 12.3ms"), "{line}");
        assert!(line.contains("preset=FORTRESS"), "{line}");
        assert!(line.ends_with("| no-face"), "{line}");
    }

    #[test]
    fn status_with_face_angles() {
        let s = StatusSample {
            elapsed_s: 2.0,
            frame: 7,
            fps: 25.0,
            fps_ema: 24.0,
            latency_ms: 9.0,
            preset: "QUALITY",
            faces: 1,
            pitch: -3.0,
            yaw: 12.0,
            roll: 1.0,
        };
        let line = format_status(&s);
        assert!(line.contains(" | P-3 Y+12 R+1"), "{line}");
    }
}
