//! Shared math helpers.

/// 2D screen-space point, in pixels. Kept as a type alias so both the
/// orchestrator (`Vec2`) and the spec (`[f32; 2]`) signatures are literally
/// the same type.
pub type Vec2 = [f32; 2];

/// Upper bound for any returned coordinate or velocity magnitude.
pub const OUTPUT_LIMIT: f32 = 1.0e6;

/// Replace non-finite values with `0.0` and clamp to `[-OUTPUT_LIMIT, OUTPUT_LIMIT]`.
#[inline]
pub fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-OUTPUT_LIMIT, OUTPUT_LIMIT)
    } else {
        0.0
    }
}

/// Clamp a timestamp difference to the reference update range `[1e-3, 0.25]` s.
#[inline]
pub fn clamp_dt(dt: f64) -> f32 {
    if dt.is_finite() {
        dt.clamp(1.0e-3, 0.25) as f32
    } else {
        1.0e-3
    }
}

/// Monotone C1 saturation of a prediction horizon.
///
/// The function is the identity for `|dt| <= 0.75 * horizon` (so short
/// prediction horizons such as 45/80/120 ms are exact), and then smoothly
/// approaches `±horizon` with a continuous first derivative:
///
/// ```text
/// k = 0.75 * h
/// |dt| <= k : f(dt) = dt
/// |dt| >  k : sign(dt) * (k + (h - k) * (1 - exp(-(|dt| - k) / (h - k))))
/// ```
///
/// It is C1 everywhere (and odd), bounded by `h`, and avoids the hard kink of
/// `clamp(dt, 0, h)` at the horizon boundary.
#[inline]
pub fn smooth_clamp(dt: f32, horizon: f32) -> f32 {
    if !dt.is_finite() {
        return 0.0;
    }
    let h = if horizon.is_finite() && horizon > 0.0 {
        horizon
    } else {
        return 0.0;
    };
    let k = 0.75 * h;
    let a = dt.abs();
    if a <= k {
        return dt;
    }
    let tail = h - k;
    let sat = k + tail * (1.0 - (-(a - k) / tail).exp());
    if dt < 0.0 {
        -sat
    } else {
        sat
    }
}

/// Smooth speed -> lead horizon mapping shared by the non-v8 algorithms.
#[inline]
pub fn adaptive_lead_s(cfg: &crate::PredictCfg, speed: f32) -> f32 {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    let ref_speed = if cfg.lead_speed_ref.is_finite() && cfg.lead_speed_ref > 1.0e-3 {
        cfg.lead_speed_ref
    } else {
        1.0
    };
    let ts = (speed / ref_speed).clamp(0.0, 1.0);
    let min_ms = sanitize(cfg.lead_min_ms).max(0.0);
    let max_ms = sanitize(cfg.lead_max_ms).max(min_ms);
    let ms = min_ms + ts * (max_ms - min_ms);
    let horizon = if cfg.horizon_s.is_finite() {
        cfg.horizon_s.max(0.0)
    } else {
        0.0
    };
    (ms * 1.0e-3).clamp(0.0, horizon)
}

/// Validated horizon (seconds).
#[inline]
pub fn horizon_of(cfg: &crate::PredictCfg) -> f32 {
    if cfg.horizon_s.is_finite() {
        cfg.horizon_s.clamp(0.0, 2.0)
    } else {
        0.0
    }
}

#[inline]
pub fn hypot2(x: f32, y: f32) -> f32 {
    let x = if x.is_finite() { x } else { 0.0 };
    let y = if y.is_finite() { y } else { 0.0 };
    x.hypot(y)
}

/// Interpret an `f32` config value as the shortest decimal that round-trips it,
/// parsed to `f64`. Keeps constants such as `0.4` bit-identical to their
/// decimal f64 counterpart (so the V8 port matches the Python reference).
#[inline]
pub fn f32_as_f64(v: f32) -> f64 {
    if !v.is_finite() {
        return v as f64;
    }
    v.to_string().parse::<f64>().unwrap_or(v as f64)
}
