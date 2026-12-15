//! Continuous-time `predict_at(now)` behaviour: arbitrary timestamps between
//! and after updates, C1 smoothness between updates, and horizon saturation.

use aim_predict::{make_predictor, AlgKind, PredictCfg, Predictor};

fn drive(kind: AlgKind) -> (Box<dyn Predictor>, f64) {
    let cfg = PredictCfg::for_kind(kind);
    let mut p = make_predictor(&cfg);
    let samples = [
        (0.50, [100.0, 200.0]),
        (0.533_333_333_333_333_4, [104.0, 198.0]),
        (0.58, [112.0, 194.0]),
        (0.61, [118.0, 190.0]),
        (0.75, [125.0, 187.0]),
    ];
    let mut last_t = 0.0;
    for (t, y) in samples {
        p.update(t, y);
        last_t = t;
    }
    (p, last_t)
}

#[test]
fn predict_at_is_continuous_between_and_after_updates() {
    let step = 1.0e-3f64;
    for kind in AlgKind::all() {
        let (p, last_t) = drive(kind);
        // Dense samples from just after the last update past the horizon.
        let mut prev = p.predict_at(last_t + 1.0e-3);
        let mut max_jump = 0.0f64;
        let t_end = last_t + 0.9;
        let mut t = last_t + 1.0e-3 + step;
        while t <= t_end {
            let cur = p.predict_at(t);
            let jump = ((cur[0] - prev[0]) as f64).hypot((cur[1] - prev[1]) as f64);
            max_jump = max_jump.max(jump);
            assert!(
                jump < 5.0,
                "{kind:?}: discontinuity at t={t:.4}, jump={jump:.3}"
            );
            prev = cur;
            t += step;
        }
        assert!(max_jump < 5.0);
    }
}

fn numerical_derivative(p: &dyn Predictor, t: f64) -> [f64; 2] {
    let eps = 1.0e-4;
    let a = p.predict_at(t - eps);
    let b = p.predict_at(t + eps);
    [
        (b[0] as f64 - a[0] as f64) / (2.0 * eps),
        (b[1] as f64 - a[1] as f64) / (2.0 * eps),
    ]
}

#[test]
fn smooth_algorithms_are_c1_between_updates() {
    // For every algorithm except V8's hard clamp, the extrapolation saturator
    // is C1, so the derivative changes continuously across the horizon.
    let step = 1.0e-3f64;
    for kind in AlgKind::all() {
        let (p, last_t) = drive(kind);
        let mut prev_d = numerical_derivative(p.as_ref(), last_t + 0.01);
        let mut max_dd = 0.0f64;
        let mut t = last_t + 0.01 + step;
        let end = last_t + 0.75;
        while t <= end {
            let d = numerical_derivative(p.as_ref(), t);
            let dd = (d[0] - prev_d[0]).hypot(d[1] - prev_d[1]);
            max_dd = max_dd.max(dd);
            prev_d = d;
            t += step;
        }
        if kind == AlgKind::V8 {
            // V8 exact port keeps the reference hard clamp at 0.4 s: position
            // is continuous and clamped beyond 0.4 s.
            let at_h = p.predict_at(last_t + 0.4);
            let beyond = p.predict_at(last_t + 0.75);
            assert!((at_h[0] - beyond[0]).abs() < 1e-3 && (at_h[1] - beyond[1]).abs() < 1e-3);
        } else {
            assert!(
                max_dd < 2.0,
                "{kind:?}: derivative jump too large ({max_dd:.4}) between samples"
            );
            // Smooth saturation must lose most of its velocity across the
            // horizon and keep decaying beyond it (no hard kink).
            let d0 = numerical_derivative(p.as_ref(), last_t + 0.01);
            let dh = numerical_derivative(p.as_ref(), last_t + 0.4);
            let dfar = numerical_derivative(p.as_ref(), last_t + 0.9);
            let m0 = d0[0].hypot(d0[1]);
            let mh = dh[0].hypot(dh[1]);
            let mfar = dfar[0].hypot(dfar[1]);
            assert!(
                m0 > 1.0 && mfar < 0.1 * m0.max(mh),
                "{kind:?}: horizon not saturating: d0={m0:.3} dh={mh:.3} dfar={mfar:.3}"
            );
        }
    }
}

#[test]
fn predictions_are_exact_in_short_horizon_identity_region() {
    // smooth_clamp is identity for dt <= 0.75 * horizon; every non-v8
    // algorithm crosses 45/80/120 ms linearly in dt from its state at t_last.
    for kind in AlgKind::all() {
        if kind == AlgKind::V8 {
            continue;
        }
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        // Settle on a clean constant-velocity track so acceleration state is
        // negligible for every algorithm (including ConstAccel).
        let dt = 1.0 / 60.0;
        let mut last_t = 0.0;
        for i in 0..90 {
            last_t = i as f64 * dt;
            let y = [100.0 + 100.0 * last_t as f32, 200.0 - 50.0 * last_t as f32];
            p.update(last_t, y);
        }
        let p45 = p.predict_at(last_t + 0.045);
        let p80 = p.predict_at(last_t + 0.08);
        let p120 = p.predict_at(last_t + 0.12);
        let slope1 = (
            (p80[0] - p45[0]) as f64 / 0.035,
            (p80[1] - p45[1]) as f64 / 0.035,
        );
        let slope2 = (
            (p120[0] - p80[0]) as f64 / 0.040,
            (p120[1] - p80[1]) as f64 / 0.040,
        );
        assert!(
            (slope1.0 - slope2.0).abs() < 0.2 && (slope1.1 - slope2.1).abs() < 0.2,
            "{kind:?}: prediction not linear in short horizon: {slope1:?} vs {slope2:?}"
        );
        assert!(
            (slope1.0 - 100.0).abs() < 0.5 && (slope1.1 + 50.0).abs() < 0.5,
            "{kind:?}: short-horizon slope wrong: {slope1:?}"
        );
    }
}

#[test]
fn late_and_irregular_frames_do_not_jump() {
    for kind in AlgKind::all() {
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        for i in 0..60 {
            let t = i as f64 / 60.0;
            p.update(t, [200.0 + i as f32, 150.0]);
        }
        let before = p.update(1.0 + 1.0 / 60.0, [262.0, 150.0]);
        // Late frame: 1.5 s gap. dt clamp keeps the update bounded.
        let after = p.update(2.5, [262.0, 150.0]);
        for v in [after.pos[0], after.pos[1], after.shown[0], after.shown[1]] {
            assert!(v.is_finite(), "{kind:?}: non-finite after late frame");
        }
        let jump =
            ((after.pos[0] - before.pos[0]) as f64).hypot((after.pos[1] - before.pos[1]) as f64);
        assert!(
            jump < 200.0,
            "{kind:?}: late frame caused excessive jump {jump:.2} px"
        );
        // A duplicate / backwards timestamp must not panic or produce NaN.
        let dup = p.update(2.4, [261.0, 150.0]);
        assert!(dup.pos[0].is_finite() && dup.pos[1].is_finite());
    }
}
