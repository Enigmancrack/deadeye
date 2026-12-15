//! Per-algorithm sanity tests: constant-velocity prediction, jitter reduction
//! on stationary noisy input, finiteness/boundedness, and reset behaviour.

use aim_predict::{make_predictor, AlgKind, PredictCfg};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }
    fn next_u32(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }
    /// Uniform in [-1, 1].
    fn sym(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn all_kinds() -> Vec<AlgKind> {
    AlgKind::all()
}

#[test]
fn alg_kind_names_and_parse_roundtrip() {
    let kinds = AlgKind::all();
    assert_eq!(kinds.len(), 9);
    for k in &kinds {
        assert_eq!(AlgKind::parse(k.as_str()), Some(*k));
        assert!(!k.as_str().is_empty());
    }
    assert_eq!(AlgKind::parse("one_euro"), Some(AlgKind::OneEuro));
    assert_eq!(AlgKind::parse("const-accel"), Some(AlgKind::ConstAccel));
    assert_eq!(AlgKind::parse("nope"), None);
}

#[test]
fn make_predictor_names_match_kind() {
    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let p = make_predictor(&cfg);
        assert_eq!(p.name(), kind.as_str());
    }
}

#[test]
fn constant_velocity_prediction_is_accurate() {
    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        let dt = 1.0 / 60.0;
        let mut err2_45 = 0.0f64;
        let mut err2_80 = 0.0f64;
        let mut err2_120 = 0.0f64;
        let mut n = 0usize;
        for i in 0..360 {
            let t = i as f64 * dt;
            let true_pos = [300.0 + 120.0 * t as f32, 200.0 - 80.0 * t as f32];
            let u = p.update(t, true_pos);
            assert_eq!(u.pos.len(), 2);
            if i >= 100 {
                for (h, acc) in [
                    (0.045f64, &mut err2_45),
                    (0.08, &mut err2_80),
                    (0.12, &mut err2_120),
                ] {
                    let pred = p.predict_at(t + h);
                    let tx = 300.0 + 120.0 * (t + h) as f32;
                    let ty = 200.0 - 80.0 * (t + h) as f32;
                    let dx = pred[0] - tx;
                    let dy = pred[1] - ty;
                    *acc += (dx * dx + dy * dy) as f64;
                }
                n += 1;
            }
        }
        let rmse45 = (err2_45 / n as f64).sqrt();
        let rmse80 = (err2_80 / n as f64).sqrt();
        let rmse120 = (err2_120 / n as f64).sqrt();
        assert!(
            rmse45 < 3.0 && rmse80 < 4.5 && rmse120 < 6.5,
            "{kind:?}: constant-velocity prediction RMSE too high: 45ms={rmse45:.3} 80ms={rmse80:.3} 120ms={rmse120:.3}"
        );
    }
}

fn rms_second_diff(samples: &[[f32; 2]]) -> f64 {
    if samples.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for w in samples.windows(3) {
        for axis in 0..2 {
            let d2 = w[2][axis] - 2.0 * w[1][axis] + w[0][axis];
            acc += (d2 as f64) * (d2 as f64);
        }
    }
    (acc / ((samples.len() - 2) * 2) as f64).sqrt()
}

#[test]
fn stationary_noisy_jitter_is_reduced() {
    let dt = 1.0 / 60.0;
    let sigma = 1.5f32;
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    let mut raw = Vec::new();
    let mut noisy = Vec::new();
    for i in 0..900 {
        let t = i as f64 * dt;
        let n = [rng.sym() * sigma, rng.sym() * sigma];
        let y = [400.0 + n[0], 300.0 + n[1]];
        noisy.push((t, y));
        raw.push(y);
    }
    // Ignore the first second (filter warm-up) for both raw and filtered.
    let warm = 60usize;
    let raw_jitter = rms_second_diff(&raw[warm..]);
    assert!(raw_jitter > 0.5, "raw noise should have measurable jitter");

    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        let mut rendered = Vec::new();
        for (t, y) in &noisy {
            p.update(*t, *y);
            rendered.push(p.predict_at(*t));
        }
        let out_jitter = rms_second_diff(&rendered[warm..]);
        assert!(
            out_jitter < raw_jitter * 0.75,
            "{kind:?}: jitter not reduced enough: raw={raw_jitter:.4} out={out_jitter:.4}"
        );
    }
}

#[test]
fn update_invariants_hold_at_measurement_time() {
    let dt = 1.0 / 45.0;
    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        for i in 0..120 {
            let t = 0.5 + i as f64 * dt;
            let y = [
                250.0 + 40.0 * (i as f32 * 0.2).sin(),
                180.0 + 30.0 * (i as f32 * 0.17).cos(),
            ];
            let u = p.update(t, y);
            for v in [
                u.pos[0], u.pos[1], u.vel[0], u.vel[1], u.speed, u.lead_s, u.shown[0], u.shown[1],
            ] {
                assert!(v.is_finite(), "{kind:?}: non-finite update field");
            }
            assert!(u.speed >= 0.0);
            assert!(u.lead_s >= 0.0 && u.lead_s <= cfg.horizon_s);
            let at_t = p.predict_at(t);
            assert!(
                (at_t[0] - u.pos[0]).abs() < 1e-3 && (at_t[1] - u.pos[1]).abs() < 1e-3,
                "{kind:?}: predict_at(t) != update.pos: {at_t:?} vs {:?}",
                u.pos
            );
            let at_lead = p.predict_at(t + u.lead_s as f64);
            assert!(
                (at_lead[0] - u.shown[0]).abs() < 1e-3 && (at_lead[1] - u.shown[1]).abs() < 1e-3,
                "{kind:?}: shown != predict_at(t + lead_s)"
            );
        }
    }
}

#[test]
fn non_finite_inputs_are_ignored_and_outputs_stay_bounded() {
    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let mut p = make_predictor(&cfg);
        let u0 = p.update(1.0, [100.0, 200.0]);
        let before = p.predict_at(1.05);
        let u_bad = p.update(f64::NAN, [f32::NAN, f32::INFINITY]);
        assert_eq!(u_bad.pos, u0.pos);
        let after = p.predict_at(1.05);
        assert_eq!(before, after);
        let u_bad2 = p.update(1.1, [f32::NAN, 5.0]);
        assert_eq!(u_bad2.pos, u0.pos);
        // Very large but finite inputs must not produce NaN/inf.
        let u_huge = p.update(1.2, [1.0e30, -1.0e30]);
        for v in [
            u_huge.pos[0],
            u_huge.pos[1],
            u_huge.vel[0],
            u_huge.vel[1],
            u_huge.shown[0],
            u_huge.shown[1],
        ] {
            assert!(v.is_finite(), "{kind:?}: non-finite after huge input");
            assert!(v.abs() <= 1.0e6, "{kind:?}: unbounded output {v}");
        }
        for now in [0.0, 1.2, 1.25, 2.0, 10.0, -5.0, f64::NAN, f64::INFINITY] {
            let q = p.predict_at(now);
            assert!(
                q[0].is_finite() && q[1].is_finite(),
                "{kind:?}: predict_at({now}) non-finite"
            );
            assert!(q[0].abs() <= 1.0e6 && q[1].abs() <= 1.0e6);
        }
        p.reset();
        assert_eq!(p.predict_at(2.0), [0.0, 0.0]);
        let u_after = p.update(2.0, [10.0, 20.0]);
        assert!((u_after.pos[0] - 10.0).abs() < 1e-3 && (u_after.pos[1] - 20.0).abs() < 1e-3);
    }
}

#[test]
fn update_pos_adapter_matches_update_order() {
    for kind in all_kinds() {
        let cfg = PredictCfg::for_kind(kind);
        let mut a = make_predictor(&cfg);
        let mut b = make_predictor(&cfg);
        for i in 0..30 {
            let t = 0.25 + i as f64 / 60.0;
            let y = [100.0 + i as f32, 200.0 - 0.5 * i as f32];
            let ua = a.update(t, y);
            let ub = b.update_pos(y, t);
            assert_eq!(ua, ub, "{kind:?}: update(t,y) != update_pos(y,t)");
        }
    }
}

#[test]
fn angle_predictor_port_behaviour() {
    let cfg = PredictCfg::for_kind(AlgKind::Angle);
    let mut ap = aim_predict::AnglePredictor::new(&cfg);
    assert_eq!(ap.filtered(), [0.0; 3]);
    let a0 = ap.update_angles(1.0, [10.0, -5.0, 2.0]);
    assert_eq!(a0, [10.0, -5.0, 2.0]);
    let a1 = ap.update_angles(1.1, [20.0, -15.0, 4.0]);
    // EMA: alpha * x + (1-alpha) * prev
    assert!((a1[0] - (0.45 * 20.0 + 0.55 * 10.0)).abs() < 1e-4);
    assert!((a1[1] - (0.45 * -15.0 + 0.55 * -5.0)).abs() < 1e-4);
    assert!((a1[2] - (0.45 * 4.0 + 0.55 * 2.0)).abs() < 1e-4);
    // omega estimate: alpha_w * raw diff / dt + (1-alpha_w)*prev
    let expected_w = 0.35 * (20.0 - 10.0) / 0.1;
    assert!((ap.omega()[0] - expected_w).abs() < 1e-3);
    let pred = ap.predict_at_angles(1.1 + 0.05);
    let expected = a1[0] + ap.omega()[0] * 0.05;
    assert!((pred[0] - expected).abs() < 1e-3);
    ap.reset_angles();
    assert_eq!(ap.predict_at_angles(2.0), [0.0; 3]);
    assert_eq!(ap.omega(), [0.0; 3]);
}
