//! Unit tests covering every aim-live module (happy path + edge cases).

use aim_live::*;
use aim_vision::{Bgr, Gray};
use std::collections::{BTreeMap, VecDeque};

fn gray_fill(w: usize, h: usize, v: u8) -> Gray {
    Gray::filled(w, h, v)
}

fn bgr_fill(w: usize, h: usize, p: [u8; 3]) -> Bgr {
    Bgr::from_fn(w, h, |_, _| p)
}

#[test]
fn rppg_skin_mask_and_zero_signal() {
    let black = bgr_fill(48, 48, [0, 0, 0]);
    assert!(skin_mask(&black).is_none());
    let roi = bgr_fill(60, 60, [80, 140, 220]);
    let m = skin_mask(&roi).expect("skin mask");
    assert!(m.as_slice().iter().filter(|&&v| v > 0).count() >= 50);
    let mut r = Rppg::new();
    for k in 0..10 {
        r.update(k as f64 / 30.0, &roi);
    }
    assert!(r.bpm.is_none());
    assert_eq!(r.quality, 0.0);
    r.reset();
    assert!(r.samples.is_empty());
    assert!(r.bpm.is_none());
    for k in 0..100 {
        r.update(k as f64 / 30.0, &roi);
    }
    assert!(r.bpm.is_none() || r.quality == 0.0);
}

#[test]
fn moire_and_tremor_edges() {
    assert_eq!(moire_score(&gray_fill(16, 16, 100)), 0.0);
    let flat = gray_fill(64, 64, 128);
    assert_eq!(moire_score(&flat), 0.0);

    let mut tr = MicroTremor::new();
    for i in 0..29 {
        let v = if i % 2 == 0 { 1.0 } else { -1.0 };
        assert_eq!(tr.update(v, 0.0), 0.0);
    }
    let e = tr.update(1.0, 0.0);
    assert!(e > 0.0);
    tr.reset();
    assert!(tr.xs.is_empty());
    assert_eq!(tr.energy, 0.0);
    let flat_t = MicroTremor::new();
    assert_eq!(flat_t.energy, 0.0);
}

#[test]
fn depth_boundary_gaze_edges() {
    assert_eq!(depth_consistency(&[], 320.0, 240.0), 0.0);
    let degenerate = [[0.5, 0.5, 0.1], [0.5, 0.5, 0.2]];
    assert_eq!(depth_consistency(&degenerate, 320.0, 240.0), 0.0);
    let lm = [[0.2, 0.2, 0.0], [0.8, 0.8, 1.0]];
    assert!((depth_consistency(&lm, 320.0, 240.0) - 1.0 / (192.0 / 320.0)).abs() < 1e-9);

    let fg = gray_fill(100, 100, 0);
    assert_eq!(boundary_sharpness(&fg, &[], 320.0, 240.0), 0.0);
    assert_eq!(
        boundary_sharpness(&fg, &[[0.5, 0.5], [0.51, 0.5], [0.5, 0.51]], 320.0, 240.0),
        0.0
    );

    let mut g = GazeTracker::new();
    let short = vec![[0.1f64, 0.1, 0.0]; 478];
    assert_eq!(g.update(&short[..400], 320.0, 240.0), (0.0, 0.0));
    g.gx = 0.5;
    assert_eq!(g.update(&short[..400], 320.0, 240.0), (0.5, 0.0));
    g.reset();
    assert_eq!((g.gx, g.gy), (0.0, 0.0));
    let mut full = vec![[0.0f64; 3]; 478];
    full[33] = [0.4, 0.5, 0.0];
    full[133] = [0.6, 0.5, 0.0];
    full[159] = [0.5, 0.4, 0.0];
    full[145] = [0.5, 0.5, 0.0];
    full[362] = [0.4, 0.5, 0.0];
    full[263] = [0.6, 0.5, 0.0];
    full[386] = [0.5, 0.4, 0.0];
    full[374] = [0.5, 0.5, 0.0];
    full[468] = [0.5, 0.45, 0.0];
    full[473] = [0.5, 0.45, 0.0];
    let (gx, gy) = g.update(&full, 320.0, 240.0);
    assert!(gx.abs() < 1e-9 && gy.abs() < 1e-9);
}

#[test]
fn face_sig_and_roi_and_euler() {
    let sig = face_sig(&[]);
    assert_eq!(sig.len(), 45);
    let mut lm = vec![[0.0f64; 3]; 478];
    for (i, p) in lm.iter_mut().enumerate() {
        p[0] = 0.2 + 0.001 * i as f64;
        p[1] = 0.3 + 0.0005 * i as f64;
    }
    let sig = face_sig(&lm);
    assert_eq!(sig.len(), 45);
    let mean = sig.iter().sum::<f64>() / 45.0;
    assert!((mean - 1.0).abs() < 1e-6);

    let frame = bgr_fill(320, 240, [10, 20, 30]);
    assert!(face_gray_roi(&frame, &[], 320.0, 240.0, 64).is_none());
    let small = [[0.5, 0.5, 0.0], [0.51, 0.5, 0.0], [0.5, 0.51, 0.0]];
    assert!(face_gray_roi(&frame, &small, 320.0, 240.0, 64).is_none());
    let roi = face_gray_roi(&frame, &lm, 320.0, 240.0, 64).unwrap();
    assert_eq!(roi.0.width(), 64);
    assert_eq!(roi.0.height(), 64);
    assert_eq!(roi.1, (64, 72, 216, 129));

    let id = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let (p, y, r) = euler_from_matrix4(&id);
    assert_eq!((p, y, r), (0.0, -0.0, 0.0));
}

#[test]
fn marker_parallax_and_expression() {
    assert_eq!(
        norm_t(&[
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 50.0],
            [0.0, 50.0],
            [50.0, 25.0]
        ])[0][0],
        0.03162277660097669
    );
    let src = [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]];
    let dst = [[10.0, 10.0], [130.0, 20.0], [120.0, 90.0], [5.0, 80.0]];
    let h = homography(&src, &dst).unwrap();
    assert!((h[0][0] - 1.1920245398773013).abs() < 1e-9);
    assert!(homography(&src, &src[..2]).is_none());

    let mut m = PinnedMarker::new();
    let o0 = m.update([100.0, 100.0], [300.0, 150.0], 0.0, None, 150.0);
    assert_eq!(o0, [100.0, 100.0]);
    let o1 = m.update([108.0, 104.0], [300.0, 150.0], 1.0 / 30.0, None, 150.0);
    assert!(o1[0] > 100.0 && o1[1] > 100.0);

    let mut p = ParallaxLiveness::new();
    let plane = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    for _ in 0..8 {
        p.update(&plane, [50.0, 50.0], 5.0, 50.0);
    }
    assert!(p.ref_plane.is_some());
    assert_eq!(p.is_3d, None);
    for _ in 0..15 {
        p.update(&plane, [50.0, 50.0], 20.0, 50.0);
    }
    assert_eq!(p.is_3d, Some(false));
    assert!(p.res_pct < 1e-9);

    let mut bd = BTreeMap::new();
    bd.insert("mouthSmileLeft".to_string(), 0.8);
    bd.insert("mouthSmileRight".to_string(), 0.4);
    bd.insert("jawOpen".to_string(), 0.6);
    let sc = expression_scores(&bd);
    assert!((sc["HAPPY"] - 0.6).abs() < 1e-12);
    assert!((sc["SURPRISED"] - 0.2).abs() < 1e-12);
    let mut sm = ExpressionSmoother::new(0.3);
    let h = sm.update(&[("HAPPY".to_string(), 0.9)]);
    assert_eq!(h, "HAPPY");
    let h2 = sm.update(&[("HAPPY".to_string(), 0.9)]);
    assert_eq!(h2, "HAPPY");
    sm.reset();
    assert_eq!(sm.update(&[("HAPPY".to_string(), 0.1)]), "NEUTRAL");
}

#[test]
fn trackers_unit_edges() {
    let mut e = Ema::new(0.45);
    assert_eq!(e.update(1.0), 1.0);
    assert!((e.update(2.0) - 1.45).abs() < 1e-12);
    e.reset();
    assert_eq!(e.value, None);

    let mut at = AngularTracker::new();
    let a = at.update(0.0, 10.0, 0.0, 0.0);
    assert_eq!(a, (10.0, 0.0, 0.0));
    let p = at.predict(0.5);
    assert_eq!(p, (10.0, 0.0, 0.0));
    at.reset();
    assert_eq!(at.predict(0.5), (0.0, 0.0, 0.0));

    let mut bd = BlinkDetector::new();
    assert_eq!(bd.update(0.6, 0.6, 0.0), (false, 1.0));
    assert_eq!(bd.update(0.1, 0.1, 0.1), (true, 0.5));
    assert_eq!(bd.count, 1);
    bd.update(0.6, 0.6, 70.0);
    assert_eq!(bd.samples.len(), 1);
    bd.reset();
    assert_eq!(bd.count, 0);

    let mut yd = YawnDetector::new();
    assert!(!yd.update(0.6, 0.0));
    assert!(!yd.update(0.6, 1.0));
    assert!(yd.update(0.1, 1.3));
    assert_eq!(yd.count(), 1);
    assert!(!yd.update(0.1, 130.0));
    assert_eq!(yd.count(), 0);
    yd.reset();

    let mut ft = FocusTracker::new();
    assert_eq!(ft.update(0.0, 0.0, 0.0), 1.0);
    assert_eq!(ft.update(0.1, 25.0, 0.0), 0.5);
    ft.update(40.0, 0.0, 0.0);
    assert_eq!(ft.samples.len(), 1);
    ft.reset();
    assert_eq!(ft.score, 0.0);

    assert_eq!(GestureDetector::flips([1.0, 2.0]), 0);
    assert_eq!(GestureDetector::flips([3.0, -3.0, 3.0]), 2);
    assert_eq!(GestureDetector::flips([2.0, -2.0, 2.0]), 0);
    assert_eq!(GestureDetector::flips([2.1, -2.1, 2.1]), 2);
    let mut gd = GestureDetector::new();
    for i in 0..23 {
        let v = if i % 2 == 0 { 30.0 } else { -30.0 };
        assert_eq!(gd.update(v, 0.0, i as f64 / 30.0), None);
    }
    let lbl = gd.update(30.0, 0.0, 1.0);
    assert_eq!(lbl, Some("SHAKE"));
    gd.reset();
    assert!(gd.vx.is_empty());
}

#[test]
fn extra_spoof_screen_challenge_edges() {
    let mut xl = ExtraLiveness::new();
    assert!(xl.flags(0.0).is_empty());
    assert_eq!(xl.debug(), "blk 0 ear~0.000 rig -1.00 brd 0.00");
    let frame = bgr_fill(320, 240, [0, 0, 0]);
    xl.update(&[], 320.0, 240.0, 0.0, &frame, 150.0, 0.0);
    assert_eq!(xl.n, 0);

    let mut s = SpoofSensor::new();
    let bv = [0.0; 6];
    let inp = SpoofInput {
        now: 0.0,
        xy: [0.0, 0.0],
        bv: &bv,
        fg: None,
        blt: None,
        bpm: None,
        bq: 0.0,
        moi: 0.0,
        trm: 0.0,
        dep: 0.0,
        shp: 0.0,
        gaze: [0.0, 0.0],
        rtxt: false,
        rmoi: false,
        rrppg: false,
        use_neural: false,
    };
    assert_eq!(s.update(&inp), (0.0, 0.0, vec![]));
    s.screen_quad = Some(vec![[0, 0], [1, 0], [1, 1], [0, 1]]);
    s.live_verified_until = 10.0;
    let out = s.update(&inp);
    assert_eq!(out.2, vec!["SCREEN".to_string()]);
    s.reset();
    assert!(s.screen_quad.is_some());
    assert_eq!(s.live_verified_until, 10.0);

    let plain = bgr_fill(320, 240, [128, 128, 128]);
    assert!(detect_screen_quad(&plain).is_none());

    let mut ch = LivenessChallenge::new();
    assert_eq!(ch.label(1.0).as_deref(), Some("LIVE OK"));
    ch.start(0.0, 3, "BLINK_TWICE");
    assert_eq!(ch.label(0.5).as_deref(), Some("VYZVA: BLINK_TWICE (5.5s)"));
    let mut tr = ChallengeTrack {
        blink_count: 4,
        ..Default::default()
    };
    ch.update(0.5, &mut tr);
    assert!(ch.active);
    tr.blink_count = 5;
    ch.update(0.6, &mut tr);
    assert!(!ch.active);
    assert_eq!(ch.pass_count, 1);
    assert!((tr.live_verified_until - 20.6).abs() < 1e-12);
    ch.cancel();
    assert!(!ch.active && ch.action.is_none());
    let mut q = VecDeque::new();
    q.push_back(1);
    assert_eq!(aim_live::basics::deque_len(&q), 1);
}
