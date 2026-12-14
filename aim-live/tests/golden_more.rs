//! Additional golden parity tests: extra liveness, spoof, screen quad, challenge, trackers, expression.

use aim_live::*;
use aim_vision::{Bgr, Gray};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}
fn load_json(name: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(data_dir().join(name)).unwrap()).unwrap()
}
fn load_bytes(rel: &str) -> Vec<u8> {
    fs::read(data_dir().join(rel)).unwrap()
}
fn load_f64(rel: &str) -> Vec<f64> {
    load_bytes(rel)
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn load_lm(rel: &str) -> Vec<[f64; 3]> {
    load_f64(rel)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}
fn load_bgr(rel: &str, w: usize, h: usize) -> Bgr {
    Bgr::from_vec(w, h, load_bytes(rel)).unwrap()
}
fn f(v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("expected number, got {v}"))
}
fn assert_close(a: f64, b: f64, tol: f64, ctx: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{ctx}: actual {a} expected {b} tol {tol}"
    );
}
fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect())
        .unwrap()
}

#[test]
fn golden_expression() {
    let g = load_json("expression.json");
    for (inp, outp) in g["expression_scores"]["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(g["expression_scores"]["outputs"].as_array().unwrap())
    {
        let mut bd = BTreeMap::new();
        for (k, v) in inp["blendshapes"].as_object().unwrap() {
            bd.insert(k.clone(), f(v));
        }
        let got = expression_scores(&bd);
        for (k, v) in outp["scores"].as_object().unwrap() {
            assert_close(got[k], f(v), 1e-9, &format!("expr {} {k}", inp["name"]));
        }
    }
    let sm = &g["ExpressionSmoother"];
    let alpha = f(&sm["alpha"]);
    let mut smoother = ExpressionSmoother::new(alpha);
    for (inp, outp) in sm["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(sm["outputs"].as_array().unwrap())
    {
        let pairs: Vec<(String, f64)> = inp
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), f(v)))
            .collect();
        let label = smoother.update(&pairs);
        assert_eq!(label, outp["label"].as_str().unwrap(), "smoother label");
        for (k, v) in outp["vals"].as_object().unwrap() {
            assert_close(
                smoother.get(k).unwrap(),
                f(v),
                1e-9,
                &format!("smoother {k}"),
            );
        }
    }
    assert!(smoother.get("ANGRY").is_some());
}

#[test]
fn golden_trackers() {
    let g = load_json("trackers.json");
    // EMA
    let xs: Vec<f64> = g["EMA"]["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(f)
        .collect();
    for (alpha_key, out_key) in [(0.3, "outputs_alpha_0.3"), (0.45, "outputs_alpha_0.45")] {
        let mut e = Ema::new(alpha_key);
        for (i, &x) in xs.iter().enumerate() {
            let v = e.update(x);
            assert_close(
                v,
                f(&g["EMA"][out_key][i]),
                1e-9,
                &format!("EMA {alpha_key} {i}"),
            );
        }
        e.reset();
        assert!(g["EMA"]["reset_value"].is_null() && e.value.is_none());
    }
    // AngularTracker
    let at = &g["AngularTracker"];
    let mut a = AngularTracker::new();
    for (inp, outp) in at["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(at["outputs"].as_array().unwrap())
    {
        let (pe, ye, re) = a.update(f(&inp["t"]), f(&inp["p"]), f(&inp["y"]), f(&inp["r"]));
        assert_close(pe, f(&outp["pe"]), 1e-9, "ang pe");
        assert_close(ye, f(&outp["ye"]), 1e-9, "ang ye");
        assert_close(re, f(&outp["re"]), 1e-9, "ang re");
        assert_close(a.op, f(&outp["op"]), 1e-9, "ang op");
        assert_close(a.oy, f(&outp["oy"]), 1e-9, "ang oy");
        assert_close(a.or_, f(&outp["or"]), 1e-9, "ang or");
        let pr = a.predict(0.05);
        let ep = outp["predict_0.05"].as_array().unwrap();
        let vals = [pr.0, pr.1, pr.2];
        for j in 0..3 {
            assert_close(vals[j], f(&ep[j]), 1e-9, "ang predict");
        }
    }
    a.reset();
    assert!(a.p.value.is_none() && at["reset"]["p_value"].is_null());
    let pr = a.predict(0.05);
    assert_eq!(pr, (0.0, 0.0, 0.0));
    // BlinkDetector
    let bd = &g["BlinkDetector"];
    let mut b = BlinkDetector::new();
    for (inp, outp) in bd["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(bd["outputs"].as_array().unwrap())
    {
        let (blinked, perclos) = b.update(f(&inp["bl"]), f(&inp["br"]), f(&inp["now"]));
        assert_eq!(blinked, outp["blinked"].as_bool().unwrap(), "blink blinked");
        assert_eq!(b.count, outp["count"].as_i64().unwrap(), "blink count");
        assert_eq!(b.prev, outp["prev"].as_bool().unwrap(), "blink prev");
        assert_eq!(
            b.samples.len() as u64,
            outp["samples_len"].as_u64().unwrap(),
            "blink samples"
        );
        assert_eq!(
            b.closed_since.is_none(),
            outp["closed_since"].is_null(),
            "blink closed_since"
        );
        assert_eq!(b.last_t.is_none(), outp["last_t"].is_null(), "blink last_t");
        assert_close(perclos, f(&outp["perclos"]), 1e-9, "blink perclos");
    }
    // YawnDetector
    let yd = &g["YawnDetector"];
    let mut y = YawnDetector::new();
    for (inp, outp) in yd["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(yd["outputs"].as_array().unwrap())
    {
        let yawn = y.update(f(&inp["jaw"]), f(&inp["now"]));
        assert_eq!(yawn, outp["yawn"].as_bool().unwrap());
        assert_eq!(y.count() as u64, outp["count"].as_u64().unwrap());
        assert_eq!(y.events.len() as u64, outp["events_len"].as_u64().unwrap());
        assert_eq!(y.open_since.is_none(), outp["open_since"].is_null());
    }
    y.reset();
    assert_eq!(y.count(), 0);
    assert!(y.open_since.is_none());
    // FocusTracker
    let ft = &g["FocusTracker"];
    let mut fo = FocusTracker::new();
    for (inp, outp) in ft["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(ft["outputs"].as_array().unwrap())
    {
        let s = fo.update(f(&inp["now"]), f(&inp["yaw"]), f(&inp["pitch"]));
        assert_close(s, f(outp), 1e-9, "focus");
    }
    fo.reset();
    assert_eq!(fo.samples.len(), 0);
    assert_eq!(fo.score, 0.0);
    // GestureDetector
    let gd = &g["GestureDetector"];
    for c in gd["flips_cases"].as_array().unwrap() {
        let seq: Vec<f64> = c["input"].as_array().unwrap().iter().map(f).collect();
        assert_eq!(
            GestureDetector::flips(seq) as u64,
            c["expected"].as_u64().unwrap(),
            "flips {:?}",
            c["input"]
        );
    }
    let mut ge = GestureDetector::new();
    for (inp, outp) in gd["update_inputs"]
        .as_array()
        .unwrap()
        .iter()
        .zip(gd["update_outputs"].as_array().unwrap())
    {
        let lbl = ge.update(f(&inp["vx"]), f(&inp["vy"]), f(&inp["now"]));
        assert_eq!(
            lbl.map(|s| s.to_string()),
            outp["label"].as_str().map(|s| s.to_string())
        );
        let last = outp["last"].as_object().unwrap();
        assert_eq!(ge.last.len(), last.len());
        for (k, v) in last {
            assert_close(ge.last[k], f(v), 1e-9, "gesture last");
        }
    }
    ge.reset();
    assert!(ge.last.is_empty() && ge.vx.is_empty() && ge.vy.is_empty());
}

#[test]
fn golden_extra_liveness() {
    let g = load_json("extra_liveness.json");
    let base_lm = load_lm("inputs/f00_lm.bin");

    // static_border
    let tr = &g["static_border"];
    let inp = &tr["inputs"];
    let frames = inp["frames"].as_u64().unwrap() as usize;
    let frame = load_bgr(inp["frame_bin"].as_str().unwrap(), 320, 240);
    let mut xl = ExtraLiveness::new();
    let mut cps = tr["checkpoints"].as_array().unwrap().iter().peekable();
    for k in 0..frames {
        let now = k as f64 / 30.0;
        xl.update(&base_lm, 320.0, 240.0, now, &frame, 150.0, 0.0);
        if let Some(cp) = cps.peek() {
            if cp["frame"].as_u64().unwrap() as usize == k {
                let cp = cps.next().unwrap();
                assert_eq!(xl.n as u64, cp["n"].as_u64().unwrap(), "static n {k}");
                assert_close(
                    xl.border,
                    f(&cp["border"]),
                    1e-5,
                    &format!("static border {k}"),
                );
                assert_eq!(strings(&cp["flags"]), xl.flags(now), "static flags {k}");
                assert_eq!(
                    xl.debug(),
                    cp["debug"].as_str().unwrap(),
                    "static debug {k}"
                );
                assert_eq!(xl.hist.len() as u64, cp["hist_len"].as_u64().unwrap());
                assert_eq!(
                    xl.ear_base.len() as u64,
                    cp["ear_base_len"].as_u64().unwrap()
                );
                assert_eq!(xl.rig.len() as u64, cp["rig_len"].as_u64().unwrap());
                assert_eq!(xl.closed as u64, cp["closed"].as_u64().unwrap());
                assert_close(xl.closed_t, f(&cp["closed_t"]), 1e-9, "static closed_t");
            }
        }
    }

    // blink_sequence
    let tr = &g["blink_sequence"];
    let inp = &tr["inputs"];
    let frames = inp["frames"].as_u64().unwrap() as usize;
    let close_factor = f(&inp["close_factor"]);
    let close_frames: Vec<usize> = inp["close_frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let close_points: Vec<[usize; 3]> = inp["close_points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            [
                p[0].as_u64().unwrap() as usize,
                p[1].as_u64().unwrap() as usize,
                p[2].as_u64().unwrap() as usize,
            ]
        })
        .collect();
    let frame = load_bgr(inp["frame_bin"].as_str().unwrap(), 320, 240);
    let mut xl = ExtraLiveness::new();
    let mut cps = tr["checkpoints"].as_array().unwrap().iter().peekable();
    for k in 0..frames {
        let now = k as f64 / 30.0;
        let mut lm = base_lm.clone();
        if close_frames.contains(&k) {
            for &[up, l1, l2] in &close_points {
                let mid = 0.5 * (lm[l1][1] + lm[l2][1]);
                lm[up][1] += close_factor * (mid - lm[up][1]);
            }
        }
        xl.update(&lm, 320.0, 240.0, now, &frame, 150.0, 0.0);
        if let Some(cp) = cps.peek() {
            if cp["frame"].as_u64().unwrap() as usize == k {
                let cp = cps.next().unwrap();
                assert_eq!(
                    xl.closed as u64,
                    cp["closed"].as_u64().unwrap(),
                    "blink closed {k}"
                );
                assert_close(xl.closed_t, f(&cp["closed_t"]), 1e-9, "blink closed_t");
                assert_eq!(
                    xl.last_blink.is_none(),
                    cp["last_blink"].is_null(),
                    "blink last_blink"
                );
                let eb: Vec<f64> = cp["blinks"].as_array().unwrap().iter().map(f).collect();
                let gb: Vec<f64> = xl.blinks.iter().copied().collect();
                assert_eq!(eb.len(), gb.len(), "blink count {k}");
                for i in 0..eb.len() {
                    assert_close(gb[i], eb[i], 1e-9, "blink ts");
                }
                assert_eq!(xl.debug(), cp["debug"].as_str().unwrap(), "blink debug {k}");
            }
        }
    }

    // rigid_translation
    let tr = &g["rigid_translation"];
    let inp = &tr["inputs"];
    let frames = inp["frames"].as_u64().unwrap() as usize;
    let frame = load_bgr(inp["frame_bin"].as_str().unwrap(), 320, 240);
    let mut xl = ExtraLiveness::new();
    let mut cps = tr["checkpoints"].as_array().unwrap().iter().peekable();
    for k in 0..frames {
        let now = k as f64 / 30.0;
        let mut lm = base_lm.clone();
        for p in lm.iter_mut() {
            p[0] += 0.01 * k as f64;
        }
        xl.update(&lm, 320.0, 240.0, now, &frame, 150.0, 0.0);
        if let Some(cp) = cps.peek() {
            if cp["frame"].as_u64().unwrap() as usize == k {
                let cp = cps.next().unwrap();
                assert_eq!(strings(&cp["flags"]), xl.flags(now), "rigid flags {k}");
                assert_eq!(
                    xl.rig.len() as u64,
                    cp["rig_len"].as_u64().unwrap(),
                    "rigid len {k}"
                );
                if let Some(mr) = cp.get("median_rig").and_then(|v| v.as_f64()) {
                    let vals: Vec<f64> = xl.rig.iter().copied().collect();
                    assert_close(
                        aim_live::util::median(&vals).unwrap(),
                        mr,
                        1e-5,
                        "median rig",
                    );
                }
                assert_eq!(xl.debug(), cp["debug"].as_str().unwrap(), "rigid debug {k}");
            }
        }
    }
}

fn make_fg(key: &str) -> Gray {
    match key {
        "flat128" => Gray::filled(64, 64, 128),
        "flat250" => Gray::filled(64, 64, 250),
        "checker_20_120" => {
            let mut g = Gray::new(64, 64);
            for y in 0..64 {
                for x in 0..64 {
                    g.put(x, y, if (x + y) % 2 == 0 { 20 } else { 120 });
                }
            }
            g
        }
        "checker_0_255" => {
            let mut g = Gray::new(64, 64);
            for y in 0..64 {
                for x in 0..64 {
                    g.put(x, y, if (x + y) % 2 == 0 { 0 } else { 255 });
                }
            }
            g
        }
        _ => panic!("unknown fg {key}"),
    }
}

#[test]
fn golden_spoof_sensor() {
    let g = load_json("spoof_sensor.json");
    for (name, sc) in g["scenarios"].as_object().unwrap() {
        let setup = &sc["setup"];
        let mut s = SpoofSensor::new();
        if let Some(q) = setup["screen_quad"].as_array() {
            s.screen_quad = Some(
                q.iter()
                    .map(|p| [p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32])
                    .collect(),
            );
        }
        if let Some(b) = setup["parallax_3d"].as_bool() {
            s.parallax_3d = Some(b);
        }
        if let Some(n) = setup["neural"].as_array() {
            s.set_neural(Some(f(&n[0])), f(&n[1]), f(&n[2]));
        }
        if let Some(x) = setup["xl_flags"].as_array() {
            s.xl = Some(XlSource::Stub(
                x.iter().map(|v| v.as_str().unwrap().to_string()).collect(),
            ));
        }
        for (i, st) in sc["steps"].as_array().unwrap().iter().enumerate() {
            let fg = make_fg(st["fg_key"].as_str().unwrap());
            let bv: Vec<f64> = st["bv"].as_array().unwrap().iter().map(f).collect();
            let inp = SpoofInput {
                now: f(&st["now"]),
                xy: [f(&st["xy"][0]), f(&st["xy"][1])],
                bv: &bv,
                fg: Some(&fg),
                blt: st["blt"].as_f64(),
                bpm: st["bpm"].as_f64(),
                bq: f(&st["bq"]),
                moi: f(&st["moi"]),
                trm: f(&st["trm"]),
                dep: f(&st["dep"]),
                shp: f(&st["shp"]),
                gaze: [f(&st["gaze"][0]), f(&st["gaze"][1])],
                rtxt: st["rtxt"].as_bool().unwrap(),
                rmoi: st["rmoi"].as_bool().unwrap(),
                rrppg: st["rrppg"].as_bool().unwrap(),
                use_neural: st["use_neural"].as_bool().unwrap(),
            };
            let (score, hard, reasons) = s.update(&inp);
            let exp = &sc["outputs"][i];
            assert_close(
                score,
                f(&exp[0]),
                1e-6,
                &format!("spoof {name} step {i} score"),
            );
            assert_close(
                hard,
                f(&exp[1]),
                1e-6,
                &format!("spoof {name} step {i} hard"),
            );
            assert_eq!(strings(&exp[2]), reasons, "spoof {name} step {i} reasons");
        }
        if let Some(vs) = sc.get("verified_step") {
            s.live_verified_until = f(&sc["verified_live_verified_until"]);
            let fg = make_fg(vs["fg_key"].as_str().unwrap());
            let bv: Vec<f64> = vs["bv"].as_array().unwrap().iter().map(f).collect();
            let inp = SpoofInput {
                now: f(&vs["now"]),
                xy: [f(&vs["xy"][0]), f(&vs["xy"][1])],
                bv: &bv,
                fg: Some(&fg),
                blt: vs["blt"].as_f64(),
                bpm: vs["bpm"].as_f64(),
                bq: f(&vs["bq"]),
                moi: f(&vs["moi"]),
                trm: f(&vs["trm"]),
                dep: f(&vs["dep"]),
                shp: f(&vs["shp"]),
                gaze: [f(&vs["gaze"][0]), f(&vs["gaze"][1])],
                rtxt: vs["rtxt"].as_bool().unwrap(),
                rmoi: vs["rmoi"].as_bool().unwrap(),
                rrppg: vs["rrppg"].as_bool().unwrap(),
                use_neural: vs["use_neural"].as_bool().unwrap(),
            };
            let (score, hard, reasons) = s.update(&inp);
            let exp = &sc["verified_output"];
            assert_close(score, f(&exp[0]), 1e-6, "spoof verified score");
            assert_close(hard, f(&exp[1]), 1e-6, "spoof verified hard");
            assert_eq!(strings(&exp[2]), reasons, "spoof verified reasons");
            assert_close(
                s.live_verified_until,
                f(&sc["verified_live_verified_until"]),
                1e-9,
                "verified until",
            );
        }
        if name == "xl_flags" {
            let r = &g["reset_after_xl_flags"];
            s.reset();
            assert_eq!(s.blend.len() as u64, r["blend_len"].as_u64().unwrap());
            assert_eq!(s.first_seen.is_none(), r["first_seen"].is_null());
            assert_eq!(s.gaze_hist.len() as u64, r["gaze_len"].as_u64().unwrap());
            assert_close(s.hard_score, f(&r["hard_score"]), 1e-9, "reset hard");
            assert_close(s.neural_live, f(&r["neural_live"]), 1e-9, "reset nl");
            assert_close(s.neural_print, f(&r["neural_print"]), 1e-9, "reset np");
            assert_close(s.neural_replay, f(&r["neural_replay"]), 1e-9, "reset nr");
            assert_eq!(s.parallax_3d, r["parallax_3d"].as_bool());
            assert_eq!(s.pos.len() as u64, r["pos_len"].as_u64().unwrap());
            assert!(s.reasons.is_empty());
            assert_close(s.score, f(&r["score"]), 1e-9, "reset score");
            assert_eq!(s.xl.is_none(), r["xl_is_none"].as_bool().unwrap());
        }
    }
}

#[test]
fn golden_screen_quad() {
    let g = load_json("screen_quad.json");
    let cases = [
        ("fixture_f00_320x240", "inputs/f00_320x240_bgr.bin"),
        ("fixture_f03_320x240", "inputs/f03_320x240_bgr.bin"),
        ("synth_a", "inputs/screen_synth_a_320x240_bgr.bin"),
        ("synth_b", "inputs/screen_synth_b_320x240_bgr.bin"),
    ];
    for (name, rel) in cases {
        let bgr = load_bgr(rel, 320, 240);
        let got = detect_screen_quad(&bgr);
        let exp = &g["outputs"][name];
        if exp.is_null() {
            assert!(got.is_none(), "screen {name} expected none");
            continue;
        }
        let mut gv = got.expect("screen quad");
        gv.sort();
        let mut ev: Vec<[i32; 2]> = exp["canonical_sorted_xy"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [p[0].as_i64().unwrap() as i32, p[1].as_i64().unwrap() as i32])
            .collect();
        ev.sort();
        assert_eq!(gv.len(), 4, "screen {name} len");
        for i in 0..4 {
            assert!(
                (gv[i][0] - ev[i][0]).abs() <= 2,
                "screen {name} x {i}: {:?} vs {:?}",
                gv,
                ev
            );
            assert!(
                (gv[i][1] - ev[i][1]).abs() <= 2,
                "screen {name} y {i}: {:?} vs {:?}",
                gv,
                ev
            );
        }
    }
    let plain = Bgr::filled(320, 240, 128);
    assert!(detect_screen_quad(&plain).is_none());
}

#[test]
fn golden_liveness_challenge() {
    let g = load_json("liveness_challenge.json");
    for c in g["update_cases"].as_array().unwrap() {
        let inp = &c["input"];
        let mut ch = LivenessChallenge::new();
        let action = inp["action"].as_str().unwrap();
        ch.start(
            f(&inp["start_t"]),
            inp["blink_start"].as_i64().unwrap(),
            action,
        );
        let mut tr = ChallengeTrack {
            blink_count: inp["track"]["blink_count"].as_i64().unwrap(),
            yaw: f(&inp["track"]["yaw"]),
            pitch: f(&inp["track"]["pitch"]),
            jaw_open: f(&inp["track"]["jawOpen"]),
            live_verified_until: 0.0,
        };
        ch.update(f(&inp["now"]), &mut tr);
        let exp = &c["expected"];
        assert_eq!(
            ch.action.as_deref(),
            exp["action"].as_str(),
            "{} action",
            c["name"]
        );
        assert_eq!(
            ch.active,
            exp["active"].as_bool().unwrap(),
            "{} active",
            c["name"]
        );
        assert_eq!(
            ch.fail_count,
            exp["fail_count"].as_i64().unwrap(),
            "{} fail",
            c["name"]
        );
        assert_eq!(
            ch.pass_count,
            exp["pass_count"].as_i64().unwrap(),
            "{} pass",
            c["name"]
        );
        assert_close(ch.last_ok_t, f(&exp["last_ok_t"]), 1e-9, "last_ok");
        assert_close(ch.last_fail_t, f(&exp["last_fail_t"]), 1e-9, "last_fail");
        assert_close(
            tr.live_verified_until,
            f(&exp["live_verified_until"]),
            1e-9,
            "verified",
        );
        for item in exp["labels"].as_array().unwrap() {
            assert_eq!(
                ch.label(f(&item["now"])),
                item["label"].as_str().map(|s| s.to_string()),
                "{} label",
                c["name"]
            );
        }
    }
    // maybe_auto_start
    let mas = &g["maybe_auto_start"]["events"];
    let mut ch = LivenessChallenge::new();
    for ev in mas.as_array().unwrap() {
        let now = f(&ev["now"]);
        let has_tracks = ev["has_tracks"].as_bool().unwrap();
        let bc = ev["track_blink_count"].as_i64().unwrap();
        ch.maybe_auto_start(now, if has_tracks { Some(bc) } else { None });
        assert_eq!(ch.action.as_deref(), ev["action"].as_str());
        assert_eq!(ch.active, ev["active"].as_bool().unwrap());
        assert_close(ch.start_t, f(&ev["start_t"]), 1e-9, "auto start_t");
        assert_eq!(ch.blink_start, ev["blink_start"].as_i64().unwrap());
        assert_close(
            ch.last_scheduled,
            f(&ev["last_scheduled"]),
            1e-9,
            "auto last_scheduled",
        );
    }
    // cancel
    let mut ch = LivenessChallenge::new();
    ch.start(1.0, 0, "NOD");
    ch.cancel();
    assert!(!ch.active);
    assert!(ch.action.is_none());
    // start direct
    let sd = &g["start_direct_stub_rng"];
    let mut ch = LivenessChallenge::new();
    ch.start(
        f(&sd["start_t"]),
        sd["blink_start"].as_i64().unwrap(),
        sd["action"].as_str().unwrap(),
    );
    assert_eq!(ch.action.as_deref(), sd["action"].as_str());
    assert_eq!(ch.active, sd["active"].as_bool().unwrap());
    // inactive update
    let iu = &g["inactive_update"];
    let mut ch = LivenessChallenge::new();
    let mut tr = ChallengeTrack::default();
    ch.update(f(&iu["input"]["now"]), &mut tr);
    assert_eq!(
        ch.label(f(&iu["input"]["now"])),
        iu["expected"]["label"].as_str().map(|s| s.to_string())
    );
    assert!(!ch.active);
    assert_eq!(ch.pass_count, 0);
    assert_eq!(ch.fail_count, 0);
    // constants
    assert_eq!(ch.interval, f(&g["constants"]["challenge_interval"]));
    assert_eq!(ch.timeout, f(&g["constants"]["challenge_timeout"]));
    let acts: Vec<&str> = g["constants"]["ACTIONS"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(acts, ACTIONS.to_vec());
}
