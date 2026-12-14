//! Golden parity tests against the v8-derived fixtures in tests/data.

use aim_live::*;
use aim_vision::{AdaptiveKalman, Bgr, Gray};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn load_json(name: &str) -> Value {
    let p = data_dir().join(name);
    serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap()
}

fn load_bytes(rel: &str) -> Vec<u8> {
    fs::read(data_dir().join(rel)).unwrap()
}

fn load_f64(rel: &str) -> Vec<f64> {
    let b = load_bytes(rel);
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn load_lm(rel: &str) -> Vec<[f64; 3]> {
    let v = load_f64(rel);
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

fn load_gray(rel: &str, w: usize, h: usize) -> Gray {
    Gray::from_vec(w, h, load_bytes(rel)).unwrap()
}

fn load_bgr(rel: &str, w: usize, h: usize) -> Bgr {
    Bgr::from_vec(w, h, load_bytes(rel)).unwrap()
}

#[track_caller]
fn f(v: &Value) -> f64 {
    match v.as_f64() {
        Some(x) => x,
        None => panic!(
            "expected number, got {v} at {}",
            std::panic::Location::caller()
        ),
    }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        close(actual, expected, tol),
        "{ctx}: actual {actual} expected {expected} tol {tol}"
    );
}

#[test]
fn golden_skin_mask_and_rppg() {
    let g = load_json("rppg.json");
    let roi_data = load_bytes("inputs/f03_face_roi_bgr.bin");
    let roi = Bgr::from_vec(99, 113, roi_data).unwrap();
    let mask = skin_mask(&roi).expect("skin mask");
    let sm = &g["skin_mask"];
    let cnt = mask.as_slice().iter().filter(|&&v| v > 0).count();
    assert!(
        (cnt as i64 - sm["count"].as_i64().unwrap()).abs() <= 2,
        "mask count {cnt}"
    );
    let inner = &sm["inner_box_xyxy_exclusive"];
    let (ix0, iy0, ix1, iy1) = (
        inner[0].as_i64().unwrap(),
        inner[1].as_i64().unwrap(),
        inner[2].as_i64().unwrap(),
        inner[3].as_i64().unwrap(),
    );
    let mut sb = 0.0;
    let mut sg = 0.0;
    let mut sr = 0.0;
    let mut n = 0.0;
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            if mask.get(x as usize, y as usize) > 0 {
                let p = roi.pixel(x as usize, y as usize);
                sb += p[0] as f64;
                sg += p[1] as f64;
                sr += p[2] as f64;
                n += 1.0;
            }
        }
    }
    let mb = &sm["mean_bgr"];
    assert_close(sb / n, f(&mb[0]), 1e-6, "mean B");
    assert_close(sg / n, f(&mb[1]), 1e-6, "mean G");
    assert_close(sr / n, f(&mb[2]), 1e-6, "mean R");

    // skin-mask edges
    assert!(skin_mask(&Bgr::from_fn(48, 48, |_, _| [0, 0, 0])).is_none());
    assert!(skin_mask(&Bgr::from_fn(10, 10, |_, _| [80, 140, 220])).is_none());

    let check_series = |key: &str| {
        let s = &g[key];
        let mut r = Rppg::new();
        let deltas = s["deltas_bgr"].as_array().unwrap();
        let frames = deltas[0].as_array().unwrap().len();
        for k in 0..frames {
            let mut frame = roi.clone();
            for y in 0..frame.height() {
                for x in 0..frame.width() {
                    let mut p = frame.pixel(x, y);
                    for c in 0..3 {
                        let d = deltas[c][k].as_i64().unwrap() as i32;
                        p[c] = (p[c] as i32 + d).clamp(0, 255) as u8;
                    }
                    frame.set_pixel(x, y, p);
                }
            }
            r.update(k as f64 / 30.0, &frame);
            for cp in s["checkpoints"].as_array().unwrap() {
                if cp["frame"].as_u64().unwrap() as usize == k {
                    if let Some(sm) = cp["samples"].as_u64() {
                        assert_eq!(r.samples.len() as u64, sm, "{key} frame {k} samples");
                    }
                    match cp["bpm"].as_f64() {
                        Some(eb) => assert_close(
                            r.bpm.unwrap_or(f64::NAN),
                            eb,
                            3.0,
                            &format!("{key} frame {k} bpm"),
                        ),
                        None => assert!(r.bpm.is_none(), "{key} frame {k} bpm none"),
                    }
                    assert_close(
                        r.quality,
                        f(&cp["quality"]),
                        0.05,
                        &format!("{key} frame {k} quality"),
                    );
                }
            }
        }
        let fin = &s["final"];
        if let Some(sm) = fin["samples"].as_u64() {
            assert_eq!(r.samples.len() as u64, sm, "{key} final samples");
        }
        match fin["bpm"].as_f64() {
            Some(eb) => assert_close(
                r.bpm.unwrap_or(f64::NAN),
                eb,
                3.0,
                &format!("{key} final bpm"),
            ),
            None => assert!(r.bpm.is_none(), "{key} final bpm none"),
        }
        assert_close(
            r.quality,
            f(&fin["quality"]),
            0.05,
            &format!("{key} final quality"),
        );
    };
    check_series("pulse");
    check_series("harmonic");

    // static_roi: constant roi -> final bpm None q 0 after 300 updates
    {
        let s = &g["static_roi"];
        let mut r = Rppg::new();
        let frames = g["pulse"]["frames"].as_u64().unwrap() as usize;
        for k in 0..frames {
            r.update(k as f64 / 30.0, &roi);
        }
        let fin = &s["final"];
        assert!(fin["bpm"].is_null());
        assert!(r.bpm.is_none());
        assert_eq!(r.quality, 0.0);
    }
}

#[test]
fn golden_moire_tremor_depth_boundary() {
    let g = load_json("moire.json");
    let outs = g["outputs"].as_object().unwrap();
    let cases: Vec<(&str, Option<Gray>)> = vec![
        (
            "fixture_f03_gray64",
            Some(load_gray("expected/face_gray_roi_f03_64.bin", 64, 64)),
        ),
        (
            "syn_checker_64",
            Some(load_gray("inputs/syn_checker_64_gray.bin", 64, 64)),
        ),
        (
            "syn_moire_multi20_127",
            Some(load_gray("inputs/syn_moire_multi20_127_gray.bin", 64, 64)),
        ),
        (
            "syn_moire_multi20_60",
            Some(load_gray("inputs/syn_moire_multi20_60_gray.bin", 64, 64)),
        ),
        (
            "syn_stripes_64",
            Some(load_gray("inputs/syn_stripes_64_gray.bin", 64, 64)),
        ),
        ("syn_flat_128_64", Some(Gray::filled(64, 64, 128))),
        ("too_small_16x16", Some(Gray::filled(16, 16, 128))),
    ];
    // empty image cannot be constructed: aim-vision Image has no 0-dim state.
    assert_eq!(f(&outs["empty"]), 0.0);
    for (key, img) in cases {
        let score = moire_score(&img.unwrap());
        assert_close(score, f(&outs[key]), 1e-6, &format!("moire {key}"));
    }

    let g = load_json("micro_tremor.json");
    for seqkey in ["sequence", "linear_ramp"] {
        let s = &g[seqkey];
        let xs = s["x"].as_array().unwrap();
        let ys = s["y"].as_array().unwrap();
        let outs = s["outputs"].as_array().unwrap();
        let mut t = MicroTremor::new();
        for i in 0..xs.len() {
            let e = t.update(f(&xs[i]) as f32, f(&ys[i]) as f32);
            let exp = if let Some(obj) = outs[i].as_object() {
                f(&obj["energy"])
            } else {
                f(&outs[i])
            };
            assert_close(e, exp, 1e-7, &format!("tremor {seqkey} step {i}"));
        }
        if let Some(fin) = s["final_energy"].as_f64() {
            assert_close(
                t.energy as f64,
                fin,
                1e-7,
                &format!("tremor {seqkey} final"),
            );
        }
    }
    let g = load_json("depth_consistency.json");
    for (name, rel) in [
        ("f00_320x240", "inputs/f00_lm.bin"),
        ("f03_320x240", "inputs/f03_lm.bin"),
        ("f05_320x240", "inputs/f05_lm.bin"),
    ] {
        let lm = load_lm(rel);
        assert_close(
            depth_consistency(&lm, 320.0, 240.0),
            f(&g["outputs"][name]),
            1e-6,
            name,
        );
    }
    assert_eq!(depth_consistency(&[], 320.0, 240.0), 0.0);

    let g = load_json("boundary_sharpness.json");
    for (name, gfile, lmfile) in [
        (
            "f00_320x240",
            "inputs/f00_320x240_gray.bin",
            "inputs/f00_lm.bin",
        ),
        (
            "f03_320x240",
            "inputs/f03_320x240_gray.bin",
            "inputs/f03_lm.bin",
        ),
    ] {
        let fg = load_gray(gfile, 320, 240);
        let lm = load_lm(lmfile);
        let lmxy: Vec<[f64; 2]> = lm.iter().map(|p| [p[0], p[1]]).collect();
        assert_close(
            boundary_sharpness(&fg, &lmxy, 320.0, 240.0),
            f(&g["outputs"][name]),
            0.5,
            name,
        );
    }
    assert_eq!(
        boundary_sharpness(
            &load_gray("inputs/f00_320x240_gray.bin", 320, 240),
            &[],
            320.0,
            240.0
        ),
        0.0
    );
}

#[test]
fn golden_face_gray_roi_sig_euler_gaze() {
    let g = load_json("face_gray_roi.json");
    for (name, case) in g["outputs"].as_object().unwrap() {
        let lmb = case["lm_file"]
            .as_str()
            .unwrap_or(match case["fixture"].as_str().unwrap() {
                "f00" => "inputs/f00_lm.bin",
                _ => "inputs/f03_lm.bin",
            });
        let bgrb = case["frame_file"]
            .as_str()
            .unwrap_or(match case["fixture"].as_str().unwrap() {
                "f00" => "inputs/f00_320x240_bgr.bin",
                _ => "inputs/f03_320x240_bgr.bin",
            });
        let lm = load_lm(lmb);
        let frame = load_bgr(bgrb, 320, 240);
        let size = case["size"].as_u64().unwrap() as usize;
        let (gray, bbox) = face_gray_roi(&frame, &lm, 320.0, 240.0, size).unwrap();
        let exp_bbox: Vec<i64> = case["bbox_xyxy_exclusive"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(
            [bbox.0 as i64, bbox.1 as i64, bbox.2 as i64, bbox.3 as i64],
            exp_bbox[..],
            "bbox {name}"
        );
        let exp = load_bytes(case["expected_file"].as_str().unwrap());
        assert_eq!(gray.as_slice().len(), exp.len());
        let mut max_diff = 0i32;
        for (a, b) in gray.as_slice().iter().zip(exp.iter()) {
            max_diff = max_diff.max((*a as i32 - *b as i32).abs());
        }
        assert!(max_diff <= 1, "face_gray_roi {name} max diff {max_diff}");
        let mean =
            gray.as_slice().iter().map(|&v| v as f64).sum::<f64>() / gray.as_slice().len() as f64;
        assert_close(mean, f(&case["mean"]), 0.1, &format!("mean {name}"));
    }

    let g = load_json("face_sig.json");
    for (name, rel) in [
        ("f00", "inputs/f00_lm.bin"),
        ("f03", "inputs/f03_lm.bin"),
        ("f05", "inputs/f05_lm.bin"),
    ] {
        let sig = face_sig(&load_lm(rel));
        let exp = g["outputs"][name].as_array().unwrap();
        assert_eq!(sig.len(), exp.len());
        for i in 0..sig.len() {
            assert_close(sig[i], f(&exp[i]), 1e-6, &format!("sig {name}[{i}]"));
        }
    }

    let g = load_json("euler_from_matrix.json");
    for (name, m) in g["inputs"].as_object().unwrap() {
        let mut mat = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                mat[r][c] = f(&m[r][c]);
            }
        }
        let got = euler_from_matrix4(&mat);
        let exp = g["outputs"][name].as_array().unwrap();
        assert_close(got.0, f(&exp[0]), 1e-6, &format!("euler {name} p"));
        assert_close(got.1, f(&exp[1]), 1e-6, &format!("euler {name} y"));
        assert_close(got.2, f(&exp[2]), 1e-6, &format!("euler {name} r"));
    }

    let g = load_json("gaze.json");
    let mut gaze = GazeTracker::new();
    for (name, rel) in [
        ("f00", "inputs/f00_lm.bin"),
        ("f03", "inputs/f03_lm.bin"),
        ("f05", "inputs/f05_lm.bin"),
    ] {
        gaze.reset();
        let lm = load_lm(rel);
        let got = gaze.update(&lm, 320.0, 240.0);
        let exp = g["per_fixture"][name].as_array().unwrap();
        assert_close(got.0, f(&exp[0]), 1e-5, &format!("gaze {name} x"));
        assert_close(got.1, f(&exp[1]), 1e-5, &format!("gaze {name} y"));
    }
    gaze.reset();
    let lm = load_lm("inputs/f03_lm.bin");
    let a = gaze.update(&lm, 320.0, 240.0);
    let b = gaze.update(&lm[..400], 320.0, 240.0);
    assert_eq!(a, b);
}

#[test]
fn golden_marker_parallax_adaptive_kalman() {
    let g = load_json("pinned_marker.json");
    for c in g["norm_T_cases"].as_array().unwrap() {
        let pts: Vec<[f64; 2]> = c["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [f(&p[0]), f(&p[1])])
            .collect();
        let h = norm_t(&pts);
        let exp = c["output"].as_array().unwrap();
        for r in 0..3 {
            for col in 0..3 {
                assert_close(
                    h[r][col],
                    f(&exp[r][col]),
                    1e-8,
                    &format!("normT {}", c["name"]),
                );
            }
        }
    }
    for c in g["homography_dlt_cases"].as_array().unwrap() {
        let src: Vec<[f64; 2]> = c["src"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [f(&p[0]), f(&p[1])])
            .collect();
        let dst: Vec<[f64; 2]> = c["dst"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| [f(&p[0]), f(&p[1])])
            .collect();
        match (homography(&src, &dst), c["output"].as_array()) {
            (Some(h), Some(exp)) => {
                for r in 0..3 {
                    for col in 0..3 {
                        assert_close(
                            h[r][col],
                            f(&exp[r][col]),
                            1e-8,
                            &format!("homog {}", c["name"]),
                        );
                    }
                }
            }
            (None, None) => {}
            _ => panic!("homography presence mismatch {}", c["name"]),
        }
    }
    let pm = &g["pinned_marker"];
    let run = |steps: &Vec<Value>, outs: &Vec<Value>, ctx: &str| {
        let mut m = PinnedMarker::new();
        for (i, s) in steps.iter().enumerate() {
            let mv = [f(&s["m"][0]), f(&s["m"][1])];
            let v = [f(&s["v"][0]), f(&s["v"][1])];
            let acc = if s["acc"].is_null() {
                None
            } else {
                Some([f(&s["acc"][0]), f(&s["acc"][1])])
            };
            let o = m.update(mv, v, f(&s["now"]), acc, f(&s["fw"]));
            let exp = &outs[i];
            let es = exp["shown"].as_array().unwrap();
            assert_close(o[0], f(&es[0]), 1e-8, &format!("{ctx} step {i} x"));
            assert_close(o[1], f(&es[1]), 1e-8, &format!("{ctx} step {i} y"));
            if let Some(ex) = exp["x"].as_array() {
                assert_close(
                    m.x.unwrap()[0],
                    f(&ex[0]),
                    1e-8,
                    &format!("{ctx} state x {i}"),
                );
                assert_close(
                    m.x.unwrap()[1],
                    f(&ex[1]),
                    1e-8,
                    &format!("{ctx} state y {i}"),
                );
            }
            if let Some(el) = exp["lead"].as_array() {
                assert_close(m.lead[0], f(&el[0]), 1e-8, &format!("{ctx} lead x {i}"));
                assert_close(m.lead[1], f(&el[1]), 1e-8, &format!("{ctx} lead y {i}"));
            }
        }
        m
    };
    let steps = pm["steps"].as_array().unwrap();
    let outs = pm["outputs"].as_array().unwrap();
    let m = run(steps, outs, "marker");
    if let Some(locked) = pm.get("final_locked").and_then(|v| v.as_bool()) {
        assert_eq!(m.locked, locked);
    }
    run(
        pm["fw_clamp_steps"].as_array().unwrap(),
        pm["fw_clamp_outputs"].as_array().unwrap(),
        "fwclamp",
    );

    let g = load_json("parallax.json");
    for (name, sc) in g["scenarios"].as_object().unwrap() {
        let mut p = ParallaxLiveness::new();
        for (i, st) in sc["steps"].as_array().unwrap().iter().enumerate() {
            let plane: Vec<[f64; 2]> = st["plane"]
                .as_array()
                .unwrap()
                .iter()
                .map(|q| [f(&q[0]), f(&q[1])])
                .collect();
            let nose = [f(&st["nose"][0]), f(&st["nose"][1])];
            p.update(&plane, nose, f(&st["rot_mag"]), f(&st["ioc"]));
            let exp = &sc["outputs"][i];
            assert_close(
                p.res_pct,
                f(&exp["res_pct"]),
                1e-5,
                &format!("parallax {name} step {i} res"),
            );
            assert_eq!(
                p.ref_plane.is_some(),
                exp["ref_plane_set"].as_bool().unwrap(),
                "parallax {name} step {i} ref"
            );
            assert_eq!(
                p.ref_nose.is_some(),
                !exp["ref_nose"].is_null(),
                "parallax {name} step {i} nose"
            );
            assert_eq!(
                p.is_3d,
                exp["is_3d"].as_bool(),
                "parallax {name} step {i} is3d"
            );
            assert_eq!(
                p.samples.len() as u64,
                exp["samples_len"].as_u64().unwrap(),
                "parallax {name} step {i} samples"
            );
            if let (Some(rp), Some(ep)) = (
                p.ref_plane.as_ref(),
                exp.get("ref_plane").and_then(|v| v.as_array()),
            ) {
                for j in 0..rp.len() {
                    assert_close(
                        rp[j][0],
                        f(&ep[j][0]),
                        1e-8,
                        &format!("parallax {name} refplane"),
                    );
                    assert_close(
                        rp[j][1],
                        f(&ep[j][1]),
                        1e-8,
                        &format!("parallax {name} refplane"),
                    );
                }
            }
            if let (Some(rn), Some(en)) = (p.ref_nose, exp["ref_nose"].as_array()) {
                assert_close(rn[0], f(&en[0]), 1e-8, &format!("parallax {name} refnose"));
                assert_close(rn[1], f(&en[1]), 1e-8, &format!("parallax {name} refnose"));
            }
        }
        let fin = &sc["final"];
        if let (Some(rp), Some(ep)) = (
            p.ref_plane.as_ref(),
            fin.get("ref_plane").and_then(|v| v.as_array()),
        ) {
            for j in 0..rp.len() {
                assert_close(
                    rp[j][0],
                    f(&ep[j][0]),
                    1e-8,
                    &format!("parallax {name} final refplane x {j}"),
                );
                assert_close(
                    rp[j][1],
                    f(&ep[j][1]),
                    1e-8,
                    &format!("parallax {name} final refplane y {j}"),
                );
            }
        }
        assert_eq!(
            p.is_3d,
            fin["is_3d"].as_bool(),
            "parallax {name} final is3d"
        );
        assert_close(
            p.res_pct,
            f(&fin["res_pct"]),
            1e-5,
            &format!("parallax {name} final res_pct"),
        );
    }

    let g = load_json("adaptive_kalman.json");
    let mut k = AdaptiveKalman::new();
    let steps = g["steps"].as_array().unwrap();
    let outs = g["outputs"].as_array().unwrap();
    for (i, s) in steps.iter().enumerate() {
        let p = [f(&s["p"][0]), f(&s["p"][1]), f(&s["p"][2])];
        let (speed, vx, vy) = k.update(p, f(&s["now"]), 12.0);
        let exp = &outs[i];
        assert_close(speed, f(&exp["speed"]), 1e-8, &format!("kalman speed {i}"));
        assert_close(vx, f(&exp["vx"]), 1e-8, &format!("kalman vx {i}"));
        assert_close(vy, f(&exp["vy"]), 1e-8, &format!("kalman vy {i}"));
    }
    for item in g["predict_dt"].as_array().unwrap() {
        let pd = k.predict_dt(f(&item["dt"]));
        for i in 0..6 {
            assert_close(
                pd[i],
                f(&item["out"][i]),
                1e-8,
                &format!("predict_dt {}", item["dt"]),
            );
        }
    }
    for item in g["predict_at"].as_array().unwrap() {
        let pd = k.predict_at(item["n"].as_f64().unwrap());
        for i in 0..6 {
            assert_close(
                pd[i],
                f(&item["out"][i]),
                1e-8,
                &format!("predict_at {}", item["n"]),
            );
        }
    }
}
