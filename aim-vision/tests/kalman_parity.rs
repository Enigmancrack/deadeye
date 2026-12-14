//! AdaptiveKalman parity against a verbatim numpy port of v8's class
//! (`/tmp/opencode/t4-gen-golden.py`, values stored in `tests/data/meta.json`).

mod support;

use aim_vision::AdaptiveKalman;

const KF_SCALE: f64 = 12.0;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    let d = (a - b).abs();
    assert!(d <= tol, "{what}: {a} vs golden {b} (delta {d})");
}

#[test]
fn constant_input_converges_to_a_still_point() {
    let mut k = AdaptiveKalman::new();
    for i in 0..61 {
        let now = (i + 1) as f64 / 30.0;
        k.update([100.0, 50.0, 10.0], now, KF_SCALE);
    }
    // Golden: speed 0, state [100,50,10,0,...], predict(0.05) == the input.
    let x = k.state();
    assert!(k.speed() < 1e-6, "speed {}", k.speed());
    close(x[0][0], 100.0, 1e-9, "const x");
    close(x[0][1], 50.0, 1e-9, "const y");
    close(x[0][2], 10.0, 1e-9, "const z");
    let pred = k.predict_dt(0.05);
    println!("const: speed {:.3e} pred {pred:?}", k.speed());
    close(pred[0], 100.0, 1e-6, "const pred x");
    close(pred[1], 50.0, 1e-6, "const pred y");
    close(pred[0], 100.0, 1e-6, "const pred x");
    assert!(pred[3].abs() < 1e-5 && pred[4].abs() < 1e-5);
}

/// 31 samples of a linear ramp at 30 fps; every published quantity is checked
/// against the numpy reference.
#[test]
fn ramp_trajectory_matches_the_numpy_reference() {
    let mut k = AdaptiveKalman::new();
    let mut rows = Vec::new();
    for i in 0..31 {
        let now = (i + 1) as f64 / 30.0;
        rows.push(k.update(
            [100.0 + 3.0 * f64::from(i), 50.0 - f64::from(i), 10.0],
            now,
            KF_SCALE,
        ));
    }

    // golden rows[1], rows[2]
    let golden_rows = [
        (
            3.219_719_190_146_075_3,
            3.054_493_820_104_308,
            -1.018_164_606_701_436,
        ),
        (
            3.222_299_854_212_693,
            3.056_942_053_002_187_4,
            -1.018_980_684_334_062_5,
        ),
    ];
    for (i, g) in golden_rows.iter().enumerate() {
        let r = rows[i + 1];
        close(r.0, g.0, 1e-9, "row speed");
        close(r.1, g.1, 1e-9, "row vx");
        close(r.2, g.2, 1e-9, "row vy");
    }
    let last = rows[30];
    println!(
        "ramp last: speed {:.9} vx {:.9} vy {:.9}",
        last.0, last.1, last.2
    );
    close(last.0, 3.162_277_611_714_407_6, 1e-9, "speed");
    close(last.1, 2.999_999_954_032_527, 1e-9, "vx");
    close(last.2, -0.999_999_984_677_505_8, 1e-9, "vy");

    let golden_x = [
        189.999_999_844_941_73,
        20.000_000_051_686_09,
        10.0,
        89.999_998_620_975_82,
        -29.999_999_540_325_174,
        0.0,
        8.751_353_506_003_724e-5,
        -2.917_117_775_306_499_6e-5,
        0.0,
    ];
    let x = k.state();
    for (n, g) in golden_x.iter().enumerate() {
        close(x[n / 3][n % 3], *g, 1e-6, "state");
    }

    let golden_p = [
        0.3921943951431601,
        8.602049177802254,
        94.33491435158328,
        8.602049177802254,
        392.4311047733004,
        6761.351668830014,
        94.33491435158322,
        6761.3516688300115,
        184542.07119210734,
    ];
    let p = k.covariance();
    for (n, g) in golden_p.iter().enumerate() {
        close(p[n / 3][n % 3], *g, 1e-9, "covariance");
    }

    let pred = k.predict_dt(0.05);
    let golden_pred = [
        194.499_999_841_625_68,
        18.500_000_052_791_45,
        10.0,
        2.999_999_954_032_527,
        -0.999_999_984_677_505_8,
        0.0,
    ];
    println!("ramp pred {pred:?}");
    for n in 0..6 {
        close(pred[n], golden_pred[n], 1e-9, "predict");
    }
    // predict_at(n) == predict_dt(n / 30)
    let at5 = k.predict_at(5.0);
    let dt5 = k.predict_dt(5.0 / 30.0);
    assert_eq!(at5, dt5);
    // 0.5 s lead is clamped to 0.4 s
    assert_eq!(k.predict_dt(0.5), k.predict_dt(0.4));
}
