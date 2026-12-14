//! EPnP 6-DoF pose parity: synthetic ground truth, planar disambiguation and
//! degenerate rejection. Gate from the spec: pose matrix max |delta| <= 1e-3.

mod support;

use aim_vision::geom::mul3;
use aim_vision::{euler_from_matrix, solve_pnp_epnp, Mat3};

const K: Mat3 = [[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]];

const OBJ: [[f64; 3]; 10] = [
    [-33.0, -20.0, 0.0],
    [33.0, -20.0, 0.0],
    [0.0, 0.0, 15.0],
    [-24.0, 18.0, 8.0],
    [24.0, 18.0, 8.0],
    [0.0, 30.0, -5.0],
    [-40.0, 25.0, -10.0],
    [40.0, 25.0, -10.0],
    [0.0, -35.0, -12.0],
    [-15.0, 5.0, 30.0],
];

fn euler_rot(pitch: f64, yaw: f64, roll: f64) -> Mat3 {
    let (p, y, r) = (pitch.to_radians(), yaw.to_radians(), roll.to_radians());
    let rx: Mat3 = [
        [1.0, 0.0, 0.0],
        [0.0, p.cos(), -p.sin()],
        [0.0, p.sin(), p.cos()],
    ];
    let ry: Mat3 = [
        [y.cos(), 0.0, y.sin()],
        [0.0, 1.0, 0.0],
        [-y.sin(), 0.0, y.cos()],
    ];
    let rz: Mat3 = [
        [r.cos(), -r.sin(), 0.0],
        [r.sin(), r.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    mul3(&mul3(&rz, &ry), &rx)
}

fn project(obj: &[[f64; 3]], r: &Mat3, t: &[f64; 3]) -> Vec<[f64; 2]> {
    obj.iter()
        .map(|p| {
            let c = [
                r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
                r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
                r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
            ];
            [
                K[0][0] * c[0] / c[2] + K[0][2],
                K[1][1] * c[1] / c[2] + K[1][2],
            ]
        })
        .collect()
}

fn max_rot_delta(a: &Mat3, b: &Mat3) -> f64 {
    let mut d: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            d = d.max((a[i][j] - b[i][j]).abs());
        }
    }
    d
}

#[test]
fn epnp_recovers_three_ground_truth_poses() {
    for (name, euler, t) in [
        ("front", (0.0, 0.0, 0.0), [0.0, 0.0, 600.0]),
        ("tilt", (18.0, -12.0, 7.0), [10.0, -5.0, 550.0]),
        ("strong", (-25.0, 30.0, -15.0), [-20.0, 8.0, 480.0]),
    ] {
        let r_true = euler_rot(euler.0, euler.1, euler.2);
        let uv = project(&OBJ, &r_true, &t);
        let pose = solve_pnp_epnp(&OBJ, &uv, &K).unwrap_or_else(|| panic!("{name}: no pose"));

        let dr = max_rot_delta(&pose.rotation, &r_true);
        let dt = (0..3)
            .map(|i| (pose.translation[i] - t[i]).abs())
            .fold(0.0, f64::max);
        let (p, y, ro) = euler_from_matrix(&pose.rotation);
        println!(
            "{name}: dR {dr:.3e} dt {dt:.3e} reproj {:.3e} px euler ({p:.6},{y:.6},{ro:.6}) vs {euler:?}",
            pose.reprojection_error
        );
        assert!(dr <= 1e-3, "{name}: rotation off by {dr}");
        assert!(dt <= 1e-3, "{name}: translation off by {dt}");
        assert!(
            pose.reprojection_error <= 1e-6,
            "{name}: reproj {}",
            pose.reprojection_error
        );
        assert!(
            (p - euler.0).abs() <= 1e-4
                && (y - euler.1).abs() <= 1e-4
                && (ro - euler.2).abs() <= 1e-4
        );
    }
}

/// Four coplanar points admit a mirrored solution; the depth test must pick the
/// physically valid one.
#[test]
fn epnp_disambiguates_a_planar_target() {
    let obj = [
        [-30.0, -20.0, 0.0],
        [30.0, -20.0, 0.0],
        [30.0, 20.0, 0.0],
        [-30.0, 20.0, 0.0],
    ];
    let r_true = euler_rot(10.0, 20.0, 0.0);
    let t = [0.0, 0.0, 500.0];
    let uv = project(&obj, &r_true, &t);
    let pose = solve_pnp_epnp(&obj, &uv, &K).expect("planar target must still be solvable");

    let dr = max_rot_delta(&pose.rotation, &r_true);
    let dt = (0..3)
        .map(|i| (pose.translation[i] - t[i]).abs())
        .fold(0.0, f64::max);
    let (p, y, ro) = euler_from_matrix(&pose.rotation);
    println!(
        "planar: dR {dr:.3e} dt {dt:.3e} reproj {:.3e} px euler ({p:.4},{y:.4},{ro:.4})",
        pose.reprojection_error
    );
    assert!(dr <= 1e-3, "planar rotation off by {dr}");
    assert!(dt <= 1e-3, "planar translation off by {dt}");
    assert!(
        pose.translation[2] > 0.0,
        "target must be in front of the camera"
    );
    assert!(pose.reprojection_error <= 1e-6);
}

#[test]
fn epnp_rejects_degenerate_input() {
    // fewer than four points
    assert!(solve_pnp_epnp(
        &OBJ[..3],
        &project(&OBJ[..3], &euler_rot(0.0, 0.0, 0.0), &[0.0, 0.0, 500.0]),
        &K
    )
    .is_none());
    // collinear points cannot pin a rotation
    let line = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
    ];
    let uv = project(&line, &euler_rot(0.0, 0.0, 0.0), &[0.0, 0.0, 500.0]);
    assert!(
        solve_pnp_epnp(&line, &uv, &K).is_none(),
        "collinear input must be rejected"
    );
    // all points coincident
    let same = [[5.0, 5.0, 5.0]; 4];
    assert!(solve_pnp_epnp(&same, &[[1.0, 1.0]; 4], &K).is_none());
    // length mismatch
    assert!(solve_pnp_epnp(&OBJ, &[[1.0, 1.0]; 3], &K).is_none());
}

/// `euler_from_matrix` follows v8's convention (pitch/yaw/roll in degrees).
#[test]
fn euler_convention_matches_v8() {
    let r = euler_rot(12.0, -8.0, 3.0);
    let (p, y, ro) = euler_from_matrix(&r);
    println!("euler ({p:.9},{y:.9},{ro:.9})");
    assert!((p - 12.0).abs() < 1e-9);
    assert!((y + 8.0).abs() < 1e-9);
    assert!((ro - 3.0).abs() < 1e-9);
}
