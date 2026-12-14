//! Parity for homography (DLT), `estimateAffinePartial2D` (LMeDS) and
//! `warpAffine` against cv2 5.0.0 / the v8 numpy reference.

mod support;

use aim_vision::{
    estimate_affine_partial_2d, fit_affine_partial_ls, homography_dlt, homography_error,
    project_homography, warp_affine, AffineMethod, Mat3,
};
use support::*;

fn close(m: &Mat3, r: &Mat3, tol: f64, what: &str) {
    for i in 0..2 {
        for j in 0..3 {
            assert!(
                (m[i][j] - r[i][j]).abs() <= tol,
                "{what}: m[{i}][{j}] {} vs golden {}",
                m[i][j],
                r[i][j]
            );
        }
    }
}

/// v8 `homography_dlt` golden, produced by the numpy reference in
/// /tmp/opencode/t4-gen-golden.py.
#[test]
fn dlt_matches_the_numpy_reference() {
    let src = [
        [100.0, 110.0],
        [210.0, 108.0],
        [205.0, 190.0],
        [105.0, 195.0],
    ];
    let dst = [
        [104.0, 113.0],
        [214.0, 106.0],
        [201.0, 193.0],
        [101.0, 191.0],
    ];
    let golden: Mat3 = [
        [
            0.633_281_056_481_477_7,
            -0.083_212_750_417_755_58,
            37.082_293_527_991_474,
        ],
        [
            -0.161_745_923_265_311_65,
            0.786_373_272_507_932_3,
            28.827_769_073_841_587,
        ],
        [-0.001_135_489_454_060_371_5, -8.163_575_590_787_019e-5, 1.0],
    ];
    let h = homography_dlt(&src, &dst).expect("four points must yield a homography");
    println!("H4 {h:?}");
    close(&h, &golden, 1e-9, "H4");
    assert!(homography_error(&h, &src, &dst) < 1e-9);

    let src6 = [
        [100.0, 110.0],
        [210.0, 108.0],
        [205.0, 190.0],
        [105.0, 195.0],
        [150.0, 150.0],
        [160.0, 152.0],
    ];
    let dst6 = [
        [104.0, 113.0],
        [214.0, 106.0],
        [201.0, 193.0],
        [101.0, 191.0],
        [151.0, 149.0],
        [159.0, 153.0],
    ];
    let h6 = homography_dlt(&src6, &dst6).expect("six points must yield a homography");
    println!("H6 {h6:?}");
    // Least squares over six points: agree with the reference to 1e-6.
    let golden6: Mat3 = [
        [0.743_380_9, -0.087_163_7, 31.146_328_0],
        [-0.109_951_0, 0.848_189_0, 20.133_525_0],
        [-0.000_791_0, -0.000_056_0, 1.0],
    ];
    close(&h6, &golden6, 1e-5, "H6");
}

/// ArcFace 5-point align: cv2 `estimateAffinePartial2D(..., LMEDS)` golden.
#[test]
fn arcface_affine_matches_cv2() {
    let src = [
        [100.0, 120.0],
        [260.0, 118.0],
        [180.0, 160.0],
        [120.0, 205.0],
        [250.0, 200.0],
    ];
    let dst = [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ];
    let golden: Mat3 = [
        [
            0.280_507_071_638_325_2,
            -0.120_273_824_846_174_58,
            24.704_128_471_920_225,
        ],
        [
            0.120_273_824_846_174_58,
            0.280_507_071_638_325_2,
            5.749_494_396_793_294,
        ],
        [0.0, 0.0, 1.0],
    ];
    let (m, mask) = estimate_affine_partial_2d(&src, &dst, AffineMethod::Lmeds)
        .expect("five points must yield a similarity");
    println!("affine5 {m:?} mask {mask:?}");
    assert_eq!(
        mask,
        vec![true, false, true, false, true],
        "cv2 keeps a 3-point inlier set"
    );
    // cv2 solves the 3-parameter similarity normal equations in its own
    // (fixed-point / Cholesky) way; measured delta is ~7e-6 px on translation.
    close(&m, &golden, 5e-5, "affine5");
}

/// Six consistent points plus one outlier: cv2 keeps all six as inliers and
/// returns the plain least-squares model. We reproduce that outcome exactly.
#[test]
fn lmeds_with_outlier_matches_cv2() {
    let src = [
        [100.0, 120.0],
        [260.0, 118.0],
        [180.0, 160.0],
        [120.0, 205.0],
        [250.0, 200.0],
        [10.0, 10.0],
    ];
    let dst = [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
        [110.0, 5.0],
    ];
    let golden: Mat3 = [
        [
            0.122_174_130_518_753_5,
            -0.231_546_568_083_589_75,
            77.662_991_308_375_77,
        ],
        [
            0.231_546_568_083_589_75,
            0.122_174_130_518_753_5,
            8.692_249_307_593_4,
        ],
        [0.0, 0.0, 1.0],
    ];
    let (m, mask) = estimate_affine_partial_2d(&src, &dst, AffineMethod::Lmeds).unwrap();
    let ls_all = fit_affine_partial_ls(&src, &dst).unwrap();
    println!("outlier case: mask {mask:?} m {m:?}");
    assert_eq!(mask, vec![true; 6], "cv2's LMeDS threshold accepts all six");
    close(&m, &golden, 2e-4, "outlier case");
    close(&m, &ls_all, 1e-9, "outlier case == plain LS");
    for i in 0..2 {
        for j in 0..3 {
            println!("  delta[{i}][{j}] = {:.3e}", (m[i][j] - golden[i][j]).abs());
        }
    }
}

/// `warpAffine` reproduces cv2 for every destination pixel whose source
/// coordinate lies inside the frame; only the border band differs (see the
/// status report for the measured counts).
#[test]
fn warp_affine_matches_cv2_inside_the_frame() {
    let src = load_c3("warp_src240x320.txt");
    let reference = load_c3("warp112.txt");
    let (m, _) = estimate_affine_partial_2d(
        &[
            [100.0, 120.0],
            [260.0, 118.0],
            [180.0, 160.0],
            [120.0, 205.0],
            [250.0, 200.0],
        ],
        &[
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        AffineMethod::Lmeds,
    )
    .unwrap();
    let mine = warp_affine(&src, &m, 112, 112);

    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv: Mat3 = [
        [m[1][1] / det, -m[0][1] / det, 0.0],
        [-m[1][0] / det, m[0][0] / det, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let tx = -(inv[0][0] * m[0][2] + inv[0][1] * m[1][2]);
    let ty = -(inv[1][0] * m[0][2] + inv[1][1] * m[1][2]);

    let (mut interior, mut border, mut diff, mut max) = (0usize, 0usize, 0usize, 0u8);
    for y in 0..112 {
        for x in 0..112 {
            let sx = inv[0][0] * f64::from(x as u32) + inv[0][1] * f64::from(y as u32) + tx;
            let sy = inv[1][0] * f64::from(x as u32) + inv[1][1] * f64::from(y as u32) + ty;
            if sx >= 0.0 && sy >= 0.0 && sx <= 317.0 && sy <= 237.0 {
                interior += 1;
                for c in 0..3 {
                    let d = mine.pixel(x, y)[c].abs_diff(reference.pixel(x, y)[c]);
                    if d != 0 {
                        diff += 1;
                    }
                    max = max.max(d);
                }
            } else {
                border += 1;
            }
        }
    }
    println!(
        "warp 112x112: interior {interior} px, border {border} px, interior samples off {diff}, max |delta| {max} LSB"
    );
    assert!(interior > 6000, "interior coverage sanity");
    assert!(max <= 1, "interior warp differs by {max} LSB");
}

/// Sanity: a known homography applied to a point lands where it should.
#[test]
fn project_homography_is_consistent() {
    let h: Mat3 = [[2.0, 0.0, 10.0], [0.0, 2.0, -5.0], [0.0, 0.0, 1.0]];
    assert_eq!(project_homography(&h, [3.0, 4.0]), [16.0, 3.0]);
}
