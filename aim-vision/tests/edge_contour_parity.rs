//! Parity against cv2 5.0.0 goldens for `Canny`, `dilate` and the contour family.
//!
//! Known, measured deviation: cv2 emits *two* contours for a closed 1-px ring
//! (outer border and hole border); this implementation emits outer borders only,
//! so the ring yields one contour with the same bounding box, area and perimeter.
//! Rects and quad detection in the v8 pipeline are unaffected.

mod support;

use aim_vision::{canny, dilate3x3, find_contours, ChainApprox, Contour, RetrievalMode};
use support::*;

#[test]
fn canny_matches_cv2_exactly_on_a_square() {
    let src = load_gray("square40.txt");
    let mine = canny(&src, 40.0, 140.0);
    let reference = load_gray("canny_square40.txt");
    let (max, count) = max_diff(mine.as_slice(), reference.as_slice());
    let mine_px = mine.as_slice().iter().filter(|&&v| v != 0).count();
    let ref_px = reference.as_slice().iter().filter(|&&v| v != 0).count();
    println!("canny: {mine_px} edge px vs cv2 {ref_px}, max |delta| {max}, {count} differ");
    assert_eq!(max, 0, "canny edge map differs from cv2");
    assert_eq!(mine_px, ref_px);
}

#[test]
fn dilate_matches_cv2() {
    let src = load_gray("square40.txt");
    let mine = dilate3x3(&canny(&src, 40.0, 140.0));
    let reference = load_gray("canny_square40_dil.txt");
    let (max, _) = max_diff(mine.as_slice(), reference.as_slice());
    assert_eq!(max, 0);
}

/// The Canny square ring: cv2 reports 2 contours (outer + hole) of the same
/// pixel ring, we report 1. Geometry must agree to the pixel.
#[test]
fn contour_geometry_of_the_canny_ring_matches_cv2() {
    let src = load_gray("square40.txt");
    let edges = canny(&src, 40.0, 140.0);
    let cs = find_contours(&edges, RetrievalMode::List, ChainApprox::Simple);
    assert_eq!(cs.len(), 1, "outer-border tracing yields one ring contour");

    let c = &cs[0];
    // cv2: rect (9,9,21,21) for both contours, areas 396.5 / 397.0, arc 77.071 / 77.657
    let rect = c.bounding_rect();
    println!(
        "ring: n={} rect={rect:?} area={:.3} arc={:.3}",
        c.len(),
        c.area(),
        c.arc_length(true)
    );
    assert_eq!((rect.x, rect.y, rect.w, rect.h), (9, 9, 21, 21));
    assert!((c.area() - 397.0).abs() <= 0.51, "area {}", c.area());
    assert!((c.arc_length(true) - 77.657).abs() <= 0.6);

    let approx = c.approx_poly_dp(0.04 * c.arc_length(true), true);
    println!("ring approx: {:?}", approx.points);
    assert_eq!(
        approx.len(),
        4,
        "a square ring must simplify to four corners"
    );
    assert!(approx.is_convex());
    // Every corner within 1.5 px of cv2's [[11,9],[29,10],[28,29],[9,28]].
    let cv2_corners = [[11, 9], [29, 10], [28, 29], [9, 28]];
    for corner in &approx.points {
        let best = cv2_corners
            .iter()
            .map(|c| {
                let dx = f64::from(corner[0] - c[0]);
                let dy = f64::from(corner[1] - c[1]);
                (dx * dx + dy * dy).sqrt()
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            best <= 1.5,
            "corner {corner:?} is {best:.2} px from cv2's set"
        );
    }
}

/// A filled diamond gives an unambiguous 80-pixel staircase; cv2's
/// `CHAIN_APPROX_SIMPLE` reduction of it is reproduced exactly.
#[test]
fn diamond_chain_and_simple_approximation_match_cv2_exactly() {
    let src = load_gray("diamond60.txt");
    let full = find_contours(&src, RetrievalMode::External, ChainApprox::None);
    assert_eq!(full.len(), 1);
    println!(
        "diamond: {} boundary pixels (cv2 80), area {:.3}, rect {:?}",
        full[0].len(),
        full[0].area(),
        full[0].bounding_rect()
    );
    assert_eq!(full[0].len(), 80);
    assert_eq!(
        full[0].points[..6],
        [[30, 12], [29, 13], [28, 14], [27, 15], [26, 16], [25, 17]]
    );
    assert!((full[0].area() - 720.0).abs() < 1e-9);
    assert_eq!(
        full[0].bounding_rect(),
        aim_vision::Rect {
            x: 10,
            y: 12,
            w: 41,
            h: 37
        }
    );

    let simple = find_contours(&src, RetrievalMode::External, ChainApprox::Simple);
    let cv2_simple = [
        [30, 12],
        [25, 17],
        [24, 17],
        [15, 26],
        [14, 26],
        [10, 30],
        [14, 34],
        [15, 34],
        [24, 43],
        [25, 43],
        [30, 48],
        [34, 44],
        [35, 44],
        [44, 35],
        [45, 35],
        [50, 30],
        [45, 25],
        [44, 25],
        [35, 16],
        [34, 16],
    ];
    println!(
        "diamond simple: {} points, matches cv2 = {}",
        simple[0].len(),
        simple[0].points == cv2_simple
    );
    assert_eq!(simple[0].points, cv2_simple);

    let quad = simple[0].approx_poly_dp(0.04 * simple[0].arc_length(true), true);
    println!("diamond quad: {:?}", quad.points);
    assert_eq!(quad.points, vec![[30, 12], [10, 30], [30, 48], [50, 30]]);
    assert!(quad.is_convex());
}

/// `approxPolyDP` on the hand-built quad outline behaves like cv2 (4 corners,
/// same box, same orientation-agnostic area).
#[test]
fn quad_outline_simplifies_to_four_corners() {
    let src = load_gray("quad40.txt");
    let dilated = dilate3x3(&src);
    let cs = find_contours(&dilated, RetrievalMode::List, ChainApprox::Simple);
    let total: usize = cs.iter().map(Contour::len).sum();
    println!("quad outlines: {} contours, {total} points", cs.len());
    let best = cs
        .iter()
        .map(|c| (c.approx_poly_dp(0.04 * c.arc_length(true), true), c))
        .find(|(a, _)| a.len() == 4)
        .expect("one contour must simplify to 4 corners");
    println!("quad approx: {:?} area {:.3}", best.0.points, best.0.area());
    assert!(best.0.is_convex());
    let r = best.1.bounding_rect();
    assert!((r.w - 25).abs() <= 2 && (r.h - 19).abs() <= 2, "{r:?}");
}
