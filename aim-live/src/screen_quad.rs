//! v8 `detect_screen_quad`: canny + contours + convex 4-gon screen detection.

use aim_vision::{
    bgr_to_gray, canny, dilate3x3, find_contours, resize, Bgr, ChainApprox, Contour, Interp,
    RetrievalMode,
};

/// cv2-compatible closed polygon approximation: split the contour at its
/// farthest point pair and run open Douglas-Peucker on each chain via
/// `aim_vision::Contour::approx_poly_dp`. (Upstream closed `approx_poly_dp`
/// keeps contour point 0 as a forced vertex, which differs from cv2.)
fn approx_closed_cv(c: &Contour, eps: f64) -> Contour {
    let pts = &c.points;
    let n = pts.len();
    if n < 3 {
        return Contour {
            points: pts.clone(),
        };
    }
    let mut bi = 0usize;
    let mut bj = 0usize;
    let mut best = -1i64;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = i64::from(pts[i][0]) - i64::from(pts[j][0]);
            let dy = i64::from(pts[i][1]) - i64::from(pts[j][1]);
            let d = dx * dx + dy * dy;
            if d > best {
                best = d;
                bi = i;
                bj = j;
            }
        }
    }
    let chain = |from: usize, to: usize| -> Vec<[i32; 2]> {
        let mut v = Vec::new();
        let mut k = from;
        loop {
            v.push(pts[k]);
            if k == to {
                break;
            }
            k = (k + 1) % n;
        }
        v
    };
    let a = Contour {
        points: chain(bi, bj),
    }
    .approx_poly_dp(eps, false);
    let b = Contour {
        points: chain(bj, bi),
    }
    .approx_poly_dp(eps, false);
    let mut out = a.points;
    out.pop();
    let mut bp = b.points;
    bp.pop();
    out.extend(bp);
    Contour { points: out }
}

/// Detect a screen quadrilateral; returns 4 vertices `[x, y]` in source pixels.
pub fn detect_screen_quad(frame: &Bgr) -> Option<Vec<[i32; 2]>> {
    let fw = frame.width();
    let fh = frame.height();
    if fw == 0 || fh == 0 {
        return None;
    }
    let small = if fw == 320 && fh == 240 {
        frame.clone()
    } else {
        resize(frame, 320, 240, Interp::Area)
    };
    let w = small.width();
    let h = small.height();
    let gray = bgr_to_gray(&small);
    let edges = canny(&gray, 40.0, 140.0);
    let dil = dilate3x3(&edges);
    let contours = find_contours(&dil, RetrievalMode::List, ChainApprox::Simple);
    let min_area = 0.03 * w as f64 * h as f64;
    let mut best: Option<Vec<[i32; 2]>> = None;
    let mut ba = 0.0f64;
    for c in &contours {
        let a = c.area();
        if a < min_area {
            continue;
        }
        let peri = c.arc_length(true);
        for eps in [0.02, 0.03, 0.04, 0.05] {
            let approx = approx_closed_cv(c, eps * peri);
            if approx.len() == 4 && approx.is_convex() {
                let rect = approx.bounding_rect();
                let ar = rect.w as f64 / rect.h.max(1) as f64;
                if ar > 0.3 && ar < 3.0 && rect.w as f64 > 0.10 * w as f64 && a > ba {
                    best = Some(approx.points.clone());
                    ba = a;
                }
                break;
            }
        }
    }
    let best = best?;
    let sx = fw as f64 / w as f64;
    let sy = fh as f64 / h as f64;
    Some(
        best.into_iter()
            .map(|p| [(p[0] as f64 * sx) as i32, (p[1] as f64 * sy) as i32])
            .collect(),
    )
}
