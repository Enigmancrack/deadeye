//! `findContours` / `contourArea` / `arcLength` / `approxPolyDP` /
//! `isContourConvex` / `boundingRect` equivalents.
//!
//! Tracing follows the Moore-neighbour scheme OpenCV uses for outer borders
//! (8-connected foreground, counter-clockwise sweep starting just past the
//! backtrack pixel). `RetrievalMode::List` and `RetrievalMode::External` behave
//! identically here: only outer borders of 8-connected components are emitted,
//! hole borders are not. See the crate status report for the measured
//! consequence on ring-shaped Canny output.

use crate::image::Gray;

/// Direction table, clockwise starting west: W, NW, N, NE, E, SE, S, SW.
const DX: [i32; 8] = [-1, -1, 0, 1, 1, 1, 0, -1];
const DY: [i32; 8] = [0, -1, -1, -1, 0, 1, 1, 1];

/// Integer pixel, `[x, y]`.
pub type Point2i = [i32; 2];

/// Retrieval mode (`RETR_EXTERNAL` / `RETR_LIST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalMode {
    /// `cv2.RETR_EXTERNAL`
    External,
    /// `cv2.RETR_LIST`
    List,
}

/// Chain approximation mode (`CHAIN_APPROX_NONE` / `CHAIN_APPROX_SIMPLE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainApprox {
    /// Every boundary pixel (`cv2.CHAIN_APPROX_NONE`)
    None,
    /// Only wedge vertices (`cv2.CHAIN_APPROX_SIMPLE`)
    Simple,
}

/// Axis-aligned integer rectangle, `cv2.boundingRect` semantics (inclusive).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left column.
    pub x: i32,
    /// Top row.
    pub y: i32,
    /// Width in pixels.
    pub w: i32,
    /// Height in pixels.
    pub h: i32,
}

/// Closed polygon of integer boundary points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contour {
    /// Boundary points in tracing order.
    pub points: Vec<Point2i>,
}

impl Contour {
    /// Number of stored points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// `true` when no points were stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Polyline length, `cv2.arcLength(c, closed)`.
    #[must_use]
    pub fn arc_length(&self, closed: bool) -> f64 {
        arc_length(self, closed)
    }

    /// Enclosed area, `cv2.contourArea(c)`.
    #[must_use]
    pub fn area(&self) -> f64 {
        contour_area(self)
    }

    /// `cv2.boundingRect(c)`.
    #[must_use]
    pub fn bounding_rect(&self) -> Rect {
        bounding_rect(self)
    }

    /// `cv2.isContourConvex(c)`.
    #[must_use]
    pub fn is_convex(&self) -> bool {
        is_contour_convex(self)
    }

    /// `cv2.approxPolyDP(c, eps, closed)`.
    #[must_use]
    pub fn approx_poly_dp(&self, eps: f64, closed: bool) -> Self {
        approx_poly_dp(self, eps, closed)
    }
}

fn foreground(src: &Gray, p: Point2i) -> bool {
    p[0] >= 0
        && p[1] >= 0
        && (p[0] as usize) < src.width()
        && (p[1] as usize) < src.height()
        && src.get(p[0] as usize, p[1] as usize) != 0
}

fn trace_outer(src: &Gray, start: Point2i) -> Vec<Point2i> {
    let max_steps = 8 * src.width() * src.height() + 8;
    let mut out = Vec::new();
    out.push(start);
    let mut cur = start;
    let mut backtrack: i32 = 0; // arrived at `start` from the west
    for _ in 0..max_steps {
        let mut step = None;
        for k in 1..=8_i32 {
            let d = (backtrack + 8 - k).rem_euclid(8);
            let cand = [cur[0] + DX[d as usize], cur[1] + DY[d as usize]];
            if foreground(src, cand) {
                step = Some((d, cand));
                break;
            }
        }
        let Some((d, cand)) = step else { break };
        if cand == start {
            break;
        }
        out.push(cand);
        cur = cand;
        backtrack = (d + 4) % 8;
    }
    out
}

fn dir_index(from: Point2i, to: Point2i) -> usize {
    let dx = (to[0] - from[0]).signum();
    let dy = (to[1] - from[1]).signum();
    match (dx, dy) {
        (-1, 0) => 0,
        (-1, -1) => 1,
        (0, -1) => 2,
        (1, -1) => 3,
        (1, 0) => 4,
        (1, 1) => 5,
        (0, 1) => 6,
        (-1, 1) => 7,
        _ => 8,
    }
}

fn dedup(points: &[Point2i]) -> Vec<Point2i> {
    let mut out: Vec<Point2i> = Vec::with_capacity(points.len());
    for &p in points {
        if out.last() != Some(&p) {
            out.push(p);
        }
    }
    out
}

fn chain_approx_simple(points: &[Point2i]) -> Vec<Point2i> {
    let pts = dedup(points);
    let n = pts.len();
    if n < 3 {
        return pts;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        if dir_index(prev, cur) != dir_index(cur, next) {
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(pts[0]);
    }
    out
}

/// `cv2.findContours(img, mode, method)` for binary (non-zero = foreground) input.
#[must_use]
pub fn find_contours(img: &Gray, _mode: RetrievalMode, method: ChainApprox) -> Vec<Contour> {
    let w = img.width();
    let h = img.height();
    let mut visited = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut contours = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if visited[idx] || img.get(x, y) == 0 {
                continue;
            }
            // Flood the 8-connected component, remembering its topmost-leftmost pixel.
            let start = [x as i32, y as i32];
            visited[idx] = true;
            stack.push(idx);
            while let Some(i) = stack.pop() {
                let cx = (i % w) as i32;
                let cy = (i / w) as i32;
                for d in 0..8 {
                    let nx = cx + DX[d];
                    let ny = cy + DY[d];
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let ni = ny as usize * w + nx as usize;
                    if !visited[ni] && img.get(nx as usize, ny as usize) != 0 {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
            let traced = trace_outer(img, start);
            let points = match method {
                ChainApprox::None => dedup(&traced),
                ChainApprox::Simple => chain_approx_simple(&traced),
            };
            contours.push(Contour { points });
        }
    }
    contours
}

/// `cv2.contourArea(c)` — absolute shoelace area.
#[must_use]
pub fn contour_area(c: &Contour) -> f64 {
    let pts = &c.points;
    if pts.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        acc += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
    }
    (acc * 0.5).abs()
}

/// `cv2.arcLength(c, closed)`.
#[must_use]
pub fn arc_length(c: &Contour, closed: bool) -> f64 {
    let pts = &c.points;
    if pts.len() < 2 {
        return 0.0;
    }
    let mut len = 0.0;
    for i in 1..pts.len() {
        len += dist(pts[i - 1], pts[i]);
    }
    if closed {
        len += dist(pts[pts.len() - 1], pts[0]);
    }
    len
}

fn dist(a: Point2i, b: Point2i) -> f64 {
    let dx = f64::from(a[0] - b[0]);
    let dy = f64::from(a[1] - b[1]);
    (dx * dx + dy * dy).sqrt()
}

/// Perpendicular distance from `p` to the line through `a` and `b`, or the
/// distance to `a` when the segment is degenerate.
fn point_line_dist(p: Point2i, a: Point2i, b: Point2i) -> f64 {
    let (ax, ay) = (f64::from(a[0]), f64::from(a[1]));
    let (bx, by) = (f64::from(b[0]), f64::from(b[1]));
    let (px, py) = (f64::from(p[0]), f64::from(p[1]));
    let vx = bx - ax;
    let vy = by - ay;
    let norm = (vx * vx + vy * vy).sqrt();
    if norm < 1e-12 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let cross = (vx * (py - ay) - vy * (px - ax)).abs();
    cross / norm
}

fn douglas_peucker(pts: &[Point2i], eps: f64, out: &mut Vec<Point2i>) {
    if pts.len() < 3 {
        out.extend_from_slice(pts);
        return;
    }
    let (first, last) = (pts[0], pts[pts.len() - 1]);
    let mut best = 0.0;
    let mut idx = 0;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = point_line_dist(p, first, last);
        if d > best {
            best = d;
            idx = i;
        }
    }
    if best > eps && idx > 0 {
        let mut left = Vec::new();
        douglas_peucker(&pts[..=idx], eps, &mut left);
        let mut right = Vec::new();
        douglas_peucker(&pts[idx..], eps, &mut right);
        left.pop();
        out.extend(left);
        out.extend(right);
    } else {
        out.push(first);
        out.push(last);
    }
}

/// `cv2.approxPolyDP(c, eps, closed)`.
///
/// For closed contours the polygon is split at the point farthest from point 0
/// and each half is simplified independently, which keeps the vertex set
/// symmetric and avoids the "seam" artefact of a single open sweep.
#[must_use]
pub fn approx_poly_dp(c: &Contour, eps: f64, closed: bool) -> Contour {
    let pts = dedup(&c.points);
    if pts.len() < 3 || eps <= 0.0 {
        return Contour { points: pts };
    }
    if !closed {
        let mut out = Vec::new();
        douglas_peucker(&pts, eps, &mut out);
        return Contour { points: out };
    }

    let mut far = 0;
    let mut best = -1.0;
    for (i, &p) in pts.iter().enumerate() {
        let d = dist(pts[0], p);
        if d > best {
            best = d;
            far = i;
        }
    }
    let head = pts[..=far].to_vec();
    let mut tail = pts[far..].to_vec();
    tail.push(pts[0]);

    let mut out = Vec::new();
    douglas_peucker(&head, eps, &mut out);
    out.pop();
    let mut rest = Vec::new();
    douglas_peucker(&tail, eps, &mut rest);
    // `rest` closes the loop back onto pts[0]; drop that duplicate.
    rest.pop();
    out.extend(rest);
    Contour {
        points: dedup(&out),
    }
}

/// `cv2.isContourConvex(c)`.
#[must_use]
pub fn is_contour_convex(c: &Contour) -> bool {
    let pts = &c.points;
    let n = pts.len();
    if n < 3 {
        return false;
    }
    let mut sign = 0_i32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let cc = pts[(i + 2) % n];
        let e1 = [b[0] - a[0], b[1] - a[1]];
        let e2 = [cc[0] - b[0], cc[1] - b[1]];
        let cross = e1[0] * e2[1] - e1[1] * e2[0];
        if cross != 0 {
            let s = cross.signum();
            if sign == 0 {
                sign = s;
            } else if s != sign {
                return false;
            }
        }
    }
    sign != 0
}

/// `cv2.boundingRect(c)`.
#[must_use]
pub fn bounding_rect(c: &Contour) -> Rect {
    if c.points.is_empty() {
        return Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        };
    }
    let mut minx = i32::MAX;
    let mut miny = i32::MAX;
    let mut maxx = i32::MIN;
    let mut maxy = i32::MIN;
    for p in &c.points {
        minx = minx.min(p[0]);
        miny = miny.min(p[1]);
        maxx = maxx.max(p[0]);
        maxy = maxy.max(p[1]);
    }
    Rect {
        x: minx,
        y: miny,
        w: maxx - minx + 1,
        h: maxy - miny + 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_contour_geometry() {
        let mut img = Gray::new(20, 20);
        for x in 5..15 {
            img.put(x, 5, 255);
            img.put(x, 14, 255);
        }
        for y in 5..15 {
            img.put(5, y, 255);
            img.put(14, y, 255);
        }
        let cs = find_contours(&img, RetrievalMode::List, ChainApprox::Simple);
        assert_eq!(cs.len(), 1);
        assert_eq!(
            cs[0].bounding_rect(),
            Rect {
                x: 5,
                y: 5,
                w: 10,
                h: 10
            }
        );
        assert!((cs[0].area() - 81.0).abs() < 1e-9, "{}", cs[0].area());
        assert!((cs[0].arc_length(true) - 36.0).abs() < 1e-9);
        let approx = cs[0].approx_poly_dp(0.04 * cs[0].arc_length(true), true);
        assert_eq!(approx.len(), 4);
        assert!(approx.is_convex());
    }

    #[test]
    fn area_of_triangle() {
        let c = Contour {
            points: vec![[0, 0], [4, 0], [0, 3]],
        };
        assert!((c.area() - 6.0).abs() < 1e-12);
        assert!((c.arc_length(true) - (4.0 + 3.0 + 5.0)).abs() < 1e-12);
    }

    #[test]
    fn concave_contour_is_not_convex() {
        let c = Contour {
            points: vec![[0, 0], [10, 0], [5, 5], [10, 10], [0, 10]],
        };
        assert!(!c.is_convex());
    }

    #[test]
    fn empty_contour_area_is_zero() {
        let c = Contour { points: vec![] };
        assert_eq!(c.area(), 0.0);
        assert_eq!(c.arc_length(true), 0.0);
        assert_eq!(c.bounding_rect().w, 0);
    }
}
