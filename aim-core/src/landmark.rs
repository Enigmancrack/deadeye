//! Fixed-size landmark / blendshape / matrix types.
//!
//! Layouts follow the MediaPipe Tasks C structs documented in the spec
//! (`MpNormalizedLandmark` = 40 B with x,y,z, has_visibility/visibility,
//! has_presence/presence, name pointer). The name pointer is dropped; the rest is kept so
//! `aim-mp` can copy a result into these types field by field with no allocation.

use std::ops::{Index, IndexMut};

/// Landmarks emitted by the FaceLandmarker model (478: 468 mesh + 10 iris).
pub const NUM_LANDMARKS: usize = 478;
/// Blendshape categories emitted by the model.
pub const NUM_BLENDSHAPES: usize = 52;
/// Maximum faces the pipeline tracks (FORTRESS `max_tracks = 5`).
pub const MAX_FACES: usize = 5;

/// `Cfg.nose` default (v8 line 108).
pub const NOSE_IDX: usize = 1;
/// `Cfg.leye` default (v8 line 109).
pub const LEFT_EYE_IDX: usize = 33;
/// `Cfg.reye` default (v8 line 110).
pub const RIGHT_EYE_IDX: usize = 263;
/// `Cfg.forehead` default (v8 line 111).
pub const FOREHEAD_IDX: usize = 151;

/// 5-point ArcFace alignment source indices (v8 lines 196-201).
pub const ARCFACE_SRC_IDX: [usize; 5] = [33, 263, 1, 61, 291];
/// ArcFace 112x112 destination points (v8 lines 202-204).
pub const ARCFACE_DST_5PT: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];
/// Right-eye EAR ring (v8 line 847).
pub const EAR_RIGHT_IDX: [usize; 6] = [33, 160, 158, 133, 153, 144];
/// Left-eye EAR ring (v8 line 848).
pub const EAR_LEFT_IDX: [usize; 6] = [362, 385, 387, 263, 373, 380];
/// Landmark subset used for the coarse face signature (v8 `_SIG_IDX`).
pub const FACE_SIG_IDX: [usize; 10] = [33, 263, 1, 61, 291, 152, 10, 234, 454, 168];

/// Pixel-space point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2 {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate.
    pub y: f32,
}

impl Point2 {
    /// Construct a point.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Euclidean distance to another point.
    pub fn distance(&self, other: Point2) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

/// Euler angles in degrees; the convention matches v8 `euler_from_matrix`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EulerAngles {
    /// Pitch, degrees.
    pub pitch: f32,
    /// Yaw, degrees.
    pub yaw: f32,
    /// Roll, degrees.
    pub roll: f32,
}

impl EulerAngles {
    /// Construct an angle triple.
    pub const fn new(pitch: f32, yaw: f32, roll: f32) -> Self {
        Self { pitch, yaw, roll }
    }
}

/// One normalized landmark, mirroring `MpNormalizedLandmark` minus the name pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landmark {
    /// Normalized x in `0.0..=1.0`.
    pub x: f32,
    /// Normalized y in `0.0..=1.0`.
    pub y: f32,
    /// Relative depth, roughly `-1.0..=1.0`.
    pub z: f32,
    /// `has_visibility` flag from the C struct.
    pub has_visibility: bool,
    /// Visibility value, valid only when `has_visibility`.
    pub visibility: f32,
    /// `has_presence` flag from the C struct.
    pub has_presence: bool,
    /// Presence value, valid only when `has_presence`.
    pub presence: f32,
}

impl Landmark {
    /// A landmark with `z = 0` and no visibility/presence.
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self {
            x,
            y,
            z,
            has_visibility: false,
            visibility: 0.0,
            has_presence: false,
            presence: 0.0,
        }
    }

    /// Scale the normalized coordinates into pixel space for a `w`x`h` frame.
    pub fn to_px(&self, w: f32, h: f32) -> Point2 {
        Point2::new(self.x * w, self.y * h)
    }
}

/// Axis-aligned box in pixel space (`x0 <= x1`, `y0 <= y1`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BBox {
    /// Left edge.
    pub x0: f32,
    /// Top edge.
    pub y0: f32,
    /// Right edge.
    pub x1: f32,
    /// Bottom edge.
    pub y1: f32,
}

impl BBox {
    /// Construct a box from two corners in any order.
    pub fn new(ax: f32, ay: f32, bx: f32, by: f32) -> Self {
        Self {
            x0: ax.min(bx),
            y0: ay.min(by),
            x1: ax.max(bx),
            y1: ay.max(by),
        }
    }

    /// Box width in pixels.
    pub fn width(&self) -> f32 {
        self.x1 - self.x0
    }

    /// Box height in pixels.
    pub fn height(&self) -> f32 {
        self.y1 - self.y0
    }

    /// Box center.
    pub fn center(&self) -> Point2 {
        Point2::new((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)
    }

    /// Grow the box by `factor` about its center (v8 PAD: `* 2.7` on width and height).
    pub fn expand(&self, factor: f32) -> Self {
        let center = self.center();
        let half_w = self.width() * factor * 0.5;
        let half_h = self.height() * factor * 0.5;
        Self {
            x0: center.x - half_w,
            y0: center.y - half_h,
            x1: center.x + half_w,
            y1: center.y + half_h,
        }
    }

    /// Clip the box into a `w`x`h` frame.
    pub fn clamp(&self, w: f32, h: f32) -> Self {
        Self {
            x0: self.x0.clamp(0.0, w),
            y0: self.y0.clamp(0.0, h),
            x1: self.x1.clamp(0.0, w),
            y1: self.y1.clamp(0.0, h),
        }
    }
}

/// Exactly 478 normalized landmarks, stored inline.
///
/// Size is 478 × 24 B = 11 472 B; keep long-lived sets boxed or in a caller-owned buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct LandmarkSet {
    points: [Landmark; NUM_LANDMARKS],
}

impl LandmarkSet {
    /// All-zero set.
    pub const fn new() -> Self {
        Self {
            points: [Landmark::new(0.0, 0.0, 0.0); NUM_LANDMARKS],
        }
    }

    /// Copy up to [`NUM_LANDMARKS`] points, zeroing the remainder. Returns the copied count.
    pub fn copy_from(&mut self, src: &[Landmark]) -> usize {
        let n = src.len().min(NUM_LANDMARKS);
        self.points[..n].copy_from_slice(&src[..n]);
        for slot in &mut self.points[n..] {
            *slot = Landmark::default();
        }
        n
    }

    /// All 478 points.
    pub fn as_slice(&self) -> &[Landmark] {
        &self.points
    }

    /// One point by landmark index.
    pub fn get(&self, idx: usize) -> Option<&Landmark> {
        self.points.get(idx)
    }

    /// Pixel-space bounding box over all landmarks; empty (all-zero) for a degenerate set.
    pub fn bbox_px(&self, w: f32, h: f32) -> BBox {
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for lm in &self.points {
            let px = lm.x * w;
            let py = lm.y * h;
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
            BBox { x0, y0, x1, y1 }
        } else {
            BBox::default()
        }
    }

    /// Pixel-space centroid over all landmarks.
    pub fn centroid_px(&self, w: f32, h: f32) -> Point2 {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        for lm in &self.points {
            sx += f64::from(lm.x) * f64::from(w);
            sy += f64::from(lm.y) * f64::from(h);
        }
        let n = NUM_LANDMARKS as f64;
        Point2::new((sx / n) as f32, (sy / n) as f32)
    }
}

impl Default for LandmarkSet {
    fn default() -> Self {
        Self::new()
    }
}

impl Index<usize> for LandmarkSet {
    type Output = Landmark;

    fn index(&self, index: usize) -> &Self::Output {
        &self.points[index]
    }
}

impl IndexMut<usize> for LandmarkSet {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.points[index]
    }
}

/// One blendshape category (`MpCategory` without the name pointers).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Blendshape {
    /// Category index reported by the model.
    pub index: i32,
    /// Score in `0.0..=1.0`.
    pub score: f32,
}

/// Exactly 52 blendshape categories plus the count actually filled.
#[derive(Clone, Debug, PartialEq)]
pub struct Blendshapes {
    items: [Blendshape; NUM_BLENDSHAPES],
    len: usize,
}

impl Blendshapes {
    /// Empty container.
    pub const fn new() -> Self {
        Self {
            items: [Blendshape {
                index: 0,
                score: 0.0,
            }; NUM_BLENDSHAPES],
            len: 0,
        }
    }

    /// Copy up to [`NUM_BLENDSHAPES`] categories. Returns the copied count.
    pub fn copy_from(&mut self, src: &[Blendshape]) -> usize {
        let n = src.len().min(NUM_BLENDSHAPES);
        self.items[..n].copy_from_slice(&src[..n]);
        for slot in &mut self.items[n..] {
            *slot = Blendshape::default();
        }
        self.len = n;
        n
    }

    /// The filled categories.
    pub fn as_slice(&self) -> &[Blendshape] {
        &self.items[..self.len]
    }

    /// Number of filled categories.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no category was copied.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Score for a category index, if present.
    pub fn score(&self, index: i32) -> Option<f32> {
        self.as_slice()
            .iter()
            .find(|b| b.index == index)
            .map(|b| b.score)
    }
}

impl Default for Blendshapes {
    fn default() -> Self {
        Self::new()
    }
}

/// 4x4 transformation matrix in row-major order (the layout the fixtures store).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix4 {
    /// Rows of the matrix.
    pub rows: [[f32; 4]; 4],
}

impl Matrix4 {
    /// Zero matrix.
    pub const fn new() -> Self {
        Self {
            rows: [[0.0; 4]; 4],
        }
    }

    /// Identity matrix.
    pub const fn identity() -> Self {
        Self {
            rows: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Convert MediaPipe's column-major (Eigen) buffer into row-major form.
    pub fn from_column_major(data: &[f32; 16]) -> Self {
        let mut rows = [[0.0f32; 4]; 4];
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = data[c * 4 + r];
            }
        }
        Self { rows }
    }
}

impl Default for Matrix4 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landmark_set_fixed_size_and_zero_fill() {
        assert_eq!(std::mem::size_of::<Landmark>(), 24);
        assert_eq!(NUM_LANDMARKS, 478);
        let mut set = LandmarkSet::new();
        let src = vec![Landmark::new(0.5, 0.5, 0.0); 10];
        assert_eq!(set.copy_from(&src), 10);
        assert_eq!(set[0].x, 0.5);
        assert_eq!(set[9].y, 0.5);
        assert_eq!(set[10], Landmark::default());
        assert_eq!(set.as_slice().len(), NUM_LANDMARKS);
    }

    #[test]
    fn bbox_and_expand_follow_pad_crop() {
        let mut set = LandmarkSet::new();
        for (i, lm) in set.points.iter_mut().enumerate() {
            let t = i as f32 / (NUM_LANDMARKS - 1) as f32;
            *lm = Landmark::new(0.25 + 0.5 * t, 0.25 + 0.5 * t, 0.0);
        }
        let bbox = set.bbox_px(640.0, 480.0);
        assert!((bbox.x0 - 160.0).abs() < 1e-3);
        assert!((bbox.x1 - 480.0).abs() < 1e-3);
        assert!((bbox.y0 - 120.0).abs() < 1e-3);
        assert!((bbox.y1 - 360.0).abs() < 1e-3);
        let grown = bbox.expand(2.7);
        assert!((grown.width() - 320.0 * 2.7).abs() < 1e-2);
        assert!((grown.center().x - bbox.center().x).abs() < 1e-4);
        let clipped = grown.clamp(640.0, 480.0);
        assert!(clipped.x0 >= 0.0 && clipped.x1 <= 640.0);
    }

    #[test]
    fn blendshapes_copy_and_lookup() {
        let mut bd = Blendshapes::new();
        let src = vec![
            Blendshape {
                index: 0,
                score: 0.1,
            },
            Blendshape {
                index: 1,
                score: 0.9,
            },
        ];
        assert_eq!(bd.copy_from(&src), 2);
        assert_eq!(bd.len(), 2);
        assert!(!bd.is_empty());
        assert_eq!(bd.score(1), Some(0.9));
        assert_eq!(bd.score(7), None);
    }

    #[test]
    fn matrix_column_major_transpose() {
        let mut col = [0.0f32; 16];
        for (i, v) in col.iter_mut().enumerate() {
            *v = i as f32;
        }
        let m = Matrix4::from_column_major(&col);
        assert_eq!(m.rows[0], [0.0, 4.0, 8.0, 12.0]);
        assert_eq!(m.rows[3], [3.0, 7.0, 11.0, 15.0]);
        assert_eq!(Matrix4::identity().rows[2][2], 1.0);
    }
}
