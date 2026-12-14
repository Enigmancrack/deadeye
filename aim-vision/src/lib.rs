//! Pure-Rust vision kernels for aim-rs.
//!
//! Every routine mirrors an OpenCV call made by the v8 Fortress pipeline
//! (`/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py`) but without
//! an OpenCV dependency:
//!
//! | module | OpenCV / v8 counterpart |
//! |---|---|
//! | [`resize`] | `cv2.resize` `INTER_AREA` / `INTER_LINEAR` |
//! | [`color`] | `cv2.cvtColor` `BGR2RGB` / `BGR2GRAY` / `BGR2YCrCb` |
//! | [`canny`] | `cv2.Canny`, `cv2.dilate` |
//! | [`contour`] | `cv2.findContours`, `contourArea`, `arcLength`, `approxPolyDP`, `isContourConvex`, `boundingRect` |
//! | [`homography`] | v8 `homography_dlt`, `cv2.warpPerspective` |
//! | [`affine`] | `cv2.estimateAffinePartial2D` (LMeDS), `cv2.warpAffine` |
//! | [`pnp`] | `cv2.solvePnP` (`SOLVEPNP_EPNP`), v8 `euler_from_matrix` |
//! | [`kalman`] | v8 `AdaptiveKalman` |
//!
//! All geometry is `f64`; images are `u8`. No `unsafe`, no allocation-heavy
//! temporaries in the pixel loops beyond the output buffer and one `f64` scratch
//! row buffer for separable resampling.

#![forbid(unsafe_code)]

pub mod affine;
pub mod canny;
pub mod color;
pub mod contour;
pub mod geom;
pub mod homography;
pub mod image;
pub mod kalman;
pub mod pnp;
pub mod resize;

pub use affine::{estimate_affine_partial_2d, fit_affine_partial_ls, warp_affine, AffineMethod};
pub use canny::{canny, dilate3x3, sobel3};
pub use color::{
    bgr_to_gray, bgr_to_rgb, bgr_to_ycrcb, gray_to_bgr, luma, rgb_to_bgr, ycrcb_to_bgr,
};
pub use contour::{
    approx_poly_dp, arc_length, bounding_rect, contour_area, find_contours, is_contour_convex,
    ChainApprox, Contour, Point2i, Rect, RetrievalMode,
};
pub use geom::{Mat3, Vec2, Vec3};
pub use homography::{homography_dlt, homography_error, project_homography, warp_perspective};
pub use image::{Bgr, Gray, Image, ImageError, Rgb};
pub use kalman::AdaptiveKalman;
pub use pnp::{euler_from_matrix, solve_pnp_epnp, Pose};
pub use resize::{resize, resize_with, Interp, ResizeScratch};
