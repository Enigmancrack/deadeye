//! aim-capture — camera acquisition for the aim-rs port.
//!
//! Two independent halves:
//!
//! 1. **Pure kernels** ([`kernels`]) — YUYV and MJPG to RGB8/BGR8 over plain byte
//!    slices, fixed-point BT.601, no allocation, no device. This is the half every
//!    test in this crate exercises, so the crate is green on a headless box.
//! 2. **V4L2 backend** ([`v4l2`], feature `camera`) — MMAP streaming through the
//!    `v4l` crate, format negotiation (YUYV, then MJPG), and [`ring::FrameRing`]
//!    publication of BGR8 frames for the detect thread.
//!
//! The ring holds three preallocated frames and overwrites the oldest one instead
//! of ever blocking the capture thread — the Python reference read as fast as
//! `cv2.VideoCapture` delivered and dropped stale frames implicitly.
//!
//! Frame geometry comes from [`aim_core::Cfg`]: `cap_w x cap_h` at `cap_fps` on
//! `camera_idx` ([`v4l2::CameraConfig::from_cfg`], [`ring::FrameRing::for_capture`]).
//!
//! ```no_run
//! use aim_core::Cfg;
//! use aim_capture::{Camera, CameraConfig, FrameRing};
//!
//! let cfg = Cfg::v8_default();
//! let camera = Camera::open(&CameraConfig::from_cfg(&cfg)).expect("camera");
//! let mut ring = FrameRing::for_capture(&cfg);
//! let mut session = camera.session().expect("stream");
//! let seq = session.grab_into(&mut ring).expect("frame");
//! println!("frame {seq} of {:?}", camera.negotiated());
//! ```
//!
//! This crate contains no `unsafe`; the FFI lives in `aim-mp` only.

#![deny(clippy::all)]
#![warn(missing_docs)]

pub mod error;
pub mod kernels;
pub mod pixel;
pub mod ring;
#[cfg(feature = "camera")]
pub mod v4l2;

pub use error::CaptureError;
pub use kernels::{
    mjpg_to_bgr8, mjpg_to_rgb8, rgb8_to_bgr8_in_place, yuyv_row_bytes, yuyv_to_bgr8,
    yuyv_to_bgr8_packed, yuyv_to_rgb8, yuyv_to_rgb8_packed,
};
pub use pixel::PixelFormat;
pub use ring::{Frame, FrameMeta, FrameRing, RING_SLOTS};
#[cfg(feature = "camera")]
pub use v4l2::{devices, Camera, CameraConfig, CaptureSession, FrameStamp, Negotiated, BUFFERS};
