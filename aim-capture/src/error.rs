//! The single error type of the capture crate.

use std::fmt;

/// Everything that can fail on the way from the driver to a BGR8 frame.
///
/// The variants are deliberately flat and `String`-carrying: they exist to be
/// printed and probed (`--probe`), not to be matched exhaustively in the hot path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureError {
    /// A source or destination buffer is shorter than the geometry demands.
    BufferTooSmall {
        /// Bytes the operation needs.
        needed: usize,
        /// Bytes the caller supplied.
        got: usize,
    },
    /// The geometry is unusable: zero width/height or a stride shorter than one row.
    InvalidGeometry {
        /// Row width in pixels.
        width: usize,
        /// Frame height in pixels.
        height: usize,
        /// Row stride in bytes.
        stride: usize,
    },
    /// The frame does not match the ring buffer's negotiated pixel format.
    FormatMismatch {
        /// Format the ring stores.
        expected: crate::pixel::PixelFormat,
        /// Format the caller tried to publish.
        got: crate::pixel::PixelFormat,
    },
    /// A byte buffer is not a whole number of 3-channel pixels.
    MisalignedBuffer {
        /// Length that was passed in.
        len: usize,
        /// Channel count of the pixel format.
        channels: usize,
    },
    /// The JPEG payload decoded to a different size than the negotiated format.
    DimensionMismatch {
        /// Width/height the capture format promised.
        expected: (u32, u32),
        /// Width/height the decoder produced.
        got: (u32, u32),
    },
    /// The payload does not start with a JPEG SOI marker (`FF D8`).
    NotJpeg,
    /// The JPEG decoder rejected the payload (typically a truncated frame).
    Decode(String),
    /// The device node does not exist.
    DeviceMissing {
        /// V4L2 index that was asked for.
        index: u32,
        /// Path that was checked.
        path: String,
    },
    /// The driver or a lower V4L2 layer failed.
    Backend(String),
    /// The device offers neither of the two supported capture formats.
    UnsupportedFormat {
        /// FourCCs the device reported, comma separated.
        fourccs: String,
    },
    /// The driver returned a frame with zero payload bytes.
    EmptyFrame,
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CaptureError::BufferTooSmall { needed, got } => {
                write!(f, "buffer too small: need {needed} bytes, got {got}")
            }
            CaptureError::InvalidGeometry {
                width,
                height,
                stride,
            } => write!(f, "invalid geometry: {width}x{height} with stride {stride}"),
            CaptureError::FormatMismatch { expected, got } => write!(
                f,
                "ring buffer stores {expected}, cannot publish a {got} frame"
            ),
            CaptureError::MisalignedBuffer { len, channels } => write!(
                f,
                "buffer of {len} bytes is not a whole number of {channels}-channel pixels"
            ),
            CaptureError::DimensionMismatch { expected, got } => write!(
                f,
                "jpeg is {}x{}, capture format promised {}x{}",
                got.0, got.1, expected.0, expected.1
            ),
            CaptureError::NotJpeg => f.write_str("payload is not a jpeg (no SOI marker)"),
            CaptureError::Decode(msg) => write!(f, "jpeg decode failed: {msg}"),
            CaptureError::DeviceMissing { index, path } => {
                write!(f, "no camera at index {index} ({path})")
            }
            CaptureError::Backend(msg) => write!(f, "v4l2 backend error: {msg}"),
            CaptureError::UnsupportedFormat { fourccs } => write!(
                f,
                "device offers neither YUYV nor MJPG (offered: {fourccs})"
            ),
            CaptureError::EmptyFrame => f.write_str("driver returned an empty frame"),
        }
    }
}

impl std::error::Error for CaptureError {}

impl From<std::io::Error> for CaptureError {
    fn from(err: std::io::Error) -> Self {
        CaptureError::Backend(err.to_string())
    }
}
