//! Pixel formats this crate understands.
//!
//! The two *capture* formats are the ones a UVC camera negotiates on Linux
//! (`YUYV`, `MJPG`). The two *memory* formats describe what the ring buffer
//! stores — always 8-bit interleaved 3-channel, which is what `aim-vision` and
//! `aim-mp` expect (`MpImageCreateFromUint8Data` wants SRGB = 3 channels).

use std::fmt;

/// A pixel layout on the wire or in the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Packed YUV 4:2:2, 2 pixels per 4-byte macropixel (`YUYV`, `YUY2`, `YUNV`).
    Yuyv,
    /// Motion JPEG, one complete JPEG image per frame (`MJPG`, `JPEG`).
    Mjpg,
    /// Interleaved 8-bit RGB in memory (`RGB3`).
    Rgb8,
    /// Interleaved 8-bit BGR in memory (`BGR3`) — the OpenCV/`aim-vision` default.
    Bgr8,
}

impl PixelFormat {
    /// V4L2 four-character code for this format.
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            PixelFormat::Yuyv => *b"YUYV",
            PixelFormat::Mjpg => *b"MJPG",
            PixelFormat::Rgb8 => *b"RGB3",
            PixelFormat::Bgr8 => *b"BGR3",
        }
    }

    /// Map a V4L2 four-character code to a format, accepting the usual driver aliases.
    pub fn from_fourcc(fourcc: &[u8; 4]) -> Option<Self> {
        match fourcc {
            b"YUYV" | b"YUY2" | b"YUNV" => Some(PixelFormat::Yuyv),
            b"MJPG" | b"JPEG" => Some(PixelFormat::Mjpg),
            b"RGB3" => Some(PixelFormat::Rgb8),
            b"BGR3" => Some(PixelFormat::Bgr8),
            _ => None,
        }
    }

    /// Human-readable name used by `aim --probe` and the terminal status line.
    pub const fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuyv => "YUYV",
            PixelFormat::Mjpg => "MJPG",
            PixelFormat::Rgb8 => "RGB8",
            PixelFormat::Bgr8 => "BGR8",
        }
    }

    /// Channels per pixel in memory (3 for every format in this crate).
    pub const fn channels(self) -> usize {
        3
    }

    /// `true` if the format must be decoded before it can be used as a frame.
    pub const fn is_compressed(self) -> bool {
        matches!(self, PixelFormat::Mjpg)
    }

    /// `true` if the format is produced by a camera (not by the conversion kernels).
    pub const fn is_capture_format(self) -> bool {
        matches!(self, PixelFormat::Yuyv | PixelFormat::Mjpg)
    }
}

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_roundtrip_and_aliases() {
        for fmt in [
            PixelFormat::Yuyv,
            PixelFormat::Mjpg,
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
        ] {
            assert_eq!(PixelFormat::from_fourcc(&fmt.fourcc()), Some(fmt));
        }
        assert_eq!(PixelFormat::from_fourcc(b"YUY2"), Some(PixelFormat::Yuyv));
        assert_eq!(PixelFormat::from_fourcc(b"YUNV"), Some(PixelFormat::Yuyv));
        assert_eq!(PixelFormat::from_fourcc(b"JPEG"), Some(PixelFormat::Mjpg));
        assert_eq!(PixelFormat::from_fourcc(b"H264"), None);
    }

    #[test]
    fn format_flags() {
        assert!(PixelFormat::Mjpg.is_compressed());
        assert!(!PixelFormat::Yuyv.is_compressed());
        assert!(PixelFormat::Yuyv.is_capture_format());
        assert!(PixelFormat::Mjpg.is_capture_format());
        assert!(!PixelFormat::Bgr8.is_capture_format());
        assert_eq!(PixelFormat::Rgb8.channels(), 3);
        assert_eq!(PixelFormat::Yuyv.to_string(), "YUYV");
    }
}
