//! V4L2 MMAP capture backend on top of the `v4l` crate.
//!
//! Enabled by the default `camera` feature. Everything above this module is pure
//! byte handling, so a `--no-default-features` build (and the whole unit-test
//! suite) works on a machine without `/dev/video*`, a driver or libclang.
//!
//! # Lifecycle
//!
//! ```text
//! Camera::open(&CameraConfig)        // device node, caps, format, 4 buffers
//!   -> Camera::session()             // VIDIOC_REQBUFS + STREAMON (MMAP)
//!        -> CaptureSession::grab_into(&mut ring)   // DQBUF -> convert -> publish
//!   -> stream dropped at end of session             // STREAMOFF
//! ```
//!
//! [`Camera`] owns the file descriptor; [`CaptureSession`] borrows it, because a
//! V4L2 stream is a self-referential resource and this crate stays `unsafe`-free.

use std::path::{Path, PathBuf};

use aim_core::Cfg;
use v4l::buffer::Type as BufferType;
use v4l::capability::Flags as CapFlags;
use v4l::fraction::Fraction;
use v4l::io::mmap::Stream as MmapStream;
use v4l::io::traits::CaptureStream;
use v4l::prelude::Device;
use v4l::video::Capture;
use v4l::{Format, FourCC};

use crate::error::CaptureError;
use crate::kernels;
use crate::pixel::PixelFormat;
use crate::ring::{FrameMeta, FrameRing};

/// Buffers queued to the driver. Four hides USB scheduling jitter; V4L2 needs at
/// least two, and the Python reference effectively ran with three (`BUFFERSIZE=1`
/// plus the driver's own queue).
pub const BUFFERS: u32 = 4;

/// What to ask the camera for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraConfig {
    /// V4L2 index (`/dev/video<index>`).
    pub index: u32,
    /// Requested width.
    pub width: u32,
    /// Requested height.
    pub height: u32,
    /// Requested frame rate.
    pub fps: u32,
    /// Capture formats to try, in order. First supported one wins.
    pub preference: [PixelFormat; 2],
}

impl CameraConfig {
    /// YUYV first, MJPG second — same order OpenCV's V4L2 backend ends up with,
    /// so the frames match the v8 reference by default.
    pub const fn new(index: u32, width: u32, height: u32, fps: u32) -> Self {
        CameraConfig {
            index,
            width,
            height,
            fps,
            preference: [PixelFormat::Yuyv, PixelFormat::Mjpg],
        }
    }

    /// The capture half of [`Cfg`] (`camera_idx`, `cap_w`, `cap_h`, `cap_fps`).
    pub const fn from_cfg(cfg: &Cfg) -> Self {
        CameraConfig::new(cfg.camera_idx, cfg.cap_w, cfg.cap_h, cfg.cap_fps)
    }

    /// Prefer MJPG (lower USB bandwidth, camera-side JPEG encoder).
    pub const fn with_mjpg_first(mut self) -> Self {
        self.preference = [PixelFormat::Mjpg, PixelFormat::Yuyv];
        self
    }

    /// Device node this config addresses.
    pub fn path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/video{}", self.index))
    }
}

impl Default for CameraConfig {
    fn default() -> Self {
        CameraConfig::from_cfg(&Cfg::v8_default())
    }
}

/// What the driver actually gave us (it may adjust size/stride).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Negotiated {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row stride in bytes (for MJPG: compressed buffer pitch, unused by the decoder).
    pub stride: u32,
    /// Capture pixel format.
    pub format: PixelFormat,
    /// Frame rate the driver accepted.
    pub fps: u32,
}

impl Negotiated {
    /// Metadata for a frame of this format at `ts_ns`.
    pub const fn meta(&self, ts_ns: u64) -> FrameMeta {
        FrameMeta::new(ts_ns, self.width, self.height, PixelFormat::Bgr8)
    }
}

/// Driver-side frame metadata for one dequeue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameStamp {
    /// Driver sequence number (wraps, monotonic per stream).
    pub sequence: u32,
    /// Capture timestamp in nanoseconds, `0` when the driver reports none.
    pub ts_ns: u64,
    /// Bytes the driver says are valid in the dequeued buffer.
    pub bytes_used: usize,
}

/// An open capture device with a negotiated format.
pub struct Camera {
    dev: Device,
    negotiated: Negotiated,
    path: PathBuf,
    buffers: u32,
}

impl std::fmt::Debug for Camera {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Camera")
            .field("path", &self.path)
            .field("negotiated", &self.negotiated)
            .field("buffers", &self.buffers)
            .finish_non_exhaustive()
    }
}

impl Camera {
    /// Open `/dev/video<index>` and negotiate the first supported capture format.
    pub fn open(cfg: &CameraConfig) -> Result<Self, CaptureError> {
        let path = cfg.path();
        if !path.exists() {
            return Err(CaptureError::DeviceMissing {
                index: cfg.index,
                path: path.display().to_string(),
            });
        }
        Self::open_path(&path, cfg)
    }

    /// Open an explicit device node (used by tests and by `--camera <path>`).
    pub fn open_path(path: &Path, cfg: &CameraConfig) -> Result<Self, CaptureError> {
        let dev = Device::with_path(path).map_err(|err| CaptureError::Backend(err.to_string()))?;

        let caps = dev
            .query_caps()
            .map_err(|err| CaptureError::Backend(err.to_string()))?;
        if !caps.capabilities.contains(CapFlags::VIDEO_CAPTURE) {
            return Err(CaptureError::Backend(format!(
                "{} ({}) is not a video capture device",
                path.display(),
                caps.card
            )));
        }

        let offered: Vec<String> = dev
            .enum_formats()
            .map(|formats| formats.iter().map(|f| f.fourcc.to_string()).collect())
            .unwrap_or_default();
        let offered_list = || {
            if offered.is_empty() {
                "(enumeration failed)".to_string()
            } else {
                offered.join(",")
            }
        };

        let mut chosen: Option<(PixelFormat, Format)> = None;
        for candidate in cfg.preference {
            let request = Format::new(cfg.width, cfg.height, FourCC::new(&candidate.fourcc()));
            let Ok(actual_format) = dev.set_format(&request) else {
                continue;
            };
            let Some(actual) = PixelFormat::from_fourcc(&actual_format.fourcc.repr) else {
                continue;
            };
            if actual.is_capture_format() {
                chosen = Some((actual, actual_format));
                break;
            }
        }
        let Some((format, actual_format)) = chosen else {
            return Err(CaptureError::UnsupportedFormat {
                fourccs: offered_list(),
            });
        };

        let row_bytes = kernels::yuyv_row_bytes(actual_format.width as usize);
        let stride = if format == PixelFormat::Yuyv && (actual_format.stride as usize) < row_bytes {
            row_bytes as u32
        } else {
            actual_format.stride
        };

        let mut params = dev
            .params()
            .map_err(|err| CaptureError::Backend(err.to_string()))?;
        params.interval = Fraction::new(1, cfg.fps.max(1));
        let params = dev.set_params(&params).unwrap_or(params);
        let fps = params
            .interval
            .denominator
            .checked_div(params.interval.numerator)
            .unwrap_or(cfg.fps)
            .max(1);

        Ok(Camera {
            dev,
            negotiated: Negotiated {
                width: actual_format.width,
                height: actual_format.height,
                stride,
                format,
                fps,
            },
            path: path.to_path_buf(),
            buffers: BUFFERS,
        })
    }

    /// Negotiated geometry, format and frame rate.
    pub fn negotiated(&self) -> Negotiated {
        self.negotiated
    }

    /// Device node this camera was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of MMAP buffers that will be queued.
    pub fn buffers(&self) -> u32 {
        self.buffers
    }

    /// The raw device, for controls/`--probe` output.
    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// A ring buffer sized for this camera (BGR8, the pipeline's working format).
    pub fn ring(&self) -> FrameRing {
        FrameRing::new(
            self.negotiated.width as usize,
            self.negotiated.height as usize,
            PixelFormat::Bgr8,
        )
    }

    /// Start streaming; the returned session must be dropped to stop it.
    pub fn session(&self) -> Result<CaptureSession<'_>, CaptureError> {
        let stream = MmapStream::with_buffers(&self.dev, BufferType::VideoCapture, self.buffers)
            .map_err(|err| CaptureError::Backend(err.to_string()))?;
        Ok(CaptureSession {
            stream,
            negotiated: self.negotiated,
        })
    }
}

/// An active MMAP stream. Dropping it issues `STREAMOFF` (via the `v4l` crate).
///
/// Borrows the [`Camera`]; the borrow checker guarantees the device outlives the
/// stream without any `unsafe` self-reference.
pub struct CaptureSession<'a> {
    stream: MmapStream<'a>,
    negotiated: Negotiated,
}

impl<'a> CaptureSession<'a> {
    /// Negotiated format of this stream.
    pub fn negotiated(&self) -> Negotiated {
        self.negotiated
    }

    /// Dequeue the next frame as raw driver bytes (no conversion, no copy).
    ///
    /// For YUYV the slice is `height * stride` bytes; for MJPG it is one JPEG
    /// image of `bytes_used` bytes.
    pub fn read(&mut self) -> Result<(&[u8], FrameStamp), CaptureError> {
        let (buffer, metadata) = self
            .stream
            .next()
            .map_err(|err| CaptureError::Backend(err.to_string()))?;
        let valid = (metadata.bytesused as usize).min(buffer.len());
        if valid == 0 {
            return Err(CaptureError::EmptyFrame);
        }
        let stamp = FrameStamp {
            sequence: metadata.sequence,
            ts_ns: timestamp_ns(metadata.timestamp.sec, metadata.timestamp.usec),
            bytes_used: valid,
        };
        Ok((&buffer[..valid], stamp))
    }

    /// Dequeue, convert to BGR8 and publish into `ring`; returns the frame sequence.
    ///
    /// The conversion writes straight into the ring slot, so no intermediate
    /// buffer is allocated per frame.
    pub fn grab_into(&mut self, ring: &mut FrameRing) -> Result<u64, CaptureError> {
        let negotiated = self.negotiated;
        let (raw, stamp) = self.read()?;
        let meta = negotiated.meta(stamp.ts_ns);
        ring.publish_with(meta, |dst| match negotiated.format {
            PixelFormat::Yuyv => kernels::yuyv_to_bgr8(
                raw,
                negotiated.stride as usize,
                negotiated.width as usize,
                negotiated.height as usize,
                dst,
            ),
            PixelFormat::Mjpg => kernels::mjpg_to_bgr8(
                raw,
                negotiated.width as usize,
                negotiated.height as usize,
                dst,
            ),
            other => Err(CaptureError::UnsupportedFormat {
                fourccs: other.name().to_string(),
            }),
        })
    }
}

/// Convert a V4L2 `timeval` into nanoseconds (0 when the driver left it unset).
fn timestamp_ns(sec: i64, usec: i64) -> u64 {
    if sec <= 0 && usec <= 0 {
        return 0;
    }
    (sec.max(0) as u64) * 1_000_000_000 + (usec.max(0) as u64) * 1_000
}

/// Every `/dev/video*` node on this machine, sorted. Never fails: an unreadable
/// `/dev` yields an empty list, which is what `--probe` prints.
pub fn devices() -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir("/dev") else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("video"))
        })
        .collect();
    found.sort();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_from_cfg_uses_capture_fields() {
        let cfg = Cfg::v8_default();
        let config = CameraConfig::from_cfg(&cfg);
        assert_eq!(config.index, cfg.camera_idx);
        assert_eq!((config.width, config.height, config.fps), (640, 480, 30));
        assert_eq!(config.preference, [PixelFormat::Yuyv, PixelFormat::Mjpg]);
        assert_eq!(config.path(), PathBuf::from("/dev/video0"));
        assert_eq!(
            config.with_mjpg_first().preference,
            [PixelFormat::Mjpg, PixelFormat::Yuyv]
        );
    }

    #[test]
    fn timestamp_conversion() {
        assert_eq!(timestamp_ns(0, 0), 0);
        assert_eq!(timestamp_ns(3, 250_000), 3_250_000_000);
    }
}
