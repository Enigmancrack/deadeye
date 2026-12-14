//! Three-slot frame ring shared between the capture thread and the detect thread.
//!
//! The capture thread is the only writer, the pipeline is the only reader. The
//! ring never blocks and never allocates after construction: a publish copies
//! into a preallocated slot and bumps a monotonic sequence number, so a slow
//! consumer silently falls behind instead of stalling the camera.
//!
//! # Contract
//!
//! * Three slots, addressed by `seq % 3`.
//! * Publishing into a slot that still holds an unread frame overwrites the
//!   oldest data and counts it in [`FrameRing::dropped`] — "overwrite oldest",
//!   never "block producer".
//! * Readers address frames by `seq`, so a frame that has been overwritten is
//!   simply gone ([`FrameRing::get`] returns `None`) and cannot be handed out
//!   half-overwritten.
//! * [`FrameRing::mark_consumed`] tells the ring which sequence the consumer has
//!   already observed; those frames no longer count as dropped when they are
//!   replaced.

use aim_core::Cfg;

use crate::error::CaptureError;
use crate::pixel::PixelFormat;

/// Number of slots in the capture ring (fixed by the architecture: one being
/// written, one fresh, one still being consumed).
pub const RING_SLOTS: usize = 3;

/// Everything about a frame except its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMeta {
    /// Capture timestamp in nanoseconds (driver clock, 0 if the driver reported none).
    pub ts_ns: u64,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel layout of the stored bytes.
    pub format: PixelFormat,
}

impl FrameMeta {
    /// Build a frame description.
    pub const fn new(ts_ns: u64, width: u32, height: u32, format: PixelFormat) -> Self {
        FrameMeta {
            ts_ns,
            width,
            height,
            format,
        }
    }

    /// Bytes one frame of this geometry occupies (3 channels).
    pub const fn frame_bytes(&self) -> usize {
        (self.width as usize) * (self.height as usize) * 3
    }
}

/// One ring slot: sequence number, metadata and the preallocated pixel buffer.
#[derive(Clone, Debug)]
pub struct Frame {
    seq: u64,
    meta: FrameMeta,
    data: Vec<u8>,
}

impl Frame {
    /// Monotonic publish sequence; `0` is the first frame the ring ever saw.
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    /// Geometry, timestamp and format of this frame.
    pub const fn meta(&self) -> FrameMeta {
        self.meta
    }

    /// Interleaved pixel bytes (`width * height * 3`).
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The pixels, if this frame is stored as RGB8.
    pub fn as_rgb(&self) -> Option<&[u8]> {
        (self.meta.format == PixelFormat::Rgb8).then_some(self.data.as_slice())
    }

    /// The pixels, if this frame is stored as BGR8.
    pub fn as_bgr(&self) -> Option<&[u8]> {
        (self.meta.format == PixelFormat::Bgr8).then_some(self.data.as_slice())
    }
}

/// Fixed-size, allocation-free-after-construction frame ring.
#[derive(Debug)]
pub struct FrameRing {
    slots: Vec<Frame>,
    valid: [bool; RING_SLOTS],
    next_seq: u64,
    consumed: u64,
    dropped: u64,
}

impl FrameRing {
    /// Create a ring whose slots are preallocated for `width * height * 3` bytes.
    pub fn new(width: usize, height: usize, format: PixelFormat) -> Self {
        assert!(
            width > 0 && height > 0,
            "FrameRing needs a non-empty geometry"
        );
        let frame_len = width * height * 3;
        let slots = (0..RING_SLOTS)
            .map(|_| Frame {
                seq: 0,
                meta: FrameMeta::new(0, width as u32, height as u32, format),
                data: vec![0u8; frame_len],
            })
            .collect();
        FrameRing {
            slots,
            valid: [false; RING_SLOTS],
            next_seq: 0,
            consumed: 0,
            dropped: 0,
        }
    }

    /// The capture ring for `cfg`: `cap_w x cap_h`, stored as BGR8 because that is
    /// what `aim-vision`/`aim-mp` consume (v8 worked on `cv2.VideoCapture` BGR frames).
    pub fn for_capture(cfg: &Cfg) -> Self {
        FrameRing::new(cfg.cap_w as usize, cfg.cap_h as usize, PixelFormat::Bgr8)
    }

    /// Slots in the ring (always [`RING_SLOTS`]).
    pub fn capacity(&self) -> usize {
        RING_SLOTS
    }

    /// Sequence the next publish will use; `0` means nothing was published yet.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Bytes per frame in every slot.
    pub fn frame_len(&self) -> usize {
        self.slots[0].data.len()
    }

    /// Pixel layout every frame in this ring carries.
    pub fn format(&self) -> PixelFormat {
        self.slots[0].meta.format
    }

    /// Publish `src` as a new frame, copying it into the next slot.
    pub fn publish(&mut self, meta: FrameMeta, src: &[u8]) -> Result<u64, CaptureError> {
        self.publish_with(meta, |dst| {
            if src.len() < dst.len() {
                return Err(CaptureError::BufferTooSmall {
                    needed: dst.len(),
                    got: src.len(),
                });
            }
            dst.copy_from_slice(&src[..dst.len()]);
            Ok(())
        })
    }

    /// Publish a frame produced directly into the slot buffer (no second copy).
    ///
    /// `fill` writes exactly [`FrameRing::frame_len`] bytes. If it fails, the slot
    /// is invalidated — a half-written frame is never handed to a reader.
    pub fn publish_with<F>(&mut self, meta: FrameMeta, fill: F) -> Result<u64, CaptureError>
    where
        F: FnOnce(&mut [u8]) -> Result<(), CaptureError>,
    {
        if meta.format != self.format() || meta.frame_bytes() != self.frame_len() {
            if meta.format != self.format() {
                return Err(CaptureError::FormatMismatch {
                    expected: self.format(),
                    got: meta.format,
                });
            }
            return Err(CaptureError::InvalidGeometry {
                width: meta.width as usize,
                height: meta.height as usize,
                stride: 0,
            });
        }

        let seq = self.next_seq;
        let index = (seq % RING_SLOTS as u64) as usize;
        if self.valid[index] && self.slots[index].seq >= self.consumed {
            self.dropped += 1;
        }

        if let Err(err) = fill(&mut self.slots[index].data) {
            self.valid[index] = false;
            return Err(err);
        }

        let slot = &mut self.slots[index];
        slot.seq = seq;
        slot.meta = meta;
        self.valid[index] = true;
        self.next_seq = seq + 1;
        Ok(seq)
    }

    /// Newest published frame, if any.
    pub fn latest(&self) -> Option<&Frame> {
        self.next_seq.checked_sub(1).and_then(|seq| self.get(seq))
    }

    /// Frame `seq`, or `None` if it was never published or has been overwritten.
    pub fn get(&self, seq: u64) -> Option<&Frame> {
        if seq >= self.next_seq {
            return None;
        }
        let index = (seq % RING_SLOTS as u64) as usize;
        let slot = &self.slots[index];
        (self.valid[index] && slot.seq == seq).then_some(slot)
    }

    /// Record that the consumer has observed `seq` (and everything before it).
    pub fn mark_consumed(&mut self, seq: u64) {
        self.consumed = self.consumed.max(seq + 1);
    }

    /// Highest sequence the consumer has marked consumed, plus one.
    pub fn consumed(&self) -> u64 {
        self.consumed
    }

    /// Frames that were overwritten before the consumer ever marked them consumed.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 4;
    const H: usize = 2;
    const LEN: usize = W * H * 3;

    fn ring() -> FrameRing {
        FrameRing::new(W, H, PixelFormat::Bgr8)
    }

    fn meta(ts: u64) -> FrameMeta {
        FrameMeta::new(ts, W as u32, H as u32, PixelFormat::Bgr8)
    }

    #[test]
    fn fresh_ring_is_empty() {
        let ring = ring();
        assert_eq!(ring.capacity(), RING_SLOTS);
        assert_eq!(ring.frame_len(), LEN);
        assert_eq!(ring.format(), PixelFormat::Bgr8);
        assert_eq!(ring.next_seq(), 0);
        assert!(ring.latest().is_none());
        assert!(ring.get(0).is_none());
        assert_eq!(ring.dropped(), 0);
    }

    #[test]
    fn publish_copies_and_advances_seq() {
        let mut ring = ring();
        let src = vec![0xABu8; LEN];
        assert_eq!(ring.publish(meta(7), &src), Ok(0));
        let frame = ring.latest().expect("latest after one publish");
        assert_eq!(frame.seq(), 0);
        assert_eq!(frame.meta().ts_ns, 7);
        assert_eq!(frame.data(), &src[..]);
        assert_eq!(frame.as_bgr().map(<[u8]>::len), Some(LEN));
        assert!(frame.as_rgb().is_none());
        assert_eq!(ring.next_seq(), 1);
    }

    #[test]
    fn overwrites_oldest_without_blocking() {
        let mut ring = ring();
        for seq in 0..5u64 {
            ring.publish(meta(seq), &[seq as u8; LEN]).unwrap();
        }
        assert_eq!(ring.next_seq(), 5);
        assert!(ring.get(0).is_none(), "seq 0 must be evicted");
        assert!(ring.get(1).is_none(), "seq 1 must be evicted");
        for seq in 2..5u64 {
            assert_eq!(
                ring.get(seq).map(|f| f.data()[0]),
                Some(seq as u8),
                "seq {seq} must still be resident"
            );
        }
        assert_eq!(ring.latest().map(|f| f.seq()), Some(4));
    }

    #[test]
    fn consumed_frames_are_not_counted_as_dropped() {
        let mut ring = ring();
        for seq in 0..5u64 {
            ring.publish(meta(seq), &[0u8; LEN]).unwrap();
        }
        assert_eq!(ring.dropped(), 2);
        ring.mark_consumed(4);
        assert_eq!(ring.consumed(), 5);
        for _ in 0..3 {
            ring.publish(meta(0), &[0u8; LEN]).unwrap();
        }
        assert_eq!(ring.dropped(), 2, "consumed frames must not count");
        assert_eq!(ring.latest().map(|f| f.seq()), Some(7));
    }

    #[test]
    fn publish_with_failure_invalidates_slot() {
        let mut ring = ring();
        ring.publish(meta(1), &[1u8; LEN]).unwrap();
        let err = ring.publish_with(meta(2), |_| Err(CaptureError::EmptyFrame));
        assert!(matches!(err, Err(CaptureError::EmptyFrame)));
        assert_eq!(ring.next_seq(), 1, "failed publish must not advance");
        assert!(ring.get(1).is_none());
        assert_eq!(ring.latest().map(|f| f.seq()), Some(0));
        assert_eq!(ring.publish(meta(3), &[3u8; LEN]), Ok(1));
        assert_eq!(ring.latest().map(|f| f.data()[0]), Some(3));
    }

    #[test]
    fn rejects_bad_meta_and_short_source() {
        let mut ring = ring();
        let wrong_size = FrameMeta::new(0, 5, 5, PixelFormat::Bgr8);
        assert!(matches!(
            ring.publish(wrong_size, &[0u8; LEN]),
            Err(CaptureError::InvalidGeometry { .. })
        ));
        let wrong_format = FrameMeta::new(0, W as u32, H as u32, PixelFormat::Rgb8);
        assert!(matches!(
            ring.publish(wrong_format, &[0u8; LEN]),
            Err(CaptureError::FormatMismatch { .. })
        ));
        assert!(matches!(
            ring.publish(meta(0), &[0u8; LEN - 1]),
            Err(CaptureError::BufferTooSmall { .. })
        ));
        assert_eq!(ring.next_seq(), 0);
    }

    #[test]
    fn for_capture_matches_cfg_geometry() {
        use aim_core::Preset;
        let cfg = Cfg::for_preset(Preset::Fortress);
        let ring = FrameRing::for_capture(&cfg);
        assert_eq!(ring.frame_len(), cfg.capture_frame_bytes());
        assert_eq!(ring.frame_len(), 640 * 480 * 3);
        assert_eq!(ring.format(), PixelFormat::Bgr8);
    }
}
