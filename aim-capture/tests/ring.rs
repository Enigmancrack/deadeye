//! Ring buffer contract tests: three slots, overwrite-oldest, sequence addressing,
//! no allocation after construction.

use aim_capture::{CaptureError, FrameMeta, FrameRing, PixelFormat, RING_SLOTS};
use aim_core::{Cfg, Preset};

const W: usize = 8;
const H: usize = 4;
const LEN: usize = W * H * 3;

fn ring() -> FrameRing {
    FrameRing::new(W, H, PixelFormat::Bgr8)
}

fn meta(ts_ns: u64) -> FrameMeta {
    FrameMeta::new(ts_ns, W as u32, H as u32, PixelFormat::Bgr8)
}

#[test]
fn ring_has_exactly_three_preallocated_slots() {
    let ring = ring();
    assert_eq!(RING_SLOTS, 3);
    assert_eq!(ring.capacity(), 3);
    assert_eq!(ring.frame_len(), LEN);
    assert_eq!(ring.next_seq(), 0);
    assert_eq!(ring.consumed(), 0);
    assert_eq!(ring.dropped(), 0);
    assert!(ring.latest().is_none());
}

#[test]
fn sequences_address_frames_across_wrap_around() {
    let mut ring = ring();
    for seq in 0..6u64 {
        let src = vec![seq as u8; LEN];
        assert_eq!(ring.publish(meta(seq * 10), &src), Ok(seq));
        let latest = ring.latest().expect("latest");
        assert_eq!(latest.seq(), seq);
        assert_eq!(latest.meta().ts_ns, seq * 10);
        assert_eq!(latest.data()[0], seq as u8);
        assert_eq!(latest.data().len(), LEN);
    }
    // 6 publishes into 3 slots: only the last three survive, addressed by seq.
    assert!(ring.get(2).is_none(), "seq 2 was overwritten");
    for seq in 3..6u64 {
        assert_eq!(ring.get(seq).map(|f| f.seq()), Some(seq));
        assert_eq!(ring.get(seq).map(|f| f.data()[0]), Some(seq as u8));
    }
    assert!(ring.get(6).is_none(), "seq 6 was never published");
}

#[test]
fn overwrite_oldest_counts_only_unread_frames() {
    let mut ring = ring();
    for _ in 0..5 {
        ring.publish(meta(0), &[0u8; LEN]).unwrap();
    }
    // publishes 3 and 4 each replaced a still-unread frame.
    assert_eq!(ring.dropped(), 2);

    ring.mark_consumed(4);
    for _ in 0..3 {
        ring.publish(meta(0), &[0u8; LEN]).unwrap();
    }
    assert_eq!(
        ring.dropped(),
        2,
        "consumed frames must not count as dropped"
    );
    assert_eq!(ring.latest().map(|f| f.seq()), Some(7));
    assert!(ring.get(4).is_none(), "seq 4 was overwritten by seq 7");
}

#[test]
fn publish_with_writes_directly_into_the_slot() {
    let mut ring = ring();
    let seq = ring
        .publish_with(meta(1), |dst| {
            assert_eq!(dst.len(), LEN);
            for (i, byte) in dst.iter_mut().enumerate() {
                *byte = (i % 251) as u8;
            }
            Ok(())
        })
        .expect("publish_with");
    assert_eq!(seq, 0);
    let frame = ring.latest().expect("frame");
    assert_eq!(frame.data()[0], 0);
    assert_eq!(frame.data()[1], 1);
    assert_eq!(frame.data()[LEN - 1], ((LEN - 1) % 251) as u8);
    assert_eq!(frame.data().len(), LEN);
}

#[test]
fn failed_fill_never_exposes_a_half_written_frame() {
    let mut ring = ring();
    ring.publish(meta(1), &[7u8; LEN]).unwrap();
    let err = ring
        .publish_with(meta(2), |dst| {
            dst[0] = 0xEE;
            Err(CaptureError::Decode("synthetic".into()))
        })
        .unwrap_err();
    assert!(matches!(err, CaptureError::Decode(_)));
    assert_eq!(
        ring.next_seq(),
        1,
        "failed publish must not advance the sequence"
    );
    assert!(ring.get(1).is_none());
    assert_eq!(
        ring.latest().map(|f| f.seq()),
        Some(0),
        "previous frame survives"
    );
    assert_eq!(ring.latest().map(|f| f.data()[0]), Some(7));
}

#[test]
fn rejects_frames_that_do_not_match_the_ring() {
    let mut ring = ring();
    assert!(matches!(
        ring.publish(FrameMeta::new(0, 5, 5, PixelFormat::Bgr8), &[0u8; LEN]),
        Err(CaptureError::InvalidGeometry { .. })
    ));
    assert!(matches!(
        ring.publish(
            FrameMeta::new(0, W as u32, H as u32, PixelFormat::Rgb8),
            &[0u8; LEN]
        ),
        Err(CaptureError::FormatMismatch { .. })
    ));
    assert!(matches!(
        ring.publish(meta(0), &[0u8; LEN - 1]),
        Err(CaptureError::BufferTooSmall { needed, got }) if needed == LEN && got == LEN - 1
    ));
    assert_eq!(ring.next_seq(), 0);
}

#[test]
fn frame_bytes_matches_geometry() {
    let meta = FrameMeta::new(0, 640, 480, PixelFormat::Bgr8);
    assert_eq!(meta.frame_bytes(), 640 * 480 * 3);
    assert_eq!(meta.frame_bytes(), 921_600);
}

#[test]
fn for_capture_uses_cfg_capture_geometry() {
    for preset in Preset::ALL {
        let cfg = Cfg::for_preset(preset);
        let ring = FrameRing::for_capture(&cfg);
        assert_eq!(
            ring.frame_len(),
            (cfg.cap_w as usize) * (cfg.cap_h as usize) * 3,
            "preset {preset}"
        );
        assert_eq!(ring.format(), PixelFormat::Bgr8);
    }
    let cfg = Cfg::v8_default();
    assert_eq!(cfg.capture_frame_bytes(), 921_600);
}
