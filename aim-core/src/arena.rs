//! Bump arenas for the per-frame path: no `malloc` after startup, no `unsafe`.
//!
//! [`Arena`] hands out aligned byte slices (packed pixel planes, encoded JPEG buffers).
//! [`SliceArena`] hands out zeroed `T` slices; [`F32Arena`] is its `f32` alias and covers
//! resize/warp scratch buffers.

/// Byte bump arena with manual alignment.
#[derive(Clone, Debug)]
pub struct Arena {
    buf: Vec<u8>,
    used: usize,
}

impl Arena {
    /// Allocate the backing store once; `capacity` is the total byte budget.
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0; capacity],
            used: 0,
        }
    }

    /// Reuse the whole buffer from offset 0.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    /// Total byte budget.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Bytes handed out since the last [`Arena::reset`].
    pub fn used(&self) -> usize {
        self.used
    }

    /// Bytes still available.
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.used)
    }

    /// Allocate `len` bytes aligned to `align` (a power of two).
    ///
    /// Returns `None` on exhaustion or an invalid alignment; the arena is then unchanged.
    pub fn alloc(&mut self, len: usize, align: usize) -> Option<&mut [u8]> {
        if align == 0 || !align.is_power_of_two() {
            return None;
        }
        let start = self.used.checked_add(align - 1)? & !(align - 1);
        let end = start.checked_add(len)?;
        if end > self.buf.len() {
            return None;
        }
        self.used = end;
        Some(&mut self.buf[start..end])
    }

    /// Like [`Arena::alloc`] but zeroes the returned slice (deterministic scratch contents).
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Option<&mut [u8]> {
        let slice = self.alloc(len, align)?;
        slice.fill(0);
        Some(slice)
    }
}

impl Default for Arena {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Typed bump arena over a pre-allocated `Vec<T>`.
#[derive(Clone, Debug)]
pub struct SliceArena<T> {
    buf: Vec<T>,
    used: usize,
}

impl<T: Copy + Default> SliceArena<T> {
    /// Allocate the backing store once; `capacity` is the number of `T` elements.
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: vec![T::default(); capacity],
            used: 0,
        }
    }

    /// Element capacity.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Elements handed out since the last reset.
    pub fn used(&self) -> usize {
        self.used
    }

    /// Elements still available.
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.used)
    }

    /// Reuse the whole buffer from index 0.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    /// Allocate `len` zeroed elements, or `None` when the arena is exhausted.
    pub fn alloc(&mut self, len: usize) -> Option<&mut [T]> {
        let end = self.used.checked_add(len)?;
        if end > self.buf.len() {
            return None;
        }
        let slice = &mut self.buf[self.used..end];
        for slot in slice.iter_mut() {
            *slot = T::default();
        }
        self.used = end;
        Some(slice)
    }
}

impl<T: Copy + Default> Default for SliceArena<T> {
    fn default() -> Self {
        Self::new(0)
    }
}

/// `f32` scratch arena (resize rows, warp maps, FFT windows).
pub type F32Arena = SliceArena<f32>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_arena_alignment_and_exhaustion() {
        let mut arena = Arena::new(128);
        assert_eq!(arena.capacity(), 128);
        let first = arena.alloc_zeroed(3, 1).expect("first");
        assert_eq!(first.len(), 3);
        assert_eq!(arena.used(), 3);

        let aligned = arena.alloc(8, 16).expect("aligned");
        let addr = aligned.as_ptr() as usize;
        assert_eq!(addr % 16, 0);
        assert_eq!(
            arena.used(),
            24,
            "3 bytes rounded up to the next 16-byte line"
        );

        assert!(arena.alloc(10_000, 1).is_none());
        assert!(arena.alloc(4, 3).is_none(), "align must be a power of two");
        assert!(arena.alloc(4, 0).is_none());
        assert_eq!(
            arena.used(),
            24,
            "failed allocations must not consume space"
        );

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.remaining(), 128);
    }

    #[test]
    fn f32_arena_zeroes_and_reuses() {
        let mut arena = F32Arena::new(16);
        let a = arena.alloc(4).expect("a");
        a.fill(7.0);
        let b = arena.alloc(4).expect("b");
        assert_eq!(b, &[0.0f32; 4]);
        assert_eq!(arena.remaining(), 8);
        arena.reset();
        let reused = arena.alloc(16).expect("full reuse");
        assert!(reused.iter().all(|v| *v == 0.0));
        assert!(arena.alloc(1).is_none());
    }
}
