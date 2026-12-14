//! Plain dense image buffer used by every kernel in this crate.
//!
//! Interleaved channels, row-major, `u8`, no padding. The layout matches what
//! OpenCV produces for `CV_8UC1` / `CV_8UC3` so buffers can be handed to the
//! MediaPipe wrapper unchanged.

use core::fmt;

/// Interleaved, row-major 8-bit image with `C` channels.
#[derive(Clone, PartialEq, Eq)]
pub struct Image<const C: usize> {
    w: usize,
    h: usize,
    data: Vec<u8>,
}

/// Errors from the fallible constructors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    /// Buffer length does not match `w * h * C`.
    BadLength { expected: usize, got: usize },
    /// Zero-sized image or zero channels.
    Empty,
    /// Channel count passed to a runtime-checked constructor is out of range.
    BadChannels { expected: usize, got: usize },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadLength { expected, got } => {
                write!(f, "buffer length {got} does not match {expected}")
            }
            Self::Empty => f.write_str("empty image"),
            Self::BadChannels { expected, got } => {
                write!(f, "expected {expected} channels, got {got}")
            }
        }
    }
}

impl<const C: usize> Image<C> {
    /// Zero-filled image.
    ///
    /// # Panics
    /// If `w`, `h` or `C` is zero.
    #[must_use]
    pub fn new(w: usize, h: usize) -> Self {
        Self::filled(w, h, 0)
    }

    /// Image where every sample is `value`.
    ///
    /// # Panics
    /// If `w`, `h` or `C` is zero.
    #[must_use]
    pub fn filled(w: usize, h: usize, value: u8) -> Self {
        assert!(C > 0, "channel count must be non-zero");
        assert!(w > 0 && h > 0, "image dimensions must be non-zero");
        Self {
            w,
            h,
            data: vec![value; w * h * C],
        }
    }

    /// Image built from a per-pixel closure (handy in tests).
    ///
    /// # Panics
    /// If `w`, `h` or `C` is zero.
    #[must_use]
    pub fn from_fn(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> [u8; C]) -> Self {
        assert!(C > 0, "channel count must be non-zero");
        assert!(w > 0 && h > 0, "image dimensions must be non-zero");
        let mut data = Vec::with_capacity(w * h * C);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&f(x, y));
            }
        }
        Self { w, h, data }
    }

    /// Wrap an existing interleaved buffer.
    ///
    /// # Errors
    /// If the buffer length differs from `w * h * C` or a dimension is zero.
    pub fn from_vec(w: usize, h: usize, data: Vec<u8>) -> Result<Self, ImageError> {
        if C == 0 {
            return Err(ImageError::Empty);
        }
        if w == 0 || h == 0 {
            return Err(ImageError::Empty);
        }
        let expected = w * h * C;
        if data.len() != expected {
            return Err(ImageError::BadLength {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { w, h, data })
    }

    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.w
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.h
    }

    /// Channels per pixel.
    #[must_use]
    pub const fn channels(&self) -> usize {
        C
    }

    /// Pixel count.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.w * self.h
    }

    /// Always `false`; images are never zero-sized.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Interleaved samples.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Mutable interleaved samples.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Consume the image and return the buffer.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// Sample at `(x, y)`, channel `c`.
    ///
    /// # Panics
    /// If the coordinates are out of bounds.
    #[must_use]
    pub fn at(&self, x: usize, y: usize, c: usize) -> u8 {
        assert!(x < self.w && y < self.h && c < C, "index out of bounds");
        self.data[(y * self.w + x) * C + c]
    }

    /// Pixel at `(x, y)`.
    ///
    /// # Panics
    /// If the coordinates are out of bounds.
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; C] {
        assert!(x < self.w && y < self.h, "index out of bounds");
        let mut out = [0u8; C];
        out.copy_from_slice(&self.data[(y * self.w + x) * C..][..C]);
        out
    }

    /// Overwrite a pixel.
    ///
    /// # Panics
    /// If the coordinates are out of bounds.
    pub fn set_pixel(&mut self, x: usize, y: usize, px: [u8; C]) {
        assert!(x < self.w && y < self.h, "index out of bounds");
        let i = (y * self.w + x) * C;
        self.data[i..i + C].copy_from_slice(&px);
    }

    /// Raw row slice, `w * C` samples.
    ///
    /// # Panics
    /// If `y` is out of bounds.
    #[must_use]
    pub fn row(&self, y: usize) -> &[u8] {
        assert!(y < self.h, "row out of bounds");
        &self.data[y * self.w * C..(y + 1) * self.w * C]
    }

    /// Same dimensions, all zero.
    #[must_use]
    pub fn same_shape(&self) -> Self {
        Self::new(self.w, self.h)
    }
}

impl<const C: usize> fmt::Debug for Image<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image")
            .field("w", &self.w)
            .field("h", &self.h)
            .field("c", &C)
            .finish()
    }
}

/// Single-channel image.
pub type Gray = Image<1>;
/// Three-channel BGR image (OpenCV byte order).
pub type Bgr = Image<3>;
/// Three-channel RGB image.
pub type Rgb = Image<3>;

impl Gray {
    /// Value at `(x, y)`.
    ///
    /// # Panics
    /// If the coordinates are out of bounds.
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.at(x, y, 0)
    }

    /// Overwrite one sample.
    ///
    /// # Panics
    /// If the coordinates are out of bounds.
    pub fn put(&mut self, x: usize, y: usize, v: u8) {
        self.set_pixel(x, y, [v]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_fn_and_access() {
        let img = Image::<3>::from_fn(2, 2, |x, y| [x as u8, y as u8, 7]);
        assert_eq!(img.pixel(1, 1), [1, 1, 7]);
        assert_eq!(img.at(0, 1, 1), 1);
        assert_eq!(img.row(1), &[0, 1, 7, 1, 1, 7]);
    }

    #[test]
    fn from_vec_checks_length() {
        assert_eq!(
            Image::<3>::from_vec(2, 2, vec![0; 11]),
            Err(ImageError::BadLength {
                expected: 12,
                got: 11
            })
        );
        assert_eq!(Image::<1>::from_vec(0, 2, vec![]), Err(ImageError::Empty));
        assert!(Image::<1>::from_vec(2, 2, vec![0; 4]).is_ok());
    }
}
