//! A borrowed struct-of-arrays trajectory view over separated x/y slices.

use super::coord::{AsCoord, CoordSequence};

/// A point read from separated x/y coordinate buffers
///
/// Produced by [`SoACoords::get`]. Holds the two values loaded from the
/// buffers by value - no allocation, and no layer of references to chase on
/// every `x()` / `y()` call.
#[derive(Debug, Clone, Copy)]
pub struct SoACoord {
    x: f64,
    y: f64,
}

impl AsCoord for SoACoord {
    #[inline(always)]
    fn x(&self) -> f64 {
        self.x
    }

    #[inline(always)]
    fn y(&self) -> f64 {
        self.y
    }
}

/// A borrowed trajectory view over separated x/y buffers (struct-of-arrays)
///
/// Columnar geometry formats (Arrow, GeoArrow, and therefore GeoPolars)
/// store line vertices as one flat `x` buffer and one flat `y` buffer, with
/// each line owning a half-open vertex range. `SoACoords` borrows such a
/// range directly, so trajectories can be fed to every algorithm and to
/// [`pdist`][crate::distance::batch::pdist] /
/// [`cdist`][crate::distance::batch::cdist] without copying any point into
/// an owned `Vec<[f64; 2]>`.
///
/// The view never mutates and never outlives the buffers it borrows; the
/// borrow checker enforces this.
///
/// ## Example
///
/// ```rust
/// use traj_dist_rs::traits::{SoACoords, CoordSequence, AsCoord};
///
/// // Two lines sharing one coordinate buffer pair, as in a GeoArrow chunk.
/// let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
/// let y = vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0];
/// let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6]);
/// assert_eq!(views.len(), 2);
/// assert_eq!(views[1].get(2).y(), 3.0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct SoACoords<'a> {
    x: &'a [f64],
    y: &'a [f64],
}

impl<'a> SoACoords<'a> {
    /// Create a view over a pair of equal-length x/y slices
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != y.len()`.
    pub fn new(x: &'a [f64], y: &'a [f64]) -> Self {
        assert_eq!(
            x.len(),
            y.len(),
            "x and y buffers must have the same length ({} != {})",
            x.len(),
            y.len()
        );
        Self { x, y }
    }

    /// Build one view per line from an offset array over shared buffers
    ///
    /// `offsets` has `num_lines + 1` entries; line `i` spans
    /// `offsets[i]..offsets[i + 1]`, mirroring the Arrow offsets layout.
    /// Offsets must be non-decreasing and the last offset must not exceed
    /// the buffer length. Equal adjacent offsets produce an empty view.
    /// An unused prefix or suffix is allowed, but adjacent rows share an
    /// offset and cannot skip points between them. The returned `Vec` stores
    /// the views; the coordinate buffers are borrowed, not copied.
    ///
    /// # Panics
    ///
    /// Panics if `offsets` has fewer than 2 entries, if offsets decrease,
    /// if `x.len() != y.len()`, or if the last offset exceeds the buffers.
    pub fn from_ranges(x: &'a [f64], y: &'a [f64], offsets: &[usize]) -> Vec<Self> {
        assert_eq!(
            x.len(),
            y.len(),
            "x and y buffers must have the same length ({} != {})",
            x.len(),
            y.len()
        );
        assert!(
            offsets.len() >= 2,
            "offsets must contain at least 2 entries (got {})",
            offsets.len()
        );
        let last = *offsets.last().unwrap();
        assert!(
            last <= x.len(),
            "last offset {} exceeds buffer length {}",
            last,
            x.len()
        );
        offsets
            .windows(2)
            .map(|w| {
                assert!(
                    w[0] <= w[1],
                    "offsets must be non-decreasing ({} > {})",
                    w[0],
                    w[1]
                );
                Self {
                    x: &x[w[0]..w[1]],
                    y: &y[w[0]..w[1]],
                }
            })
            .collect()
    }
}

impl<'a> CoordSequence for SoACoords<'a> {
    type Coord = SoACoord;

    #[inline(always)]
    fn len(&self) -> usize {
        self.x.len()
    }

    #[inline(always)]
    fn get(&self, i: usize) -> Self::Coord {
        SoACoord {
            x: self.x[i],
            y: self.y[i],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soa_coord_reads_buffers() {
        let x = [1.0, 2.0];
        let y = [3.0, 4.0];
        let view = SoACoords::new(&x, &y);
        assert_eq!(view.len(), 2);
        assert_eq!(view.get(1).x(), 2.0);
        assert_eq!(view.get(1).y(), 4.0);
    }

    #[test]
    fn from_ranges_splits_lines() {
        let x = [0.0, 1.0, 9.0, 2.0];
        let y = [0.0, 1.0, 9.0, 2.0];
        let views = SoACoords::from_ranges(&x, &y, &[0, 2, 4]);
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].len(), 2);
        assert_eq!(views[1].get(0).x(), 9.0);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn new_rejects_length_mismatch() {
        let x = [1.0, 2.0];
        let y = [1.0];
        let _ = SoACoords::new(&x, &y);
    }

    #[test]
    #[should_panic(expected = "exceeds buffer length")]
    fn from_ranges_rejects_out_of_bounds() {
        let x = [1.0];
        let y = [1.0];
        let _ = SoACoords::from_ranges(&x, &y, &[0, 2]);
    }

    #[test]
    #[should_panic(expected = "non-decreasing")]
    fn from_ranges_rejects_decreasing_offsets() {
        let x = [1.0, 2.0];
        let y = [1.0, 2.0];
        let _ = SoACoords::from_ranges(&x, &y, &[1, 0]);
    }
}
