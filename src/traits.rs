//! # Core Traits Module
//!
//! This module defines the core traits used throughout the traj-dist-rs library
//! for coordinate and trajectory representations.
//!
//! ## Traits
//!
//! - `AsCoord`: Trait for accessing x and y coordinates of a point
//! - `CoordSequence`: Trait for accessing sequences of coordinates (trajectories)
//! - `DistanceCalculator`: Interface for DP-based distance algorithm calculators
//!
//! ## Implementations
//!
//! This module provides implementations of these traits for common types:
//! - `[f64; 2]` - Array of two f64 values (x, y)
//! - `&[f64; 2]` - Reference to array
//! - `Vec<[f64; 2]>` - Vector of coordinate arrays
//! - `SoACoords` - Borrowed view over separated x/y buffers (struct-of-arrays)
//!
//! ## Usage
//!
//! These traits allow algorithms to work with any coordinate representation
//! that implements them, providing flexibility for different use cases.
//!
//! For concrete implementations of `DistanceCalculator`, see [`crate::distance::base`]:
//! - `TrajectoryCalculator`: Computes distances on-the-fly from trajectory coordinates
//! - `PrecomputedDistanceCalculator`: Uses a precomputed distance matrix (zero-copy)

// Re-export DistanceCalculator trait for convenient access at the traits module level
pub use crate::distance::base::DistanceCalculator;

/// Trait for coordinate representation
///
/// This trait defines the interface for accessing x and y coordinates
/// of a point in 2D space. It is used by trajectory algorithms to
/// uniformly access coordinate values regardless of the underlying
/// coordinate representation.
///
/// ## Example
///
/// ```rust
/// use traj_dist_rs::traits::AsCoord;
///
/// let point = [1.0, 2.0];
/// assert_eq!(point.x(), 1.0);
/// assert_eq!(point.y(), 2.0);
/// ```
pub trait AsCoord {
    /// Get the x-coordinate (longitude or easting)
    ///
    /// Returns the x-coordinate value of the point.
    fn x(&self) -> f64;

    /// Get the y-coordinate (latitude or northing)
    ///
    /// Returns the y-coordinate value of the point.
    fn y(&self) -> f64;
}

/// Trait for coordinate sequence representation
///
/// This trait defines the interface for accessing sequences of coordinates,
/// such as trajectories or paths. It provides methods to get the length
/// of the sequence and access individual coordinates by index.
///
/// ## Example
///
/// ```rust
/// use traj_dist_rs::traits::{CoordSequence, AsCoord};
///
/// let trajectory = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
/// assert_eq!(trajectory.len(), 3);
/// assert_eq!(trajectory.get(1).x(), 1.0);
/// assert_eq!(trajectory.get(1).y(), 1.0);
/// ```
pub trait CoordSequence {
    /// The type of coordinate in this sequence
    type Coord: AsCoord;

    /// Get the number of coordinates in the sequence
    ///
    /// Returns the total number of coordinate points in the sequence.
    fn len(&self) -> usize;

    /// Check if the sequence is empty
    ///
    /// Returns `true` if the sequence contains no coordinates, `false` otherwise.
    /// This is implemented as `self.len() == 0` by default.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the i-th coordinate in the sequence
    ///
    /// Returns a copy of the coordinate at the specified index.
    ///
    /// # Panics
    ///
    /// This method may panic if the index is out of bounds.
    fn get(&self, i: usize) -> Self::Coord;
}

/// Implementation of `AsCoord` for 2-element array of f64
///
/// This implementation allows `[f64; 2]` arrays to be used as coordinates.
/// The first element is treated as x-coordinate and the second as y-coordinate.
impl AsCoord for [f64; 2] {
    fn x(&self) -> f64 {
        self[0]
    }

    fn y(&self) -> f64 {
        self[1]
    }
}

/// Implementation of `AsCoord` for references to coordinates
///
/// Blanket-lifts any `AsCoord` point type through one level of reference
/// (covers `&[f64; 2]`, `&MyPoint`, ...).
impl<T: AsCoord + ?Sized> AsCoord for &T {
    fn x(&self) -> f64 {
        (**self).x()
    }

    fn y(&self) -> f64 {
        (**self).y()
    }
}

/// Implementation of `CoordSequence` for coordinate slices
///
/// Any `[T]` whose elements implement [`AsCoord`] is a coordinate sequence.
impl<T: AsCoord + Copy> CoordSequence for [T] {
    type Coord = T;

    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, i: usize) -> Self::Coord {
        self[i]
    }
}

/// Implementation of `CoordSequence` for fixed-size coordinate arrays
impl<T: AsCoord + Copy, const N: usize> CoordSequence for [T; N] {
    type Coord = T;

    fn len(&self) -> usize {
        N
    }

    fn get(&self, i: usize) -> Self::Coord {
        self[i]
    }
}

/// Implementation of `CoordSequence` for vectors of coordinates
///
/// Blanket-lifts `Vec<T>` for any point type `T: AsCoord`, so user-defined
/// point types work without implementing anything else.
impl<T: AsCoord + Copy> CoordSequence for Vec<T> {
    type Coord = T;

    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn get(&self, i: usize) -> Self::Coord {
        self.as_slice()[i]
    }
}

/// Implementation of `CoordSequence` for shared coordinate sequences
///
/// Lets `&T` (e.g. `&Vec<[f64; 2]>`, `&[[f64; 2]]`, `&MyTraj`) be passed
/// wherever a sequence is expected.
impl<T: CoordSequence + ?Sized> CoordSequence for &T {
    type Coord = T::Coord;

    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, i: usize) -> Self::Coord {
        (**self).get(i)
    }
}

/// A point borrowed from separated x/y coordinate buffers
///
/// Produced by [`SoACoords::get`]. Holds two references into the original
/// buffers, so reading it performs no allocation and no copy of the
/// trajectory data.
#[derive(Debug, Clone, Copy)]
pub struct SoACoord<'a> {
    x: &'a f64,
    y: &'a f64,
}

impl AsCoord for SoACoord<'_> {
    fn x(&self) -> f64 {
        *self.x
    }

    fn y(&self) -> f64 {
        *self.y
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
    /// Offsets must be non-decreasing and `offsets[num_lines]` must not
    /// exceed the buffer length. Gaps between lines are allowed.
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
    type Coord = SoACoord<'a>;

    fn len(&self) -> usize {
        self.x.len()
    }

    fn get(&self, i: usize) -> Self::Coord {
        SoACoord {
            x: &self.x[i],
            y: &self.y[i],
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
