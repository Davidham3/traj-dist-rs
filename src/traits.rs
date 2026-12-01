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
