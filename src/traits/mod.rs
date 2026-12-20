//! # Core Traits Module
//!
//! This module defines the core traits used throughout the traj-dist-rs library
//! for coordinate and trajectory representations, and the built-in borrowed
//! struct-of-arrays view that implements them.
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
//! ## Files
//!
//! - `coord.rs`: the coordinate traits and their implementations on standard types
//! - `soa.rs`: the borrowed struct-of-arrays view (`SoACoords` / `SoACoord`)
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

mod coord;
mod soa;

pub use coord::{AsCoord, CoordSequence};
pub use soa::{SoACoord, SoACoords};
