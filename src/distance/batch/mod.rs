//! # Batch Computation Module
//!
//! This module provides batch computation functions for computing distances
//! between multiple trajectories efficiently.
//!
//! ## Functions
//!
//! - `pdist`: Compute pairwise distances between trajectories in a list
//! - `cdist`: Compute distances between two collections of trajectories
//!
//! ## Features
//!
//! - Support for all distance algorithms via `Metric` configuration
//! - Parallel processing with Rayon (optional)
//! - Zero-copy access to NumPy arrays (via Python bindings)
//! - Efficient memory layout
//!
//! ## Architecture
//!
//! This module uses the `Metric` struct which encapsulates the distance algorithm
//! and its parameters. To add a new algorithm:
//! 1. Add a new variant to the `DistanceAlgorithm` enum
//! 2. Add a matching branch in `Metric::distance()` method
//! 3. Add a factory method in the Python binding (`PyMetric`)
//!
//! Internally, the implementation is split across private submodules for metric
//! configuration, SOWD cell preparation, progress reporting, and the sequential
//! and parallel `pdist`/`cdist` kernels. Only the public items are re-exported
//! from this module.

mod cdist;
mod cells;
mod metric;
mod pdist;
mod progress;

pub use crate::distance::distance_type::DistanceType;
pub use cdist::cdist;
pub use metric::{DistanceAlgorithm, Metric};
pub use pdist::pdist;
