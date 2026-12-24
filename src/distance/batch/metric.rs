//! Metric configuration and algorithm dispatch for batch computation.

use crate::distance::distance_type::DistanceType;
use crate::distance::scratch::Scratch;
use crate::err::TrajDistError;
use crate::traits::{AsCoord, CoordSequence};

/// Algorithms whose kernels are Euclidean-only (no spherical variant).
fn requires_euclidean(algorithm: DistanceAlgorithm) -> bool {
    matches!(algorithm, DistanceAlgorithm::Frechet)
}

/// SOWD grids lon/lat coordinates onto a geohash-aligned lattice, so it is
/// defined for geographic (Spherical) inputs only. Pre-converted integer cell
/// paths are served by [`crate::distance::sowd::sowd_grid_cells`] directly.
fn requires_spherical(algorithm: DistanceAlgorithm) -> bool {
    matches!(algorithm, DistanceAlgorithm::SOWD { .. })
}

/// Distance algorithm with parameters
///
/// This enum combines the algorithm selection with its required parameters,
/// providing type safety and preventing invalid parameter combinations.
///
/// `#[non_exhaustive]`: future releases may add variants, so downstream
/// matches need a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DistanceAlgorithm {
    /// Symmetric Segment-Path Distance (no parameters)
    SSPD,
    /// Dynamic Time Warping (no parameters)
    DTW,
    /// Hausdorff Distance (no parameters)
    Hausdorff,
    /// Longest Common Subsequence with epsilon threshold
    LCSS { eps: f64 },
    /// Edit Distance on Real sequence with epsilon threshold (paper-faithful:
    /// index base case, `<= eps` matching)
    EDR { eps: f64 },
    /// traj-dist compatible EDR (zero-initialized boundary, strict `<` matching)
    EDRCompatTrajDist { eps: f64 },
    /// Edit distance with Real Penalty and gap point (standard semantics)
    ERP { g: [f64; 2] },
    /// traj-dist compatible ERP (the original library's gap-penalty
    /// normalization; see [`crate::distance::erp::erp_compat_traj_dist`])
    ERPCompatTrajDist { g: [f64; 2] },
    /// Discrete Frechet Distance (no parameters; Euclidean and Spherical)
    DiscretFrechet,
    /// Edit Distance with Projections (no parameters; Euclidean and Spherical)
    EDwP,
    /// Frechet Distance (no parameters, Euclidean only)
    Frechet,
    /// Symmetrized One-Way Distance on a geohash-aligned cell lattice
    /// (Spherical only; see [`crate::distance::sowd`])
    SOWD { precision: usize },
}

impl DistanceAlgorithm {
    /// Short human-readable name (also used by the error messages below).
    fn name(&self) -> &'static str {
        match self {
            Self::SSPD => "SSPD",
            Self::DTW => "DTW",
            Self::Hausdorff => "Hausdorff",
            Self::LCSS { .. } => "LCSS",
            Self::EDR { .. } => "EDR",
            Self::EDRCompatTrajDist { .. } => "EDRCompatTrajDist",
            Self::ERP { .. } => "ERP",
            Self::ERPCompatTrajDist { .. } => "ERPCompatTrajDist",
            Self::DiscretFrechet => "Discret Frechet",
            Self::EDwP => "EDwP",
            Self::Frechet => "Frechet",
            Self::SOWD { .. } => "SOWD",
        }
    }

    /// Validate hyperparameters of the algorithm configuration.
    ///
    /// `eps` (LCSS/EDR family) must be finite and non-negative: a NaN `eps`
    /// silently disables every match and a negative `eps` can never match.
    /// `g` (ERP family) is a coordinate pair: any finite value is legal
    /// (negative longitudes included), NaN/inf is not.
    pub fn validate(&self) -> Result<(), TrajDistError> {
        match *self {
            Self::LCSS { eps } | Self::EDR { eps } | Self::EDRCompatTrajDist { eps } => {
                if !eps.is_finite() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "eps must be finite, got {eps}"
                    )));
                }
                if eps < 0.0 {
                    return Err(TrajDistError::InvalidParams(format!(
                        "eps must be non-negative, got {eps}"
                    )));
                }
                Ok(())
            }
            Self::ERP { g } | Self::ERPCompatTrajDist { g } => {
                if !g[0].is_finite() || !g[1].is_finite() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "gap point g must be finite, got [{}, {}]",
                        g[0], g[1]
                    )));
                }
                Ok(())
            }
            Self::SOWD { precision } => {
                if crate::distance::sowd::check_precision(precision).is_err() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "precision must be between 1 and {}, got {precision}",
                        crate::distance::sowd::MAX_PRECISION
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl std::fmt::Display for DistanceAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Metric configuration for distance calculations
///
/// This struct wraps a `DistanceAlgorithm` and `DistanceType` to provide
/// distance calculation for batch computation.
///
/// Note: This is different from `TrajectoryCalculator` in `base.rs`, which
/// is used for single trajectory pair computations with precomputed matrices.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::batch::{Metric, DistanceAlgorithm, DistanceType};
///
/// let metric = Metric::new(
///     DistanceAlgorithm::LCSS { eps: 5.0 },
///     DistanceType::Euclidean,
/// )
/// .unwrap();
///
/// // Invalid combinations and hyperparameters are rejected at construction:
/// assert!(Metric::new(DistanceAlgorithm::Frechet, DistanceType::Spherical).is_err());
/// assert!(Metric::new(DistanceAlgorithm::LCSS { eps: -1.0 }, DistanceType::Euclidean).is_err());
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Metric {
    algorithm: DistanceAlgorithm,
    distance_type: DistanceType,
}

impl Metric {
    /// Create a new metric
    ///
    /// # Arguments
    /// - `algorithm`: The distance algorithm to use
    /// - `distance_type`: The distance type (Euclidean or Spherical)
    ///
    /// # Errors
    /// - [`TrajDistError::InvalidParams`] when the algorithm/distance-type
    ///   combination is unsupported (continuous Fréchet is Euclidean-only)
    ///   or hyperparameters are invalid
    ///   (`eps` must be finite and non-negative; `g` must be finite).
    pub fn new(
        algorithm: DistanceAlgorithm,
        distance_type: DistanceType,
    ) -> Result<Self, TrajDistError> {
        algorithm.validate()?;
        let metric = Self {
            algorithm,
            distance_type,
        };
        metric.check_supported()?;
        Ok(metric)
    }

    /// Get the algorithm
    pub fn algorithm(&self) -> DistanceAlgorithm {
        self.algorithm
    }

    /// Get the distance type
    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }
}

impl std::fmt::Display for Metric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.algorithm.name(), self.distance_type)
    }
}

impl Metric {
    /// Compute the distance between two trajectories
    ///
    /// # Arguments
    /// - `traj1`: First trajectory
    /// - `traj2`: Second trajectory
    ///
    /// # Returns
    /// The distance value, or [`TrajDistError::InvalidParams`] for an
    /// unsupported algorithm/distance-type combination (checked again here
    /// so this method is safe on its own; [`Metric::new`] rejects the same
    /// combinations at construction time).
    pub fn distance<T: CoordSequence>(&self, traj1: &T, traj2: &T) -> Result<f64, TrajDistError>
    where
        T::Coord: AsCoord,
    {
        let mut scratch = Scratch::new();
        self.distance_with_scratch(&mut scratch, traj1, traj2)
    }

    /// Compute the distance between two trajectories using reusable scratch buffers.
    ///
    /// This is the row-loop entry point: create one [`Scratch`], reuse it across
    /// calls, and call [`Scratch::shrink`] when done. Results are bit-identical
    /// to [`Metric::distance`], which allocates fresh scratch storage per call.
    ///
    /// # Example
    ///
    /// ```
    /// use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch};
    ///
    /// let metric = Metric::new(DistanceAlgorithm::DTW, DistanceType::Euclidean).unwrap();
    /// let mut scratch = Scratch::new();
    /// let a = vec![[0.0, 0.0], [1.0, 1.0]];
    /// let b = vec![[0.0, 1.0], [1.0, 0.0]];
    /// assert_eq!(
    ///     metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
    ///     metric.distance(&a, &b).unwrap()
    /// );
    /// ```
    pub fn distance_with_scratch<T: CoordSequence>(
        &self,
        scratch: &mut Scratch,
        traj1: &T,
        traj2: &T,
    ) -> Result<f64, TrajDistError>
    where
        T::Coord: AsCoord,
    {
        self.check_supported()?;
        Ok(self.distance_unchecked_with_scratch(scratch, traj1, traj2))
    }

    /// Combination guard shared by [`Metric::new`], [`Metric::distance`] and
    /// the batch entry points.
    pub(super) fn check_supported(&self) -> Result<(), TrajDistError> {
        if self.distance_type == DistanceType::Spherical && requires_euclidean(self.algorithm) {
            return Err(TrajDistError::InvalidParams(format!(
                "{algo} only supports Eucliedan distance",
                algo = self.algorithm
            )));
        }
        if self.distance_type == DistanceType::Euclidean && requires_spherical(self.algorithm) {
            return Err(TrajDistError::InvalidParams(format!(
                "{algo} only supports Spherical distance: it grids lon/lat coordinates onto a \
                 geohash-aligned lattice; for pre-converted integer cell paths call \
                 traj_dist_rs::distance::sowd::sowd_grid_cells directly",
                algo = self.algorithm
            )));
        }
        Ok(())
    }

    /// Hot-path computation assuming the combination is supported.
    pub(super) fn distance_unchecked<T: CoordSequence>(&self, traj1: &T, traj2: &T) -> f64
    where
        T::Coord: AsCoord,
    {
        let mut scratch = Scratch::new();
        self.distance_unchecked_with_scratch(&mut scratch, traj1, traj2)
    }

    pub(super) fn distance_unchecked_with_scratch<T: CoordSequence>(
        &self,
        scratch: &mut Scratch,
        traj1: &T,
        traj2: &T,
    ) -> f64
    where
        T::Coord: AsCoord,
    {
        match self.algorithm {
            DistanceAlgorithm::SSPD => {
                crate::distance::sspd::sspd_with_scratch(traj1, traj2, self.distance_type, scratch)
            }
            DistanceAlgorithm::DTW => {
                crate::distance::dtw::dtw_with_scratch(traj1, traj2, self.distance_type, scratch)
                    .distance
            }
            DistanceAlgorithm::Hausdorff => crate::distance::hausdorff::hausdorff_with_scratch(
                traj1,
                traj2,
                self.distance_type,
                scratch,
            ),
            DistanceAlgorithm::LCSS { eps } => {
                crate::distance::lcss::lcss_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::EDR { eps } => {
                crate::distance::edr::edr_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::EDRCompatTrajDist { eps } => {
                crate::distance::edr::edr_compat_traj_dist_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::ERP { g } => {
                crate::distance::erp::erp_standard_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    &g,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::ERPCompatTrajDist { g } => {
                crate::distance::erp::erp_compat_traj_dist_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    &g,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::DiscretFrechet => {
                crate::distance::discret_frechet::discret_frechet_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::EDwP => {
                crate::distance::edwp::edwp_with_distance_type(
                    traj1,
                    traj2,
                    false,
                    self.distance_type,
                )
                .distance
            }
            DistanceAlgorithm::Frechet => {
                debug_assert_eq!(self.distance_type, DistanceType::Euclidean);
                crate::distance::frechet::frechet(traj1, traj2)
            }
            DistanceAlgorithm::SOWD { precision } => {
                debug_assert_eq!(self.distance_type, DistanceType::Spherical);
                crate::distance::sowd::sowd_pair_value(traj1, traj2, precision)
            }
        }
    }
}
