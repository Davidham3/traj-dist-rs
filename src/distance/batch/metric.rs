//! Metric configuration and algorithm dispatch for batch computation.

use crate::distance::scratch::Scratch;
use crate::distance::validation;
use crate::err::TrajDistError;
use crate::traits::CoordSequence;
use crate::{DistanceType, DpOutput};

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
    Sspd,
    /// Dynamic Time Warping (no parameters)
    Dtw,
    /// Hausdorff Distance (no parameters)
    Hausdorff,
    /// Normalized Longest Common Subsequence with inclusive scalar threshold.
    Lcss { eps: f64 },
    /// Raw edit count with index boundaries and inclusive matching (both axes
    /// in Euclidean mode, Haversine metres in spherical mode).
    Edr { eps: f64 },
    /// traj-dist compatible EDR (zero boundaries, strict scalar matching, normalized).
    EdrCompatTrajDist { eps: f64 },
    /// Edit distance with Real Penalty and gap point (standard semantics)
    Erp { g: [f64; 2] },
    /// traj-dist compatible Erp (the original library's gap-penalty
    /// normalization; see [`crate::distance::erp::erp_compat_traj_dist`])
    ErpCompatTrajDist { g: [f64; 2] },
    /// Discrete Frechet Distance (no parameters; Euclidean and Spherical)
    DiscreteFrechet,
    /// Edit Distance with Projections (no parameters; Euclidean and Spherical)
    Edwp,
    /// Frechet Distance (no parameters, Euclidean only)
    Frechet,
    /// Symmetrized One-Way Distance on a geohash-aligned cell lattice
    /// (Spherical only; see [`crate::sowd`])
    Sowd { precision: usize },
}

impl DistanceAlgorithm {
    /// Short human-readable name (also used by the error messages below).
    fn name(&self) -> &'static str {
        match self {
            Self::Sspd => "SSPD",
            Self::Dtw => "DTW",
            Self::Hausdorff => "Hausdorff",
            Self::Lcss { .. } => "LCSS",
            Self::Edr { .. } => "EDR",
            Self::EdrCompatTrajDist { .. } => "EDRCompatTrajDist",
            Self::Erp { .. } => "ERP",
            Self::ErpCompatTrajDist { .. } => "ERPCompatTrajDist",
            Self::DiscreteFrechet => "Discrete Frechet",
            Self::Edwp => "EDwP",
            Self::Frechet => "Frechet",
            Self::Sowd { .. } => "SOWD",
        }
    }

    fn validate(&self, model: DistanceType) -> Result<(), TrajDistError> {
        match *self {
            Self::Lcss { eps } | Self::Edr { eps } | Self::EdrCompatTrajDist { eps } => {
                validation::epsilon(eps)
            }
            Self::Erp { g } | Self::ErpCompatTrajDist { g } => validation::gap_point(&g, model),
            Self::Frechet if model != DistanceType::Euclidean => Err(TrajDistError::InvalidParams(
                "Fréchet requires Euclidean distance".into(),
            )),
            Self::Sowd { .. } if model != DistanceType::Spherical => Err(
                TrajDistError::InvalidParams("SOWD requires spherical distance".into()),
            ),
            Self::Sowd { precision } => crate::distance::sowd::check_precision(precision),
            _ => Ok(()),
        }
    }
}

impl std::fmt::Display for DistanceAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Controls which trajectories define the geohash lattice for SOWD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SowdLatticeScope {
    /// Use a shared lattice in a batch and a pair-local lattice for a single pair.
    Auto,
    /// Use one lattice defined by all trajectories in the call.
    Shared,
    /// Build a separate lattice for each pair.
    PerPair,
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
/// use traj_dist_rs::{Metric, DistanceAlgorithm, DistanceType};
///
/// let metric = Metric::new(
///     DistanceAlgorithm::Lcss { eps: 5.0 },
///     DistanceType::Euclidean,
/// )
/// .unwrap();
///
/// // Invalid combinations and hyperparameters are rejected at construction:
/// assert!(Metric::new(DistanceAlgorithm::Frechet, DistanceType::Spherical).is_err());
/// assert!(Metric::new(DistanceAlgorithm::Lcss { eps: -1.0 }, DistanceType::Euclidean).is_err());
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Metric {
    algorithm: DistanceAlgorithm,
    distance_type: DistanceType,
    sowd_lattice_scope: Option<SowdLatticeScope>,
}

impl Metric {
    /// Create a new metric.
    ///
    /// For SOWD this defaults to [`SowdLatticeScope::Auto`], even when rebuilding
    /// from [`Self::algorithm`] and [`Self::distance_type`]. Use [`Self::sowd`]
    /// to set an explicit scope.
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
        algorithm.validate(distance_type)?;
        Ok(Self {
            algorithm,
            distance_type,
            sowd_lattice_scope: matches!(algorithm, DistanceAlgorithm::Sowd { .. })
                .then_some(SowdLatticeScope::Auto),
        })
    }

    /// Create a spherical SOWD metric with the specified lattice scope.
    ///
    /// All scopes are equivalent when computing a single pair.
    ///
    /// # Errors
    /// Returns [`TrajDistError::InvalidParams`] if `precision` is not in `1..=12`.
    pub fn sowd(precision: usize, lattice_scope: SowdLatticeScope) -> Result<Self, TrajDistError> {
        let mut metric = Self::new(
            DistanceAlgorithm::Sowd { precision },
            DistanceType::Spherical,
        )?;
        metric.sowd_lattice_scope = Some(lattice_scope);
        Ok(metric)
    }

    /// Return the configured SOWD lattice scope, or `None` for non-SOWD metrics.
    ///
    /// Rebuilding via [`Self::new`] from [`Self::algorithm`] and
    /// [`Self::distance_type`] resets a SOWD metric to [`SowdLatticeScope::Auto`].
    pub fn sowd_lattice_scope(&self) -> Option<SowdLatticeScope> {
        self.sowd_lattice_scope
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
    /// Compute the distance between two checked trajectories.
    pub fn distance<T: CoordSequence, U: CoordSequence>(
        &self,
        traj1: &T,
        traj2: &U,
    ) -> Result<f64, TrajDistError> {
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
    /// let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
    /// let mut scratch = Scratch::new();
    /// let a = vec![[0.0, 0.0], [1.0, 1.0]];
    /// let b = vec![[0.0, 1.0], [1.0, 0.0]];
    /// assert_eq!(
    ///     metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
    ///     metric.distance(&a, &b).unwrap()
    /// );
    /// ```
    pub fn distance_with_scratch<T: CoordSequence, U: CoordSequence>(
        &self,
        scratch: &mut Scratch,
        traj1: &T,
        traj2: &U,
    ) -> Result<f64, TrajDistError> {
        validation::pair(
            traj1,
            traj2,
            self.distance_type,
            self.algorithm,
            DpOutput::DistanceOnly,
        )?;
        self.distance_validated(scratch, traj1, traj2)
    }

    /// Scalar dispatch for already validated inputs, including batch pairs.
    pub(super) fn distance_validated<T: CoordSequence, U: CoordSequence>(
        &self,
        scratch: &mut Scratch,
        traj1: &T,
        traj2: &U,
    ) -> Result<f64, TrajDistError> {
        let value = match self.algorithm {
            DistanceAlgorithm::Sspd => {
                crate::distance::sspd::sspd_with_scratch(traj1, traj2, self.distance_type, scratch)
            }
            DistanceAlgorithm::Dtw => {
                crate::distance::dtw::dtw_with_scratch(traj1, traj2, self.distance_type, scratch)
                    .distance
            }
            DistanceAlgorithm::Hausdorff => crate::distance::hausdorff::hausdorff_with_scratch(
                traj1,
                traj2,
                self.distance_type,
                scratch,
            ),
            DistanceAlgorithm::Lcss { eps } => {
                crate::distance::lcss::lcss_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::Edr { eps } => {
                crate::distance::edr::edr_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::EdrCompatTrajDist { eps } => {
                crate::distance::edr::edr_compat_traj_dist_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    eps,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::Erp { g } => {
                crate::distance::erp::erp_standard_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    &g,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::ErpCompatTrajDist { g } => {
                crate::distance::erp::erp_compat_traj_dist_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    &g,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::DiscreteFrechet => {
                crate::distance::discrete_frechet::discrete_frechet_with_scratch(
                    traj1,
                    traj2,
                    self.distance_type,
                    scratch,
                )
                .distance
            }
            DistanceAlgorithm::Edwp => {
                crate::distance::edwp::edwp_with_scratch(traj1, traj2, self.distance_type, scratch)
                    .distance
            }
            DistanceAlgorithm::Frechet => {
                debug_assert_eq!(self.distance_type, DistanceType::Euclidean);
                crate::distance::frechet::frechet_with_scratch(traj1, traj2, scratch)
            }
            DistanceAlgorithm::Sowd { precision } => {
                debug_assert_eq!(self.distance_type, DistanceType::Spherical);
                crate::distance::sowd::sowd_pair_value_with_scratch(
                    traj1, traj2, precision, scratch,
                )?
            }
        };
        validation::finite(value)
    }
}
