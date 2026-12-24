//! # Discret Frechet Distance Algorithm
//!
//! This module implements the Discrete Fréchet distance algorithm for comparing trajectories.
//! The Discrete Fréchet distance is a measure of similarity between two curves that takes
//! into account the location and ordering of the points along the curves.
//!
//! ## Algorithm Description
//!
//! The Discrete Fréchet distance is computed using dynamic programming where:
//! - `C[i][j] = max(dist(t0[i-1], t1[j-1]), min(C[i][j-1], C[i-1][j-1], C[i-1][j]))`
//! - First row and column (except `C[0][0]`) are initialized to infinity
//!
//! Intuitively, it represents the minimum length of a leash required for a person
//! and their dog to walk along the two trajectories without backtracking.
//!
//! ## Complexity
//!
//! - Time complexity: O(n*m) where n and m are the lengths of the two trajectories
//! - Space complexity:
//!   - O(n*m) when using full matrix (use_full_matrix=true)
//!   - O(m) auxiliary DP storage with `use_full_matrix = false`: two rows of
//!     `m + 1` cells, where `m` is the length of the second sequence.

use crate::distance::base::DistanceCalculator;
use crate::distance::distance_type::DistanceType;
use crate::distance::scratch::{Scratch, f64_rows_pair, trajectory_calculator};
use crate::traits::{AsCoord, CoordSequence};

/// Discret Frechet distance using a distance calculator
///
/// The discret Frechet distance is a measure of similarity between two curves
/// that takes into account the location and ordering of the points along the curves.
///
/// It is computed using dynamic programming where:
/// - `C[i][j] = max(dist(t0[i-1], t1[j-1]), min(C[i][j-1], C[i-1][j-1], C[i-1][j]))`
/// - First row and column (except `C[0][0]`) are initialized to infinity
///
/// The algorithm consumes only the pairwise point-distance matrix, so it runs
/// on both distance types: Euclidean, and Spherical (Haversine) with the same
/// kernel and clamping as every other spherical measure.
///
/// # Arguments
///
/// * `calculator` - A distance calculator that implements the `DistanceCalculator` trait
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///   if false (default), return None for the matrix to save space
///
/// # Type Parameters
///
/// * `D` - A type that implements the `DistanceCalculator` trait
///
/// # Returns
///
/// Returns a `DpResult` containing the distance and optionally the full DP matrix.
/// If either trajectory is empty, returns `DpResult` with `f64::MAX` as distance and `None` as matrix.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::discret_frechet::discret_frechet;
/// use traj_dist_rs::distance::base::{DistanceCalculator, TrajectoryCalculator};
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let traj2 = vec![[0.0, 0.1], [1.0, 1.1]];
///
/// let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
/// let result = discret_frechet(&calculator, false);
/// println!("Discrete Fréchet distance: {}", result.distance);
/// ```
pub fn discret_frechet<D: DistanceCalculator>(
    calculator: &D,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    if let Some(v) = crate::distance::base::dp_degenerate_guard(calculator, f64::MAX) {
        return v;
    }
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    if use_full_matrix {
        let width = n1 + 1;
        // Create cost matrix (n0 + 1) x (n1 + 1)
        let mut c = vec![0.0; (n0 + 1) * width];

        // Initialize first row and column to infinity (except C[0][0])
        for i in 1..=n0 {
            c[i * width] = f64::INFINITY;
        }
        for val in &mut c[1..=n1] {
            *val = f64::INFINITY;
        }

        for i in 1..=n0 {
            let row_offset = i * width;
            let prev_row_offset = (i - 1) * width;

            for j in 1..=n1 {
                let dist = calculator.dis_between(i - 1, j - 1);

                // C[i][j] = max(dist, min(C[i][j-1], C[i-1][j-1], C[i-1][j]))
                let min_prev = c[row_offset + (j - 1)]
                    .min(c[prev_row_offset + (j - 1)])
                    .min(c[prev_row_offset + j]);

                c[row_offset + j] = dist.max(min_prev);
            }
        }

        crate::distance::DpResult::with_matrix(c[n0 * width + n1], c)
    } else {
        // Optimized version: use only 2 rows
        let mut prev_row = vec![f64::INFINITY; n1 + 1];
        let mut curr_row = vec![f64::INFINITY; n1 + 1];
        crate::distance::DpResult::new(discret_frechet_rolling_core(
            calculator,
            &mut prev_row,
            &mut curr_row,
        ))
    }
}

fn discret_frechet_rolling_core<'a, D: DistanceCalculator>(
    calculator: &D,
    mut prev_row: &'a mut [f64],
    mut curr_row: &'a mut [f64],
) -> f64 {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    prev_row.fill(f64::INFINITY);
    prev_row[0] = 0.0;

    for i in 1..=n0 {
        curr_row[0] = f64::INFINITY;
        for j in 1..=n1 {
            let dist = calculator.dis_between(i - 1, j - 1);

            // C[i][j] = max(dist, min(C[i][j-1], C[i-1][j-1], C[i-1][j]))
            let min_prev = curr_row[j - 1].min(prev_row[j - 1]).min(prev_row[j]);
            curr_row[j] = dist.max(min_prev);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n1]
}

pub(crate) fn discret_frechet_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    let Scratch {
        cache1,
        cache2,
        dp_rows,
        ..
    } = scratch;
    let calculator = trajectory_calculator(traj1, traj2, distance_type, cache1, cache2);
    if let Some(v) = crate::distance::base::dp_degenerate_guard(&calculator, f64::MAX) {
        return v;
    }
    let width = calculator.len_seq2() + 1;
    let (prev_row, curr_row) = f64_rows_pair(dp_rows, width);
    crate::distance::DpResult::new(discret_frechet_rolling_core(
        &calculator,
        prev_row,
        curr_row,
    ))
}

/// Discret Frechet distance between two trajectories using Euclidean geometry
///
/// This is a convenience function that creates a TrajectoryCalculator with Euclidean distance
/// and calls discret_frechet. This function is kept for backward compatibility.
///
/// # Arguments
///
/// * `t0` - The first trajectory to compare
/// * `t1` - The second trajectory to compare
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///   if false (default), return None for the matrix to save space
///
/// # Type Parameters
///
/// * `T` - A type that implements the `CoordSequence` trait
///
/// # Returns
///
/// Returns a `DpResult` containing the distance and optionally the full DP matrix.
/// If either trajectory is empty, returns `DpResult` with `f64::MAX` as distance and `None` as matrix.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::discret_frechet::discret_frechet_euclidean;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let traj2 = vec![[0.0, 0.1], [1.0, 1.1]];
///
/// let result = discret_frechet_euclidean(&traj1, &traj2, false);
/// println!("Discrete Fréchet distance: {}", result.distance);
/// ```
#[cfg(test)]
pub(crate) fn discret_frechet_euclidean<T: crate::traits::CoordSequence>(
    t0: &T,
    t1: &T,
    use_full_matrix: bool,
) -> crate::distance::DpResult
where
    T::Coord: crate::traits::AsCoord,
{
    use crate::distance::base::TrajectoryCalculator;
    use crate::distance::distance_type::DistanceType;

    let calculator = TrajectoryCalculator::new(t0, t1, DistanceType::Euclidean);
    discret_frechet(&calculator, use_full_matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::base::TrajectoryCalculator;
    use crate::distance::distance_type::DistanceType;

    #[test]
    fn test_discret_frechet_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let dist = discret_frechet(&calculator, false);
        println!("Discret Frechet distance: {}", dist);
        assert!(dist.distance > 0.0);
    }

    #[test]
    fn test_discret_frechet_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result = discret_frechet(&calculator, false);
        println!(
            "Discret Frechet distance for identical trajectories: {}",
            result.distance
        );
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn test_discret_frechet_euclidean_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let dist = discret_frechet_euclidean(&t0, &t1, false);
        println!("Discret Frechet Euclidean distance: {}", dist);
        assert!(dist.distance > 0.0);
    }

    #[test]
    fn test_discret_frechet_euclidean_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

        let result = discret_frechet_euclidean(&t0, &t1, false);
        println!(
            "Discret Frechet Euclidean distance for identical trajectories: {}",
            result.distance
        );
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn test_discret_frechet_euclidean_empty() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![];

        let result = discret_frechet_euclidean(&t0, &t1, false);
        println!(
            "Discret Frechet Euclidean distance for empty trajectory: {}",
            result.distance
        );
        assert_eq!(result.distance, f64::MAX);
    }

    #[test]
    fn test_discret_frechet_euclidean_single_point() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[1.0, 1.0]];

        let result = discret_frechet_euclidean(&t0, &t1, false);
        println!(
            "Discret Frechet Euclidean distance for single point: {}",
            result.distance
        );

        // Single point trajectories: distance should be the Euclidean distance
        let sqrt_2 = std::f64::consts::SQRT_2;
        assert!((result.distance - sqrt_2).abs() < 1e-6);
    }

    #[test]
    fn test_discret_frechet_consistency_between_modes() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result_optimized = discret_frechet(&calculator, false);
        let result_full = discret_frechet(&calculator, true);

        // Both modes should produce the same distance
        assert!((result_optimized.distance - result_full.distance).abs() < 1e-10);

        // Optimized mode should not return matrix
        assert!(result_optimized.matrix.is_none());

        // Full mode should return matrix
        assert!(result_full.matrix.is_some());
    }

    #[test]
    fn test_discret_frechet_with_precomputed_distances() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let distance_matrix =
            crate::distance::utils::precompute_distance_matrix(&t0, &t1, DistanceType::Euclidean);

        let calculator = crate::distance::base::PrecomputedDistanceCalculator::new(
            &distance_matrix,
            t0.len(),
            t1.len(),
        );

        let result = discret_frechet(&calculator, false);

        println!(
            "Discret Frechet distance with precomputed distances: {}",
            result.distance
        );

        assert!(result.distance > 0.0);
    }

    #[test]
    fn test_discret_frechet_spherical_matches_manual_dp() {
        use crate::distance::spherical::great_circle_distance;

        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.01, 0.0], [0.02, 0.01]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.005], [0.01, 0.006], [0.02, 0.014]];

        // Manual DP over the great-circle matrix, same recurrence as the kernel.
        let d = |i: usize, j: usize| great_circle_distance(&t0[i], &t1[j]);
        let (n0, n1) = (3usize, 3usize);
        let mut c = vec![vec![f64::INFINITY; n1 + 1]; n0 + 1];
        c[0][0] = 0.0;
        for i in 1..=n0 {
            for j in 1..=n1 {
                let min_prev = c[i][j - 1].min(c[i - 1][j - 1]).min(c[i - 1][j]);
                c[i][j] = d(i - 1, j - 1).max(min_prev);
            }
        }

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let result = discret_frechet(&calculator, true);
        assert!(
            (result.distance - c[n0][n1]).abs() < 1e-9,
            "kernel {} != manual DP {}",
            result.distance,
            c[n0][n1]
        );
        // Full-matrix cell (n0, n1) equals the returned distance.
        let m = result.matrix.unwrap();
        assert_eq!(m[n0 * (n1 + 1) + n1], result.distance);
    }

    #[test]
    fn test_discret_frechet_spherical_properties() {
        // Equator, small extent: haversine degenerates to planar distances, so
        // the spherical branch must track the euclidean branch on scaled input.
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.01, 0.005], [0.02, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[0.002, 0.001], [0.012, 0.004], [0.022, 0.002]];

        let euc = discret_frechet(
            &TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean),
            false,
        )
        .distance;
        let sph = discret_frechet(
            &TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical),
            false,
        )
        .distance;
        // euclidean is in degrees; convert with the radius used by both the
        // spherical kernel and upstream traj-dist (R = 6378137.0).
        let deg2m = std::f64::consts::PI / 180.0 * 6378137.0;
        assert!(
            (sph - euc * deg2m).abs() / (euc * deg2m) < 1e-6,
            "spherical {sph} vs euclidean*deg2m {}",
            euc * deg2m
        );

        // Identical inputs are exactly 0 in both modes; symmetry holds.
        let sph_ident = discret_frechet(
            &TrajectoryCalculator::new(&t0, &t0, DistanceType::Spherical),
            false,
        )
        .distance;
        assert_eq!(sph_ident, 0.0);
        let fwd = discret_frechet(
            &TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical),
            false,
        )
        .distance;
        let bwd = discret_frechet(
            &TrajectoryCalculator::new(&t1, &t0, DistanceType::Spherical),
            false,
        )
        .distance;
        assert!((fwd - bwd).abs() < 1e-12);
    }

    #[test]
    fn test_discret_frechet_spherical_degenerate_matches_euclidean_branch() {
        let ok: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.01, 0.01]];
        let empty: Vec<[f64; 2]> = vec![];
        let nan: Vec<[f64; 2]> = vec![[f64::NAN, 0.0], [0.01, 0.01]];
        let inf: Vec<[f64; 2]> = vec![[f64::INFINITY, 0.0], [0.01, 0.01]];
        let one: Vec<[f64; 2]> = vec![[0.02, 0.02]];

        for (a, b, want) in [
            (&empty, &ok, f64::MAX),
            (&ok, &empty, f64::MAX),
            (&empty, &empty, f64::MAX),
        ] {
            let d = discret_frechet(
                &TrajectoryCalculator::new(a, b, DistanceType::Spherical),
                false,
            )
            .distance;
            assert_eq!(d, want);
        }
        assert!(
            discret_frechet(
                &TrajectoryCalculator::new(&nan, &ok, DistanceType::Spherical),
                false
            )
            .distance
            .is_nan()
        );
        assert_eq!(
            discret_frechet(
                &TrajectoryCalculator::new(&inf, &ok, DistanceType::Spherical),
                false
            )
            .distance,
            f64::INFINITY
        );
        // A one-point side returns the exact great-circle distance, no sentinel.
        let d = discret_frechet(
            &TrajectoryCalculator::new(&one, &ok, DistanceType::Spherical),
            false,
        )
        .distance;
        assert!(d.is_finite() && d > 0.0);
    }
}
