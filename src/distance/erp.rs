//! # ERP (Edit distance with Real Penalty) Algorithm
//!
//! This module implements the Edit distance with Real Penalty algorithm for comparing trajectories.
//! ERP is a distance measure that allows for gaps in the matching and uses a reference point `g`
//! to penalize insertions and deletions.
//!
//! ## Algorithm Description
//!
//! ERP computes the minimum cost of transforming one trajectory into another using three operations:
//! - Match: match two points with their distance as cost
//! - Delete: remove a point from trajectory 1 with distance to reference point `g` as cost
//! - Insert: add a point from trajectory 2 with distance to reference point `g` as cost
//!
//! Two implementations are provided:
//! - `erp_standard`: Correct implementation with cumulative initialization
//! - `erp_compat_traj_dist`: Compatible implementation that matches the bug in the original traj-dist library
//!
//! ## Complexity
//!
//! - Time complexity: O(n*m) where n and m are the lengths of the two trajectories
//! - Space complexity:
//!   - O(n*m) when using full matrix (use_full_matrix=true)
//!   - O(m) for the rolling DP rows when using the optimized two-row matrix
//!     (use_full_matrix=false, default), where m is the second trajectory length
//!   - Total auxiliary space in rolling mode is O(n+m): ERP precomputes the gap
//!     distances for every point of both trajectories, and spherical mode also
//!     caches both trajectories' trig values

use crate::distance::base::{DistanceCalculator, TrajectoryCalculator};
use crate::distance::distance_type::DistanceType;
use crate::distance::scratch::{Scratch, f64_rows_pair, f64_slice, trajectory_calculator};
use crate::traits::{AsCoord, CoordSequence};

/// Precompute the distances from every point of both sequences to the gap
/// point `g` (the `gt0_dist` / `gt1_dist` vectors ERP needs).
fn distances_to_gap_point<T: CoordSequence, U: CoordSequence, C: AsCoord>(
    calculator: &TrajectoryCalculator<'_, T, U>,
    g: &C,
) -> (Vec<f64>, Vec<f64>) {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    let mut gt0_dist = Vec::with_capacity(n0);
    let mut gt1_dist = Vec::with_capacity(n1);
    for i in 0..n0 {
        gt0_dist.push(calculator.first_gap(g, i));
    }
    for j in 0..n1 {
        gt1_dist.push(calculator.second_gap(g, j));
    }
    (gt0_dist, gt1_dist)
}

pub(crate) fn erp_standard<T: CoordSequence, U: CoordSequence, C: AsCoord>(
    calculator: &TrajectoryCalculator<'_, T, U>,
    g: &C,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    let (gt0_dist, gt1_dist) = distances_to_gap_point(calculator, g);
    erp_standard_with_distances(calculator, &gt0_dist, &gt1_dist, use_full_matrix)
}

pub(crate) fn erp_compat_traj_dist<T: CoordSequence, U: CoordSequence, C: AsCoord>(
    calculator: &TrajectoryCalculator<'_, T, U>,
    g: &C,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    let (gt0_dist, gt1_dist) = distances_to_gap_point(calculator, g);
    erp_compat_traj_dist_with_distances(calculator, &gt0_dist, &gt1_dist, use_full_matrix)
}

/// ERP (compat version) using precomputed distance arrays
///
/// This is a convenience function that accepts precomputed distance arrays
/// instead of computing them on the fly.
///
/// # Arguments
///
/// * `calculator` - A distance calculator that implements the `DistanceCalculator` trait
/// * `gt0_dist` - Precomputed distances from points in trajectory 0 to gap point g
/// * `gt1_dist` - Precomputed distances from points in trajectory 1 to gap point g
/// * `use_full_matrix` - If true, use full (n0+1) x (n1+1) DP matrix;
///   if false (default), use optimized 2-row matrix to save space
///
/// # Type Parameters
///
/// * `D` - A type that implements the `DistanceCalculator` trait
///
/// # Returns
///
/// Returns a `DpResult` containing the ERP distance and optionally the full DP matrix.
// Shared DP kernel: called by `erp_compat_traj_dist` (after deriving the
// gap-distance vectors from `g`) and by the Python binding's matrix entry
// point `erp_compat_traj_dist_with_matrix` (with caller-supplied vectors).
pub(crate) fn erp_compat_traj_dist_with_distances<D: DistanceCalculator>(
    calculator: &D,
    gt0_dist: &[f64],
    gt1_dist: &[f64],
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    // Compute total sums (INCORRECT implementation - matches traj-dist bug)
    let sum_t0_total: f64 = gt0_dist.iter().sum();
    let sum_t1_total: f64 = gt1_dist.iter().sum();

    if use_full_matrix {
        // Create cost matrix (n0 + 1) x (n1 + 1)
        let mut c = vec![0.0; (n0 + 1) * (n1 + 1)];

        // Initialize first column and row with TOTAL sum (INCORRECT - traj-dist bug)
        for i in 1..=n0 {
            c[i * (n1 + 1)] = sum_t0_total;
        }

        #[allow(clippy::needless_range_loop)]
        for j in 1..=n1 {
            c[j] = sum_t1_total;
        }

        // Fill the cost matrix
        for i in 1..=n0 {
            for j in 1..=n1 {
                let dist = calculator.dis_between(i - 1, j - 1);

                let derp0 = c[(i - 1) * (n1 + 1) + j] + gt0_dist[i - 1];
                let derp1 = c[i * (n1 + 1) + (j - 1)] + gt1_dist[j - 1];
                let derp01 = c[(i - 1) * (n1 + 1) + (j - 1)] + dist;

                c[i * (n1 + 1) + j] = derp0.min(derp1).min(derp01);
            }
        }

        crate::distance::DpResult::with_matrix(c[n0 * (n1 + 1) + n1], c)
    } else {
        // Optimized version: use only 2 rows
        let mut prev_row = vec![0.0; n1 + 1];
        let mut curr_row = vec![0.0; n1 + 1];
        crate::distance::DpResult::new(erp_compat_rolling_core(
            calculator,
            gt0_dist,
            gt1_dist,
            &mut prev_row,
            &mut curr_row,
        ))
    }
}

fn erp_compat_rolling_core<'a, D: DistanceCalculator>(
    calculator: &D,
    gt0_dist: &[f64],
    gt1_dist: &[f64],
    mut prev_row: &'a mut [f64],
    mut curr_row: &'a mut [f64],
) -> f64 {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    let sum_t0_total: f64 = gt0_dist.iter().sum();
    let sum_t1_total: f64 = gt1_dist.iter().sum();
    prev_row.fill(0.0);
    curr_row.fill(0.0);

    // Initialize prev_row (row 0) with TOTAL sum (INCORRECT - traj-dist bug)
    #[allow(clippy::needless_range_loop)]
    for j in 1..=n1 {
        prev_row[j] = sum_t1_total;
    }

    for i in 1..=n0 {
        // Initialize first column with TOTAL sum (INCORRECT - traj-dist bug)
        curr_row[0] = sum_t0_total;

        for j in 1..=n1 {
            let dist = calculator.dis_between(i - 1, j - 1);

            let derp0 = prev_row[j] + gt0_dist[i - 1];
            let derp1 = curr_row[j - 1] + gt1_dist[j - 1];
            let derp01 = prev_row[j - 1] + dist;

            curr_row[j] = derp0.min(derp1).min(derp01);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n1]
}

/// ERP (standard version) using precomputed distance arrays
///
/// This is a convenience function that accepts precomputed distance arrays
/// instead of computing them on the fly.
///
/// # Arguments
///
/// * `calculator` - A distance calculator that implements the `DistanceCalculator` trait
/// * `gt0_dist` - Precomputed distances from points in trajectory 0 to gap point g
/// * `gt1_dist` - Precomputed distances from points in trajectory 1 to gap point g
/// * `use_full_matrix` - If true, use full (n0+1) x (n1+1) DP matrix;
///   if false (default), use optimized 2-row matrix to save space
///
/// # Type Parameters
///
/// * `D` - A type that implements the `DistanceCalculator` trait
///
/// # Returns
///
/// Returns a `DpResult` containing the ERP distance and optionally the full DP matrix.
// Shared DP kernel: called by `erp_standard` (after deriving the
// gap-distance vectors from `g`) and by the Python binding's matrix entry
// point `erp_standard_with_matrix` (with caller-supplied vectors).
pub(crate) fn erp_standard_with_distances<D: DistanceCalculator>(
    calculator: &D,
    gt0_dist: &[f64],
    gt1_dist: &[f64],
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    if use_full_matrix {
        // Create cost matrix (n0 + 1) x (n1 + 1)
        let mut c = vec![0.0; (n0 + 1) * (n1 + 1)];

        // Initialize first column and row with cumulative sum (CORRECT implementation)
        let mut sum_t0 = 0.0;
        for i in 1..=n0 {
            sum_t0 += gt0_dist[i - 1];
            c[i * (n1 + 1)] = sum_t0;
        }

        let mut sum_t1 = 0.0;
        #[allow(clippy::needless_range_loop)]
        for j in 1..=n1 {
            sum_t1 += gt1_dist[j - 1];
            c[j] = sum_t1;
        }

        // Fill the cost matrix
        for i in 1..=n0 {
            for j in 1..=n1 {
                let dist = calculator.dis_between(i - 1, j - 1);

                let derp0 = c[(i - 1) * (n1 + 1) + j] + gt0_dist[i - 1];
                let derp1 = c[i * (n1 + 1) + (j - 1)] + gt1_dist[j - 1];
                let derp01 = c[(i - 1) * (n1 + 1) + (j - 1)] + dist;

                c[i * (n1 + 1) + j] = derp0.min(derp1).min(derp01);
            }
        }

        crate::distance::DpResult::with_matrix(c[n0 * (n1 + 1) + n1], c)
    } else {
        // Optimized version: use only 2 rows
        let mut prev_row = vec![0.0; n1 + 1];
        let mut curr_row = vec![0.0; n1 + 1];
        crate::distance::DpResult::new(erp_standard_rolling_core(
            calculator,
            gt0_dist,
            gt1_dist,
            &mut prev_row,
            &mut curr_row,
        ))
    }
}

fn erp_standard_rolling_core<'a, D: DistanceCalculator>(
    calculator: &D,
    gt0_dist: &[f64],
    gt1_dist: &[f64],
    mut prev_row: &'a mut [f64],
    mut curr_row: &'a mut [f64],
) -> f64 {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    prev_row.fill(0.0);
    curr_row.fill(0.0);

    // Initialize prev_row (row 0) with cumulative sum for the first row
    let mut sum_t1 = 0.0;
    for j in 1..=n1 {
        sum_t1 += gt1_dist[j - 1];
        prev_row[j] = sum_t1;
    }

    // Keep track of cumulative sum for column 0
    let mut sum_t0 = 0.0;

    for i in 1..=n0 {
        // Set curr_row[0] to cumulative sum of gt0_dist[0..i]
        sum_t0 += gt0_dist[i - 1];
        curr_row[0] = sum_t0;

        for j in 1..=n1 {
            let dist = calculator.dis_between(i - 1, j - 1);

            let derp0 = prev_row[j] + gt0_dist[i - 1];
            let derp1 = curr_row[j - 1] + gt1_dist[j - 1];
            let derp01 = prev_row[j - 1] + dist;

            curr_row[j] = derp0.min(derp1).min(derp01);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n1]
}

fn erp_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    g: &[f64; 2],
    compat: bool,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    let Scratch {
        cache1,
        cache2,
        dp_rows,
        gap0,
        gap1,
        ..
    } = scratch;
    let calculator = trajectory_calculator(traj1, traj2, distance_type, cache1, cache2);
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    let gt0_dist = f64_slice(gap0, n0);
    let gt1_dist = f64_slice(gap1, n1);
    for (i, slot) in gt0_dist.iter_mut().enumerate() {
        *slot = calculator.first_gap(g, i);
    }
    for (j, slot) in gt1_dist.iter_mut().enumerate() {
        *slot = calculator.second_gap(g, j);
    }
    let (prev_row, curr_row) = f64_rows_pair(dp_rows, n1 + 1);
    let distance = if compat {
        erp_compat_rolling_core(&calculator, gt0_dist, gt1_dist, prev_row, curr_row)
    } else {
        erp_standard_rolling_core(&calculator, gt0_dist, gt1_dist, prev_row, curr_row)
    };
    crate::distance::DpResult::new(distance)
}

pub(crate) fn erp_standard_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    g: &[f64; 2],
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    erp_with_scratch(traj1, traj2, distance_type, g, false, scratch)
}

pub(crate) fn erp_compat_traj_dist_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    g: &[f64; 2],
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    erp_with_scratch(traj1, traj2, distance_type, g, true, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::base::TrajectoryCalculator;
    use crate::distance::distance_type::DistanceType;

    #[test]
    fn test_erp_euclidean_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let g = [0.0, 0.0];

        let calc_compat = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_standard = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let dist_compat = erp_compat_traj_dist(&calc_compat, &g, false);
        let dist_standard = erp_standard(&calc_standard, &g, false);

        println!("ERP Euclidean (compat) distance: {}", dist_compat);
        println!("ERP Euclidean (standard) distance: {}", dist_standard);

        // Note: For some trajectory pairs, the bug may not cause different results
        // The difference is most apparent when trajectories have different lengths
        assert!(dist_compat.distance >= 0.0);
        assert!(dist_standard.distance >= 0.0);
    }

    #[test]
    fn test_erp_euclidean_different_lengths() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0]];
        let g = [0.0, 0.0];

        let calc_compat = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_standard = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let dist_compat = erp_compat_traj_dist(&calc_compat, &g, false);
        let dist_standard = erp_standard(&calc_standard, &g, false);

        println!(
            "ERP Euclidean (compat) distance (different lengths): {}",
            dist_compat
        );
        println!(
            "ERP Euclidean (standard) distance (different lengths): {}",
            dist_standard
        );

        // They should be different due to the bug
        assert!(dist_compat != dist_standard);
    }

    #[test]
    fn test_erp_euclidean_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let g = [0.0, 0.0];

        let calc_compat = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_standard = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let dist_compat = erp_compat_traj_dist(&calc_compat, &g, false);
        let dist_standard = erp_standard(&calc_standard, &g, false);

        println!(
            "ERP Euclidean (compat) distance for identical trajectories: {}",
            dist_compat
        );
        println!(
            "ERP Euclidean (standard) distance for identical trajectories: {}",
            dist_standard
        );

        // For identical trajectories, both should be small
        assert!(dist_compat.distance < 1e-6);
        assert!(dist_standard.distance < 1e-6);
    }

    #[test]
    fn test_erp_spherical_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let g = [0.0, 0.0];

        let calc_compat = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let calc_standard = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);

        let dist_compat = erp_compat_traj_dist(&calc_compat, &g, false);
        let dist_standard = erp_standard(&calc_standard, &g, false);

        println!("ERP Spherical (compat) distance: {}", dist_compat);
        println!("ERP Spherical (standard) distance: {}", dist_standard);

        // They should be different due to the bug
        assert!(dist_compat != dist_standard);
        assert!(dist_compat.distance > 0.0);
        assert!(dist_standard.distance > 0.0);
    }

    #[test]
    fn test_erp_difference_between_implementations() {
        // Test to verify the difference between the two implementations
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0]];
        let g = [0.0, 0.0];

        let calc_compat_euclidean = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_standard_euclidean = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_compat_spherical = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let calc_standard_spherical = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);

        let dist_compat_euclidean = erp_compat_traj_dist(&calc_compat_euclidean, &g, false);
        let dist_standard_euclidean = erp_standard(&calc_standard_euclidean, &g, false);
        let dist_compat_spherical = erp_compat_traj_dist(&calc_compat_spherical, &g, false);
        let dist_standard_spherical = erp_standard(&calc_standard_spherical, &g, false);

        println!(
            "ERP Euclidean (compat): {}, (standard): {}",
            dist_compat_euclidean, dist_standard_euclidean
        );
        println!(
            "ERP Spherical (compat): {}, (standard): {}",
            dist_compat_spherical, dist_standard_spherical
        );

        // The compat version (with bug) should give different results
        assert!(dist_compat_euclidean != dist_standard_euclidean);
        assert!(dist_compat_spherical != dist_standard_spherical);
    }

    #[test]
    fn test_erp_consistency_between_modes_standard() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];
        let g = [0.0, 0.0];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let dist_optimized = erp_standard(&calculator, &g, false);
        let dist_full = erp_standard(&calculator, &g, true);

        // Both modes should produce the same result
        assert!((dist_optimized.distance - dist_full.distance).abs() < 1e-10);
    }

    #[test]
    fn test_erp_standard_rolling_boundary_path() {
        // Regression test: the rolling implementation must accumulate the
        // column-0 boundary value BEFORE assigning it to curr_row[0].
        // The optimal path here runs along the column-0 boundary, so a lagged
        // initialization silently returned 0.0 instead of the true distance.
        let t0: Vec<[f64; 2]> = vec![[0.0, 5.0], [10.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[10.0, 0.0]];
        let g = [0.0, 0.0];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let dist_optimized = erp_standard(&calculator, &g, false);
        let dist_full = erp_standard(&calculator, &g, true);

        assert!(
            (dist_optimized.distance - dist_full.distance).abs() < 1e-10,
            "rolling {} != full {}",
            dist_optimized.distance,
            dist_full.distance
        );
        assert!(
            (dist_optimized.distance - 5.0).abs() < 1e-10,
            "expected paper-faithful ERP distance 5.0, got {}",
            dist_optimized.distance
        );
    }

    #[test]
    fn test_erp_consistency_between_modes_compat() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];
        let g = [0.0, 0.0];

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let dist_optimized = erp_compat_traj_dist(&calculator, &g, false);
        let dist_full = erp_compat_traj_dist(&calculator, &g, true);

        // Both modes should produce the same result
        assert!((dist_optimized.distance - dist_full.distance).abs() < 1e-10);
    }

    #[test]
    fn test_erp_with_precomputed_distances() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let g = [0.0, 0.0];

        let distance_matrix =
            crate::distance::utils::precompute_distance_matrix(&t0, &t1, DistanceType::Euclidean);

        let gt0_dist: Vec<f64> = t0
            .iter()
            .map(|p| DistanceType::Euclidean.distance(&g, p))
            .collect();
        let gt1_dist: Vec<f64> = t1
            .iter()
            .map(|p| DistanceType::Euclidean.distance(&g, p))
            .collect();

        let calculator = crate::distance::base::PrecomputedDistanceCalculator::new(
            &distance_matrix,
            t0.len(),
            t1.len(),
        );

        let result = erp_standard_with_distances(&calculator, &gt0_dist, &gt1_dist, false);

        println!(
            "ERP distance with precomputed distances: {}",
            result.distance
        );

        assert!(result.distance >= 0.0);
    }

    #[test]
    fn test_erp_public_entries_delegate_to_shared_kernel() {
        // The `g`-taking public entry points must be thin wrappers: they derive
        // gt0/gt1 from the calculator and delegate to the shared kernels. Lock
        // bit equality across the delegation for both variants, both distance
        // types, and both matrix modes.

        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]];
        let g = [0.25, -0.5];

        for dist_type in [DistanceType::Euclidean, DistanceType::Spherical] {
            let calculator = TrajectoryCalculator::new(&t0, &t1, dist_type);
            let gt0: Vec<f64> = (0..t0.len()).map(|i| calculator.first_gap(&g, i)).collect();
            let gt1: Vec<f64> = (0..t1.len())
                .map(|j| calculator.second_gap(&g, j))
                .collect();

            for use_full_matrix in [false, true] {
                let via_g = erp_standard(&calculator, &g, use_full_matrix);
                let via_kernel =
                    erp_standard_with_distances(&calculator, &gt0, &gt1, use_full_matrix);
                assert_eq!(via_g.distance.to_bits(), via_kernel.distance.to_bits());
                assert_eq!(via_g.matrix, via_kernel.matrix);

                let via_g_compat = erp_compat_traj_dist(&calculator, &g, use_full_matrix);
                let via_kernel_compat =
                    erp_compat_traj_dist_with_distances(&calculator, &gt0, &gt1, use_full_matrix);
                assert_eq!(
                    via_g_compat.distance.to_bits(),
                    via_kernel_compat.distance.to_bits()
                );
                assert_eq!(via_g_compat.matrix, via_kernel_compat.matrix);
            }
        }
    }
}
