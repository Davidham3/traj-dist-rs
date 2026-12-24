//! # EDR (Edit Distance on Real sequence) Algorithm
//!
//! This module implements the Edit Distance on Real sequence algorithm for comparing trajectories.
//! EDR is a distance measure that allows for gaps in the matching and uses a threshold to determine
//! if two points match. It's particularly useful for comparing trajectories with different lengths
//! or with temporal shifts.
//!
//! ## Algorithm Description
//!
//! EDR measures the number of edit operations (insertions, deletions, substitutions)
//! needed to transform one trajectory into another, where two points are considered
//! matching if their distance is within a given threshold (epsilon).
//!
//! This module provides two conventions (mirroring the `erp_standard` /
//! `erp_compat_traj_dist` precedent):
//!
//! - [`edr`]: paper-faithful EDR (Chen et al., SIGMOD 2005, Definition 2).
//!   The DP base case is `pi[i][0] = i`, `pi[0][j] = j` (dropping leading
//!   points costs one edit each), points match when `dist <= eps`, and the
//!   raw edit count is normalized by `max(n, m)`.
//! - [`edr_compat_traj_dist`]: bug-for-bug compatible with the original
//!   traj-dist library: the first row and column are initialized to 0
//!   (skipping leading points is free) and points match with strict `<`.
//!   Values may be smaller than the paper-faithful EDR.
//!
//! ## Complexity
//!
//! - Time complexity: O(n*m) where n and m are the lengths of the two trajectories
//! - Space complexity:
//!   - O(n*m) when using full matrix (use_full_matrix=true)
//!   - O(min(n,m)) when using optimized 2-row matrix (use_full_matrix=false, default)

use crate::distance::base::DistanceCalculator;
use crate::distance::distance_type::DistanceType;
use crate::distance::scratch::{Scratch, f64_rows_pair, trajectory_calculator};
use crate::traits::{AsCoord, CoordSequence};

/// Base-case convention of the EDR dynamic program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaseInit {
    /// traj-dist compatible: first row and column are all 0, so skipping
    /// leading points of a trajectory is free.
    Zero,
    /// Paper Definition 2 base case: `pi[i][0] = i`, `pi[0][j] = j`.
    Index,
}

/// Shared EDR dynamic program behind the two public conventions.
///
/// * `base` - boundary initialization convention (see [`BaseInit`]).
/// * `match_lte` - match predicate: `dist <= eps` (paper Definition 1)
///   or `dist < eps` (traj-dist compatible).
// The DP addresses the flat row-major matrix via row offsets, so iterator
// rewriting of the column loop would be less readable than the index loop.
#[allow(clippy::needless_range_loop)]
fn edr_dp<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
    base: BaseInit,
    match_lte: bool,
) -> crate::distance::DpResult {
    if let Some(v) = crate::distance::base::dp_degenerate_guard(calculator, 1.0) {
        return v;
    }
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    let max_len = n0.max(n1);
    let subcost = |dist: f64| -> f64 {
        let matched = if match_lte { dist <= eps } else { dist < eps };
        if matched { 0.0 } else { 1.0 }
    };

    if use_full_matrix {
        let width = n1 + 1;
        let mut c = vec![0.0; (n0 + 1) * width];
        if base == BaseInit::Index {
            for i in 1..=n0 {
                c[i * width] = i as f64;
            }
            for j in 1..=n1 {
                c[j] = j as f64;
            }
        }

        for i in 1..=n0 {
            let row_offset = i * width;
            let prev_row_offset = (i - 1) * width;

            for j in 1..=n1 {
                let dist = calculator.dis_between(i - 1, j - 1);
                let subcost = subcost(dist);

                // 1. Insert: c[i][j-1] + 1
                // 2. Delete: c[i-1][j] + 1
                // 3. Match/Substitute: c[i-1][j-1] + subcost
                let insert_cost: f64 = c[row_offset + (j - 1)] + 1.0;
                let delete_cost: f64 = c[prev_row_offset + j] + 1.0;
                let match_cost: f64 = c[prev_row_offset + (j - 1)] + subcost;

                c[row_offset + j] = insert_cost.min(delete_cost).min(match_cost);
            }
        }

        let distance = c[n0 * width + n1] / max_len as f64;
        crate::distance::DpResult::with_matrix(distance, c)
    } else {
        // Optimized version: use only 2 rows
        let mut prev_row = vec![0.0; n1 + 1];
        let mut curr_row = vec![0.0; n1 + 1];
        crate::distance::DpResult::new(edr_rolling_core(
            calculator,
            eps,
            base,
            match_lte,
            &mut prev_row,
            &mut curr_row,
        ))
    }
}

fn edr_rolling_core<'a, D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    base: BaseInit,
    match_lte: bool,
    mut prev_row: &'a mut [f64],
    mut curr_row: &'a mut [f64],
) -> f64 {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();
    let max_len = n0.max(n1);
    let subcost = |dist: f64| -> f64 {
        let matched = if match_lte { dist <= eps } else { dist < eps };
        if matched { 0.0 } else { 1.0 }
    };

    if base == BaseInit::Index {
        for (j, slot) in prev_row.iter_mut().enumerate() {
            *slot = j as f64;
        }
    } else {
        prev_row.fill(0.0);
    }
    curr_row.fill(0.0);

    for i in 1..=n0 {
        curr_row[0] = if base == BaseInit::Index {
            i as f64
        } else {
            0.0
        };
        for j in 1..=n1 {
            let dist = calculator.dis_between(i - 1, j - 1);
            let subcost = subcost(dist);

            let insert_cost: f64 = curr_row[j - 1] + 1.0;
            let delete_cost: f64 = prev_row[j] + 1.0;
            let match_cost: f64 = prev_row[j - 1] + subcost;

            curr_row[j] = insert_cost.min(delete_cost).min(match_cost);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    prev_row[n1] / max_len as f64
}

fn edr_dp_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    eps: f64,
    base: BaseInit,
    match_lte: bool,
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
    if let Some(v) = crate::distance::base::dp_degenerate_guard(&calculator, 1.0) {
        return v;
    }
    let width = calculator.len_seq2() + 1;
    let (prev_row, curr_row) = f64_rows_pair(dp_rows, width);
    crate::distance::DpResult::new(edr_rolling_core(
        &calculator,
        eps,
        base,
        match_lte,
        prev_row,
        curr_row,
    ))
}

pub(crate) fn edr_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    eps: f64,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    edr_dp_with_scratch(
        traj1,
        traj2,
        distance_type,
        eps,
        BaseInit::Index,
        true,
        scratch,
    )
}

pub(crate) fn edr_compat_traj_dist_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    eps: f64,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    edr_dp_with_scratch(
        traj1,
        traj2,
        distance_type,
        eps,
        BaseInit::Zero,
        false,
        scratch,
    )
}

/// Paper-faithful EDR (Edit Distance on Real sequence) distance
///
/// Implements Chen et al. (SIGMOD 2005, Definition 2): the DP base case is
/// `pi[i][0] = i`, `pi[0][j] = j`, two points match when their distance is
/// `<= eps`, and the raw edit count is normalized by `max(n, m)`.
///
/// Note: the original traj-dist library uses a different convention
/// (zero-initialized boundaries and strict `<` matching), which makes
/// skipping leading points free and can return smaller values. Use
/// [`edr_compat_traj_dist`] to reproduce that behavior exactly.
///
/// # Arguments:
///
/// * `calculator` - A distance calculator that implements the `DistanceCalculator` trait
/// * `eps` - The distance threshold for considering two points as matching
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///   if false (default), return None for the matrix to save space
///
/// # Returns
///
/// Returns a `DpResult` containing the EDR distance (value between 0 and 1) and optionally the full DP matrix.
/// If either trajectory is empty, returns `DpResult` with 1.0 as distance and `None` as matrix.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::edr::edr;
/// use traj_dist_rs::distance::base::{DistanceCalculator, TrajectoryCalculator};
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let traj2 = vec![[0.0, 0.1], [1.0, 1.1]];
///
/// let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
/// let result = edr(&calculator, 0.5, false);
/// println!("EDR distance: {}", result.distance);
/// ```
pub fn edr<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    edr_dp(calculator, eps, use_full_matrix, BaseInit::Index, true)
}

/// traj-dist compatible EDR distance (zero-initialized boundary, strict `<`)
///
/// Bug-for-bug compatible with the original traj-dist implementation: the
/// first row and column of the DP matrix are initialized to 0 (so dropping
/// leading points costs nothing) and two points match only when their
/// distance is strictly less than `eps`. Values may be smaller than the
/// paper-faithful [`edr`].
///
/// # Arguments
///
/// * `calculator` - A distance calculator that implements the `DistanceCalculator` trait
/// * `eps` - The distance threshold for considering two points as matching
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///   if false (default), return None for the matrix to save space
///
/// # Returns
///
/// Returns a `DpResult` containing the EDR distance (value between 0 and 1) and optionally the full DP matrix.
/// If either trajectory is empty, returns `DpResult` with 1.0 as distance and `None` as matrix.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::edr::edr_compat_traj_dist;
/// use traj_dist_rs::distance::base::{DistanceCalculator, TrajectoryCalculator};
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0]];
/// let traj2 = vec![[10.0, 0.0], [11.0, 0.0]];
///
/// let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
/// let result = edr_compat_traj_dist(&calculator, 0.5, false);
/// println!("compat EDR distance (leading point is free): {}", result.distance);
/// ```
pub fn edr_compat_traj_dist<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    edr_dp(calculator, eps, use_full_matrix, BaseInit::Zero, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::base::TrajectoryCalculator;
    use crate::distance::distance_type::DistanceType;

    // ---- P2: dual-convention tests ----

    #[test]
    fn test_edr_paper_prefix_counts_prefix_removal() {
        // Definition 2 base case (pi[i][0]=i, pi[0][j]=j): dropping the leading
        // point of t0 costs one substitution -> raw 1, normalized 1/4 = 0.25.
        // (traj-dist's zero initialization made this free: 0.0.)
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let full = edr(&calculator, 0.5, true);
        let rolling = edr(&calculator, 0.5, false);
        assert!(
            (full.distance - 0.25).abs() < 1e-12,
            "paper EDR (full) = {}, expected 0.25",
            full.distance
        );
        assert!(
            (rolling.distance - 0.25).abs() < 1e-12,
            "paper EDR (rolling) = {}, expected 0.25",
            rolling.distance
        );
    }

    #[test]
    fn test_edr_compat_prefix_is_free() {
        // The compat variant must keep the legacy traj-dist behavior bit-exact.
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let full = edr_compat_traj_dist(&calculator, 0.5, true);
        let rolling = edr_compat_traj_dist(&calculator, 0.5, false);
        assert_eq!(full.distance, 0.0);
        assert_eq!(rolling.distance, 0.0);
    }

    #[test]
    fn test_edr_paper_boundary_uses_lte() {
        // Deliberate divergence at dist == eps: paper Definition 1 matches with
        // "<=", the compat (traj-dist) variant uses strict "<".
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [2.0, 0.0]];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        // Paper: point pair (1,0)-(2,0) is exactly eps apart -> match -> 0/2 = 0
        let paper = edr(&calculator, 1.0, false);
        assert!(
            (paper.distance - 0.0).abs() < 1e-12,
            "paper EDR at boundary = {}, expected 0.0 (<= matches)",
            paper.distance
        );
        // Compat: strict "<" rejects the boundary match -> one substitution -> 1/2
        let compat = edr_compat_traj_dist(&calculator, 1.0, false);
        assert!(
            (compat.distance - 0.5).abs() < 1e-12,
            "compat EDR at boundary = {}, expected 0.5 (strict < rejects)",
            compat.distance
        );
    }

    #[test]
    fn test_edr_paper_modes_consistent() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let rolling = edr(&calculator, 1.0, false);
        let full = edr(&calculator, 1.0, true);
        assert!((rolling.distance - full.distance).abs() < 1e-10);
        assert!(rolling.matrix.is_none());
        assert!(full.matrix.is_some());
    }

    #[test]
    fn test_edr_paper_empty_returns_one() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result = edr(&calculator, 1.0, false);
        assert_eq!(result.distance, 1.0);
    }

    #[test]
    fn test_edr_paper_identical_is_zero_and_symmetric() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [3.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.5], [1.0, 1.5], [3.0, 1.5]];
        let calc = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let rev = TrajectoryCalculator::new(&t1, &t0, DistanceType::Euclidean);
        let ab = edr(&calc, 1.0, false);
        let ba = edr(&rev, 1.0, false);
        assert!((ab.distance - ba.distance).abs() < 1e-12);

        let same = TrajectoryCalculator::new(&t0, &t0, DistanceType::Euclidean);
        assert!(edr(&same, 1e-6, false).distance < 1e-12);
    }

    #[test]
    fn test_edr_euclidean_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let eps = 0.5;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result = edr(&calculator, eps, false);
        println!("EDR Euclidean distance: {}", result.distance);
        assert!(result.distance >= 0.0 && result.distance <= 1.0);
    }

    #[test]
    fn test_edr_euclidean_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let eps = 1e-6;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result = edr(&calculator, eps, false);
        println!(
            "EDR Euclidean distance for identical trajectories: {}",
            result.distance
        );
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn test_edr_euclidean_eps_effect() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.1], [1.0, 1.1]];

        let calc_small = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let calc_large = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        // Small eps: points don't match, distance is larger
        let result_small = edr(&calc_small, 0.05, false);

        // Large eps: points match, distance is smaller
        let result_large = edr(&calc_large, 1000.0, false);

        assert!(result_large.distance <= result_small.distance);
    }

    #[test]
    fn test_edr_euclidean_empty() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![];
        let eps = 1.0;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result = edr(&calculator, eps, false);
        println!(
            "EDR Euclidean distance for empty trajectory: {}",
            result.distance
        );
        assert_eq!(result.distance, 1.0);
    }

    #[test]
    fn test_edr_spherical_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let eps = 100.0;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let result = edr(&calculator, eps, false);
        println!("EDR Spherical distance: {}", result.distance);
        assert!(result.distance >= 0.0 && result.distance <= 1.0);
    }

    #[test]
    fn test_edr_spherical_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let eps = 1e-6;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let result = edr(&calculator, eps, false);
        println!(
            "EDR Spherical distance for identical trajectories: {}",
            result.distance
        );
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn test_edr_spherical_eps_effect() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.1], [1.0, 1.1]];

        let calc_small = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let calc_large = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);

        // Small eps: points don't match, distance is larger
        let result_small = edr(&calc_small, 10.0, false);

        // Large eps: points match, distance is smaller
        let result_large = edr(&calc_large, 100000.0, false);

        assert!(result_large.distance <= result_small.distance);
    }

    #[test]
    fn test_edr_with_both_distance_types() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let eps = 100.0;

        let euclidean_calc = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let spherical_calc = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);

        let euclidean_result = edr(&euclidean_calc, eps, false);
        let spherical_result = edr(&spherical_calc, eps, false);

        assert!(euclidean_result.distance >= 0.0 && euclidean_result.distance <= 1.0);
        assert!(spherical_result.distance >= 0.0 && spherical_result.distance <= 1.0);
    }

    #[test]
    fn test_edr_consistency_between_modes() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];
        let eps = 1.0;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
        let result_optimized = edr(&calculator, eps, false);
        let result_full = edr(&calculator, eps, true);

        // Both modes should produce the same distance
        assert!((result_optimized.distance - result_full.distance).abs() < 1e-10);

        // Optimized mode should not return matrix
        assert!(result_optimized.matrix.is_none());

        // Full mode should return matrix
        assert!(result_full.matrix.is_some());
    }

    #[test]
    fn test_edr_with_precomputed_distances() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let distance_matrix =
            crate::distance::utils::precompute_distance_matrix(&t0, &t1, DistanceType::Euclidean);

        let calculator = crate::distance::base::PrecomputedDistanceCalculator::new(
            &distance_matrix,
            t0.len(),
            t1.len(),
        );

        let result = edr(&calculator, 0.5, false);

        println!(
            "EDR distance with precomputed distances: {}",
            result.distance
        );

        assert!(result.distance >= 0.0 && result.distance <= 1.0);
    }
}
