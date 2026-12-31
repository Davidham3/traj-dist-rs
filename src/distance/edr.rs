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
//!   points costs one edit each) and the raw edit count is returned. Planar
//!   coordinates match when both axis differences are `<= eps` (Definition 1).
//!   Spherical coordinates compare Haversine metres, and matrix inputs compare
//!   the supplied scalar costs, inclusively.
//! - [`edr_compat_traj_dist`]: bug-for-bug compatible with the original
//!   traj-dist library: the first row and column are initialized to 0
//!   (skipping leading points is free), points match with strict scalar `<`,
//!   and the edit count is normalized by `max(n, m)`.
//!
//! ## Complexity
//!
//! - Time complexity: O(n*m) where n and m are the lengths of the two trajectories
//! - Space complexity:
//!   - O(n*m) when using full matrix (use_full_matrix=true)
//!   - O(m) for the rolling DP rows when using the optimized two-row matrix
//!     (use_full_matrix=false, default), where m is the second trajectory length
//!   - Total auxiliary space in rolling mode is O(n+m) when spherical
//!     trajectory caches (or other per-trajectory precomputation) are active

use crate::distance::base::DistanceCalculator;
use crate::distance::distance_type::DistanceType;
use crate::distance::scratch::{Scratch, f64_rows_pair, trajectory_calculator};
use crate::traits::{AsCoord, CoordSequence};

/// Matching, boundary, and output convention of the EDR dynamic program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Convention {
    /// traj-dist compatible: first row and column are all 0, so skipping
    /// leading points of a trajectory is free.
    Zero,
    /// Paper Definition 2 base case: `pi[i][0] = i`, `pi[0][j] = j`.
    Index,
}

impl Convention {
    #[inline]
    fn subcost(self, calculator: &impl DistanceCalculator, i: usize, j: usize, eps: f64) -> f64 {
        let matched = match self {
            Self::Index => calculator.edr_match(i, j, eps),
            Self::Zero => calculator.dis_between(i, j) < eps,
        };
        if matched { 0.0 } else { 1.0 }
    }

    fn distance(self, raw: f64, n: usize, m: usize) -> f64 {
        match self {
            Self::Index => raw,
            Self::Zero => raw / n.max(m) as f64,
        }
    }
}

/// Shared EDR dynamic program behind the two public conventions.
// The DP addresses the flat row-major matrix via row offsets, so iterator
// rewriting of the column loop would be less readable than the index loop.
#[allow(clippy::needless_range_loop)]
fn edr_dp<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
    base: Convention,
) -> crate::distance::DpResult {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    if use_full_matrix {
        let width = n1 + 1;
        let mut c = vec![0.0; (n0 + 1) * width];
        if base == Convention::Index {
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
                let subcost = base.subcost(calculator, i - 1, j - 1, eps);

                // 1. Insert: c[i][j-1] + 1
                // 2. Delete: c[i-1][j] + 1
                // 3. Match/Substitute: c[i-1][j-1] + subcost
                let insert_cost: f64 = c[row_offset + (j - 1)] + 1.0;
                let delete_cost: f64 = c[prev_row_offset + j] + 1.0;
                let match_cost: f64 = c[prev_row_offset + (j - 1)] + subcost;

                c[row_offset + j] = insert_cost.min(delete_cost).min(match_cost);
            }
        }

        let distance = base.distance(c[n0 * width + n1], n0, n1);
        crate::distance::DpResult::with_matrix(distance, c)
    } else {
        // Optimized version: use only 2 rows
        let mut prev_row = vec![0.0; n1 + 1];
        let mut curr_row = vec![0.0; n1 + 1];
        crate::distance::DpResult::new(edr_rolling_core(
            calculator,
            eps,
            base,
            &mut prev_row,
            &mut curr_row,
        ))
    }
}

fn edr_rolling_core<'a, D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    base: Convention,
    mut prev_row: &'a mut [f64],
    mut curr_row: &'a mut [f64],
) -> f64 {
    let n0 = calculator.len_seq1();
    let n1 = calculator.len_seq2();

    if base == Convention::Index {
        for (j, slot) in prev_row.iter_mut().enumerate() {
            *slot = j as f64;
        }
    } else {
        prev_row.fill(0.0);
    }
    curr_row.fill(0.0);

    for i in 1..=n0 {
        curr_row[0] = if base == Convention::Index {
            i as f64
        } else {
            0.0
        };
        for j in 1..=n1 {
            let subcost = base.subcost(calculator, i - 1, j - 1, eps);

            let insert_cost: f64 = curr_row[j - 1] + 1.0;
            let delete_cost: f64 = prev_row[j] + 1.0;
            let match_cost: f64 = prev_row[j - 1] + subcost;

            curr_row[j] = insert_cost.min(delete_cost).min(match_cost);
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    base.distance(prev_row[n1], n0, n1)
}

fn edr_dp_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    eps: f64,
    base: Convention,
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
    let width = calculator.len_seq2() + 1;
    let (prev_row, curr_row) = f64_rows_pair(dp_rows, width);
    crate::distance::DpResult::new(edr_rolling_core(&calculator, eps, base, prev_row, curr_row))
}

pub(crate) fn edr_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    eps: f64,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    edr_dp_with_scratch(traj1, traj2, distance_type, eps, Convention::Index, scratch)
}

pub(crate) fn edr_compat_traj_dist_with_scratch<T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    eps: f64,
    scratch: &mut Scratch,
) -> crate::distance::DpResult
where
    T::Coord: AsCoord,
{
    edr_dp_with_scratch(traj1, traj2, distance_type, eps, Convention::Zero, scratch)
}

pub(crate) fn edr<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    edr_dp(calculator, eps, use_full_matrix, Convention::Index)
}

pub(crate) fn edr_compat_traj_dist<D: DistanceCalculator>(
    calculator: &D,
    eps: f64,
    use_full_matrix: bool,
) -> crate::distance::DpResult {
    edr_dp(calculator, eps, use_full_matrix, Convention::Zero)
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
        // point of t0 costs one deletion.
        // (traj-dist's zero initialization made this free: 0.0.)
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let t1: Vec<[f64; 2]> = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);

        let full = edr(&calculator, 0.5, true);
        let rolling = edr(&calculator, 0.5, false);
        assert_eq!(full.distance, 1.0);
        assert_eq!(rolling.distance, 1.0);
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
        assert_eq!(result.distance, 2.0);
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
    fn test_edr_spherical_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let eps = 100.0;

        let calculator = TrajectoryCalculator::new(&t0, &t1, DistanceType::Spherical);
        let result = edr(&calculator, eps, false);
        println!("EDR Spherical distance: {}", result.distance);
        assert_eq!(result.distance, 2.0);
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

        assert_eq!(euclidean_result.distance, 0.0);
        assert_eq!(spherical_result.distance, 2.0);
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

        assert_eq!(result.distance, 2.0);
    }
}
