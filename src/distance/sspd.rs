//! # SSPD (Symmetric Segment-Path Distance) Algorithm
//!
//! This module implements the Symmetric Segment-Path Distance algorithm for comparing trajectories.
//! SSPD measures the distance between two trajectories by computing the average distance from
//! each point in one trajectory to the other trajectory, and then symmetrizing the result.
//!
//! ## Algorithm Description
//!
//! The SSPD algorithm works as follows:
//! 1. For each point in trajectory A, compute its distance to trajectory B
//! 2. For each point in trajectory B, compute its distance to trajectory A
//! 3. Average these distances to get the symmetric distance
//!
//! For both Euclidean and Spherical distances, this is the mean of the two
//! directional distances, consistent with the original SSPD definition.
//!
//! ## Complexity
//!
//! The time complexity is O(n*m) where n and m are the lengths of the two trajectories.

use crate::distance::distance_type::DistanceType;
use crate::distance::euclidean::point_to_trajectory_simple;
use crate::distance::spherical::{
    SphericalTrajectoryCache, great_circle_distance_cached, point_to_path_cached,
};
use crate::traits::{AsCoord, CoordSequence};

/// One-way segment-path distance between two trajectories.
///
/// **The direction depends on `dist_type`, and it is not the same for both
/// distance types:**
///
/// * `Euclidean`: mean over the points of `t1` of each point's distance to the
///   segments of `t2`, i.e. `t1 -> t2`.
/// * `Spherical`: mean over the points of `t2` of each point's distance to the
///   segments of `t1`, i.e. `t2 -> t1` — the mirror image, matching the
///   reference implementation's `_g_spd`.
///
/// `sspd` is unaffected by this: it averages both directions, so the swap
/// cancels and `sspd` stays symmetric. The asymmetry matters only if this
/// function is ever exported or reused for one-way work (a one-way distance is
/// on the roadmap as SOWD), which is why it is spelled out here rather than
/// left to the name.
///
/// # Arguments
///
/// * `t1` - first trajectory (the source for Euclidean, the target for Spherical)
/// * `t2` - second trajectory (the target for Euclidean, the source for Spherical)
/// * `dist_type` - The type of distance to use (Euclidean or Spherical)
///
/// # Type Parameters
///
/// * `T` - A type that implements the `CoordSequence` trait
///
/// # Returns
///
/// Returns the mean segment-path distance in the direction named above
/// (`t1 -> t2` for Euclidean, `t2 -> t1` for Spherical), or `f64::MAX` when the
/// inputs have no usable segment on the required side: Euclidean needs at least
/// one point in `t1` and a segment in `t2`, Spherical the mirror image.
fn spd<T: CoordSequence>(t1: &T, t2: &T, dist_type: DistanceType) -> f64
where
    T::Coord: AsCoord,
{
    let l_t1 = t1.len();
    let l_t2 = t2.len();

    if (dist_type == DistanceType::Euclidean && (l_t1 == 0 || l_t2 < 2))
        || (dist_type == DistanceType::Spherical && (l_t1 < 2 || l_t2 == 0))
    {
        return f64::MAX;
    }

    let mut sum = 0.0;

    match dist_type {
        DistanceType::Euclidean => {
            for i in 0..l_t1 {
                let point = t1.get(i);
                sum += point_to_trajectory_simple(t2, &point);
            }
        }
        DistanceType::Spherical => {
            // Use cached spherical distance for better performance
            let cache1 = SphericalTrajectoryCache::from_trajectory(t1);
            let cache2 = SphericalTrajectoryCache::from_trajectory(t2);

            for j in 0..l_t2 {
                let mut dist_j0 = f64::MAX;

                for i in 0..(l_t1 - 1) {
                    // Precompute distances needed for point_to_path
                    let d_ij = great_circle_distance_cached(&cache1, i, &cache2, j);
                    let d_i1j = great_circle_distance_cached(&cache1, i + 1, &cache2, j);
                    let d_i_i1 = great_circle_distance_cached(&cache1, i, &cache1, i + 1);

                    let dist = point_to_path_cached(
                        &cache1,
                        i,
                        &cache1,
                        i + 1,
                        &cache2,
                        j,
                        d_ij,
                        d_i1j,
                        d_i_i1,
                    );
                    dist_j0 = dist_j0.min(dist);
                }

                sum += dist_j0;
            }
        }
    }

    sum / if dist_type == DistanceType::Euclidean {
        l_t1
    } else {
        l_t2
    } as f64
}

/// SSPD (Symmetric Segmented Path Distance) between two trajectories using specified distance type
///
/// Computes the symmetric segment-path distance between two trajectories using the specified
/// distance type (Euclidean or Spherical). This is the main function for SSPD computation.
///
/// # Arguments
///
/// * `t1` - The first trajectory to compare
/// * `t2` - The second trajectory to compare
/// * `dist_type` - The type of distance to use (Euclidean or Spherical)
///
/// # Type Parameters
///
/// * `T` - A type that implements the `CoordSequence` trait
///
/// # Returns
///
/// Returns the SSPD distance between the two trajectories, or `f64::MAX` if either trajectory is empty
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::sspd::sspd;
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];
///
/// let distance = sspd(&traj1, &traj2, DistanceType::Euclidean);
/// println!("SSPD distance: {}", distance);
/// ```
pub fn sspd<T: CoordSequence>(t1: &T, t2: &T, dist_type: DistanceType) -> f64
where
    T::Coord: AsCoord,
{
    let l_t1 = t1.len();
    let l_t2 = t2.len();

    // Uniform degenerate-input policy: NaN coordinates -> NaN, infinite
    // coordinates -> INFINITY, before the MAX-sentinels and the directional
    // means (averaging a directional f64::MAX with a finite one-sided value
    // would otherwise leak f64::MAX/2 or INFINITY).
    if let Some(v) = crate::distance::base::nonfinite_value(t1)
        .merge(crate::distance::base::nonfinite_value(t2))
        .short_circuit()
    {
        return v;
    }

    // SSPD is a segment-path statistic: without at least one segment on each
    // side it is undefined. Short-circuit with the exact sentinel BEFORE the
    // directional means: averaging a directional f64::MAX with a finite
    // one-sided value would otherwise leak f64::MAX/2 or INFINITY.
    if l_t1 < 2 || l_t2 < 2 {
        return f64::MAX;
    }

    match dist_type {
        DistanceType::Euclidean => {
            // Compute symmetric distance
            let spd1 = spd(t1, t2, dist_type);
            let spd2 = spd(t2, t1, dist_type);

            (spd1 + spd2) / 2.0
        }
        DistanceType::Spherical => {
            // Compute symmetric distance as the mean of the two directional
            // distances, consistently with the Euclidean branch and the
            // original SSPD definition.
            // Note: the original traj-dist library returned the sum here
            // (a known bug, see upstream PR bguillouet/traj-dist#23); we
            // intentionally diverge from that behavior.
            let dist1 = spd(t1, t2, dist_type);
            let dist2 = spd(t2, t1, dist_type);

            (dist1 + dist2) / 2.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sspd_euclidean_simple() {
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let dist = sspd(&t1, &t2, DistanceType::Euclidean);
        println!("SSPD Euclidean distance: {}", dist);
        assert!(dist > 0.0);
    }

    #[test]
    fn test_sspd_euclidean_identical() {
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t2: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

        let dist = sspd(&t1, &t2, DistanceType::Euclidean);
        println!(
            "SSPD Euclidean distance for identical trajectories: {}",
            dist
        );
        assert!(dist < 1e-6);
    }

    #[test]
    fn test_sspd_spherical_simple() {
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let dist = sspd(&t1, &t2, DistanceType::Spherical);
        println!("SSPD Spherical distance: {}", dist);
        assert!(dist > 0.0);
    }

    #[test]
    fn test_sspd_spherical_is_mean_of_directional_spd() {
        // Regression test: spherical SSPD must be the mean (not the sum) of
        // the two directional spd values, matching the Euclidean branch and
        // the original SSPD definition.
        let t1: Vec<[f64; 2]> = vec![[116.0, 39.0], [116.5, 39.5], [117.0, 40.0]];
        let t2: Vec<[f64; 2]> = vec![[116.2, 39.3], [116.7, 39.8]];

        let spd12 = spd(&t1, &t2, DistanceType::Spherical);
        let spd21 = spd(&t2, &t1, DistanceType::Spherical);
        let dist = sspd(&t1, &t2, DistanceType::Spherical);

        assert!((dist - (spd12 + spd21) / 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_sspd_with_both_distance_types() {
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let euclidean_dist = sspd(&t1, &t2, DistanceType::Euclidean);
        let spherical_dist = sspd(&t1, &t2, DistanceType::Spherical);

        assert!(euclidean_dist > 0.0);
        assert!(spherical_dist > 0.0);
    }

    /// `spd` runs the *opposite* direction for each distance type: the mean over
    /// `t1`'s points to `t2`'s segments for Euclidean, the mean over `t2`'s
    /// points to `t1`'s segments for Spherical. `sspd` averages both, so nothing
    /// user-visible depends on this today; the test pins the semantics so the
    /// direction cannot drift again, and so that a future export of a one-way
    /// distance starts from a stated convention.
    #[test]
    fn test_spd_direction_per_distance_type() {
        use crate::distance::euclidean::point_to_trajectory_simple;
        use crate::distance::spherical::point_to_path_simple;

        // Deliberately asymmetric: 2 points vs 4 points, non-collinear.
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0]];
        let t2: Vec<[f64; 2]> = vec![[0.0, 3.0], [3.0, 3.0], [7.0, 3.0], [10.0, 1.0]];

        // Independent reference for each direction, computed straight from the
        // per-point-to-path helpers rather than from `spd` itself.
        let t1_to_t2_eucl = t1
            .iter()
            .map(|p| point_to_trajectory_simple(&t2, p))
            .sum::<f64>()
            / t1.len() as f64;
        let t2_to_t1_sph = t2
            .iter()
            .map(|p3| {
                (0..t1.len() - 1)
                    .map(|i| point_to_path_simple(&t1[i], &t1[i + 1], p3))
                    .fold(f64::INFINITY, f64::min)
            })
            .sum::<f64>()
            / t2.len() as f64;

        let spd_eucl = spd(&t1, &t2, DistanceType::Euclidean);
        let spd_sph = spd(&t1, &t2, DistanceType::Spherical);

        assert!(
            (spd_eucl - t1_to_t2_eucl).abs() <= 1e-9 * t1_to_t2_eucl.abs(),
            "Euclidean spd should be the t1 -> t2 mean: got {spd_eucl}, expected {t1_to_t2_eucl}"
        );
        // Spherical distances are metres on a sphere; compare loosely because
        // the cached path reuses precomputed radians.
        assert!(
            (spd_sph - t2_to_t1_sph).abs() <= 1e-6 * t2_to_t1_sph.abs().max(1.0),
            "Spherical spd should be the t2 -> t1 mean: got {spd_sph}, expected {t2_to_t1_sph}"
        );

        // And the two directions really do differ, so the assertion above is not
        // vacuous: swapping the arguments changes the answer for both types.
        assert!(
            (spd(&t2, &t1, DistanceType::Euclidean) - spd_eucl).abs() > 1e-9,
            "Euclidean spd did not distinguish direction"
        );
        assert!(
            (spd(&t2, &t1, DistanceType::Spherical) - spd_sph).abs() > 1e-6,
            "Spherical spd did not distinguish direction"
        );

        // sspd is still symmetric despite the per-type direction.
        let forward = sspd(&t1, &t2, DistanceType::Spherical);
        let backward = sspd(&t2, &t1, DistanceType::Spherical);
        assert!(
            (forward - backward).abs() <= 1e-9 * forward.max(1.0),
            "sspd must stay symmetric: {forward} vs {backward}"
        );
    }
}
