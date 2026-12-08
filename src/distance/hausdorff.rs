//! # Hausdorff Distance Algorithm
//!
//! This module implements the Hausdorff distance algorithm for comparing trajectories.
//! The Hausdorff distance measures how far two subsets of a metric space are from each other.
//! It is defined as the maximum of all distances from a point in one set to the closest point in the other set.
//!
//! ## Algorithm Description
//!
//! The Hausdorff distance between two sets A and B is calculated as:
//! H(A, B) = max(h(A, B), h(B, A))
//! where h(A, B) = max(min(d(a, b))) for all a in A, b in B
//!
//! ## Complexity
//!
//! The time complexity is O(n*m) where n and m are the lengths of the two trajectories.

use crate::distance::distance_type::DistanceType;
use crate::distance::euclidean::{euclidean_distance, point_to_trajectory};
use crate::distance::spherical::{
    SphericalTrajectoryCache, great_circle_distance_cached, point_to_path_cached,
};
use crate::traits::{AsCoord, CoordSequence};

/// Directed Hausdorff distance from trajectory t1 to trajectory t2 using specified distance type
///
/// This is a helper function that computes the one-way Hausdorff distance from trajectory t1 to t2.
/// It is used internally by the main `hausdorff` function to compute the symmetric distance.
///
/// # Arguments
///
/// * `t1` - The source trajectory
/// * `t2` - The target trajectory
/// * `mdist` - Precomputed pairwise distances between points in t1 and t2
/// * `t2_dist` - Precomputed distances between consecutive points in t2
/// * `dist_type` - The type of distance to use (Euclidean or Spherical)
///
/// # Type Parameters
///
/// * `T` - A type that implements the `CoordSequence` trait
///
/// # Returns
///
/// Returns the directed Hausdorff distance from t1 to t2
fn directed_hausdorff<T: CoordSequence>(
    t1: &T,
    t2: &T,
    mdist: &[f64],
    t2_dist: &[f64],
    dist_type: DistanceType,
) -> f64
where
    T::Coord: AsCoord,
{
    let l_t1 = t1.len();
    let l_t2 = t2.len();

    let mut dh: f64 = 0.0;
    for i1 in 0..l_t1 {
        let point = t1.get(i1);
        // Extract distances from point i1 to all points in t2
        let mdist_i1 = &mdist[i1 * l_t2..(i1 + 1) * l_t2];

        let dist = match dist_type {
            DistanceType::Euclidean => point_to_trajectory(&point, t2, mdist_i1, t2_dist, l_t2),
            DistanceType::Spherical => {
                unreachable!("Spherical distance should use directed_hausdorff_spherical_cached")
            }
        };
        dh = dh.max(dist);
    }
    dh
}

/// Directed Hausdorff distance for spherical geometry using cached values
///
/// Uses precomputed caches for optimal spherical distance performance.
///
/// NOTE on direction: this function computes `h(cache2 -> cache1)` — for each
/// point of `cache2` it takes the min distance over segments of `cache1`, then
/// the max. This mirrors the original traj-dist Cython `_g_directed_hausdorff`,
/// whose actual direction is the reverse of its docstring (and of the euclidean
/// directed function). The symmetric Hausdorff below takes `max(dh1, dh2)`, so
/// the reversed direction is invisible in the final result. If this function is
/// ever promoted to a public API, its direction must be labeled correctly.
///
/// A one-point target trajectory (`n0 == 1`) has no segment to measure against.
/// The euclidean branch handles that case in `point_to_trajectory` by returning
/// the real point-to-point distance; the same is done here with the great-circle
/// distance, so both distance types agree. Without it the segment loop below
/// never runs and every point degenerates to `f64::MAX`.
fn directed_hausdorff_spherical_cached(
    cache1: &SphericalTrajectoryCache,
    cache2: &SphericalTrajectoryCache,
    mdist: &[f64],
    t1_dist: &[f64],
) -> f64 {
    let n0 = cache1.len();
    let n1 = cache2.len();

    let mut dh: f64 = 0.0;
    for j in 0..n1 {
        let mut dist_j0 = f64::MAX;

        if n0 == 1 {
            // Single-point target: the real distance to that point
            // (`mdist` is laid out as `i * n1 + j`, so `mdist[j]` is the
            // distance from cache2[j] to cache1[0]).
            dist_j0 = mdist[j];
        } else {
            for i in 0..(n0 - 1) {
                let d_ij = mdist[i * n1 + j];
                let d_i1j = mdist[(i + 1) * n1 + j];
                let seg_len = t1_dist[i];

                let dist =
                    point_to_path_cached(cache1, i, cache1, i + 1, cache2, j, d_ij, d_i1j, seg_len);
                dist_j0 = dist_j0.min(dist);
            }
        }
        dh = dh.max(dist_j0);
    }
    dh
}

/// Hausdorff distance between two trajectories using specified distance type
///
/// Computes the Hausdorff distance between two trajectories using the specified
/// distance type (Euclidean or Spherical). The Hausdorff distance is defined as
/// the maximum of all distances from a point in one trajectory to the closest point in the other trajectory.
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
/// Returns the Hausdorff distance between the two trajectories, or `f64::MAX` if either trajectory is empty
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::hausdorff::hausdorff;
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];
///
/// let distance = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
/// println!("Hausdorff distance: {}", distance);
/// ```
pub fn hausdorff<T: CoordSequence>(t1: &T, t2: &T, dist_type: DistanceType) -> f64
where
    T::Coord: AsCoord,
{
    let l_t1 = t1.len();
    let l_t2 = t2.len();

    // Uniform degenerate-input policy: NaN coordinates -> NaN, infinite
    // coordinates -> INFINITY (max over non-finite pairwise distances).
    if let Some(v) = crate::distance::base::nonfinite_value(t1)
        .merge(crate::distance::base::nonfinite_value(t2))
        .short_circuit()
    {
        return v;
    }

    if l_t1 == 0 || l_t2 == 0 {
        return f64::MAX;
    }

    match dist_type {
        DistanceType::Euclidean => {
            // Compute pairwise distances
            let mdist = {
                let mut distances = vec![0.0; l_t1 * l_t2];
                for i in 0..l_t1 {
                    let coord1 = t1.get(i);
                    for j in 0..l_t2 {
                        let coord2 = t2.get(j);
                        distances[i * l_t2 + j] = euclidean_distance(&coord1, &coord2);
                    }
                }
                distances
            };

            // Compute distances between consecutive points
            let t1_dist = {
                let mut distances = Vec::with_capacity(l_t1.saturating_sub(1));
                for i in 0..(l_t1 - 1) {
                    distances.push(euclidean_distance(&t1.get(i), &t1.get(i + 1)));
                }
                distances
            };

            let t2_dist = {
                let mut distances = Vec::with_capacity(l_t2.saturating_sub(1));
                for i in 0..(l_t2 - 1) {
                    distances.push(euclidean_distance(&t2.get(i), &t2.get(i + 1)));
                }
                distances
            };

            let dh1 = directed_hausdorff(t1, t2, &mdist, &t2_dist, dist_type);

            // Transpose the distance matrix for the second direction
            let mdist_transposed = {
                let mut transposed = vec![0.0; l_t1 * l_t2];
                for i in 0..l_t1 {
                    for j in 0..l_t2 {
                        transposed[j * l_t1 + i] = mdist[i * l_t2 + j];
                    }
                }
                transposed
            };

            let dh2 = directed_hausdorff(t2, t1, &mdist_transposed, &t1_dist, dist_type);

            dh1.max(dh2)
        }
        DistanceType::Spherical => {
            // Use cached spherical distance for better performance
            let cache1 = SphericalTrajectoryCache::from_trajectory(t1);
            let cache2 = SphericalTrajectoryCache::from_trajectory(t2);

            // Compute pairwise distances using cache
            let mdist = {
                let mut distances = vec![0.0; l_t1 * l_t2];
                for i in 0..l_t1 {
                    for j in 0..l_t2 {
                        distances[i * l_t2 + j] =
                            great_circle_distance_cached(&cache1, i, &cache2, j);
                    }
                }
                distances
            };

            // Compute distances between consecutive points using cache
            let t1_dist = {
                let mut distances = Vec::with_capacity(l_t1.saturating_sub(1));
                for i in 0..(l_t1 - 1) {
                    distances.push(great_circle_distance_cached(&cache1, i, &cache1, i + 1));
                }
                distances
            };

            let t2_dist = {
                let mut distances = Vec::with_capacity(l_t2.saturating_sub(1));
                for i in 0..(l_t2 - 1) {
                    distances.push(great_circle_distance_cached(&cache2, i, &cache2, i + 1));
                }
                distances
            };

            let dh1 = directed_hausdorff_spherical_cached(&cache1, &cache2, &mdist, &t1_dist);

            // Transpose the distance matrix for the second direction
            let mdist_transposed = {
                let mut transposed = vec![0.0; l_t1 * l_t2];
                for i in 0..l_t1 {
                    for j in 0..l_t2 {
                        transposed[j * l_t1 + i] = mdist[i * l_t2 + j];
                    }
                }
                transposed
            };

            let dh2 =
                directed_hausdorff_spherical_cached(&cache2, &cache1, &mdist_transposed, &t2_dist);

            dh1.max(dh2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hausdorff_euclidean_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let dist = hausdorff(&t0, &t1, DistanceType::Euclidean);
        println!("Hausdorff Euclidean distance: {}", dist);
        assert!(dist > 0.0);
    }

    #[test]
    fn test_hausdorff_euclidean_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

        let dist = hausdorff(&t0, &t1, DistanceType::Euclidean);
        println!(
            "Hausdorff Euclidean distance for identical trajectories: {}",
            dist
        );
        assert!(dist < 1e-6);
    }

    #[test]
    fn test_hausdorff_spherical_simple() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let dist = hausdorff(&t0, &t1, DistanceType::Spherical);
        println!("Hausdorff Spherical distance: {}", dist);
        assert!(dist > 0.0);
    }

    #[test]
    fn test_hausdorff_spherical_identical() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

        let dist = hausdorff(&t0, &t1, DistanceType::Spherical);
        println!(
            "Hausdorff Spherical distance for identical trajectories: {}",
            dist
        );
        assert!(dist < 1e-6);
    }

    #[test]
    fn test_hausdorff_with_both_distance_types() {
        let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let t1: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

        let euclidean_dist = hausdorff(&t0, &t1, DistanceType::Euclidean);
        let spherical_dist = hausdorff(&t0, &t1, DistanceType::Spherical);

        assert!(euclidean_dist > 0.0);
        assert!(spherical_dist > 0.0);
    }
}
