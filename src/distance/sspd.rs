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
//! So is the scratch space: the point-to-point distances are evaluated once into an
//! `n x m` table per direction and read out of it, instead of being recomputed once per
//! segment each pair belongs to. That table is about `16 n m` bytes for the pair
//! together, and nothing budgets it - see "Input rejection and resource limits" in the
//! documentation.

use crate::distance::distance_type::DistanceType;
use crate::distance::euclidean::{euclidean_distance, point_to_trajectory};
use crate::distance::scratch::{Scratch, f64_slice};
use crate::distance::spherical::{
    SphericalTrajectoryCache, great_circle_distance_cached, point_to_path_cached,
};
use crate::traits::{AsCoord, CoordSequence};
/// Point-to-point distances from every point of `probes` to every point of `path`,
/// flattened row-major (`probes.len() x path.len()`).
///
/// The argument order is the one the point-to-segment kernel expects: the probe comes
/// first, exactly as the table-free shape of this computation passed
/// `euclidean_distance(point, &segment_vertex)`. A caller that needs the other
/// direction builds a second table with the arguments swapped rather than transposing
/// this one, so no bit-for-bit equality between `distance(a, b)` and `distance(b, a)`
/// is ever assumed.
fn euclidean_point_table_into<T>(probes: &T, path: &T, table: &mut [f64])
where
    T: CoordSequence,
    T::Coord: AsCoord,
{
    let l_probes = probes.len();
    let l_path = path.len();
    for i in 0..l_probes {
        let probe = probes.get(i);
        for j in 0..l_path {
            let vertex = path.get(j);
            table[i * l_path + j] = euclidean_distance(&probe, &vertex);
        }
    }
}

/// Lengths of the `path.len() - 1` segments of `path`, in the argument order the
/// kernel used (`euclidean_distance(start, end)`).
fn euclidean_segment_lengths_into<T>(path: &T, lengths: &mut [f64])
where
    T: CoordSequence,
    T::Coord: AsCoord,
{
    for (i, slot) in lengths.iter_mut().enumerate() {
        *slot = euclidean_distance(&path.get(i), &path.get(i + 1));
    }
}

/// Mean distance from each point of `probes` to the segments of `path`, from a
/// precomputed table.
///
/// `table` is the `probes x path` point-distance table and `path_seg` the segment
/// lengths, both in the layout the builders above produce. They are arguments rather
/// than locals because the symmetric distance needs these numbers twice: the second
/// direction reads the same geometry from the other side. Degenerate shapes are the
/// caller's business - [`sspd`] answers with the `f64::MAX` sentinel before either
/// kernel is reached.
fn spd_from_tables_euclidean<T>(probes: &T, path: &T, table: &[f64], path_seg: &[f64]) -> f64
where
    T: CoordSequence,
    T::Coord: AsCoord,
{
    let l_probes = probes.len();
    let l_path = path.len();
    let mut sum = 0.0;
    for i in 0..l_probes {
        sum += point_to_trajectory(
            &probes.get(i),
            path,
            &table[i * l_path..(i + 1) * l_path],
            path_seg,
            l_path,
        );
    }
    sum / l_probes as f64
}

/// Great-circle distances from every point of `probes` to every point of `path`,
/// flattened row-major. Same reasoning as [`euclidean_point_table_into`].
fn spherical_point_table_into(
    path: &SphericalTrajectoryCache,
    probes: &SphericalTrajectoryCache,
    table: &mut [f64],
) {
    let l_path = path.len();
    let l_probes = probes.len();
    for i in 0..l_path {
        for j in 0..l_probes {
            table[i * l_probes + j] = great_circle_distance_cached(path, i, probes, j);
        }
    }
}

/// Lengths of the segments of `path` (`path.len() - 1` values).
fn spherical_segment_lengths_into(path: &SphericalTrajectoryCache, lengths: &mut [f64]) {
    for (i, slot) in lengths.iter_mut().enumerate() {
        *slot = great_circle_distance_cached(path, i, path, i + 1);
    }
}

/// Spherical counterpart of [`spd_from_tables_euclidean`]. `table` is laid out
/// `path x probes` (the order [`spherical_point_table_into`] builds, because that is
/// the argument order `point_to_path_cached` names its distances in).
fn spd_from_tables_spherical(
    path: &SphericalTrajectoryCache,
    probes: &SphericalTrajectoryCache,
    table: &[f64],
    path_seg: &[f64],
) -> f64 {
    let l_path = path.len();
    let l_probes = probes.len();
    let mut sum = 0.0;
    for j in 0..l_probes {
        let mut dist_j0 = f64::MAX;
        for i in 0..(l_path - 1) {
            let dist = point_to_path_cached(
                path,
                i,
                path,
                i + 1,
                probes,
                j,
                table[i * l_probes + j],
                table[(i + 1) * l_probes + j],
                path_seg[i],
            );
            dist_j0 = dist_j0.min(dist);
        }
        sum += dist_j0;
    }
    sum / l_probes as f64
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
    let mut scratch = Scratch::new();
    sspd_with_scratch(t1, t2, dist_type, &mut scratch)
}

pub(crate) fn sspd_with_scratch<T: CoordSequence>(
    t1: &T,
    t2: &T,
    dist_type: DistanceType,
    scratch: &mut Scratch,
) -> f64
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

    // Each direction needs the n x m point distances plus the segment lengths of the
    // trajectory it treats as its path, so both are built once here and read by both
    // directions. Table-free, this computation evaluated every point pair once per
    // segment it belongs to (so four times over) and recomputed every segment length
    // once per probe point. Sharing them measured at least 1.25x for Euclidean and
    // 1.14x for Spherical at every shape tried for 1.0.0-rc.7 (400x400 up to
    // 2000x2000): the fastest table-free run was still slower than the slowest run of
    // this shape, across three independent builds per side measured alternately on a
    // pinned core. The spherical caches move up here for the same reason: each
    // directional call used to build both of them from scratch.
    //
    // Each direction gets its own table, built in the argument order its kernel names
    // distances in, instead of a transpose of the other's (the shape `hausdorff`
    // uses). A transpose moves values exactly, and it agreed bit for bit with this
    // shape over 4 500 spherical measurements, but its speed difference sat inside the
    // measurement noise, so this keeps the stronger property: no value reaches a kernel
    // that the kernel would not have computed itself, which is what makes the result
    // bit-identical to `(spd(t1, t2) + spd(t2, t1)) / 2` rather than merely close to
    // it. `test_sspd_matches_the_table_free_reference_bit_for_bit` is the pin.
    match dist_type {
        DistanceType::Euclidean => {
            let Scratch {
                table_a,
                table_b,
                lengths_a,
                lengths_b,
                ..
            } = scratch;
            let t1_seg = f64_slice(lengths_a, l_t1.saturating_sub(1));
            let t2_seg = f64_slice(lengths_b, l_t2.saturating_sub(1));
            let table_12 = f64_slice(table_a, l_t1 * l_t2);
            let table_21 = f64_slice(table_b, l_t2 * l_t1);

            euclidean_segment_lengths_into(t1, t1_seg);
            euclidean_segment_lengths_into(t2, t2_seg);
            euclidean_point_table_into(t1, t2, table_12);
            euclidean_point_table_into(t2, t1, table_21);

            let spd1 = spd_from_tables_euclidean(t1, t2, table_12, t2_seg);
            let spd2 = spd_from_tables_euclidean(t2, t1, table_21, t1_seg);

            (spd1 + spd2) / 2.0
        }
        DistanceType::Spherical => {
            let Scratch {
                cache1,
                cache2,
                table_a,
                table_b,
                lengths_a,
                lengths_b,
                ..
            } = scratch;
            cache1.fill_from_trajectory(t1);
            cache2.fill_from_trajectory(t2);
            let cache1: &SphericalTrajectoryCache = cache1;
            let cache2: &SphericalTrajectoryCache = cache2;
            let t1_seg = f64_slice(lengths_a, l_t1.saturating_sub(1));
            let t2_seg = f64_slice(lengths_b, l_t2.saturating_sub(1));
            let table_12 = f64_slice(table_a, l_t1 * l_t2);
            let table_21 = f64_slice(table_b, l_t2 * l_t1);

            spherical_segment_lengths_into(cache1, t1_seg);
            spherical_segment_lengths_into(cache2, t2_seg);
            spherical_point_table_into(cache1, cache2, table_12);
            spherical_point_table_into(cache2, cache1, table_21);

            let dist1 = spd_from_tables_spherical(cache1, cache2, table_12, t1_seg);
            let dist2 = spd_from_tables_spherical(cache2, cache1, table_21, t2_seg);

            // Symmetric distance: the mean of the two directional distances,
            // consistently with the Euclidean branch and the original SSPD
            // definition. Note: the original traj-dist library returned the sum
            // here (a known bug, see upstream PR bguillouet/traj-dist#23); we
            // intentionally diverge from that behavior.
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

        let spd12 = spd_reference(&t1, &t2, DistanceType::Spherical);
        let spd21 = spd_reference(&t2, &t1, DistanceType::Spherical);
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

        let spd_eucl = spd_reference(&t1, &t2, DistanceType::Euclidean);
        let spd_sph = spd_reference(&t1, &t2, DistanceType::Spherical);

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
            (spd_reference(&t2, &t1, DistanceType::Euclidean) - spd_eucl).abs() > 1e-9,
            "Euclidean spd did not distinguish direction"
        );
        assert!(
            (spd_reference(&t2, &t1, DistanceType::Spherical) - spd_sph).abs() > 1e-6,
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

    /// The two directional means `sspd` builds must produce, bit for bit, what the
    /// table-free reference produces. This is the acceptance pin for the shared-table
    /// rewrite: the tables are built with the argument order each direction's kernel
    /// expects, so reuse may not change a single bit. Both distance
    /// types are a real cross-check here: the reference recomputes every value in the
    /// loop, this one reads it out of a table built beforehand.
    #[test]
    fn test_sspd_matches_the_table_free_reference_bit_for_bit() {
        fn shape(n: usize, seed: u64, scale: f64) -> Vec<[f64; 2]> {
            // Deterministic xorshift; no rand dependency in the test path.
            let mut state = seed | 1;
            (0..n)
                .map(|_| {
                    let mut next = || {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state as f64) / (u64::MAX as f64)
                    };
                    [next() * scale, next() * scale]
                })
                .collect()
        }

        type Case = (&'static str, Vec<[f64; 2]>, Vec<[f64; 2]>);
        let cases: Vec<Case> = vec![
            ("two_vs_four", shape(2, 7, 10.0), shape(4, 11, 10.0)),
            ("equal_50", shape(50, 3, 100.0), shape(50, 5, 100.0)),
            ("unequal_9_31", shape(9, 13, 1.0), shape(31, 17, 1.0)),
            (
                "identical_collinear",
                vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
                vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            ),
            (
                "duplicated_vertices",
                vec![[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]],
                vec![[1.0, 1.0], [1.0, 1.0]],
            ),
            ("minimal_2x2", shape(2, 19, 1e8), shape(2, 23, 1e8)),
            ("huge_scale", shape(7, 29, 1e155), shape(11, 31, 1e155)),
            ("tiny_scale", shape(7, 37, 1e-8), shape(13, 41, 1e-8)),
            ("gps_like", shape(120, 43, 0.5), shape(80, 47, 0.5)),
        ];

        for (label, t1, t2) in cases {
            for dist_type in [DistanceType::Euclidean, DistanceType::Spherical] {
                let expected =
                    (spd_reference(&t1, &t2, dist_type) + spd_reference(&t2, &t1, dist_type)) / 2.0;
                let actual = sspd(&t1, &t2, dist_type);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{label} / {dist_type:?}: table path gave {actual} \
                     ({:016x}), table-free reference gave {expected} ({:016x})",
                    actual.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    /// Test-only table-free reference implementation of the one-way segment-path
    /// distance.
    ///
    /// This is the shape `sspd` had before the distance tables were shared between
    /// the two directions: every point-to-point distance and every segment length is
    /// recomputed inside the loop. It is kept here, out of the production path, for
    /// one purpose - `sspd` reads the same geometry from a table, and
    /// `test_sspd_matches_the_table_free_reference_bit_for_bit` asserts the two agree
    /// down to the last bit. Without it the table path would have nothing to be
    /// checked against except its own output.
    ///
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
    fn spd_reference<T: CoordSequence>(t1: &T, t2: &T, dist_type: DistanceType) -> f64
    where
        T::Coord: AsCoord,
    {
        use crate::distance::euclidean::point_to_trajectory_simple;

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
}
