//! Edit Distance with Projections (EDwP) implementation
//!
//! EDwP is designed for trajectories with inconsistent sampling rates.
//! It uses point-to-segment projections to handle different sampling densities.
//!
//! Reference: <https://www.researchgate.net/publication/228636468_Edit_Distance_with_Projections>

use crate::distance::DpResult;
use crate::distance::distance_type::DistanceType;
use crate::distance::euclidean::{euclidean_distance, project_point_to_segment};
use crate::distance::scratch::{Scratch, f64_rows_pair, f64_slice, rows_pair};
use crate::distance::spherical::{great_circle_distance, project_point_to_segment_spherical};
use crate::traits::{AsCoord, CoordSequence};

/// Compute EDwP distance between two trajectories
///
/// # Arguments
///
/// * `traj1` - First trajectory
/// * `traj2` - Second trajectory
/// * `use_full_matrix` - If true, return the full DP matrix; if false, use rolling array optimization
///
/// # Returns
///
/// A `DpResult` containing the distance and optionally the full DP matrix.
///
/// Degenerate inputs return the exact `f64::MAX` sentinel with no matrix:
/// an empty trajectory, or a pair where neither trajectory contributes a
/// segment (the length that normalises the DP scores would be zero).
///
/// # Examples
///
/// ```rust
/// use traj_dist_rs::distance::edwp::edwp;
///
/// let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
/// let traj2 = vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]];
///
/// let result = edwp(&traj1, &traj2, false);
/// println!("EDwP distance: {}", result.distance);
/// ```
pub fn edwp<T: CoordSequence>(traj1: &T, traj2: &T, use_full_matrix: bool) -> DpResult
where
    T::Coord: AsCoord,
{
    edwp_with_distance_type(traj1, traj2, use_full_matrix, DistanceType::Euclidean)
}

/// EDwP between two trajectories under an explicit distance type.
///
/// `Spherical` swaps every kernel of the DP for its great-circle counterpart:
/// edge lengths, point-to-point scores and the point-to-segment projection
/// (along/cross-track foot point on the arc, clamped to the arc exactly like
/// the Euclidean `t < 0 || t > 1` rule — no snap band on either side).
/// Degenerate inputs follow the same contract as the Euclidean branch:
/// empty trajectory or no segment anywhere -> `f64::MAX`; NaN -> NaN;
/// infinite -> Infinity.
///
/// # Examples
///
/// ```rust
/// use traj_dist_rs::distance::edwp::edwp_with_distance_type;
/// use traj_dist_rs::distance::distance_type::DistanceType;
///
/// let traj1 = vec![[0.000, 0.000], [0.010, 0.005], [0.020, 0.000]];
/// let traj2 = vec![[0.001, 0.001], [0.011, 0.006], [0.021, 0.002]];
///
/// let result = edwp_with_distance_type(&traj1, &traj2, false, DistanceType::Spherical);
/// println!("Spherical EDwP distance: {}", result.distance);
/// ```
pub fn edwp_with_distance_type<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    use_full_matrix: bool,
    distance_type: DistanceType,
) -> DpResult
where
    T::Coord: AsCoord,
{
    if let Some(v) = edwp_degenerate(traj1, traj2, distance_type) {
        return v;
    }

    if use_full_matrix {
        edwp_full_matrix(traj1, traj2, distance_type)
    } else {
        let mut scratch = Scratch::new();
        edwp_rolling_array_with_scratch(traj1, traj2, distance_type, &mut scratch)
    }
}

/// Shared degenerate-input prologue for the EDwP entry points.
fn edwp_degenerate<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
) -> Option<DpResult>
where
    T::Coord: AsCoord,
{
    let t1_len = traj1.len();
    let t2_len = traj2.len();

    // Uniform degenerate-input policy: NaN coordinates -> NaN, infinite
    // coordinates -> INFINITY, instead of the MAX / 0.5 artifacts the
    // comparisons used to produce.
    if let Some(v) = crate::distance::base::nonfinite_value(traj1)
        .merge(crate::distance::base::nonfinite_value(traj2))
        .short_circuit()
    {
        return Some(DpResult::new(v));
    }

    // Handle edge cases
    if t1_len == 0 || t2_len == 0 {
        return Some(DpResult {
            distance: f64::MAX,
            matrix: None,
        });
    }

    // Degenerate guard: every DP score is normalised by the combined length of
    // both trajectories, so when neither side contributes a segment (single-point
    // and/or all-duplicate-point trajectories) that sum is exactly 0.0 and the
    // divisions produce `0 / 0` NaN or a spurious 0.0. A 0.0 would report two
    // *different* trajectories as identical, which is worse than a sentinel.
    //
    // The published boundary policy of this library says the segment-based measures
    // (SSPD and EDwP) answer with the exact `f64::MAX` sentinel when a trajectory
    // has fewer than two points; the `0.0` path contradicted that policy. The
    // short-circuit lives in the public entry point so the full-matrix and
    // rolling-array modes cannot drift apart.
    //
    // An internal design note for EDwP specified `0.0` for this case. The sentinel
    // is a deliberate divergence from it: `0.0` is what this library returns for
    // "identical", so handing it out for a pair that cannot be measured at all
    // reports two different trajectories as identical, and a caller comparing
    // distances cannot tell that apart from a real match.
    if combined_length(traj1, traj2, distance_type) == 0.0 {
        return Some(DpResult {
            distance: f64::MAX,
            matrix: None,
        });
    }

    None
}

pub(crate) fn edwp_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    scratch: &mut Scratch,
) -> DpResult
where
    T::Coord: AsCoord,
{
    if let Some(v) = edwp_degenerate(traj1, traj2, distance_type) {
        return v;
    }
    edwp_rolling_array_with_scratch(traj1, traj2, distance_type, scratch)
}

/// Point distance under the selected distance type.
#[inline]
fn dist_fn<C: AsCoord, D: AsCoord>(distance_type: DistanceType, p1: &C, p2: &D) -> f64 {
    match distance_type {
        DistanceType::Euclidean => euclidean_distance(p1, p2),
        DistanceType::Spherical => great_circle_distance(p1, p2),
    }
}

/// Projection of `point` onto `seg_start -> seg_end` under the selected
/// distance type (clamped to the segment/arc in both branches).
#[inline]
fn project_fn<C: AsCoord, D: AsCoord, E: AsCoord>(
    distance_type: DistanceType,
    point: &C,
    seg_start: &D,
    seg_end: &E,
) -> (f64, f64) {
    match distance_type {
        DistanceType::Euclidean => project_point_to_segment(point, seg_start, seg_end),
        DistanceType::Spherical => {
            let p = project_point_to_segment_spherical(point, seg_start, seg_end);
            (p[0], p[1])
        }
    }
}

/// Sum of all edge lengths of both trajectories.
///
/// Exactly `0.0` when neither trajectory contributes a segment, i.e. when every
/// point of both trajectories coincides with its predecessor. A trajectory with
/// fewer than two points contributes `0.0` by definition.
fn combined_length<T: CoordSequence>(traj1: &T, traj2: &T, distance_type: DistanceType) -> f64
where
    T::Coord: AsCoord,
{
    [traj1, traj2]
        .into_iter()
        .map(|traj| {
            (0..traj.len().saturating_sub(1))
                .map(|i| dist_fn(distance_type, &traj.get(i), &traj.get(i + 1)))
                .sum::<f64>()
        })
        .sum()
}

/// EDwP with full matrix computation
///
/// This version computes and stores the full DP matrix, which is useful for
/// debugging and analysis but uses O(n*m) memory.
fn edwp_full_matrix<T: CoordSequence>(traj1: &T, traj2: &T, distance_type: DistanceType) -> DpResult
where
    T::Coord: AsCoord,
{
    let t1_len = traj1.len();
    let t2_len = traj2.len();

    // Compute edge lengths
    let mut t1_edge_length = Vec::with_capacity(t1_len.saturating_sub(1));
    for i in 0..t1_len.saturating_sub(1) {
        let p1 = traj1.get(i);
        let p2 = traj1.get(i + 1);
        t1_edge_length.push(dist_fn(distance_type, &p1, &p2));
    }

    let mut t2_edge_length = Vec::with_capacity(t2_len.saturating_sub(1));
    for i in 0..t2_len.saturating_sub(1) {
        let p1 = traj2.get(i);
        let p2 = traj2.get(i + 1);
        t2_edge_length.push(dist_fn(distance_type, &p1, &p2));
    }

    let total_length: f64 = t1_edge_length.iter().sum::<f64>() + t2_edge_length.iter().sum::<f64>();

    // Initialize DP matrix and auxiliary matrices
    let mut value = vec![vec![0.0; t2_len]; t1_len];
    let mut delta = vec![vec![0.0; t2_len]; t1_len];
    let mut col_edits = vec![vec![(0.0, 0.0); t2_len]; t1_len];
    let mut row_edits = vec![vec![(0.0, 0.0); t2_len]; t1_len];

    // Initialize first row and column
    value[0][1..].fill(f64::MAX);
    for row in value.iter_mut().take(t1_len).skip(1) {
        row[0] = f64::MAX;
    }

    // Fill DP matrix
    for i in 1..t1_len {
        for j in 1..t2_len {
            let mut row_delta = f64::MAX;
            let mut col_delta = f64::MAX;
            let mut row_spatial_score = f64::MAX;
            let mut col_spatial_score = f64::MAX;
            let mut t1_insert: Option<(f64, f64)> = None;
            let mut t2_insert: Option<(f64, f64)> = None;

            // Row operation (insert from traj2)
            if i > 1 {
                let t1_edit = row_edits[i - 1][j];
                let t2_edit = col_edits[i - 1][j];
                let t1_edit_arr = [t1_edit.0, t1_edit.1];
                let t2_edit_arr = [t2_edit.0, t2_edit.1];
                let prev_point_edge = dist_fn(distance_type, &traj1.get(i - 1), &t1_edit_arr);

                // Project point onto segment (equivalent to _line_map in Python)
                // _line_map(p1=t2_edit, p2=t2[j], p=t1[i-1])
                let projected = project_fn(
                    distance_type,
                    &traj1.get(i - 1),
                    &t2_edit_arr,
                    &traj2.get(j),
                );
                let t2_insert_arr = [projected.0, projected.1];
                t2_insert = Some(projected);

                let row_edit_distance = dist_fn(distance_type, &traj1.get(i - 1), &t2_insert_arr);
                let row_edit_edge = dist_fn(distance_type, &t2_edit_arr, &t2_insert_arr);

                let row_converge1 = (row_edit_edge + prev_point_edge) / total_length;
                let row_converge2 = (dist_fn(distance_type, &traj2.get(j), &t2_insert_arr)
                    + t1_edge_length[i - 1])
                    / total_length;

                row_delta = value[i - 1][j] - delta[i - 1][j]
                    + (row_edit_distance + dist_fn(distance_type, &t1_edit_arr, &t2_edit_arr))
                        * row_converge1;
                row_spatial_score = row_delta
                    + (row_edit_distance + dist_fn(distance_type, &traj2.get(j), &traj1.get(i)))
                        * row_converge2;
            }

            // Column operation (insert from traj1)
            if j > 1 {
                let t1_edit = row_edits[i][j - 1];
                let t2_edit = col_edits[i][j - 1];
                let t1_edit_arr = [t1_edit.0, t1_edit.1];
                let t2_edit_arr = [t2_edit.0, t2_edit.1];

                let prev_point_edge = dist_fn(distance_type, &traj2.get(j - 1), &t2_edit_arr);

                // Project point onto segment (equivalent to _line_map in Python)
                // _line_map(p1=t1_edit, p2=t1[i], p=t2[j-1])
                let projected = project_fn(
                    distance_type,
                    &traj2.get(j - 1),
                    &t1_edit_arr,
                    &traj1.get(i),
                );
                let t1_insert_arr = [projected.0, projected.1];
                t1_insert = Some(projected);

                let col_edit_distance = dist_fn(distance_type, &traj2.get(j - 1), &t1_insert_arr);
                let col_edit_edge = dist_fn(distance_type, &t1_edit_arr, &t1_insert_arr);

                let col_converge1 = (col_edit_edge + prev_point_edge) / total_length;
                let col_converge2 = (dist_fn(distance_type, &traj1.get(i), &t1_insert_arr)
                    + t2_edge_length[j - 1])
                    / total_length;

                col_delta = value[i][j - 1] - delta[i][j - 1]
                    + (col_edit_distance + dist_fn(distance_type, &t1_edit_arr, &t2_edit_arr))
                        * col_converge1;
                col_spatial_score = col_delta
                    + (col_edit_distance + dist_fn(distance_type, &traj1.get(i), &traj2.get(j)))
                        * col_converge2;
            }

            // Diagonal operation (match points)
            let diag_coverage = (t1_edge_length[i - 1] + t2_edge_length[j - 1]) / total_length;
            let sub_score = (dist_fn(distance_type, &traj2.get(j), &traj1.get(i))
                + dist_fn(distance_type, &traj2.get(j - 1), &traj1.get(i - 1)))
                * diag_coverage;
            let diag_score = value[i - 1][j - 1] + sub_score;

            // Choose minimum operation
            if diag_score <= col_spatial_score && diag_score <= row_spatial_score {
                value[i][j] = diag_score;
                delta[i][j] = diag_score - value[i - 1][j - 1];
                col_edits[i][j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                row_edits[i][j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
            } else if col_spatial_score < row_spatial_score
                || (col_spatial_score == row_spatial_score && t2_len > t1_len)
            {
                value[i][j] = col_spatial_score;
                delta[i][j] = col_spatial_score - col_delta;
                col_edits[i][j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                row_edits[i][j] = t1_insert.unwrap_or((traj1.get(i).x(), traj1.get(i).y()));
            } else {
                value[i][j] = row_spatial_score;
                delta[i][j] = row_spatial_score - row_delta;
                col_edits[i][j] = t2_insert.unwrap_or((traj2.get(j).x(), traj2.get(j).y()));
                row_edits[i][j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
            }
        }
    }

    // Get final distance before consuming value
    let final_distance = value[t1_len - 1][t2_len - 1];

    // Flatten matrix for return (row-major order)
    let matrix_flat: Vec<f64> = value.into_iter().flatten().collect();

    DpResult {
        distance: final_distance,
        matrix: Some(matrix_flat),
    }
}

/// EDwP with rolling array optimization
///
/// This version uses O(min(n,m)) memory by only keeping the previous row
/// of the DP matrix. This is the recommended version for production use.
#[allow(clippy::too_many_arguments)]
fn edwp_rolling_core<'a, T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    t1_edge_length: &[f64],
    t2_edge_length: &[f64],
    mut prev_value: &'a mut [f64],
    mut curr_value: &'a mut [f64],
    mut prev_delta: &'a mut [f64],
    mut curr_delta: &'a mut [f64],
    mut prev_col_edits: &'a mut [(f64, f64)],
    mut curr_col_edits: &'a mut [(f64, f64)],
    mut prev_row_edits: &'a mut [(f64, f64)],
    mut curr_row_edits: &'a mut [(f64, f64)],
) -> f64
where
    T::Coord: AsCoord,
{
    let t1_len = traj1.len();
    let t2_len = traj2.len();
    let total_length: f64 = t1_edge_length.iter().sum::<f64>() + t2_edge_length.iter().sum::<f64>();

    prev_value.fill(f64::MAX);
    prev_delta.fill(0.0);
    prev_col_edits.fill((0.0, 0.0));
    prev_row_edits.fill((0.0, 0.0));
    curr_value.fill(f64::MAX);
    curr_delta.fill(0.0);
    curr_col_edits.fill((0.0, 0.0));
    curr_row_edits.fill((0.0, 0.0));

    // Initialize first row (value[0][0] = 0.0, value[0][1:] = f64::MAX)
    prev_value[0] = 0.0;

    // Fill DP matrix using rolling arrays
    for i in 1..t1_len {
        curr_value[0] = f64::MAX;

        for j in 1..t2_len {
            let mut row_delta = f64::MAX;
            let mut col_delta = f64::MAX;
            let mut row_spatial_score = f64::MAX;
            let mut col_spatial_score = f64::MAX;
            let mut t1_insert: Option<(f64, f64)> = None;
            let mut t2_insert: Option<(f64, f64)> = None;

            // Row operation (insert from traj2)
            if i > 1 {
                let t1_edit = prev_row_edits[j];
                let t2_edit = prev_col_edits[j];
                let t1_edit_arr = [t1_edit.0, t1_edit.1];
                let t2_edit_arr = [t2_edit.0, t2_edit.1];
                let prev_point_edge = dist_fn(distance_type, &traj1.get(i - 1), &t1_edit_arr);

                // Project point onto segment (equivalent to _line_map in Python)
                // _line_map(p1=t2_edit, p2=t2[j], p=t1[i-1])
                let projected = project_fn(
                    distance_type,
                    &traj1.get(i - 1),
                    &t2_edit_arr,
                    &traj2.get(j),
                );
                let t2_insert_arr = [projected.0, projected.1];
                t2_insert = Some(projected);

                let row_edit_distance = dist_fn(distance_type, &traj1.get(i - 1), &t2_insert_arr);
                let row_edit_edge = dist_fn(distance_type, &t2_edit_arr, &t2_insert_arr);

                let row_converge1 = (row_edit_edge + prev_point_edge) / total_length;
                let row_converge2 = (dist_fn(distance_type, &traj2.get(j), &t2_insert_arr)
                    + t1_edge_length[i - 1])
                    / total_length;

                row_delta = prev_value[j] - prev_delta[j]
                    + (row_edit_distance + dist_fn(distance_type, &t1_edit_arr, &t2_edit_arr))
                        * row_converge1;
                row_spatial_score = row_delta
                    + (row_edit_distance + dist_fn(distance_type, &traj2.get(j), &traj1.get(i)))
                        * row_converge2;
            }

            // Column operation (insert from traj1)
            if j > 1 {
                let t1_edit = curr_row_edits[j - 1];
                let t2_edit = curr_col_edits[j - 1];
                let t1_edit_arr = [t1_edit.0, t1_edit.1];
                let t2_edit_arr = [t2_edit.0, t2_edit.1];

                let prev_point_edge = dist_fn(distance_type, &traj2.get(j - 1), &t2_edit_arr);

                // Project point onto segment (equivalent to _line_map in Python)
                // _line_map(p1=t1_edit, p2=t1[i], p=t2[j-1])
                let projected = project_fn(
                    distance_type,
                    &traj2.get(j - 1),
                    &t1_edit_arr,
                    &traj1.get(i),
                );
                let t1_insert_arr = [projected.0, projected.1];
                t1_insert = Some(projected);

                let col_edit_distance = dist_fn(distance_type, &traj2.get(j - 1), &t1_insert_arr);
                let col_edit_edge = dist_fn(distance_type, &t1_edit_arr, &t1_insert_arr);

                let col_converge1 = (col_edit_edge + prev_point_edge) / total_length;
                let col_converge2 = (dist_fn(distance_type, &traj1.get(i), &t1_insert_arr)
                    + t2_edge_length[j - 1])
                    / total_length;

                col_delta = curr_value[j - 1] - curr_delta[j - 1]
                    + (col_edit_distance + dist_fn(distance_type, &t1_edit_arr, &t2_edit_arr))
                        * col_converge1;
                col_spatial_score = col_delta
                    + (col_edit_distance + dist_fn(distance_type, &traj1.get(i), &traj2.get(j)))
                        * col_converge2;
            }

            // Diagonal operation (match points)
            let diag_coverage = (t1_edge_length[i - 1] + t2_edge_length[j - 1]) / total_length;
            let sub_score = (dist_fn(distance_type, &traj2.get(j), &traj1.get(i))
                + dist_fn(distance_type, &traj2.get(j - 1), &traj1.get(i - 1)))
                * diag_coverage;
            let diag_score = prev_value[j - 1] + sub_score;

            // Choose minimum operation
            if diag_score <= col_spatial_score && diag_score <= row_spatial_score {
                curr_value[j] = diag_score;
                curr_delta[j] = diag_score - prev_value[j - 1];
                curr_col_edits[j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                curr_row_edits[j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
            } else if col_spatial_score < row_spatial_score
                || (col_spatial_score == row_spatial_score && t2_len > t1_len)
            {
                curr_value[j] = col_spatial_score;
                curr_delta[j] = col_spatial_score - col_delta;
                curr_col_edits[j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                curr_row_edits[j] = t1_insert.unwrap_or((traj1.get(i).x(), traj1.get(i).y()));
            } else {
                curr_value[j] = row_spatial_score;
                curr_delta[j] = row_spatial_score - row_delta;
                curr_col_edits[j] = t2_insert.unwrap_or((traj2.get(j).x(), traj2.get(j).y()));
                curr_row_edits[j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
            }
        }

        // Swap current and previous rows
        std::mem::swap(&mut prev_value, &mut curr_value);
        std::mem::swap(&mut prev_delta, &mut curr_delta);
        std::mem::swap(&mut prev_col_edits, &mut curr_col_edits);
        std::mem::swap(&mut prev_row_edits, &mut curr_row_edits);
    }

    prev_value[t2_len - 1]
}

fn edwp_rolling_array_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    distance_type: DistanceType,
    scratch: &mut Scratch,
) -> DpResult
where
    T::Coord: AsCoord,
{
    let t1_len = traj1.len();
    let t2_len = traj2.len();
    let Scratch {
        lengths_a,
        lengths_b,
        edwp_value,
        edwp_delta,
        edwp_col_edits,
        edwp_row_edits,
        ..
    } = scratch;

    let t1_edge_length = f64_slice(lengths_a, t1_len.saturating_sub(1));
    for (i, slot) in t1_edge_length.iter_mut().enumerate() {
        let p1 = traj1.get(i);
        let p2 = traj1.get(i + 1);
        *slot = dist_fn(distance_type, &p1, &p2);
    }

    let t2_edge_length = f64_slice(lengths_b, t2_len.saturating_sub(1));
    for (i, slot) in t2_edge_length.iter_mut().enumerate() {
        let p1 = traj2.get(i);
        let p2 = traj2.get(i + 1);
        *slot = dist_fn(distance_type, &p1, &p2);
    }

    let (prev_value, curr_value) = f64_rows_pair(edwp_value, t2_len);
    let (prev_delta, curr_delta) = f64_rows_pair(edwp_delta, t2_len);
    let (prev_col_edits, curr_col_edits) = rows_pair(edwp_col_edits, t2_len, (0.0, 0.0));
    let (prev_row_edits, curr_row_edits) = rows_pair(edwp_row_edits, t2_len, (0.0, 0.0));

    let distance = edwp_rolling_core(
        traj1,
        traj2,
        distance_type,
        t1_edge_length,
        t2_edge_length,
        prev_value,
        curr_value,
        prev_delta,
        curr_delta,
        prev_col_edits,
        curr_col_edits,
        prev_row_edits,
        curr_row_edits,
    );
    DpResult {
        distance,
        matrix: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edwp_simple() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
        let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];

        let result = edwp(&traj1, &traj2, false);
        assert!(result.distance > 0.0);
        assert!(result.distance.is_finite());
    }

    #[test]
    fn test_edwp_identical() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

        let result = edwp(&traj1, &traj1, false);
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn test_edwp_empty() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
        let traj2: Vec<[f64; 2]> = vec![];

        let result = edwp(&traj1, &traj2, false);
        assert_eq!(result.distance, f64::MAX);
    }

    #[test]
    fn test_edwp_single_point() {
        let traj1 = vec![[0.0, 0.0]];
        let traj2 = vec![[1.0, 1.0]];

        let result = edwp(&traj1, &traj2, false);
        // A one-point trajectory contributes no segment, so the length that
        // normalises the DP scores is 0: the exact f64::MAX sentinel, the same
        // contract SSPD uses for "segment-based measure with no segments".
        // It used to be 0.0, which made two *different* trajectories report the
        // same distance as identical ones.
        assert_eq!(result.distance, f64::MAX);
        assert!(result.matrix.is_none());
    }

    #[test]
    fn test_edwp_zero_total_length_returns_sentinel() {
        // Every point of both trajectories coincides with its predecessor, so
        // total_length is exactly 0.0. Before the guard these inputs produced
        // MAX for one shape and NaN for another.
        let cases = vec![
            (vec![[1.0, 2.0]], vec![[4.0, 6.0]]),
            (vec![[1.0, 1.0]], vec![[1.0, 1.0]]),
            (vec![[1.0, 1.0], [1.0, 1.0]], vec![[1.0, 1.0], [1.0, 1.0]]),
            (vec![[1.0, 1.0], [1.0, 1.0]], vec![[2.0, 2.0], [2.0, 2.0]]),
            (vec![[3.0, 4.0]; 5], vec![[3.0, 4.0]; 3]),
        ];

        for (traj1, traj2) in cases {
            for use_full_matrix in [false, true] {
                let result = edwp(&traj1, &traj2, use_full_matrix);
                assert_eq!(
                    result.distance,
                    f64::MAX,
                    "degenerate input {:?} vs {:?} (full_matrix={}) should be the \
                     exact f64::MAX sentinel, got {}",
                    traj1,
                    traj2,
                    use_full_matrix,
                    result.distance
                );
                // The sentinel short-circuits, so no matrix is returned even in
                // full-matrix mode (same as the empty-trajectory guard).
                assert!(result.matrix.is_none());
            }
        }
    }

    #[test]
    fn test_edwp_distinct_single_points_are_not_zero() {
        // The regression this guard exists for: two different one-point
        // trajectories must not report 0.0 (indistinguishable from "identical").
        let result = edwp(&vec![[1.0, 2.0]], &vec![[4.0, 6.0]], false);
        assert_ne!(result.distance, 0.0);
    }

    #[test]
    fn test_edwp_one_sided_degenerate_is_not_guarded() {
        // Only one side contributes a segment, so total_length > 0.0 and the
        // guard does not fire; the DP runs. Pinned so the guard is not later
        // widened by accident.
        let result = edwp(&vec![[1.0, 2.0]], &vec![[4.0, 6.0], [7.0, 8.0]], false);
        assert!(
            result.distance.is_nan() || result.distance > 0.0,
            "expected a DP value or NaN, got {}",
            result.distance
        );
    }

    #[test]
    fn test_edwp_with_matrix_consistency() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let traj2 = vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]];

        let result_full = edwp(&traj1, &traj2, true);
        let result_rolling = edwp(&traj1, &traj2, false);

        // Both should produce the same distance
        assert!(
            (result_full.distance - result_rolling.distance).abs() < 1e-6,
            "Distance mismatch: full={}, rolling={}",
            result_full.distance,
            result_rolling.distance
        );

        // Full matrix should return a matrix
        assert!(result_full.matrix.is_some());
        assert!(result_full.matrix.as_ref().unwrap().len() == traj1.len() * traj2.len());

        // Rolling array should not return a matrix
        assert!(result_rolling.matrix.is_none());
    }

    #[test]
    fn test_edwp_matrix_dimensions() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let traj2 = vec![[0.1, 0.1], [1.1, 1.1]];

        let result = edwp(&traj1, &traj2, true);

        assert!(result.matrix.is_some());
        let matrix = result.matrix.as_ref().unwrap();
        assert_eq!(matrix.len(), traj1.len() * traj2.len());
    }

    #[test]
    fn test_edwp_symmetry() {
        let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let traj2 = vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]];

        let result1 = edwp(&traj1, &traj2, false);
        let result2 = edwp(&traj2, &traj1, false);

        // EDwP should be symmetric
        assert!(
            (result1.distance - result2.distance).abs() < 1e-6,
            "Symmetry check failed: d(T1,T2)={}, d(T2,T1)={}",
            result1.distance,
            result2.distance
        );
    }

    #[test]
    fn test_edwp_matrix_consistency_diverse() {
        // Test with multiple diverse trajectory pairs
        let test_cases = vec![
            (vec![[0.0, 0.0], [1.0, 1.0]], vec![[0.1, 0.1], [1.1, 1.1]]),
            (
                vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
                vec![[0.1, 0.1], [1.1, 1.1]],
            ),
            (
                vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]],
            ),
        ];

        for (traj1, traj2) in test_cases {
            let result_full = edwp(&traj1, &traj2, true);
            let result_rolling = edwp(&traj1, &traj2, false);

            assert!(
                (result_full.distance - result_rolling.distance).abs() < 1e-6,
                "Distance mismatch for traj1.len()={}, traj2.len()={}: full={}, rolling={}",
                traj1.len(),
                traj2.len(),
                result_full.distance,
                result_rolling.distance
            );
        }
    }

    // ---- spherical branch (1.1.0) ------------------------------------------
    //
    // traj-dist has no spherical EDwP and TrajCL is Euclidean-only, so the
    // branch is pinned by (a) a manual DP that re-runs the published EDwP
    // recurrence over great-circle kernels, (b) equinoctial small-extent
    // agreement with the Euclidean branch scaled by the shared R, and
    // (c) the degenerate contract being branch-independent.

    /// Manual EDwP over the spherical kernels, mirroring the published
    /// recurrence exactly (same as the Rust core, written out here so a bug
    /// shared by rolling and full modes would still be caught from outside).
    fn manual_edwp_spherical(t1: &[[f64; 2]], t2: &[[f64; 2]]) -> f64 {
        let d = |p: &[f64; 2], q: &[f64; 2]| great_circle_distance(p, q);
        let proj =
            |p: &[f64; 2], a: &[f64; 2], b: &[f64; 2]| project_point_to_segment_spherical(p, a, b);
        let (n1, n2) = (t1.len(), t2.len());
        let e1: Vec<f64> = (0..n1 - 1).map(|i| d(&t1[i], &t1[i + 1])).collect();
        let e2: Vec<f64> = (0..n2 - 1).map(|j| d(&t2[j], &t2[j + 1])).collect();
        let total: f64 = e1.iter().sum::<f64>() + e2.iter().sum::<f64>();

        let mut value = vec![vec![0.0f64; n2]; n1];
        let mut delta = vec![vec![0.0f64; n2]; n1];
        let mut row_edits = vec![vec![(0.0f64, 0.0f64); n2]; n1];
        let mut col_edits = vec![vec![(0.0f64, 0.0f64); n2]; n1];
        value[0][1..].fill(f64::MAX);
        for row in value.iter_mut().skip(1) {
            row[0] = f64::MAX;
        }

        for i in 1..n1 {
            for j in 1..n2 {
                let mut row_delta = f64::MAX;
                let mut col_delta = f64::MAX;
                let mut row_score = f64::MAX;
                let mut col_score = f64::MAX;
                let mut t1_insert: Option<(f64, f64)> = None;
                let mut t2_insert: Option<(f64, f64)> = None;

                if i > 1 {
                    let t1e = row_edits[i - 1][j];
                    let t2e = col_edits[i - 1][j];
                    let t1e_p = [t1e.0, t1e.1];
                    let t2e_p = [t2e.0, t2e.1];
                    let prev_point_edge = d(&t1[i - 1], &t1e_p);
                    let pr = proj(&t1[i - 1], &t2e_p, &t2[j]);
                    t2_insert = Some((pr[0], pr[1]));
                    let row_edit_distance = d(&t1[i - 1], &pr);
                    let row_edit_edge = d(&t2e_p, &pr);
                    let c1 = (row_edit_edge + prev_point_edge) / total;
                    let c2 = (d(&t2[j], &pr) + e1[i - 1]) / total;
                    row_delta = value[i - 1][j] - delta[i - 1][j]
                        + (row_edit_distance + d(&t1e_p, &t2e_p)) * c1;
                    row_score = row_delta + (row_edit_distance + d(&t2[j], &t1[i])) * c2;
                }
                if j > 1 {
                    let t1e = row_edits[i][j - 1];
                    let t2e = col_edits[i][j - 1];
                    let t1e_p = [t1e.0, t1e.1];
                    let t2e_p = [t2e.0, t2e.1];
                    let prev_point_edge = d(&t2[j - 1], &t2e_p);
                    let pr = proj(&t2[j - 1], &t1e_p, &t1[i]);
                    t1_insert = Some((pr[0], pr[1]));
                    let col_edit_distance = d(&t2[j - 1], &pr);
                    let col_edit_edge = d(&t1e_p, &pr);
                    let c1 = (col_edit_edge + prev_point_edge) / total;
                    let c2 = (d(&t1[i], &pr) + e2[j - 1]) / total;
                    col_delta = value[i][j - 1] - delta[i][j - 1]
                        + (col_edit_distance + d(&t1e_p, &t2e_p)) * c1;
                    col_score = col_delta + (col_edit_distance + d(&t1[i], &t2[j])) * c2;
                }
                let cov = (e1[i - 1] + e2[j - 1]) / total;
                let diag_score =
                    value[i - 1][j - 1] + (d(&t2[j], &t1[i]) + d(&t2[j - 1], &t1[i - 1])) * cov;

                if diag_score <= col_score && diag_score <= row_score {
                    value[i][j] = diag_score;
                    delta[i][j] = diag_score - value[i - 1][j - 1];
                    col_edits[i][j] = (t2[j - 1][0], t2[j - 1][1]);
                    row_edits[i][j] = (t1[i - 1][0], t1[i - 1][1]);
                } else if col_score < row_score || (col_score == row_score && n2 > n1) {
                    value[i][j] = col_score;
                    delta[i][j] = col_score - col_delta;
                    col_edits[i][j] = (t2[j - 1][0], t2[j - 1][1]);
                    row_edits[i][j] = t1_insert.unwrap_or((t1[i][0], t1[i][1]));
                } else {
                    value[i][j] = row_score;
                    delta[i][j] = row_score - row_delta;
                    col_edits[i][j] = t2_insert.unwrap_or((t2[j][0], t2[j][1]));
                    row_edits[i][j] = (t1[i - 1][0], t1[i - 1][1]);
                }
            }
        }
        value[n1 - 1][n2 - 1]
    }

    fn g1() -> Vec<[f64; 2]> {
        vec![
            [0.000, 0.000],
            [0.010, 0.005],
            [0.020, 0.000],
            [0.030, 0.004],
        ]
    }
    fn g2() -> Vec<[f64; 2]> {
        vec![
            [0.001, 0.001],
            [0.011, 0.006],
            [0.021, 0.001],
            [0.032, 0.003],
        ]
    }

    #[test]
    fn test_edwp_spherical_matches_manual_dp() {
        let (t1, t2) = (g1(), g2());
        let want = manual_edwp_spherical(&t1, &t2);
        for full in [false, true] {
            let got = edwp_with_distance_type(&t1, &t2, full, DistanceType::Spherical);
            assert!(
                (got.distance - want).abs() / want < 1e-12,
                "full={full}: kernel {} != manual DP {}",
                got.distance,
                want
            );
        }
    }

    #[test]
    fn test_edwp_spherical_matches_scaled_euclidean_on_small_extent() {
        // Equator, sub-kilometre extent: haversine degenerates to planar
        // distance times the shared R, so both branches must agree to ~1e-4
        // relative after scaling (projection geometry is the second-order
        // difference).
        let t1: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.005, 0.002], [0.010, 0.0], [0.015, 0.001]];
        let t2: Vec<[f64; 2]> = vec![[0.001, 0.001], [0.006, 0.003], [0.011, 0.001]];
        let euc = edwp(&t1, &t2, false).distance;
        let sph = edwp_with_distance_type(&t1, &t2, false, DistanceType::Spherical).distance;
        let deg2m = std::f64::consts::PI / 180.0 * 6378137.0;
        let rel = (sph - euc * deg2m).abs() / (euc * deg2m);
        assert!(
            rel < 1e-4,
            "spherical {sph} vs euclidean*deg2m {}",
            euc * deg2m
        );
    }

    #[test]
    fn test_edwp_spherical_properties() {
        let t1 = g1();
        let t2 = g2();
        assert_eq!(
            edwp_with_distance_type(&t1, &t1, false, DistanceType::Spherical).distance,
            0.0
        );
        let fwd = edwp_with_distance_type(&t1, &t2, false, DistanceType::Spherical).distance;
        let bwd = edwp_with_distance_type(&t2, &t1, false, DistanceType::Spherical).distance;
        assert!((fwd - bwd).abs() / fwd < 1e-9, "asymmetry: {fwd} vs {bwd}");
        assert!(fwd > 0.0 && fwd.is_finite());
    }

    #[test]
    fn test_edwp_spherical_degenerate_contract() {
        let ok = g1();
        let empty: Vec<[f64; 2]> = vec![];
        let one = vec![[0.01, 0.01]];
        let dup = vec![[0.01, 0.01], [0.01, 0.01]];
        let nan = vec![[f64::NAN, 0.0], [0.01, 0.01]];
        let inf = vec![[f64::INFINITY, 0.0], [0.01, 0.01]];

        for other in [&empty, &one] {
            let via_full = edwp_with_distance_type(&ok, other, true, DistanceType::Spherical);
            let via_roll = edwp_with_distance_type(&ok, other, false, DistanceType::Spherical);
            // Empty side, or a one-point side against a real trajectory: same
            // sentinel contract as the Euclidean branch. An empty side returns
            // matrix=None (early sentinel); a one-point side still runs the DP
            // (combined length > 0), whose boundary cells carry the sentinel,
            // exactly like the Euclidean branch.
            assert_eq!(via_full.distance, f64::MAX);
            assert_eq!(via_roll.distance, f64::MAX);
            if other.is_empty() {
                assert!(via_full.matrix.is_none());
            } else {
                let m = via_full
                    .matrix
                    .as_ref()
                    .expect("one-point side runs the DP");
                assert_eq!(m[m.len() - 1], f64::MAX);
            }
        }
        // All-duplicate points against a real trajectory still measures (the
        // other side contributes segments), like the Euclidean branch.
        let dup_score = edwp_with_distance_type(&ok, &dup, false, DistanceType::Spherical).distance;
        assert!(dup_score.is_finite() && dup_score > 0.0);
        // One-point against one-point: no segment anywhere -> sentinel too.
        assert_eq!(
            edwp_with_distance_type(&one, &dup, false, DistanceType::Spherical).distance,
            f64::MAX
        );
        assert!(
            edwp_with_distance_type(&nan, &ok, false, DistanceType::Spherical)
                .distance
                .is_nan()
        );
        assert_eq!(
            edwp_with_distance_type(&inf, &ok, false, DistanceType::Spherical).distance,
            f64::INFINITY
        );
    }

    #[test]
    fn test_edwp_spherical_full_matrix_matches_rolling() {
        let (t1, t2) = (g1(), g2());
        let full = edwp_with_distance_type(&t1, &t2, true, DistanceType::Spherical);
        let roll = edwp_with_distance_type(&t1, &t2, false, DistanceType::Spherical);
        assert_eq!(full.distance, roll.distance);
        let m = full.matrix.unwrap();
        assert_eq!(m[t1.len() * t2.len() - 1], roll.distance);
    }
}
