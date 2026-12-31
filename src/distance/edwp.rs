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
use crate::distance::spherical::{
    great_circle_distance, normalize_longitude_degrees, project_point_to_segment_spherical,
};
use crate::distance::validation;
use crate::traits::{AsCoord, CoordSequence};
use crate::{DistanceAlgorithm, DpOutput, TrajDistError, TrajectoryLocation};

/// Shared direct-call boundary. The caller may impose an additional budget for
/// the full DP tables, after validation and the stationary shortcut.
pub(crate) fn checked<E: From<TrajDistError>>(
    first: &impl CoordSequence,
    second: &impl CoordSequence,
    model: DistanceType,
    output: DpOutput,
    check_full_matrix: impl FnOnce(usize, usize) -> Result<(), E>,
) -> Result<DpResult, E> {
    let (n, m) = (first.len(), second.len());
    let algorithm = DistanceAlgorithm::Edwp;
    validation::trajectory_size(n, model, algorithm)?;
    validation::trajectory_size(m, model, algorithm)?;
    validation::trajectory(first, TrajectoryLocation::FirstInput, model, algorithm)?;
    validation::trajectory(second, TrajectoryLocation::SecondInput, model, algorithm)?;
    if let Some(distance) = stationary_distance(first, second, model) {
        return Ok(DpResult::new(validation::finite(distance)?));
    }
    validation::working_shape(n, m, algorithm, output)?;
    let result = if output.has_matrix() {
        check_full_matrix(n, m)?;
        edwp_full_matrix(first, second, model)
    } else {
        edwp_rolling_array_with_scratch(first, second, model, &mut Scratch::new())
    };
    Ok(validation::dp(result)?)
}

/// EDwP's stationarity check uses exact position equality, not edge lengths:
/// roundoff can make spherical aliases have nonzero length, and underflow can
/// make genuinely moving paths appear to have zero length.
fn stationary_distance(
    first: &impl CoordSequence,
    second: &impl CoordSequence,
    model: DistanceType,
) -> Option<f64> {
    fn origin(traj: &impl CoordSequence, model: DistanceType) -> Option<[f64; 2]> {
        let first = traj.get(0);
        let spherical = model == DistanceType::Spherical;
        let (x, y) = (first.x(), first.y());
        let pole = spherical && y.abs() == 90.0;
        // Reduce each longitude separately: their difference can round to an
        // apparent multiple of 360. The shared helper keeps the same exact
        // periodic adjustments used by the spherical distance kernel.
        let lon = if pole {
            0.0
        } else if spherical {
            normalize_longitude_degrees(x)
        } else {
            x
        };
        (1..traj.len())
            .all(|i| {
                let p = traj.get(i);
                p.y() == y
                    && (pole
                        || p.x() == x
                        || (spherical && normalize_longitude_degrees(p.x()) == lon))
            })
            .then_some([lon, y])
    }

    let mut p = origin(first, model)?;
    let mut q = origin(second, model)?;
    if model == DistanceType::Spherical {
        // Longitude is immaterial at a pole. Evaluate along the meridian
        // through the other point rather than picking an arbitrary one.
        if p[1].abs() == 90.0 {
            p[0] = q[0];
        } else if q[1].abs() == 90.0 {
            q[0] = p[0];
        }
    }
    Some(dist_fn(model, &p, &q))
}

pub(crate) fn edwp_with_scratch(
    traj1: &impl CoordSequence,
    traj2: &impl CoordSequence,
    distance_type: DistanceType,
    scratch: &mut Scratch,
) -> DpResult {
    if let Some(distance) = stationary_distance(traj1, traj2, distance_type) {
        return DpResult::new(distance);
    }
    edwp_rolling_array_with_scratch(traj1, traj2, distance_type, scratch)
}

/// Fill each edge buffer once. Moving paths for which normalization underflows
/// or overflows still produce a checked non-finite-result error, without DP.
fn edge_lengths(
    traj: &impl CoordSequence,
    distance_type: DistanceType,
    lengths: &mut [f64],
) -> f64 {
    for (i, slot) in lengths.iter_mut().enumerate() {
        *slot = dist_fn(distance_type, &traj.get(i), &traj.get(i + 1));
    }
    lengths.iter().sum()
}

fn invalid_normalization(total: f64) -> Option<DpResult> {
    if total == 0.0 {
        Some(DpResult::new(f64::NAN))
    } else if !total.is_finite() {
        Some(DpResult::new(total))
    } else {
        None
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditOp {
    Diagonal,
    Row,
    Column,
}

fn select_edit(diagonal: f64, row: f64, column: f64, prefer_column: bool) -> EditOp {
    if diagonal <= column && diagonal <= row {
        EditOp::Diagonal
    } else if column < row || (column == row && prefer_column) {
        EditOp::Column
    } else {
        EditOp::Row
    }
}

/// Resolve an exact row/column score tie with a total order on the two
/// trajectories. Comparing the second trajectory against the first reverses
/// when the inputs are swapped, so the same physical candidate wins in swapped
/// runs and the score is symmetric. Length is the primary key, preserving the
/// legacy preference for inserting from the longer trajectory; equal-length
/// ties compare the coordinate sequences lexicographically. `-0.0` and `+0.0`
/// compare equal because both are finite coordinates.
fn prefer_column_on_score_tie(first: &impl CoordSequence, second: &impl CoordSequence) -> bool {
    if second.len() != first.len() {
        return second.len() > first.len();
    }
    for i in 0..first.len() {
        let a = first.get(i);
        let b = second.get(i);
        for (lhs, rhs) in [(a.x(), b.x()), (a.y(), b.y())] {
            if rhs < lhs {
                return false;
            }
            if rhs > lhs {
                return true;
            }
        }
    }
    false
}

/// EDwP with full matrix computation
///
/// This version computes and stores the full DP matrix, which is useful for
/// debugging and analysis but uses O(n*m) memory.
fn edwp_full_matrix(
    traj1: &impl CoordSequence,
    traj2: &impl CoordSequence,
    distance_type: DistanceType,
) -> DpResult {
    let t1_len = traj1.len();
    let t2_len = traj2.len();

    let mut t1_edge_length = vec![0.0; t1_len - 1];
    let mut t2_edge_length = vec![0.0; t2_len - 1];
    let total_length = edge_lengths(traj1, distance_type, &mut t1_edge_length)
        + edge_lengths(traj2, distance_type, &mut t2_edge_length);
    if let Some(result) = invalid_normalization(total_length) {
        return result;
    }

    let prefer_column_tie = prefer_column_on_score_tie(traj1, traj2);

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
            let mut row_delta = f64::INFINITY;
            let mut col_delta = f64::INFINITY;
            let mut row_spatial_score = f64::INFINITY;
            let mut col_spatial_score = f64::INFINITY;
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
            match select_edit(
                diag_score,
                row_spatial_score,
                col_spatial_score,
                prefer_column_tie,
            ) {
                EditOp::Diagonal => {
                    value[i][j] = diag_score;
                    delta[i][j] = diag_score - value[i - 1][j - 1];
                    col_edits[i][j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                    row_edits[i][j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
                }
                EditOp::Column => {
                    value[i][j] = col_spatial_score;
                    delta[i][j] = col_spatial_score - col_delta;
                    col_edits[i][j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                    row_edits[i][j] = t1_insert.unwrap_or((traj1.get(i).x(), traj1.get(i).y()));
                }
                EditOp::Row => {
                    value[i][j] = row_spatial_score;
                    delta[i][j] = row_spatial_score - row_delta;
                    col_edits[i][j] = t2_insert.unwrap_or((traj2.get(j).x(), traj2.get(j).y()));
                    row_edits[i][j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
                }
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
/// This version uses O(m) rolling DP workspace (two rows plus the rolling
/// edit arrays, where m is the second trajectory length) by only keeping the
/// previous row. The segment-length arrays for both trajectories add O(n+m),
/// so total auxiliary space is O(n+m). This is the recommended version for
/// production use.
#[allow(clippy::too_many_arguments)]
fn edwp_rolling_core<'a, T: CoordSequence, U: CoordSequence>(
    traj1: &T,
    traj2: &U,
    distance_type: DistanceType,
    total_length: f64,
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
    let prefer_column_tie = prefer_column_on_score_tie(traj1, traj2);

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
            let mut row_delta = f64::INFINITY;
            let mut col_delta = f64::INFINITY;
            let mut row_spatial_score = f64::INFINITY;
            let mut col_spatial_score = f64::INFINITY;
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
            match select_edit(
                diag_score,
                row_spatial_score,
                col_spatial_score,
                prefer_column_tie,
            ) {
                EditOp::Diagonal => {
                    curr_value[j] = diag_score;
                    curr_delta[j] = diag_score - prev_value[j - 1];
                    curr_col_edits[j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                    curr_row_edits[j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
                }
                EditOp::Column => {
                    curr_value[j] = col_spatial_score;
                    curr_delta[j] = col_spatial_score - col_delta;
                    curr_col_edits[j] = (traj2.get(j - 1).x(), traj2.get(j - 1).y());
                    curr_row_edits[j] = t1_insert.unwrap_or((traj1.get(i).x(), traj1.get(i).y()));
                }
                EditOp::Row => {
                    curr_value[j] = row_spatial_score;
                    curr_delta[j] = row_spatial_score - row_delta;
                    curr_col_edits[j] = t2_insert.unwrap_or((traj2.get(j).x(), traj2.get(j).y()));
                    curr_row_edits[j] = (traj1.get(i - 1).x(), traj1.get(i - 1).y());
                }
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

fn edwp_rolling_array_with_scratch(
    traj1: &impl CoordSequence,
    traj2: &impl CoordSequence,
    distance_type: DistanceType,
    scratch: &mut Scratch,
) -> DpResult {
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

    let t1_edge_length = f64_slice(lengths_a, t1_len - 1);
    let t2_edge_length = f64_slice(lengths_b, t2_len - 1);
    let total_length = edge_lengths(traj1, distance_type, t1_edge_length)
        + edge_lengths(traj2, distance_type, t2_edge_length);
    if let Some(result) = invalid_normalization(total_length) {
        return result;
    }

    let (prev_value, curr_value) = f64_rows_pair(edwp_value, t2_len);
    let (prev_delta, curr_delta) = f64_rows_pair(edwp_delta, t2_len);
    let (prev_col_edits, curr_col_edits) = rows_pair(edwp_col_edits, t2_len, (0.0, 0.0));
    let (prev_row_edits, curr_row_edits) = rows_pair(edwp_row_edits, t2_len, (0.0, 0.0));

    let distance = edwp_rolling_core(
        traj1,
        traj2,
        distance_type,
        total_length,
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

    fn edwp(traj1: &impl CoordSequence, traj2: &impl CoordSequence, full: bool) -> DpResult {
        edwp_with_distance_type(traj1, traj2, full, DistanceType::Euclidean)
    }

    fn edwp_with_distance_type(
        traj1: &impl CoordSequence,
        traj2: &impl CoordSequence,
        full: bool,
        model: DistanceType,
    ) -> DpResult {
        let output = if full {
            DpOutput::WithMatrix
        } else {
            DpOutput::DistanceOnly
        };
        crate::edwp(traj1, traj2, model, output).unwrap()
    }

    #[test]
    fn tie_policy_uses_diagonal_priority_and_stable_trajectory_order() {
        assert_eq!(select_edit(1.0, 1.0, 1.0, true), EditOp::Diagonal);
        assert_eq!(select_edit(1.0, 1.0, 1.0, false), EditOp::Diagonal);
        assert_eq!(select_edit(2.0, 1.0, 1.0, true), EditOp::Column);
        assert_eq!(select_edit(2.0, 1.0, 1.0, false), EditOp::Row);
        assert_eq!(select_edit(2.0, 1.5, 1.0, true), EditOp::Column);
        assert_eq!(select_edit(2.0, 1.0, 1.5, false), EditOp::Row);

        let short = [[0.0, 0.0], [1.0, 0.0]];
        let long = [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]];
        assert!(prefer_column_on_score_tie(&short, &long));
        assert!(!prefer_column_on_score_tie(&long, &short));
        let high = [[0.0, 0.0], [2.0, 0.0]];
        assert!(prefer_column_on_score_tie(&short, &high));
        assert!(!prefer_column_on_score_tie(&high, &short));
        let negative_zero = [[-0.0, 0.0], [1.0, -0.0]];
        let positive_zero = [[0.0, 0.0], [1.0, 0.0]];
        assert!(!prefer_column_on_score_tie(&negative_zero, &positive_zero));
        assert!(!prefer_column_on_score_tie(&positive_zero, &negative_zero));
    }

    #[test]
    fn test_edwp_tiny_segment_projection_is_not_degenerate() {
        // Squaring the tiny segment underflows to zero, but the segment is not
        // zero-length: projecting the apex point onto it must leave distance s.
        let s = 1e-200;
        let base = [[0.0, 0.0], [2.0 * s, 0.0]];
        let apex = [[0.0, 0.0], [s, s], [2.0 * s, 0.0]];
        for full in [false, true] {
            let result = edwp(&base, &apex, full);
            assert!(
                (result.distance - s).abs() < s * 1e-12,
                "full={full}: expected {s}, got {}",
                result.distance
            );
        }
        // A genuinely zero-length segment keeps its probe semantics.
        assert_eq!(
            project_point_to_segment(&[3.0, 4.0], &[1.0, 1.0], &[1.0, 1.0]),
            (3.0, 4.0)
        );
    }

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
    fn test_edwp_one_stationary_side_still_runs_dp() {
        let result = edwp(&[[1.0, 2.0]; 2], &[[4.0, 6.0], [7.0, 8.0]], true);
        assert!(result.distance > 0.0);
        assert!(result.matrix.is_some());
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
    fn test_edwp_spherical_full_matrix_matches_rolling() {
        let (t1, t2) = (g1(), g2());
        let full = edwp_with_distance_type(&t1, &t2, true, DistanceType::Spherical);
        let roll = edwp_with_distance_type(&t1, &t2, false, DistanceType::Spherical);
        assert_eq!(full.distance, roll.distance);
        let m = full.matrix.unwrap();
        assert_eq!(m[t1.len() * t2.len() - 1], roll.distance);
    }
}
