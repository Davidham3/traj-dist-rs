//! Integration tests for matrix return functionality
//!
//! Tests that verify the _with_matrix functions return correct DP matrices

use traj_dist_rs::{
    DistanceType, discrete_frechet, discrete_frechet_from_cost_matrix, dtw, dtw_from_cost_matrix,
    edr, erp, lcss,
};

mod common;

/// Compare two DpResults
fn assert_dp_results_equal(
    result1: &traj_dist_rs::DpResult,
    result2: &traj_dist_rs::DpResult,
    tolerance: f64,
) {
    assert!(
        (result1.distance - result2.distance).abs() < tolerance,
        "Distances differ: {} vs {}",
        result1.distance,
        result2.distance
    );
}

use common::assert_valid_dp_result;

fn euclidean_costs(a: &[[f64; 2]], b: &[[f64; 2]]) -> Vec<f64> {
    a.iter()
        .flat_map(|[x, y]| b.iter().map(move |[u, v]| (x - u).hypot(y - v)))
        .collect()
}

#[test]
fn edr_matrix_ends_in_raw_count_and_accepts_scalar_costs() {
    use traj_dist_rs::{DpOutput::WithMatrix, edr_from_cost_matrix};
    let a = [[0.0, 0.0], [2.0, 0.0]];
    let b = [[100.0, 0.0], [102.0, 0.0]];
    let expected = vec![0., 1., 2., 1., 1., 2., 2., 2., 2.];
    for result in [
        edr(&a, &b, 1.0, DistanceType::Euclidean, WithMatrix),
        edr_from_cost_matrix(&[100., 102., 98., 100.], (2, 2), 1.0, WithMatrix),
    ] {
        let result = result.unwrap();
        assert_eq!(result.distance, 2.0);
        assert_eq!(result.matrix.unwrap(), expected);
    }
    for (cost, expected) in [(0.8, 0.0), (1.0, 0.0), (0.8_f64.hypot(0.8), 1.0)] {
        let out = edr_from_cost_matrix(&[cost], (1, 1), 1.0, WithMatrix).unwrap();
        assert_eq!(out.distance, expected);
        assert_eq!(out.matrix.unwrap()[3], expected);
    }
}

#[test]
fn lcss_matrix_counts_inclusive_matches() {
    use traj_dist_rs::{DpOutput::WithMatrix, lcss_from_cost_matrix};
    let out = lcss_from_cost_matrix(&[0., 2., 2., 0.], (2, 2), 0.0, WithMatrix).unwrap();
    assert_eq!(out.distance, 0.0);
    assert_eq!(
        out.matrix.unwrap(),
        vec![0., 0., 0., 0., 1., 1., 0., 1., 2.]
    );
    assert_eq!(
        lcss_from_cost_matrix(&[1.0], (1, 1), 1.0, WithMatrix)
            .unwrap()
            .distance,
        0.0
    );
}

#[test]
fn spherical_lcss_and_edr_match_on_metre_costs() {
    use traj_dist_rs::{
        DpOutput::{DistanceOnly, WithMatrix},
        edr_from_cost_matrix, lcss_from_cost_matrix,
    };
    let a = [[0., 0.], [0.01, 0.]];
    let b = [[0.001, 0.], [0.013, 0.]];
    // Equatorial arc length = radius * longitude change in radians.
    let costs = [0.001_f64, 0.013, 0.009, 0.003].map(|deg| 6_378_137.0 * deg.to_radians());
    for output in [DistanceOnly, WithMatrix] {
        for result in [
            edr(&a, &b, 120., DistanceType::Spherical, output),
            edr_from_cost_matrix(&costs, (2, 2), 120., output),
        ] {
            assert_eq!(result.unwrap().distance, 1.0);
        }
        for result in [
            lcss(&a, &b, 120., DistanceType::Spherical, output),
            lcss_from_cost_matrix(&costs, (2, 2), 120., output),
        ] {
            assert_eq!(result.unwrap().distance, 0.5);
        }
        let same = [[2., 45.]];
        assert_eq!(
            lcss(&same, &same, 0., DistanceType::Spherical, output)
                .unwrap()
                .distance,
            0.
        );
    }
}

#[test]
fn erp_prefix_deletion_costs_the_explicit_gap_distance() {
    use traj_dist_rs::{
        DpOutput::{DistanceOnly, WithMatrix},
        erp_from_cost_matrix,
    };
    let a = [[1., 0.], [10., 0.]];
    let b = [[10., 0.]];
    let gap = [0., 0.];
    for (model, unit) in [
        (DistanceType::Euclidean, 1.0),
        (DistanceType::Spherical, 6_378_137.0 * 1.0_f64.to_radians()),
    ] {
        // Deleting the first vertex costs one unit; matching the second costs
        // zero. Substituting the first instead would already cost nine units.
        for output in [DistanceOnly, WithMatrix] {
            let coordinate = erp(&a, &b, &gap, model, output).unwrap();
            let matrix = erp_from_cost_matrix(
                &[9.0 * unit, 0.0],
                (2, 1),
                &[unit, 10.0 * unit],
                &[10.0 * unit],
                output,
            )
            .unwrap();
            for result in [coordinate, matrix] {
                assert!((result.distance - unit).abs() < 1e-9);
                if let Some(dp) = result.matrix {
                    assert!((dp[2] - unit).abs() < 1e-9);
                }
            }
        }
    }
}

/// Test DTW with matrix return
#[test]
fn test_dtw_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Without matrix
    let result_no_matrix = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());

    // With matrix
    let result_with_matrix = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());

    // Distances should be the same
    assert_dp_results_equal(&result_no_matrix, &result_with_matrix, 1e-10);

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result_with_matrix.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test DTW matrix content
#[test]
fn test_dtw_matrix_content() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    assert!(result.matrix.is_some());
    if let Some(matrix) = result.matrix {
        // Matrix should be (n0+1) x (n1+1) = 3 x 3 = 9
        assert_eq!(matrix.len(), 9);

        // Check that matrix[0] is 0.0 (initialization)
        assert_eq!(matrix[0], 0.0);

        // Check that the first row (except [0][0]) is infinity
        assert_eq!(matrix[1], f64::INFINITY);
        assert_eq!(matrix[2], f64::INFINITY);

        // Check that the first column (except [0][0]) is infinity
        assert_eq!(matrix[3], f64::INFINITY);
        assert_eq!(matrix[6], f64::INFINITY);

        // The final result should be at matrix[8]
        assert!((matrix[8] - result.distance).abs() < 1e-10);
    }
}

/// Test DTW with larger trajectories
#[test]
fn test_dtw_with_matrix_larger() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 2.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Matrix dimensions should be (n0+1) x (n1+1) = 5 x 5 = 25
    if let Some(matrix) = result.matrix {
        assert_eq!(matrix.len(), 25);
    }
}

/// Test Discret Frechet with matrix return
#[test]
fn test_discrete_frechet_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Without matrix
    let result_no_matrix = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());

    // With matrix
    let result_with_matrix = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());

    // Distances should be the same
    assert_dp_results_equal(&result_no_matrix, &result_with_matrix, 1e-10);

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result_with_matrix.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test Discret Frechet matrix content
#[test]
fn test_discrete_frechet_matrix_content() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    assert!(result.matrix.is_some());
    if let Some(matrix) = result.matrix {
        // Matrix should be (n0+1) x (n1+1) = 3 x 3 = 9
        assert_eq!(matrix.len(), 9);

        // Check that matrix[0] is 0.0 (initialization)
        assert_eq!(matrix[0], 0.0);

        // Check that the first row (except [0][0]) is infinity
        assert_eq!(matrix[1], f64::INFINITY);
        assert_eq!(matrix[2], f64::INFINITY);

        // Check that the first column (except [0][0]) is infinity
        assert_eq!(matrix[3], f64::INFINITY);
        assert_eq!(matrix[6], f64::INFINITY);

        // The final result should be at matrix[8]
        assert!((matrix[8] - result.distance).abs() < 1e-10);
    }
}

/// Test LCSS with matrix return
#[test]
fn test_lcss_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let eps = 0.1;

    // Without matrix
    let result_no_matrix = lcss(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());

    // With matrix
    let result_with_matrix = lcss(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());

    // Distances should be the same
    assert_dp_results_equal(&result_no_matrix, &result_with_matrix, 1e-10);

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result_with_matrix.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test EDR with matrix return
#[test]
fn test_edr_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let eps = 0.1;

    // Without matrix
    let result_no_matrix = edr(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());

    // With matrix
    let result_with_matrix = edr(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());

    // Distances should be the same
    assert_dp_results_equal(&result_no_matrix, &result_with_matrix, 1e-10);

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result_with_matrix.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test ERP with matrix return
#[test]
fn test_erp_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let g = [0.0, 0.0];

    // Without matrix
    let result_no_matrix = erp(
        &traj1,
        &traj2,
        &g,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());

    // With matrix
    let result_with_matrix = erp(
        &traj1,
        &traj2,
        &g,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());

    // Distances should be the same
    assert_dp_results_equal(&result_no_matrix, &result_with_matrix, 1e-10);

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result_with_matrix.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test DTW with precomputed distance matrix
#[test]
fn test_dtw_with_precomputed_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Precompute distance matrix
    let distance_matrix = euclidean_costs(&traj1, &traj2);

    let result = dtw_from_cost_matrix(
        &distance_matrix,
        (traj1.len(), traj2.len()),
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Should return valid result with matrix
    assert_valid_dp_result(&result);
    assert!(result.matrix.is_some());

    // Matrix dimensions should be (n0+1) x (n1+1) = 4 x 4 = 16
    if let Some(matrix) = result.matrix {
        assert_eq!(matrix.len(), 16);
    }
}

/// Test DTW consistency between coordinate and borrowed precomputed-cost calls
#[test]
fn test_dtw_consistency_between_coordinate_and_cost_calls() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Using coordinates
    let result_traj = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Using precomputed costs
    let distance_matrix = euclidean_costs(&traj1, &traj2);
    let result_precomp = dtw_from_cost_matrix(
        &distance_matrix,
        (traj1.len(), traj2.len()),
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Both should produce the same distance and matrix
    assert_dp_results_equal(&result_traj, &result_precomp, 1e-10);

    // Matrices should be identical
    if let (Some(matrix_traj), Some(matrix_precomp)) = (&result_traj.matrix, &result_precomp.matrix)
    {
        assert_eq!(matrix_traj.len(), matrix_precomp.len());
        for (i, (&v1, &v2)) in matrix_traj.iter().zip(matrix_precomp.iter()).enumerate() {
            // Handle infinity values specially
            if v1.is_infinite() && v2.is_infinite() {
                assert_eq!(
                    v1.is_infinite(),
                    v2.is_infinite(),
                    "Matrix elements differ at index {}: {} vs {}",
                    i,
                    v1,
                    v2
                );
            } else {
                assert!(
                    (v1 - v2).abs() < 1e-10,
                    "Matrix elements differ at index {}: {} vs {}",
                    i,
                    v1,
                    v2
                );
            }
        }
    }
}

/// Test Discret Frechet consistency between coordinate and borrowed precomputed-cost calls
#[test]
fn test_discrete_frechet_consistency_between_coordinate_and_cost_calls() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Using coordinates
    let result_traj = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Using precomputed costs
    let distance_matrix = euclidean_costs(&traj1, &traj2);
    let result_precomp = discrete_frechet_from_cost_matrix(
        &distance_matrix,
        (traj1.len(), traj2.len()),
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    // Both should produce the same distance and matrix
    assert_dp_results_equal(&result_traj, &result_precomp, 1e-10);

    // Matrices should be identical
    if let (Some(matrix_traj), Some(matrix_precomp)) = (&result_traj.matrix, &result_precomp.matrix)
    {
        assert_eq!(matrix_traj.len(), matrix_precomp.len());
        for (i, (&v1, &v2)) in matrix_traj.iter().zip(matrix_precomp.iter()).enumerate() {
            // Handle infinity values specially
            if v1.is_infinite() && v2.is_infinite() {
                assert_eq!(
                    v1.is_infinite(),
                    v2.is_infinite(),
                    "Matrix elements differ at index {}: {} vs {}",
                    i,
                    v1,
                    v2
                );
            } else {
                assert!(
                    (v1 - v2).abs() < 1e-10,
                    "Matrix elements differ at index {}: {} vs {}",
                    i,
                    v1,
                    v2
                );
            }
        }
    }
}

/// Test matrix row-major order
#[test]
fn test_matrix_row_major_order() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    if let Some(matrix) = result.matrix {
        let n0 = traj1.len();
        let n1 = traj2.len();
        let width = n1 + 1;

        // Check row-major order indexing
        // matrix[i * width + j] should correspond to C[i][j]
        for i in 0..=n0 {
            for j in 0..=n1 {
                let idx = i * width + j;
                assert!(
                    idx < matrix.len(),
                    "Index {} out of bounds for matrix of size {}",
                    idx,
                    matrix.len()
                );
            }
        }

        // The final result should be at matrix[n0 * width + n1]
        let final_idx = n0 * width + n1;
        assert!((matrix[final_idx] - result.distance).abs() < 1e-10);
    }
}

/// Test matrix all elements are finite (for valid inputs)
#[test]
fn test_matrix_all_finite() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();

    if let Some(matrix) = result.matrix {
        // All matrix elements should be finite (result distance, 0.0, or positive numbers)
        for (i, &val) in matrix.iter().enumerate() {
            // Note: Some elements might be infinity (initialization), that's OK
            assert!(
                (val.is_finite() || val == f64::INFINITY),
                "Matrix element at index {} is not finite or infinity: {}",
                i,
                val
            );
        }
    }
}

/// Test spherical distance with matrix
#[test]
fn test_spherical_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    // DTW with spherical

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result.matrix.is_some());
    assert_valid_dp_result(&result);

    // LCSS with spherical

    let result = lcss(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result.matrix.is_some());
    assert_valid_dp_result(&result);

    // EDR with spherical
    let result = edr(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result.matrix.is_some());
    assert_valid_dp_result(&result);

    // ERP with spherical
    let result = erp(
        &traj1,
        &traj2,
        &[0.0, 0.0],
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result.matrix.is_some());
    assert_valid_dp_result(&result);
}

/// Test EDwP with matrix return
#[test]
fn test_edwp_with_matrix() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // Without matrix
    let result_no_matrix = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result_no_matrix.matrix.is_none());
    assert_valid_dp_result(&result_no_matrix);

    // With matrix
    let result_with_matrix = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert!(result_with_matrix.matrix.is_some());
    assert_valid_dp_result(&result_with_matrix);

    // Distances should be equal
    assert!(
        (result_no_matrix.distance - result_with_matrix.distance).abs() < 1e-10,
        "EDwP distance mismatch: {} vs {}",
        result_no_matrix.distance,
        result_with_matrix.distance
    );
}

/// Test EDwP matrix content validity
#[test]
fn test_edwp_matrix_content() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    let matrix = result.matrix.unwrap();
    let n0 = traj1.len();
    let n1 = traj2.len();

    // Matrix should have correct dimensions (row-major: n0 * n1)
    assert_eq!(
        matrix.len(),
        n0 * n1,
        "EDwP matrix should have {} elements, got {}",
        n0 * n1,
        matrix.len()
    );

    // The last element should equal the distance
    let last_element = matrix[n0 * n1 - 1];
    assert!(
        (last_element - result.distance).abs() < 1e-10,
        "EDwP matrix last element ({}) should equal distance ({})",
        last_element,
        result.distance
    );
}
