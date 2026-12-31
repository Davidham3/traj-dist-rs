//! Integration tests for all algorithms
//!
//! Tests correctness of all distance algorithms

use traj_dist_rs::{
    DistanceType, discrete_frechet, dtw, edr, erp, erp_compat_traj_dist, hausdorff, lcss, sspd,
};

mod common;
use common::{assert_valid_distance, assert_valid_dp_result};

/// Test SSPD algorithm
#[test]
fn test_sspd_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
    assert!(
        dist > 0.0,
        "SSPD should give positive distance for different trajectories"
    );
}

/// Test SSPD with spherical distance
#[test]
fn test_sspd_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let dist = sspd(&traj1, &traj2, DistanceType::Spherical).unwrap();
    assert_valid_distance(dist);
    assert!(
        dist > 0.0,
        "SSPD should give positive distance for different trajectories"
    );
}

/// Test SSPD symmetry property
#[test]
fn test_sspd_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let dist12 = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    let dist21 = sspd(&traj2, &traj1, DistanceType::Euclidean).unwrap();

    // SSPD should be symmetric
    assert!(
        (dist12 - dist21).abs() < 1e-10,
        "SSPD should be symmetric: {} vs {}",
        dist12,
        dist21
    );
}

/// Test DTW algorithm
#[test]
fn test_dtw_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "DTW should give positive distance for different trajectories"
    );
}

/// Test DTW with spherical distance
#[test]
fn test_dtw_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "DTW should give positive distance for different trajectories"
    );
}

/// Test DTW symmetry property
#[test]
fn test_dtw_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result1 = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    let result2 = dtw(
        &traj2,
        &traj1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // DTW should be symmetric
    assert!(
        (result1.distance - result2.distance).abs() < 1e-10,
        "DTW should be symmetric: {} vs {}",
        result1.distance,
        result2.distance
    );
}

/// Test Discret Frechet algorithm
#[test]
fn test_discrete_frechet_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "Discret Frechet should give positive distance for different trajectories"
    );
}

/// Test Discret Frechet symmetry property
#[test]
fn test_discrete_frechet_integer_grid_regression() {
    let a = [[2.0, 0.0], [0.0, 1.0], [1.0, 4.0], [4.0, 4.0], [3.0, 3.0]];
    let b = [[1.0, 3.0], [2.0, 0.0], [0.0, 2.0], [2.0, 1.0]];

    // The standard min-max recurrence gives sqrt(10). Shapely 2.2.0 with
    // GEOS 3.14.1 returned sqrt(13) for this pair without densification.
    let expected = 10.0_f64.sqrt();

    for use_full_matrix in [false, true] {
        for (order, result) in [
            (
                "a → b",
                discrete_frechet(
                    &a,
                    &b,
                    DistanceType::Euclidean,
                    if use_full_matrix {
                        traj_dist_rs::DpOutput::WithMatrix
                    } else {
                        traj_dist_rs::DpOutput::DistanceOnly
                    },
                )
                .unwrap(),
            ),
            (
                "b → a",
                discrete_frechet(
                    &b,
                    &a,
                    DistanceType::Euclidean,
                    if use_full_matrix {
                        traj_dist_rs::DpOutput::WithMatrix
                    } else {
                        traj_dist_rs::DpOutput::DistanceOnly
                    },
                )
                .unwrap(),
            ),
        ] {
            assert!(
                (result.distance - expected).abs() <= 1e-12,
                "{order}, use_full_matrix={use_full_matrix}: expected {expected}, got {}",
                result.distance
            );
            assert_eq!(result.matrix.is_some(), use_full_matrix);
        }
    }
}

#[test]
fn test_discrete_frechet_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result1 = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    let result2 = discrete_frechet(
        &traj2,
        &traj1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // Discret Frechet should be symmetric
    assert!(
        (result1.distance - result2.distance).abs() < 1e-10,
        "Discret Frechet should be symmetric: {} vs {}",
        result1.distance,
        result2.distance
    );
}

/// Test Hausdorff algorithm
#[test]
fn test_hausdorff_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();

    assert_valid_distance(dist);
    assert!(
        dist > 0.0,
        "Hausdorff should give positive distance for different trajectories"
    );
}

/// Test Hausdorff with spherical distance
#[test]
fn test_hausdorff_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let dist = hausdorff(&traj1, &traj2, DistanceType::Spherical).unwrap();

    assert_valid_distance(dist);
    assert!(
        dist > 0.0,
        "Hausdorff should give positive distance for different trajectories"
    );
}

/// Test Hausdorff symmetry property
#[test]
fn test_hausdorff_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let dist12 = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    let dist21 = hausdorff(&traj2, &traj1, DistanceType::Euclidean).unwrap();

    // Hausdorff should be symmetric
    assert!(
        (dist12 - dist21).abs() < 1e-10,
        "Hausdorff should be symmetric: {} vs {}",
        dist12,
        dist21
    );
}

/// Test LCSS algorithm
#[test]
fn test_lcss_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.1], [1.0, 1.1], [2.0, 2.1]];

    let eps = 0.2;

    let result = lcss(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    // With small epsilon, distance should be positive
    assert!(
        result.distance >= 0.0 && result.distance <= 1.0,
        "LCSS distance should be in [0, 1]"
    );
}

/// Test LCSS with spherical distance
#[test]
fn test_lcss_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.01], [1.0, 1.01]];

    let eps = 0.1;

    let result = lcss(
        &traj1,
        &traj2,
        eps,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance >= 0.0 && result.distance <= 1.0,
        "LCSS distance should be in [0, 1]"
    );
}

/// Test LCSS symmetry property
#[test]
fn test_lcss_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let eps = 0.1;

    let result1 = lcss(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    let result2 = lcss(
        &traj2,
        &traj1,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // LCSS should be symmetric
    assert!(
        (result1.distance - result2.distance).abs() < 1e-10,
        "LCSS should be symmetric: {} vs {}",
        result1.distance,
        result2.distance
    );
}

/// Test EDR algorithm
#[test]
fn test_edr_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.1], [1.0, 1.1], [2.0, 2.1]];

    let eps = 0.2;

    let result = edr(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    // With small epsilon, distance should be small
    assert!(
        result.distance >= 0.0,
        "EDR distance should be non-negative"
    );
}

/// Test EDR with spherical distance
#[test]
fn test_edr_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.01], [1.0, 1.01]];

    let eps = 0.1;

    let result = edr(
        &traj1,
        &traj2,
        eps,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance >= 0.0,
        "EDR distance should be non-negative"
    );
}

/// Test EDR symmetry property
#[test]
fn test_edr_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let eps = 0.1;

    let result1 = edr(
        &traj1,
        &traj2,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    let result2 = edr(
        &traj2,
        &traj1,
        eps,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // EDR should be symmetric
    assert!(
        (result1.distance - result2.distance).abs() < 1e-10,
        "EDR should be symmetric: {} vs {}",
        result1.distance,
        result2.distance
    );
}

/// Test ERP standard algorithm
#[test]
fn test_erp_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let g = [0.0, 0.0];

    let result = erp(
        &traj1,
        &traj2,
        &g,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "ERP should give positive distance for different trajectories"
    );
}

/// Test ERP with spherical distance
#[test]
fn test_erp_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let g = [0.0, 0.0];

    let result = erp(
        &traj1,
        &traj2,
        &g,
        DistanceType::Spherical,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "ERP should give positive distance for different trajectories"
    );
}

/// Test ERP compat_traj_dist algorithm
#[test]
fn test_erp_compat_traj_dist() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let g = [0.0, 0.0];

    let result = erp_compat_traj_dist(
        &traj1,
        &traj2,
        &g,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "ERP compat should give positive distance for different trajectories"
    );
}

/// Test algorithm monotonicity (identical trajectories should have smallest distance)
#[test]
fn test_algorithm_monotonicity() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj3: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // DTW

    let dist_12 = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;

    let dist_13 = dtw(
        &traj1,
        &traj3,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;

    assert!(
        dist_12 < dist_13,
        "Identical trajectories should have smaller distance"
    );

    // Hausdorff
    let dist_12 = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    let dist_13 = hausdorff(&traj1, &traj3, DistanceType::Euclidean).unwrap();

    assert!(
        dist_12 < dist_13,
        "Identical trajectories should have smaller distance"
    );
}

/// Test all algorithms with same trajectory pair
#[test]
fn test_all_algorithms_same_pair() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    // SSPD
    let dist_sspd = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist_sspd);

    // DTW

    let dist_dtw = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert_valid_distance(dist_dtw);

    // Discret Frechet
    let dist_frechet = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert_valid_distance(dist_frechet);

    // Hausdorff
    let dist_hausdorff = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist_hausdorff);

    // LCSS
    let dist_lcss = lcss(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert!((0.0..=1.0).contains(&dist_lcss));

    // EDR
    let dist_edr = edr(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert_valid_distance(dist_edr);

    // ERP
    let dist_erp = erp(
        &traj1,
        &traj2,
        &[0.0, 0.0],
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert_valid_distance(dist_erp);
}

/// Test algorithms with increasing trajectory lengths
#[test]
fn test_algorithms_increasing_length() {
    let base_traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // Create trajectories with increasing lengths
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let traj3: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]];

    // SSPD
    let dist_2 = sspd(&base_traj, &traj2, DistanceType::Euclidean).unwrap();
    let dist_3 = sspd(&base_traj, &traj3, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist_2);
    assert_valid_distance(dist_3);

    // DTW

    let dtw_2 = dtw(
        &base_traj,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;

    let dtw_3 = dtw(
        &base_traj,
        &traj3,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;

    assert_valid_distance(dtw_2);
    assert_valid_distance(dtw_3);

    // Hausdorff
    let hausdorff_2 = hausdorff(&base_traj, &traj2, DistanceType::Euclidean).unwrap();
    let hausdorff_3 = hausdorff(&base_traj, &traj3, DistanceType::Euclidean).unwrap();

    assert_valid_distance(hausdorff_2);
    assert_valid_distance(hausdorff_3);
}

/// Test algorithms with very close trajectories
#[test]
fn test_algorithms_very_close_trajectories() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.001, 0.001], [1.001, 1.001], [2.001, 2.001]];

    // SSPD
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert!(
        dist < 0.01,
        "Very close trajectories should have small distance"
    );

    // DTW

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(
        result.distance < 0.01,
        "Very close trajectories should have small distance"
    );

    // Hausdorff
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert!(
        dist < 0.01,
        "Very close trajectories should have small distance"
    );
}

/// Test algorithms with orthogonal trajectories
#[test]
fn test_algorithms_orthogonal_trajectories() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]; // Horizontal
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]; // Vertical

    // SSPD
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
}

/// Test EDwP algorithm
#[test]
fn test_edwp_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "EDwP should give positive distance for different trajectories"
    );
}

/// Test EDwP symmetry property
#[test]
fn test_edwp_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let result1 = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    let result2 = traj_dist_rs::edwp(
        &traj2,
        &traj1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // EDwP should be symmetric
    assert!(
        (result1.distance - result2.distance).abs() < 1e-10,
        "EDwP should be symmetric: {} vs {}",
        result1.distance,
        result2.distance
    );
}

/// Test EDwP consistency between full matrix and rolling array modes
#[test]
fn test_edwp_consistency_between_modes() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result_full = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    let result_rolling = traj_dist_rs::edwp(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();

    // Both should produce the same distance
    assert!(
        (result_full.distance - result_rolling.distance).abs() < 1e-10,
        "EDwP distance mismatch between full matrix and rolling array modes: full={}, rolling={}",
        result_full.distance,
        result_rolling.distance
    );

    // Full matrix should return a matrix
    assert!(result_full.matrix.is_some());
    assert_eq!(
        result_full.matrix.as_ref().unwrap().len(),
        traj1.len() * traj2.len()
    );

    // Rolling array should not return a matrix
    assert!(result_rolling.matrix.is_none());
}

/// P2: EDR dual conventions — paper and traj-dist-compat diverge on the prefix
/// fixture, and the batch Metric paths must agree with the pairwise functions.
#[test]
fn test_edr_dual_convention_pairwise_vs_batch() {
    use traj_dist_rs::edr_compat_traj_dist;
    use traj_dist_rs::{DistanceAlgorithm, Metric, pdist};

    let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
    let t1: Vec<[f64; 2]> = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];

    let paper_pair = edr(
        &t0,
        &t1,
        0.5,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    let compat_pair = edr_compat_traj_dist(
        &t0,
        &t1,
        0.5,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;

    // Conventions diverge: dropping the leading point costs one edit (paper)
    // versus being free (traj-dist compat).
    assert_eq!(paper_pair, 1.0, "one deletion, not normalized");

    assert!(
        compat_pair.abs() < 1e-12,
        "compat EDR prefix = {}, expected 0.0",
        compat_pair
    );

    // Batch computation must match the pairwise results for both conventions.
    let extra: Vec<[f64; 2]> = vec![[5.0, 5.0], [6.0, 6.0]];
    let trajs: Vec<Vec<[f64; 2]>> = vec![t0.clone(), t1.clone(), extra.clone()];
    let paper_metric =
        Metric::new(DistanceAlgorithm::Edr { eps: 0.5 }, DistanceType::Euclidean).unwrap();
    let compat_metric = Metric::new(
        DistanceAlgorithm::EdrCompatTrajDist { eps: 0.5 },
        DistanceType::Euclidean,
    )
    .unwrap();

    let d_paper = pdist(&trajs, &paper_metric, traj_dist_rs::BatchOptions::default()).unwrap();
    let d_compat = pdist(
        &trajs,
        &compat_metric,
        traj_dist_rs::BatchOptions::default(),
    )
    .unwrap();

    // compressed index of (0,1) in a 3-element pdist is position 0
    assert!((d_paper[0] - paper_pair).abs() < 1e-12);
    assert!((d_compat[0] - compat_pair).abs() < 1e-12);

    // Cross-check all pairs pairwise vs batch for both conventions.
    for (idx, (i, j)) in [(0usize, 1usize), (0, 2), (1, 2)].iter().enumerate() {
        let p = edr(
            &trajs[*i],
            &trajs[*j],
            0.5,
            DistanceType::Euclidean,
            traj_dist_rs::DpOutput::DistanceOnly,
        )
        .unwrap()
        .distance;
        let q = edr_compat_traj_dist(
            &trajs[*i],
            &trajs[*j],
            0.5,
            DistanceType::Euclidean,
            traj_dist_rs::DpOutput::DistanceOnly,
        )
        .unwrap()
        .distance;
        assert!(
            (d_paper[idx] - p).abs() < 1e-12,
            "paper batch/pairwise mismatch"
        );
        assert!(
            (d_compat[idx] - q).abs() < 1e-12,
            "compat batch/pairwise mismatch"
        );
    }
}

#[test]
fn edr_planar_matches_both_axes_at_inclusive_eps() {
    for output in [
        traj_dist_rs::DpOutput::DistanceOnly,
        traj_dist_rs::DpOutput::WithMatrix,
    ] {
        let a = [[0.0, 0.0]];
        for b in [[[0.8, 0.8]], [[1.0, 0.0]], [[0.0, -1.0]]] {
            assert_eq!(
                edr(&a, &b, 1.0, DistanceType::Euclidean, output)
                    .unwrap()
                    .distance,
                0.0
            );
        }
        for b in [[[1.01, 0.0]], [[0.0, -1.01]]] {
            assert_eq!(
                edr(&a, &b, 1.0, DistanceType::Euclidean, output)
                    .unwrap()
                    .distance,
                1.0
            );
        }
    }
}

#[test]
fn lcss_planar_uses_inclusive_radial_threshold() {
    let a = [[0.0, 0.0]];
    for output in [
        traj_dist_rs::DpOutput::DistanceOnly,
        traj_dist_rs::DpOutput::WithMatrix,
    ] {
        for (b, eps, expected) in [
            ([[1.0, 0.0]], 1.0, 0.0),
            (a, 0.0, 0.0),
            ([[0.8, 0.8]], 1.0, 1.0),
        ] {
            assert_eq!(
                lcss(&a, &b, eps, DistanceType::Euclidean, output)
                    .unwrap()
                    .distance,
                expected
            );
        }
    }
}

#[test]
fn edwp_spherical_inserts_at_interior_equatorial_foot() {
    use traj_dist_rs::{
        DpOutput::{DistanceOnly, WithMatrix},
        edwp,
    };
    let base = [[0., 0.], [4., 0.]];
    let apex = [[0., 0.], [2., 1.], [4., 0.]];
    // Identical endpoints have zero replacement cost. With only one edge on
    // the base, the one feasible edit projects the apex to (2°, 0°). Its
    // geodesic cost is 1° of meridian, with weights summing to one.
    let expected = 6_378_137.0 * 1.0_f64.to_radians();
    for output in [DistanceOnly, WithMatrix] {
        let result = edwp(&base, &apex, DistanceType::Spherical, output).unwrap();
        assert!((result.distance - expected).abs() < 1e-8);
    }
}

/// Reference values for the gap point the Python `erp_compat_traj_dist` default
/// uses, `(0.0, 0.0)`, matching upstream traj-dist's `erp(g=None)`.
///
/// The default itself lives in the binding layer (`src/binding/distance/erp.rs`),
/// so this test pins the core-side numbers that default must produce and records
/// that the choice is observable: for these trajectories the DP really does visit
/// a gap point, so a different default (the centroid of the two trajectories, as
/// this binding used to compute) yields a different distance.
#[test]
fn test_erp_compat_default_gap_point_reference() {
    use traj_dist_rs::{DistanceAlgorithm, Metric, pdist};

    // Unequal lengths -> the DP has to insert a gap, so `g` is observable.
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.0], [20.0, 0.0]];

    let at_origin = erp_compat_traj_dist(
        &traj1,
        &traj2,
        &[0.0, 0.0],
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert!(
        (at_origin - 10.0).abs() < 1e-9,
        "ERP compat with the default gap point (0, 0) should be 10.0, got {at_origin}"
    );

    // The centroid of the two trajectories, i.e. the previous default.
    let centroid = [10.0, 0.0];
    let at_centroid = erp_compat_traj_dist(
        &traj1,
        &traj2,
        &centroid,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap()
    .distance;
    assert_ne!(
        at_origin, at_centroid,
        "the gap point should be observable for this fixture, otherwise the test \
         proves nothing about the default"
    );

    // Same reference value through the batch Metric entry point, which has no
    // default at all (g is part of DistanceAlgorithm::ErpCompatTrajDist).
    let metric = Metric::new(
        DistanceAlgorithm::ErpCompatTrajDist { g: [0.0, 0.0] },
        DistanceType::Euclidean,
    )
    .unwrap();
    let trajs = vec![traj1, traj2];
    let batch = pdist(&trajs, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
    assert!(
        (batch[0] - at_origin).abs() < 1e-9,
        "batch and pairwise ERP compat should agree: batch={}, pairwise={}",
        batch[0],
        at_origin
    );
}

#[test]
fn test_edwp_equal_length_score_tie_is_symmetric_on_every_path() {
    use traj_dist_rs::{
        BatchOptions, DistanceAlgorithm, DpOutput, Metric, RowwiseOptions, Scratch, cdist, edwp,
        rowwise,
    };

    let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]];
    let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]];

    for model in [DistanceType::Euclidean, DistanceType::Spherical] {
        let ab_full = edwp(&a, &b, model, DpOutput::WithMatrix).unwrap().distance;
        let ba_full = edwp(&b, &a, model, DpOutput::WithMatrix).unwrap().distance;
        let ab_rolling = edwp(&a, &b, model, DpOutput::DistanceOnly)
            .unwrap()
            .distance;
        let ba_rolling = edwp(&b, &a, model, DpOutput::DistanceOnly)
            .unwrap()
            .distance;
        assert_eq!(ab_full.to_bits(), ba_full.to_bits(), "{model:?} full");
        assert_eq!(
            ab_rolling.to_bits(),
            ba_rolling.to_bits(),
            "{model:?} rolling"
        );
        let ab_matrix = edwp(&a, &b, model, DpOutput::WithMatrix)
            .unwrap()
            .matrix
            .unwrap();
        let ba_matrix = edwp(&b, &a, model, DpOutput::WithMatrix)
            .unwrap()
            .matrix
            .unwrap();
        for row in 0..a.len() {
            for column in 0..b.len() {
                let lhs = ab_matrix[row * b.len() + column];
                let rhs = ba_matrix[column * a.len() + row];
                if model == DistanceType::Euclidean {
                    assert_eq!(lhs.to_bits(), rhs.to_bits(), "matrix[{row},{column}]");
                } else {
                    assert!(
                        (lhs - rhs).abs() <= 1e-12 * lhs.abs().max(rhs.abs()).max(1.0),
                        "matrix[{row},{column}]: {lhs} vs {rhs}"
                    );
                }
            }
        }
        assert!((ab_full - ab_rolling).abs() <= 1e-12 * ab_full.abs().max(1.0));
        if model == DistanceType::Euclidean {
            let expected = 3.0 / 7.0;
            assert!(
                (ab_full - expected).abs() <= 1e-12,
                "fixed reference: expected {expected}, got {ab_full}"
            );
            assert!(
                (ab_rolling - expected).abs() <= 1e-12,
                "fixed reference rolling: expected {expected}, got {ab_rolling}"
            );
        }

        let metric = Metric::new(DistanceAlgorithm::Edwp, model).unwrap();
        let mut scratch = Scratch::new();
        let ab_scratch = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
        let ba_scratch = metric.distance_with_scratch(&mut scratch, &b, &a).unwrap();
        assert_eq!(
            ab_scratch.to_bits(),
            ba_scratch.to_bits(),
            "{model:?} scratch"
        );
        assert_eq!(
            ab_scratch.to_bits(),
            ab_rolling.to_bits(),
            "{model:?} scratch/rolling"
        );

        let ab_cdist = cdist(
            &[a.as_slice()],
            &[b.as_slice()],
            &metric,
            BatchOptions::default(),
        )
        .unwrap();
        let ba_cdist = cdist(
            &[b.as_slice()],
            &[a.as_slice()],
            &metric,
            BatchOptions::default(),
        )
        .unwrap();
        assert_eq!(
            ab_cdist[0].to_bits(),
            ba_cdist[0].to_bits(),
            "{model:?} cdist"
        );
        let ab_row = rowwise(
            &[a.as_slice()],
            &[b.as_slice()],
            &metric,
            RowwiseOptions::default(),
        )
        .unwrap();
        let ba_row = rowwise(
            &[b.as_slice()],
            &[a.as_slice()],
            &metric,
            RowwiseOptions::default(),
        )
        .unwrap();
        assert_eq!(
            ab_row[0].to_bits(),
            ba_row[0].to_bits(),
            "{model:?} rowwise"
        );
        assert_eq!(
            ab_row[0].to_bits(),
            ab_rolling.to_bits(),
            "{model:?} rowwise/rolling"
        );
    }
}
