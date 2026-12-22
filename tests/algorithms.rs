//! Integration tests for all algorithms
//!
//! Tests correctness of all distance algorithms

use traj_dist_rs::distance::base::TrajectoryCalculator;
use traj_dist_rs::distance::discret_frechet::discret_frechet;
use traj_dist_rs::distance::distance_type::DistanceType;
use traj_dist_rs::distance::dtw::dtw;
use traj_dist_rs::distance::edr::edr;
use traj_dist_rs::distance::erp::erp_compat_traj_dist;
use traj_dist_rs::distance::erp::erp_standard;
use traj_dist_rs::distance::hausdorff::hausdorff;
use traj_dist_rs::distance::lcss::lcss;
use traj_dist_rs::distance::sspd::sspd;

mod common;
use common::{assert_valid_distance, assert_valid_dp_result};

/// Test SSPD algorithm
#[test]
fn test_sspd_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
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

    let dist = sspd(&traj1, &traj2, DistanceType::Spherical);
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

    let dist12 = sspd(&traj1, &traj2, DistanceType::Euclidean);
    let dist21 = sspd(&traj2, &traj1, DistanceType::Euclidean);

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

    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);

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

    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Spherical);
    let result = dtw(&calculator, false);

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

    let calc1 = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result1 = dtw(&calc1, false);

    let calc2 = TrajectoryCalculator::new(&traj2, &traj1, DistanceType::Euclidean);
    let result2 = dtw(&calc2, false);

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
fn test_discret_frechet_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "Discret Frechet should give positive distance for different trajectories"
    );
}

/// Test Discret Frechet symmetry property
#[test]
fn test_discret_frechet_integer_grid_regression() {
    let a = [[2.0, 0.0], [0.0, 1.0], [1.0, 4.0], [4.0, 4.0], [3.0, 3.0]];
    let b = [[1.0, 3.0], [2.0, 0.0], [0.0, 2.0], [2.0, 1.0]];

    // The standard min-max recurrence gives sqrt(10). Shapely 2.2.0 with
    // GEOS 3.14.1 returned sqrt(13) for this pair without densification.
    let expected = 10.0_f64.sqrt();
    let ab = TrajectoryCalculator::new(&a, &b, DistanceType::Euclidean);
    let ba = TrajectoryCalculator::new(&b, &a, DistanceType::Euclidean);
    for use_full_matrix in [false, true] {
        for (order, result) in [
            ("a → b", discret_frechet(&ab, use_full_matrix)),
            ("b → a", discret_frechet(&ba, use_full_matrix)),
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
fn test_discret_frechet_symmetry() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let calc1 = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result1 = discret_frechet(&calc1, false);

    let calc2 = TrajectoryCalculator::new(&traj2, &traj1, DistanceType::Euclidean);
    let result2 = discret_frechet(&calc2, false);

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

    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);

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

    let dist = hausdorff(&traj1, &traj2, DistanceType::Spherical);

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

    let dist12 = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    let dist21 = hausdorff(&traj2, &traj1, DistanceType::Euclidean);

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
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = lcss(&calculator, eps, false);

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
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Spherical);
    let result = lcss(&calculator, eps, false);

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
    let calc1 = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result1 = lcss(&calc1, eps, false);

    let calc2 = TrajectoryCalculator::new(&traj2, &traj1, DistanceType::Euclidean);
    let result2 = lcss(&calc2, eps, false);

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
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = edr(&calculator, eps, false);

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
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Spherical);
    let result = edr(&calculator, eps, false);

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
    let calc1 = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result1 = edr(&calc1, eps, false);

    let calc2 = TrajectoryCalculator::new(&traj2, &traj1, DistanceType::Euclidean);
    let result2 = edr(&calc2, eps, false);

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
fn test_erp_standard_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let g = [0.0, 0.0];
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &g, false);

    assert_valid_dp_result(&result);
    assert!(
        result.distance > 0.0,
        "ERP should give positive distance for different trajectories"
    );
}

/// Test ERP with spherical distance
#[test]
fn test_erp_standard_spherical() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];

    let g = [0.0, 0.0];
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Spherical);
    let result = erp_standard(&calculator, &g, false);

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
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = erp_compat_traj_dist(&calculator, &g, false);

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
    let calc_12 = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let dist_12 = dtw(&calc_12, false).distance;

    let calc_13 = TrajectoryCalculator::new(&traj1, &traj3, DistanceType::Euclidean);
    let dist_13 = dtw(&calc_13, false).distance;

    assert!(
        dist_12 < dist_13,
        "Identical trajectories should have smaller distance"
    );

    // Hausdorff
    let dist_12 = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    let dist_13 = hausdorff(&traj1, &traj3, DistanceType::Euclidean);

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
    let dist_sspd = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist_sspd);

    // DTW
    let calc = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let dist_dtw = dtw(&calc, false).distance;
    assert_valid_distance(dist_dtw);

    // Discret Frechet
    let dist_frechet = discret_frechet(&calc, false).distance;
    assert_valid_distance(dist_frechet);

    // Hausdorff
    let dist_hausdorff = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist_hausdorff);

    // LCSS
    let dist_lcss = lcss(&calc, 0.1, false).distance;
    assert!((0.0..=1.0).contains(&dist_lcss));

    // EDR
    let dist_edr = edr(&calc, 0.1, false).distance;
    assert_valid_distance(dist_edr);

    // ERP
    let dist_erp = erp_standard(&calc, &[0.0, 0.0], false).distance;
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
    let dist_2 = sspd(&base_traj, &traj2, DistanceType::Euclidean);
    let dist_3 = sspd(&base_traj, &traj3, DistanceType::Euclidean);
    assert_valid_distance(dist_2);
    assert_valid_distance(dist_3);

    // DTW
    let calc_2 = TrajectoryCalculator::new(&base_traj, &traj2, DistanceType::Euclidean);
    let dtw_2 = dtw(&calc_2, false).distance;

    let calc_3 = TrajectoryCalculator::new(&base_traj, &traj3, DistanceType::Euclidean);
    let dtw_3 = dtw(&calc_3, false).distance;

    assert_valid_distance(dtw_2);
    assert_valid_distance(dtw_3);

    // Hausdorff
    let hausdorff_2 = hausdorff(&base_traj, &traj2, DistanceType::Euclidean);
    let hausdorff_3 = hausdorff(&base_traj, &traj3, DistanceType::Euclidean);

    assert_valid_distance(hausdorff_2);
    assert_valid_distance(hausdorff_3);
}

/// Test algorithms with very close trajectories
#[test]
fn test_algorithms_very_close_trajectories() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.001, 0.001], [1.001, 1.001], [2.001, 2.001]];

    // SSPD
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert!(
        dist < 0.01,
        "Very close trajectories should have small distance"
    );

    // DTW
    let calc = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calc, false);
    assert!(
        result.distance < 0.01,
        "Very close trajectories should have small distance"
    );

    // Hausdorff
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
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
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW
    let calc = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calc, false);
    assert_valid_dp_result(&result);

    // Hausdorff
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);
}

/// Test EDwP algorithm
#[test]
fn test_edwp_euclidean() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]];

    let result = traj_dist_rs::distance::edwp::edwp(&traj1, &traj2, false);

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

    let result1 = traj_dist_rs::distance::edwp::edwp(&traj1, &traj2, false);
    let result2 = traj_dist_rs::distance::edwp::edwp(&traj2, &traj1, false);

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

    let result_full = traj_dist_rs::distance::edwp::edwp(&traj1, &traj2, true);
    let result_rolling = traj_dist_rs::distance::edwp::edwp(&traj1, &traj2, false);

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
    use traj_dist_rs::distance::batch::{DistanceAlgorithm, Metric, pdist};
    use traj_dist_rs::distance::edr::edr_compat_traj_dist;

    let t0: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];
    let t1: Vec<[f64; 2]> = vec![[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]];

    let calc = TrajectoryCalculator::new(&t0, &t1, DistanceType::Euclidean);
    let paper_pair = edr(&calc, 0.5, false).distance;
    let compat_pair = edr_compat_traj_dist(&calc, 0.5, false).distance;

    // Conventions diverge: dropping the leading point costs one edit (paper)
    // versus being free (traj-dist compat).
    assert!(
        (paper_pair - 0.25).abs() < 1e-12,
        "paper EDR prefix = {}, expected 0.25",
        paper_pair
    );
    assert!(
        compat_pair.abs() < 1e-12,
        "compat EDR prefix = {}, expected 0.0",
        compat_pair
    );

    // Batch computation must match the pairwise results for both conventions.
    let extra: Vec<[f64; 2]> = vec![[5.0, 5.0], [6.0, 6.0]];
    let trajs: Vec<Vec<[f64; 2]>> = vec![t0.clone(), t1.clone(), extra.clone()];
    let paper_metric =
        Metric::new(DistanceAlgorithm::EDR { eps: 0.5 }, DistanceType::Euclidean).unwrap();
    let compat_metric = Metric::new(
        DistanceAlgorithm::EDRCompatTrajDist { eps: 0.5 },
        DistanceType::Euclidean,
    )
    .unwrap();

    let d_paper = pdist(&trajs, &paper_metric, false, false).unwrap();
    let d_compat = pdist(&trajs, &compat_metric, false, false).unwrap();

    // compressed index of (0,1) in a 3-element pdist is position 0
    assert!((d_paper[0] - paper_pair).abs() < 1e-12);
    assert!((d_compat[0] - compat_pair).abs() < 1e-12);

    // Cross-check all pairs pairwise vs batch for both conventions.
    for (idx, (i, j)) in [(0usize, 1usize), (0, 2), (1, 2)].iter().enumerate() {
        let c = TrajectoryCalculator::new(&trajs[*i], &trajs[*j], DistanceType::Euclidean);
        let p = edr(&c, 0.5, false).distance;
        let q = edr_compat_traj_dist(&c, 0.5, false).distance;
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
    use traj_dist_rs::distance::batch::{DistanceAlgorithm, Metric, pdist};

    // Unequal lengths -> the DP has to insert a gap, so `g` is observable.
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]];
    let traj2: Vec<[f64; 2]> = vec![[0.0, 0.0], [20.0, 0.0]];
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);

    let at_origin = erp_compat_traj_dist(&calculator, &[0.0, 0.0], false).distance;
    assert!(
        (at_origin - 10.0).abs() < 1e-9,
        "ERP compat with the default gap point (0, 0) should be 10.0, got {at_origin}"
    );

    // The centroid of the two trajectories, i.e. the previous default.
    let centroid = [10.0, 0.0];
    let at_centroid = erp_compat_traj_dist(&calculator, &centroid, false).distance;
    assert_ne!(
        at_origin, at_centroid,
        "the gap point should be observable for this fixture, otherwise the test \
         proves nothing about the default"
    );

    // Same reference value through the batch Metric entry point, which has no
    // default at all (g is part of DistanceAlgorithm::ERPCompatTrajDist).
    let metric = Metric::new(
        DistanceAlgorithm::ERPCompatTrajDist { g: [0.0, 0.0] },
        DistanceType::Euclidean,
    )
    .unwrap();
    drop(calculator);
    let trajs = vec![traj1, traj2];
    let batch = pdist(&trajs, &metric, false, false).unwrap();
    assert!(
        (batch[0] - at_origin).abs() < 1e-9,
        "batch and pairwise ERP compat should agree: batch={}, pairwise={}",
        batch[0],
        at_origin
    );
}
