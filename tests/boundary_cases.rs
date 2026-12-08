//! Integration tests for boundary cases
//!
//! Tests edge cases like empty trajectories, single point trajectories,
//! identical trajectories, etc.

use traj_dist_rs::distance::base::TrajectoryCalculator;
use traj_dist_rs::distance::discret_frechet::discret_frechet;
use traj_dist_rs::distance::distance_type::DistanceType;
use traj_dist_rs::distance::dtw::dtw;
use traj_dist_rs::distance::edr::edr;
use traj_dist_rs::distance::erp::erp_standard;
use traj_dist_rs::distance::hausdorff::hausdorff;
use traj_dist_rs::distance::lcss::lcss;
use traj_dist_rs::distance::spherical::great_circle_distance;
use traj_dist_rs::distance::sspd::sspd;

mod common;

/// Assert that identical trajectories have very small distance
fn assert_identical_distance(distance: f64) {
    assert!(
        distance < 1e-6,
        "Identical trajectories should have distance < 1e-6, got: {}",
        distance
    );
}

use common::{assert_valid_distance, assert_valid_dp_result};

/// Test empty trajectories
#[test]
fn test_empty_trajectories() {
    let empty: Vec<[f64; 2]> = vec![];
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

    // SSPD should return f64::MAX for empty trajectories
    let dist = sspd(&empty, &traj, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);

    let dist = sspd(&traj, &empty, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);

    let dist = sspd(&empty, &empty, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);

    // DTW should return f64::MAX for empty trajectories
    let calculator = TrajectoryCalculator::new(&empty, &traj, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_eq!(result.distance, f64::MAX);

    let calculator = TrajectoryCalculator::new(&traj, &empty, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_eq!(result.distance, f64::MAX);

    // Discret Frechet should return f64::MAX for empty trajectories
    let calculator = TrajectoryCalculator::new(&empty, &traj, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);
    assert_eq!(result.distance, f64::MAX);

    let calculator = TrajectoryCalculator::new(&traj, &empty, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);
    assert_eq!(result.distance, f64::MAX);

    // Hausdorff should return f64::MAX for empty trajectories
    let dist = hausdorff(&empty, &traj, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);

    let dist = hausdorff(&traj, &empty, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);

    // LCSS should return 1.0 for empty trajectories
    let calculator = TrajectoryCalculator::new(&empty, &traj, DistanceType::Euclidean);
    let result = lcss(&calculator, 0.1, false);
    assert_eq!(result.distance, 1.0);

    let calculator = TrajectoryCalculator::new(&traj, &empty, DistanceType::Euclidean);
    let result = lcss(&calculator, 0.1, false);
    assert_eq!(result.distance, 1.0);

    // EDR should return appropriate value for empty trajectories
    let calculator = TrajectoryCalculator::new(&empty, &traj, DistanceType::Euclidean);
    let result = edr(&calculator, 0.1, false);
    assert!(result.distance.is_finite());

    let calculator = TrajectoryCalculator::new(&traj, &empty, DistanceType::Euclidean);
    let result = edr(&calculator, 0.1, false);
    assert!(result.distance.is_finite());

    // ERP should return appropriate value for empty trajectories
    let calculator = TrajectoryCalculator::new(&empty, &traj, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert!(result.distance.is_finite());

    let calculator = TrajectoryCalculator::new(&traj, &empty, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert!(result.distance.is_finite());
}

/// Test single point trajectories
#[test]
fn test_single_point_trajectories() {
    let p1: Vec<[f64; 2]> = vec![[0.0, 0.0]];
    let p2: Vec<[f64; 2]> = vec![[1.0, 1.0]];

    // SSPD needs at least one segment on each side: exact sentinel,
    // stable under the symmetric averaging (rc.6 fix).
    let dist = sspd(&p1, &p2, DistanceType::Euclidean);
    assert_eq!(dist, f64::MAX);
    let dist_sph = sspd(&p1, &p2, DistanceType::Spherical);
    assert_eq!(dist_sph, f64::MAX);

    // DTW single point should work
    let calculator = TrajectoryCalculator::new(&p1, &p2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Discret Frechet single point should work
    let calculator = TrajectoryCalculator::new(&p1, &p2, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);
    assert_valid_dp_result(&result);
    // Single point distance should be the Euclidean distance
    let sqrt_2 = std::f64::consts::SQRT_2;
    assert!((result.distance - sqrt_2).abs() < 1e-6);

    // Hausdorff single point should work
    let dist = hausdorff(&p1, &p2, DistanceType::Euclidean);
    assert_valid_distance(dist);
    assert!((dist - sqrt_2).abs() < 1e-6);

    // Hausdorff single point with spherical distance: the great-circle distance
    // to that point, not the f64::MAX sentinel the segment loop used to produce
    // (rc.7). Both distance types now agree on "there is a real distance".
    let dist_sph = hausdorff(&p1, &p2, DistanceType::Spherical);
    assert_valid_distance(dist_sph);
    assert_ne!(dist_sph, f64::MAX);
    let expected_sph = great_circle_distance(&p1[0], &p2[0]);
    assert!(
        (dist_sph - expected_sph).abs() < 1e-6,
        "Spherical Hausdorff single point should be the great-circle distance \
         {expected_sph}, got {dist_sph}"
    );

    // LCSS single point should work
    let calculator = TrajectoryCalculator::new(&p1, &p2, DistanceType::Euclidean);
    let result = lcss(&calculator, 0.1, false);
    assert_valid_dp_result(&result);

    // EDR single point should work
    let calculator = TrajectoryCalculator::new(&p1, &p2, DistanceType::Euclidean);
    let result = edr(&calculator, 0.1, false);
    assert_valid_dp_result(&result);

    // ERP single point should work
    let calculator = TrajectoryCalculator::new(&p1, &p2, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert_valid_dp_result(&result);
}

/// Test identical trajectories
#[test]
fn test_identical_trajectories() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // SSPD identical should be 0
    let dist = sspd(&traj, &traj, DistanceType::Euclidean);
    assert_identical_distance(dist);

    // DTW identical should be 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_identical_distance(result.distance);

    // Discret Frechet identical should be 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);
    assert_identical_distance(result.distance);

    // Hausdorff identical should be 0
    let dist = hausdorff(&traj, &traj, DistanceType::Euclidean);
    assert_identical_distance(dist);

    // LCSS identical with large eps should give normalized distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Euclidean);
    let result = lcss(&calculator, 10.0, false);
    assert!(result.distance < 1e-6);

    // EDR identical with large eps should give distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Euclidean);
    let result = edr(&calculator, 10.0, false);
    assert_identical_distance(result.distance);

    // ERP identical should give distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert_identical_distance(result.distance);
}

/// Test identical trajectories with spherical distance
#[test]
fn test_identical_trajectories_spherical() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // SSPD identical should be 0
    let dist = sspd(&traj, &traj, DistanceType::Spherical);
    assert_identical_distance(dist);

    // DTW identical should be 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Spherical);
    let result = dtw(&calculator, false);
    assert_identical_distance(result.distance);

    // Hausdorff identical should be 0
    let dist = hausdorff(&traj, &traj, DistanceType::Spherical);
    assert_identical_distance(dist);

    // LCSS identical with large eps should give normalized distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Spherical);
    let result = lcss(&calculator, 10.0, false);
    assert!(result.distance < 1e-6);

    // EDR identical with large eps should give distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Spherical);
    let result = edr(&calculator, 10.0, false);
    assert_identical_distance(result.distance);

    // ERP identical should give distance of 0
    let calculator = TrajectoryCalculator::new(&traj, &traj, DistanceType::Spherical);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert_identical_distance(result.distance);
}

/// Test very different trajectories
#[test]
fn test_very_different_trajectories() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[10.0, 10.0], [11.0, 11.0]];

    // SSPD should give large distance
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert!(dist > 5.0);

    // DTW should give large distance
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert!(result.distance > 5.0);

    // Hausdorff should give large distance
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert!(dist > 5.0);
}

/// Test trajectories of different lengths
#[test]
fn test_different_length_trajectories() {
    let short: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let long: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];

    // SSPD should handle different lengths
    let dist = sspd(&short, &long, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW should handle different lengths
    let calculator = TrajectoryCalculator::new(&short, &long, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Discret Frechet should handle different lengths
    let calculator = TrajectoryCalculator::new(&short, &long, DistanceType::Euclidean);
    let result = discret_frechet(&calculator, false);
    assert_valid_dp_result(&result);

    // Hausdorff should handle different lengths
    let dist = hausdorff(&short, &long, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // LCSS should handle different lengths
    let calculator = TrajectoryCalculator::new(&short, &long, DistanceType::Euclidean);
    let result = lcss(&calculator, 0.1, false);
    assert_valid_dp_result(&result);

    // EDR should handle different lengths
    let calculator = TrajectoryCalculator::new(&short, &long, DistanceType::Euclidean);
    let result = edr(&calculator, 0.1, false);
    assert_valid_dp_result(&result);

    // ERP should handle different lengths
    let calculator = TrajectoryCalculator::new(&short, &long, DistanceType::Euclidean);
    let result = erp_standard(&calculator, &[0.0, 0.0], false);
    assert_valid_dp_result(&result);
}

/// Test with zero coordinates
#[test]
fn test_zero_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.0, 0.0]];
    let traj2: Vec<[f64; 2]> = vec![[1.0, 1.0], [1.0, 1.0]];

    // SSPD should handle zero coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW should handle zero coordinates
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Hausdorff should handle zero coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);
}

/// Test with negative coordinates
#[test]
fn test_negative_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[-1.0, -1.0], [-2.0, -2.0]];
    let traj2: Vec<[f64; 2]> = vec![[-3.0, -3.0], [-4.0, -4.0]];

    // SSPD should handle negative coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW should handle negative coordinates
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Hausdorff should handle negative coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);
}

/// Test with very large coordinates
#[test]
fn test_large_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[1e6, 1e6], [1e6 + 1.0, 1e6 + 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[1e6 + 10.0, 1e6 + 10.0], [1e6 + 11.0, 1e6 + 11.0]];

    // SSPD should handle large coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW should handle large coordinates
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Hausdorff should handle large coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);
}

/// Test with very small coordinates
#[test]
fn test_small_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[1e-6, 1e-6], [2e-6, 2e-6]];
    let traj2: Vec<[f64; 2]> = vec![[3e-6, 3e-6], [4e-6, 4e-6]];

    // SSPD should handle small coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);

    // DTW should handle small coordinates
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    assert_valid_dp_result(&result);

    // Hausdorff should handle small coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean);
    assert_valid_distance(dist);
}

/// Test EDwP empty trajectories
#[test]
fn test_edwp_empty_trajectories() {
    let empty: Vec<[f64; 2]> = vec![];
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];

    // EDwP should return f64::MAX for empty trajectories
    let result = traj_dist_rs::distance::edwp::edwp(&empty, &traj, false);
    assert_eq!(result.distance, f64::MAX);

    let result = traj_dist_rs::distance::edwp::edwp(&traj, &empty, false);
    assert_eq!(result.distance, f64::MAX);

    let result = traj_dist_rs::distance::edwp::edwp(&empty, &empty, false);
    assert_eq!(result.distance, f64::MAX);
}

/// Test EDwP single point trajectories
#[test]
fn test_edwp_single_point() {
    let p1: Vec<[f64; 2]> = vec![[0.0, 0.0]];
    let p2: Vec<[f64; 2]> = vec![[1.0, 1.0]];

    // EDwP is a segment-based measure: with no segment on either side the length
    // that normalises the DP scores is 0, so it returns the exact f64::MAX
    // sentinel, just like SSPD (rc.7; it used to return 0.0, which reported two
    // different trajectories as identical).
    let result = traj_dist_rs::distance::edwp::edwp(&p1, &p2, false);
    assert_eq!(result.distance, f64::MAX);
    assert!(result.matrix.is_none());

    // Identical one-point trajectories use the same sentinel (SSPD does too).
    let result = traj_dist_rs::distance::edwp::edwp(&p1, &p1, false);
    assert_eq!(result.distance, f64::MAX);
}

/// Test EDwP trajectories made of duplicate points (zero total length)
#[test]
fn test_edwp_zero_total_length() {
    let dup_a: Vec<[f64; 2]> = vec![[1.0, 1.0], [1.0, 1.0]];
    let dup_b: Vec<[f64; 2]> = vec![[2.0, 2.0], [2.0, 2.0]];
    let dup_c: Vec<[f64; 2]> = vec![[3.0, 4.0], [3.0, 4.0], [3.0, 4.0]];

    for (traj1, traj2) in [(&dup_a, &dup_b), (&dup_a, &dup_a), (&dup_a, &dup_c)] {
        for use_full_matrix in [false, true] {
            let result = traj_dist_rs::distance::edwp::edwp(traj1, traj2, use_full_matrix);
            assert_eq!(
                result.distance,
                f64::MAX,
                "zero-total-length input should return the exact f64::MAX sentinel \
                 (full_matrix={}): got {}",
                use_full_matrix,
                result.distance
            );
        }
    }
}

/// Test EDwP identical trajectories
#[test]
fn test_edwp_identical() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // EDwP identical should be 0
    let result = traj_dist_rs::distance::edwp::edwp(&traj, &traj, false);
    assert_identical_distance(result.distance);
}

/// A one-point trajectory must be handled the same way by both distance types.
///
/// The Euclidean branch has always special-cased a one-point target
/// (`point_to_trajectory`, `l_t == 1`); the spherical branch used to fall through
/// to its segment loop and return `f64::MAX`. rc.7 mirrors the special case, so
/// the two branches agree that a real distance exists.
#[test]
fn test_one_point_target_branches_agree() {
    let point: Vec<[f64; 2]> = vec![[116.0, 39.0]];
    let other_point: Vec<[f64; 2]> = vec![[117.0, 40.0]];
    let curve: Vec<[f64; 2]> = vec![[116.4, 39.4], [117.2, 40.3], [118.0, 41.0]];

    // Hausdorff: point vs point, point vs curve, and curve vs point all used to
    // return f64::MAX on the spherical branch while the Euclidean branch
    // returned a real value.
    for (t1, t2) in [
        (&point, &other_point),
        (&point, &curve),
        (&curve, &point),
        (&point, &point),
    ] {
        let euclidean = hausdorff(t1, t2, DistanceType::Euclidean);
        let spherical = hausdorff(t1, t2, DistanceType::Spherical);

        assert_valid_distance(euclidean);
        assert_valid_distance(spherical);
        assert_ne!(
            spherical,
            f64::MAX,
            "spherical Hausdorff hit the sentinel for {:?} vs {:?}",
            t1,
            t2
        );

        // Sentinels now match on both branches (never one sentinel + one value).
        assert_eq!(euclidean == f64::MAX, spherical == f64::MAX);

        // Point vs point: the spherical value is exactly the great-circle distance.
        if t1.len() == 1 && t2.len() == 1 {
            let expected = great_circle_distance(&t1[0], &t2[0]);
            assert!(
                (spherical - expected).abs() < 1e-6,
                "spherical Hausdorff {:?} vs {:?}: expected great-circle distance \
                 {expected}, got {spherical}",
                t1,
                t2
            );
        }
    }

    // Point vs curve: the `curve -> point` direction dominates, so the symmetric
    // Hausdorff distance is the distance from the *farthest* curve vertex to the
    // point (this is the value the Euclidean branch has always returned, and the
    // spherical branch now reproduces).
    for (t1, t2) in [(&point, &curve), (&curve, &point)] {
        let (the_point, the_curve) = if t1.len() == 1 { (t1, t2) } else { (t2, t1) };
        let farthest = (0..the_curve.len())
            .map(|i| great_circle_distance(&the_point[0], &the_curve[i]))
            .fold(f64::MIN, f64::max);
        let spherical = hausdorff(t1, t2, DistanceType::Spherical);
        assert!(
            (spherical - farthest).abs() <= farthest * 1e-9,
            "spherical Hausdorff {:?} vs {:?} should be the distance to the farthest \
             vertex {farthest}, got {spherical}",
            t1,
            t2
        );
    }
}

/// SSPD keeps its sentinel on both distance types for fewer than two points.
///
/// This is deliberately NOT relaxed by the one-point fix above: SSPD is a
/// segment-path statistic and has no segment to measure.
#[test]
fn test_sspd_single_point_sentinel_both_branches() {
    let p1: Vec<[f64; 2]> = vec![[116.0, 39.0]];
    let p2: Vec<[f64; 2]> = vec![[117.0, 40.0]];
    let curve: Vec<[f64; 2]> = vec![[116.4, 39.4], [117.2, 40.3]];

    for dist_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        assert_eq!(sspd(&p1, &p2, dist_type), f64::MAX);
        assert_eq!(sspd(&p1, &p1, dist_type), f64::MAX);
        assert_eq!(sspd(&p1, &curve, dist_type), f64::MAX);
        assert_eq!(sspd(&curve, &p1, dist_type), f64::MAX);
    }
}

#[test]
fn test_identical_trajectory_is_exact_zero_for_segment_measures() {
    // SSPD and Hausdorff were the only algorithms that could answer non-zero for an
    // identical pair: the projection parameter of a segment's own end vertex rounds to
    // `1.0 - 1 ulp` often enough to take the interior branch, whose perpendicular
    // residual is ~1e-15 of the coordinate scale. `skewed` is the measured offender
    // (euclidean sspd returned 1.0467283057891835e-16 for it before the guard), and
    // `huge` shows the same artifact at a scale where it reads 1e140 rather than 1e-16.
    let skewed: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let huge: Vec<[f64; 2]> = vec![[0.0, 0.0], [1e155, 1e155], [2e155, 2e155]];

    for dist_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        assert_eq!(sspd(&skewed, &skewed, dist_type), 0.0);
        assert_eq!(hausdorff(&skewed, &skewed, dist_type), 0.0);
    }

    // `huge` is euclidean only: coordinates that absurd are not valid lon/lat.
    assert_eq!(sspd(&huge, &huge, DistanceType::Euclidean), 0.0);
    assert_eq!(hausdorff(&huge, &huge, DistanceType::Euclidean), 0.0);
}
