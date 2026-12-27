//! Integration tests for boundary cases
//!
//! Tests edge cases like empty trajectories, single point trajectories,
//! identical trajectories, etc.

use traj_dist_rs::{
    DistanceType, DpOutput, TrajDistError, TrajectoryIssue, TrajectoryLocation, discrete_frechet,
    dtw, edr, erp, hausdorff, lcss, sspd,
};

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

#[test]
fn empty_trajectories_report_the_caller_side() {
    let empty = [];
    let valid = [[0.0, 0.0], [1.0, 1.0]];
    for (first, second, location) in [
        (&empty[..], &valid[..], TrajectoryLocation::FirstInput),
        (&valid[..], &empty[..], TrajectoryLocation::SecondInput),
        (&empty[..], &empty[..], TrajectoryLocation::FirstInput),
    ] {
        let model = DistanceType::Euclidean;
        let output = DpOutput::DistanceOnly;
        let errors = [
            sspd(&first, &second, model).unwrap_err(),
            hausdorff(&first, &second, model).unwrap_err(),
            dtw(&first, &second, model, output).unwrap_err(),
            discrete_frechet(&first, &second, model, output).unwrap_err(),
            lcss(&first, &second, 0.1, model, output).unwrap_err(),
            edr(&first, &second, 0.1, model, output).unwrap_err(),
            erp(&first, &second, &[0.0; 2], model, output).unwrap_err(),
            traj_dist_rs::edwp(&first, &second, model, output).unwrap_err(),
        ];
        for error in errors {
            assert!(
                matches!(error, TrajDistError::InvalidTrajectory { location: found, issue: TrajectoryIssue::Empty } if found == location)
            );
        }
    }
}

// Independent spherical point reference (same fixed Earth radius).
fn great_circle_distance(a: &[f64; 2], b: &[f64; 2]) -> f64 {
    let dlon = (b[0] - a[0]).to_radians();
    let dlat = (b[1] - a[1]).to_radians();
    let h = (dlat / 2.0).sin().powi(2)
        + a[1].to_radians().cos() * b[1].to_radians().cos() * (dlon / 2.0).sin().powi(2);
    2.0 * 6_378_137.0 * h.sqrt().asin()
}

/// Test single point trajectories
#[test]
fn test_single_point_trajectories() {
    let p1: Vec<[f64; 2]> = vec![[0.0, 0.0]];
    let p2: Vec<[f64; 2]> = vec![[1.0, 1.0]];

    // DTW single point should work

    let result = dtw(&p1, &p2, DistanceType::Euclidean, DpOutput::DistanceOnly).unwrap();
    assert_valid_dp_result(&result);

    // Discret Frechet single point should work

    let result =
        discrete_frechet(&p1, &p2, DistanceType::Euclidean, DpOutput::DistanceOnly).unwrap();
    assert_valid_dp_result(&result);
    // Single point distance should be the Euclidean distance
    let sqrt_2 = std::f64::consts::SQRT_2;
    assert!((result.distance - sqrt_2).abs() < 1e-6);

    // Hausdorff single point should work
    let dist = hausdorff(&p1, &p2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
    assert!((dist - sqrt_2).abs() < 1e-6);

    // Hausdorff single point with spherical distance: the great-circle distance
    // to that point, not the f64::MAX sentinel the segment loop used to produce
    // (rc.7). Both distance types now agree on "there is a real distance".
    let dist_sph = hausdorff(&p1, &p2, DistanceType::Spherical).unwrap();
    assert_valid_distance(dist_sph);
    assert_ne!(dist_sph, f64::MAX);
    let expected_sph = great_circle_distance(&p1[0], &p2[0]);
    assert!(
        (dist_sph - expected_sph).abs() < 1e-6,
        "Spherical Hausdorff single point should be the great-circle distance \
         {expected_sph}, got {dist_sph}"
    );

    // LCSS single point should work

    let result = lcss(
        &p1,
        &p2,
        0.1,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // EDR single point should work

    let result = edr(
        &p1,
        &p2,
        0.1,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // ERP single point should work

    let result = erp(
        &p1,
        &p2,
        &[0.0, 0.0],
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);
}

/// Test identical trajectories
#[test]
fn test_identical_trajectories() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // SSPD identical should be 0
    let dist = sspd(&traj, &traj, DistanceType::Euclidean).unwrap();
    assert_identical_distance(dist);

    // DTW identical should be 0

    let result = dtw(
        &traj,
        &traj,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);

    // Discret Frechet identical should be 0

    let result = discrete_frechet(
        &traj,
        &traj,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);

    // Hausdorff identical should be 0
    let dist = hausdorff(&traj, &traj, DistanceType::Euclidean).unwrap();
    assert_identical_distance(dist);

    // LCSS identical with large eps should give normalized distance of 0

    let result = lcss(
        &traj,
        &traj,
        10.0,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result.distance < 1e-6);

    // EDR identical with large eps should give distance of 0

    let result = edr(
        &traj,
        &traj,
        10.0,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);

    // ERP identical should give distance of 0

    let result = erp(
        &traj,
        &traj,
        &[0.0, 0.0],
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);
}

/// Test identical trajectories with spherical distance
#[test]
fn test_identical_trajectories_spherical() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // SSPD identical should be 0
    let dist = sspd(&traj, &traj, DistanceType::Spherical).unwrap();
    assert_identical_distance(dist);

    // DTW identical should be 0

    let result = dtw(
        &traj,
        &traj,
        DistanceType::Spherical,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);

    // Hausdorff identical should be 0
    let dist = hausdorff(&traj, &traj, DistanceType::Spherical).unwrap();
    assert_identical_distance(dist);

    // LCSS identical with large eps should give normalized distance of 0

    let result = lcss(
        &traj,
        &traj,
        10.0,
        DistanceType::Spherical,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result.distance < 1e-6);

    // EDR identical with large eps should give distance of 0

    let result = edr(
        &traj,
        &traj,
        10.0,
        DistanceType::Spherical,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);

    // ERP identical should give distance of 0

    let result = erp(
        &traj,
        &traj,
        &[0.0, 0.0],
        DistanceType::Spherical,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_identical_distance(result.distance);
}

/// Test very different trajectories
#[test]
fn test_very_different_trajectories() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[10.0, 10.0], [11.0, 11.0]];

    // SSPD should give large distance
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert!(dist > 5.0);

    // DTW should give large distance

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert!(result.distance > 5.0);

    // Hausdorff should give large distance
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert!(dist > 5.0);
}

/// Test trajectories of different lengths
#[test]
fn test_different_length_trajectories() {
    let short: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
    let long: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];

    // SSPD should handle different lengths
    let dist = sspd(&short, &long, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW should handle different lengths

    let result = dtw(
        &short,
        &long,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Discret Frechet should handle different lengths

    let result = discrete_frechet(
        &short,
        &long,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff should handle different lengths
    let dist = hausdorff(&short, &long, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // LCSS should handle different lengths

    let result = lcss(
        &short,
        &long,
        0.1,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // EDR should handle different lengths

    let result = edr(
        &short,
        &long,
        0.1,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // ERP should handle different lengths

    let result = erp(
        &short,
        &long,
        &[0.0, 0.0],
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);
}

/// Test with zero coordinates
#[test]
fn test_zero_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [0.0, 0.0]];
    let traj2: Vec<[f64; 2]> = vec![[1.0, 1.0], [1.0, 1.0]];

    // SSPD should handle zero coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW should handle zero coordinates

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff should handle zero coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
}

/// Test with negative coordinates
#[test]
fn test_negative_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[-1.0, -1.0], [-2.0, -2.0]];
    let traj2: Vec<[f64; 2]> = vec![[-3.0, -3.0], [-4.0, -4.0]];

    // SSPD should handle negative coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW should handle negative coordinates

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff should handle negative coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
}

/// Test with very large coordinates
#[test]
fn test_large_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[1e6, 1e6], [1e6 + 1.0, 1e6 + 1.0]];
    let traj2: Vec<[f64; 2]> = vec![[1e6 + 10.0, 1e6 + 10.0], [1e6 + 11.0, 1e6 + 11.0]];

    // SSPD should handle large coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW should handle large coordinates

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff should handle large coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
}

/// Test with very small coordinates
#[test]
fn test_small_coordinates() {
    let traj1: Vec<[f64; 2]> = vec![[1e-6, 1e-6], [2e-6, 2e-6]];
    let traj2: Vec<[f64; 2]> = vec![[3e-6, 3e-6], [4e-6, 4e-6]];

    // SSPD should handle small coordinates
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);

    // DTW should handle small coordinates

    let result = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_valid_dp_result(&result);

    // Hausdorff should handle small coordinates
    let dist = hausdorff(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    assert_valid_distance(dist);
}

#[test]
fn edwp_stationary_trajectories_return_their_point_distance() {
    let a = [[1.0, 1.0]; 2];
    for (b, distance) in [([[2.0, 2.0]; 3], 2.0_f64.sqrt()), ([[1.0, 1.0]; 3], 0.0)] {
        for output in [DpOutput::DistanceOnly, DpOutput::WithMatrix] {
            let result = traj_dist_rs::edwp(&a, &b, DistanceType::Euclidean, output).unwrap();
            assert_eq!(result.distance, distance);
            assert!(result.matrix.is_none());
        }
    }
}

/// Test EDwP identical trajectories
#[test]
fn test_edwp_identical() {
    let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];

    // EDwP identical should be 0
    let result = traj_dist_rs::edwp(
        &traj,
        &traj,
        DistanceType::Euclidean,
        DpOutput::DistanceOnly,
    )
    .unwrap();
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
        let euclidean = hausdorff(t1, t2, DistanceType::Euclidean).unwrap();
        let spherical = hausdorff(t1, t2, DistanceType::Spherical).unwrap();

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
        let spherical = hausdorff(t1, t2, DistanceType::Spherical).unwrap();
        assert!(
            (spherical - farthest).abs() <= farthest * 1e-9,
            "spherical Hausdorff {:?} vs {:?} should be the distance to the farthest \
             vertex {farthest}, got {spherical}",
            t1,
            t2
        );
    }
}

#[test]
fn segment_measures_require_two_points_on_each_side() {
    let p: Vec<_> = vec![[116.0, 39.0]];
    let curve = vec![[116.4, 39.4], [117.2, 40.3]];
    for model in [DistanceType::Euclidean, DistanceType::Spherical] {
        for (a, b, location) in [
            (&p, &curve, TrajectoryLocation::FirstInput),
            (&curve, &p, TrajectoryLocation::SecondInput),
        ] {
            for err in [
                sspd(a, b, model).unwrap_err(),
                traj_dist_rs::edwp(a, b, model, DpOutput::WithMatrix).unwrap_err(),
            ] {
                assert!(
                    matches!(err, TrajDistError::InvalidTrajectory { location: found, issue: TrajectoryIssue::TooFewPoints { required: 2, actual: 1 } } if found == location)
                );
            }
        }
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
        assert_eq!(sspd(&skewed, &skewed, dist_type).unwrap(), 0.0);
        assert_eq!(hausdorff(&skewed, &skewed, dist_type).unwrap(), 0.0);
    }

    // `huge` is euclidean only: coordinates that absurd are not valid lon/lat.
    assert_eq!(sspd(&huge, &huge, DistanceType::Euclidean).unwrap(), 0.0);
    assert_eq!(
        hausdorff(&huge, &huge, DistanceType::Euclidean).unwrap(),
        0.0
    );
}
