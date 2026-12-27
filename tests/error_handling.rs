//! Checked errors consistently replace the legacy non-finite/sentinel policy.

use traj_dist_rs::{
    DistanceAlgorithm, DistanceType::Euclidean, DpOutput::DistanceOnly, Metric, TrajDistError,
    TrajectoryIssue, TrajectoryLocation, discrete_frechet, dtw, edr, erp, hausdorff, lcss, sspd,
};

#[test]
fn non_finite_coordinates_are_rejected_by_all_metrics() {
    let valid = [[0.0, 0.0], [1.0, 1.0]];
    let algorithms = [
        DistanceAlgorithm::Sspd,
        DistanceAlgorithm::Dtw,
        DistanceAlgorithm::Hausdorff,
        DistanceAlgorithm::Lcss { eps: 1.0 },
        DistanceAlgorithm::Edr { eps: 1.0 },
        DistanceAlgorithm::EdrCompatTrajDist { eps: 1.0 },
        DistanceAlgorithm::Erp { g: [0.0; 2] },
        DistanceAlgorithm::ErpCompatTrajDist { g: [0.0; 2] },
        DistanceAlgorithm::DiscreteFrechet,
        DistanceAlgorithm::Edwp,
        DistanceAlgorithm::Frechet,
    ];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let invalid = [valid[0], [1.0, value]];
        for algorithm in algorithms {
            let metric = Metric::new(algorithm, Euclidean).unwrap();
            let error = metric.distance(&valid, &invalid).unwrap_err();
            assert!(
                matches!(error, TrajDistError::InvalidTrajectory {
                location: TrajectoryLocation::SecondInput,
                issue: TrajectoryIssue::NonFiniteCoordinate { index: 1, value: found },
            } if found.to_bits() == value.to_bits()),
                "{algorithm:?}: {error:?}"
            );
        }
    }
}

#[test]
fn invalid_epsilon_and_gap_point_are_rejected() {
    let a = [[0.0, 0.0], [1.0, 1.0]];
    for eps in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            lcss(&a, &a, eps, Euclidean, DistanceOnly),
            Err(TrajDistError::InvalidParams(_))
        ));
        assert!(matches!(
            edr(&a, &a, eps, Euclidean, DistanceOnly),
            Err(TrajDistError::InvalidParams(_))
        ));
    }
    for value in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            erp(&a, &a, &[value, 0.0], Euclidean, DistanceOnly),
            Err(TrajDistError::InvalidParams(_))
        ));
    }
}

#[test]
fn zero_and_large_thresholds_are_valid() {
    let a = [[0.0, 0.0], [1.0, 1.0]];
    let b = [[0.0, 0.1], [1.0, 1.1]];
    assert_eq!(
        lcss(&a, &b, 0.0, Euclidean, DistanceOnly).unwrap().distance,
        1.0
    );
    assert!(edr(&a, &b, 0.0, Euclidean, DistanceOnly).unwrap().distance > 0.0);
    assert_eq!(
        lcss(&a, &b, 1000.0, Euclidean, DistanceOnly)
            .unwrap()
            .distance,
        0.0
    );
    assert_eq!(
        edr(&a, &b, 1000.0, Euclidean, DistanceOnly)
            .unwrap()
            .distance,
        0.0
    );
}

#[test]
fn subnormal_coordinates_remain_valid() {
    let a = [[f64::from_bits(1), f64::from_bits(1)], [1.0, 1.0]];
    let b = [[0.0, 0.0], [1.0, 1.0]];
    assert!(sspd(&a, &b, Euclidean).unwrap().is_finite());
    assert!(hausdorff(&a, &b, Euclidean).unwrap().is_finite());
    assert!(
        dtw(&a, &b, Euclidean, DistanceOnly)
            .unwrap()
            .distance
            .is_finite()
    );
    assert!(
        discrete_frechet(&a, &b, Euclidean, DistanceOnly)
            .unwrap()
            .distance
            .is_finite()
    );
}
