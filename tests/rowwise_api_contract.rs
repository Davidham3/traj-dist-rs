use std::{error::Error, fmt::Debug};

use traj_dist_rs::{
    BatchOptions, DistanceAlgorithm, DistanceType, Metric, RowwiseSide, SowdLatticeScope,
    TrajDistError, TrajectoryIssue, TrajectoryLocation, sowd,
};

// These downstream matches intentionally have no wildcard. Changing either enum's
// variants (or making it non-exhaustive) would break existing downstream code.
fn input_index(location: TrajectoryLocation) -> Option<usize> {
    match location {
        TrajectoryLocation::FirstInput | TrajectoryLocation::SecondInput => None,
        TrajectoryLocation::Collection { index }
        | TrajectoryLocation::CdistFirst { index }
        | TrajectoryLocation::CdistSecond { index } => Some(index),
    }
}

fn issue_index(issue: TrajectoryIssue) -> Option<usize> {
    match issue {
        TrajectoryIssue::Empty | TrajectoryIssue::TooFewPoints { .. } => None,
        TrajectoryIssue::NonFiniteCoordinate { index, .. }
        | TrajectoryIssue::LatitudeOutOfRange { index, .. }
        | TrajectoryIssue::LongitudeOutOfRange { index, .. } => Some(index),
    }
}

#[test]
fn existing_validation_enums_are_exhaustive_downstream() {
    assert_eq!(
        input_index(TrajectoryLocation::CdistSecond { index: 2 }),
        Some(2)
    );
    assert_eq!(issue_index(TrajectoryIssue::Empty), None);
}

#[test]
fn rowwise_failure_preserves_row_side_and_source() {
    fn assert_traits<T: Copy + Eq + Debug>() {}
    assert_traits::<RowwiseSide>();

    for side in [RowwiseSide::First, RowwiseSide::Second, RowwiseSide::Pair] {
        let side_name = match side {
            RowwiseSide::First => "First",
            RowwiseSide::Second => "Second",
            RowwiseSide::Pair => "Pair",
            _ => panic!("unexpected side: {side:?}"),
        };
        let err = TrajDistError::RowwiseFailure {
            row: 42,
            side,
            source: Box::new(TrajDistError::InvalidParams("test reason".into())),
        };
        let message = err.to_string();
        assert!(message.contains("42"));
        assert!(message.contains(side_name));
        assert!(message.contains("Invalid parameters: test reason"));

        let inner = Error::source(&err)
            .and_then(|source| source.downcast_ref::<TrajDistError>())
            .expect("rowwise error exposes the inner TrajDistError directly");
        assert!(matches!(inner, TrajDistError::InvalidParams(reason) if reason == "test reason"));
        match &err {
            TrajDistError::RowwiseFailure {
                row,
                side: observed,
                source,
            } => {
                assert_eq!(*row, 42);
                assert_eq!(*observed, side);
                assert!(std::ptr::eq(source.as_ref(), inner));
            }
            _ => panic!("unexpected error: {err:?}"),
        }
    }
}

#[test]
fn sowd_new_defaults_to_auto() {
    let metric = Metric::new(
        DistanceAlgorithm::Sowd { precision: 5 },
        DistanceType::Spherical,
    )
    .unwrap();
    assert_eq!(metric.sowd_lattice_scope(), Some(SowdLatticeScope::Auto));
}

#[test]
fn sowd_factory_preserves_scope_until_rebuilt() {
    fn assert_traits<T: Copy + Eq + Debug>() {}
    assert_traits::<SowdLatticeScope>();

    for scope in [
        SowdLatticeScope::Shared,
        SowdLatticeScope::PerPair,
        SowdLatticeScope::Auto,
    ] {
        let metric = Metric::sowd(5, scope).unwrap();
        assert_eq!(metric.sowd_lattice_scope(), Some(scope));
        match metric.sowd_lattice_scope().unwrap() {
            SowdLatticeScope::Shared | SowdLatticeScope::PerPair | SowdLatticeScope::Auto => {}
            other => panic!("unexpected scope: {other:?}"),
        }
        assert_eq!(metric.algorithm(), DistanceAlgorithm::Sowd { precision: 5 });
        assert_eq!(metric.distance_type(), DistanceType::Spherical);
        assert_eq!(metric.to_string(), "SOWD/spherical");
        let rebuilt = Metric::new(metric.algorithm(), metric.distance_type()).unwrap();
        assert_eq!(rebuilt.sowd_lattice_scope(), Some(SowdLatticeScope::Auto));
    }
}

#[test]
fn sowd_scope_does_not_change_single_pair_behavior() {
    let first = [[0.0, 0.0], [0.1, 0.1]];
    let second = [[0.0, 0.1], [0.1, 0.2]];
    let expected = sowd(&first, &second, 5).unwrap();
    assert!(expected > 0.0);
    for scope in [
        SowdLatticeScope::Auto,
        SowdLatticeScope::Shared,
        SowdLatticeScope::PerPair,
    ] {
        let metric = Metric::sowd(5, scope).unwrap();
        assert_eq!(
            metric.distance(&first, &second).unwrap().to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn sowd_metric_still_validates_precision_and_model() {
    for precision in [0, 13] {
        assert!(matches!(
            Metric::sowd(precision, SowdLatticeScope::Shared),
            Err(TrajDistError::InvalidParams(_))
        ));
    }
    assert!(matches!(
        Metric::new(
            DistanceAlgorithm::Sowd { precision: 5 },
            DistanceType::Euclidean
        ),
        Err(TrajDistError::InvalidParams(_))
    ));
}

#[test]
fn existing_metric_and_batch_options_contract_stays_compatible() {
    fn assert_traits<T: Copy + Send + Sync>() {}
    assert_traits::<Metric>();

    let metric = Metric::new(
        DistanceAlgorithm::Lcss { eps: 5.0 },
        DistanceType::Euclidean,
    )
    .unwrap();
    assert_eq!(metric.sowd_lattice_scope(), None);
    assert_eq!(metric.algorithm(), DistanceAlgorithm::Lcss { eps: 5.0 });
    assert_eq!(metric.distance_type(), DistanceType::Euclidean);
    assert_eq!(metric.to_string(), "LCSS/euclidean");
    assert!(matches!(
        Metric::new(
            DistanceAlgorithm::Lcss { eps: -1.0 },
            DistanceType::Euclidean
        ),
        Err(TrajDistError::InvalidParams(_))
    ));

    let BatchOptions {
        parallel,
        show_progress,
    } = BatchOptions {
        parallel: true,
        show_progress: false,
    };
    assert!(parallel);
    assert!(!show_progress);
}
