//! Public Rust contracts for aligned rowwise distances and validation.

use std::{cell::Cell, marker::PhantomData};

use traj_dist_rs::{
    AsCoord, CoordSequence, DistanceAlgorithm, DistanceType, DpOutput, Metric, RowwiseOptions,
    RowwiseSide, Scratch, SoACoords, SowdLatticeScope, TrajDistError, TrajectoryIssue,
    TrajectoryLocation, dtw, rowwise,
};

type Track = Vec<[f64; 2]>;

fn execution_modes() -> impl Iterator<Item = RowwiseOptions> {
    [
        RowwiseOptions::default(),
        #[cfg(feature = "parallel")]
        RowwiseOptions {
            parallel: true,
            chunk_size: Some(2),
            ..Default::default()
        },
        #[cfg(feature = "parallel")]
        RowwiseOptions {
            parallel: true,
            ..Default::default()
        },
    ]
    .into_iter()
}

fn euclidean(algorithm: DistanceAlgorithm) -> Metric {
    Metric::new(algorithm, DistanceType::Euclidean).unwrap()
}

fn ragged_tracks() -> ([Track; 5], [Track; 5]) {
    (
        [
            vec![[0.0, 0.0], [1.0, 0.5]],
            vec![[3.0, 1.0], [4.0, 1.5], [5.0, 2.0], [6.0, 2.5]],
            vec![[-4.0, 2.0], [-3.0, 2.5], [-2.0, 1.5]],
            vec![[8.0, 1.0], [9.0, -1.0]],
            vec![[2.0, 0.0], [3.0, -0.5], [3.5, -1.0]],
        ],
        [
            vec![[0.2, 0.1], [0.7, 0.8], [1.5, 0.4]],
            vec![[4.0, 1.0], [5.0, 1.5]],
            vec![[-3.5, 2.1], [-2.8, 2.6]],
            vec![[8.0, 1.0], [9.0, -1.0]],
            vec![[2.3, -0.1], [2.5, -0.3], [3.0, -0.7], [3.7, -1.1]],
        ],
    )
}

fn assert_bits(actual: &[f64], expected: &[f64], context: impl std::fmt::Display) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context}: row {row}: {actual} != {expected}"
        );
    }
}

#[test]
fn all_non_sowd_metrics_match_aligned_pairs_bitwise() {
    use DistanceAlgorithm::*;
    let (first, second) = ragged_tracks();
    for model in [DistanceType::Euclidean, DistanceType::Spherical] {
        let eps = if model == DistanceType::Euclidean {
            0.45
        } else {
            50_000.0
        };
        let g = [-1.5, 0.25];
        let algorithms = [
            Sspd,
            Dtw,
            Hausdorff,
            Lcss { eps },
            Edr { eps },
            EdrCompatTrajDist { eps },
            Erp { g },
            ErpCompatTrajDist { g },
            DiscreteFrechet,
            Edwp,
            Frechet,
        ];

        for algorithm in algorithms {
            if model == DistanceType::Spherical && matches!(algorithm, Frechet) {
                continue;
            }
            let metric = Metric::new(algorithm, model).unwrap();
            let mut a = first.clone();
            let mut b = second.clone();
            if !matches!(algorithm, Sspd | Edwp) {
                // Exercise both point-vs-curve (in either direction) and point-vs-point.
                a[2].truncate(1);
                b[3].truncate(1);
                a[4].truncate(1);
                b[4].truncate(1);
            }
            let mut scratch = Scratch::new();
            let mut expected = Vec::new();
            for (row, (left, right)) in a.iter().zip(&b).enumerate() {
                let distance = metric.distance(left, right).unwrap();
                assert_eq!(
                    metric
                        .distance_with_scratch(&mut scratch, left, right)
                        .unwrap()
                        .to_bits(),
                    distance.to_bits(),
                    "{metric}: scratch at row {row}"
                );
                if matches!(algorithm, Dtw) {
                    assert_eq!(
                        dtw(left, right, model, DpOutput::WithMatrix)
                            .unwrap()
                            .distance
                            .to_bits(),
                        distance.to_bits(),
                        "{metric}: full matrix at row {row}"
                    );
                }
                expected.push(distance);
            }
            for options in execution_modes() {
                for _ in 0..2 {
                    let actual = rowwise(&a, &b, &metric, options).unwrap();
                    assert_bits(&actual, &expected, format_args!("{metric}, {options:?}"));
                }
            }
        }
    }
}

// Borrows the stored point rather than copying it. The wrapper is neither Copy
// nor Sync (Cell is !Sync); the sequence itself is Sync and can be shared.
struct BorrowedPoint<'a>(&'a [f64; 2], PhantomData<Cell<()>>);

impl AsCoord for BorrowedPoint<'_> {
    fn x(&self) -> f64 {
        self.0[0]
    }

    fn y(&self) -> f64 {
        self.0[1]
    }
}

struct BorrowedTrack<'a>(&'a [[f64; 2]]);

impl<'a> CoordSequence for BorrowedTrack<'a> {
    type Coord = BorrowedPoint<'a>;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, i: usize) -> Self::Coord {
        BorrowedPoint(&self.0[i], PhantomData)
    }
}

#[test]
fn accepts_mixed_and_borrowed_coordinate_types_without_mutation() {
    let metric = euclidean(DistanceAlgorithm::Dtw);
    let (first, second) = ragged_tracks();
    let x = [
        0.2, 0.7, 1.5, 4.0, 5.0, -3.5, -2.8, 8.0, 9.0, 2.3, 2.5, 3.0, 3.7,
    ];
    let y = [
        0.1, 0.8, 0.4, 1.0, 1.5, 2.1, 2.6, 1.0, -1.0, -0.1, -0.3, -0.7, -1.1,
    ];
    let offsets = [0, 3, 5, 7, 9, 13];
    let columns = SoACoords::from_ranges(&x, &y, &offsets);
    let left_refs = first.each_ref().map(|t| BorrowedTrack(t));
    let right_refs = second.each_ref().map(|t| BorrowedTrack(t));
    let owned_before = (first.clone(), second.clone());
    let columns_before = (x, y);
    let expected: Vec<_> = first
        .iter()
        .zip(&second)
        .map(|(a, b)| metric.distance(a, b).unwrap())
        .collect();
    let expected_soa: Vec<_> = second
        .iter()
        .rev()
        .zip(&second)
        .map(|(a, b)| metric.distance(a, b).unwrap())
        .collect();
    let reversed_columns: Vec<_> = columns.iter().rev().copied().collect();

    for options in execution_modes() {
        for _ in 0..2 {
            for (result, label) in [
                (rowwise(&first, &columns, &metric, options), "Vec/SoA"),
                (
                    rowwise(&left_refs, &columns, &metric, options),
                    "borrowed/SoA",
                ),
                (
                    rowwise(&first, &right_refs, &metric, options),
                    "Vec/borrowed",
                ),
                (
                    rowwise(&left_refs, &right_refs, &metric, options),
                    "borrowed/borrowed",
                ),
            ] {
                assert_bits(&result.unwrap(), &expected, label);
            }
            assert_bits(
                &rowwise(&reversed_columns, &columns, &metric, options).unwrap(),
                &expected_soa,
                "SoA/SoA",
            );
        }
    }
    for (after, before) in first
        .iter()
        .zip(&owned_before.0)
        .chain(second.iter().zip(&owned_before.1))
    {
        assert_eq!(after.len(), before.len());
        for (point, snapshot) in after.iter().zip(before) {
            assert_bits(point, snapshot, "owned coordinates unchanged");
        }
    }
    assert_bits(&x, &columns_before.0, "x column unchanged");
    assert_bits(&y, &columns_before.1, "y column unchanged");
}

#[test]
fn rejects_empty_or_mismatched_collections_without_row_context() {
    let metric = euclidean(DistanceAlgorithm::Dtw);
    let empty: [Track; 0] = [];
    let invalid_row = [vec![]];
    let two_rows = [vec![[0.0, 0.0]], vec![[1.0, 0.0]]];
    for options in execution_modes() {
        for (first, second, reason) in [
            (empty.as_slice(), empty.as_slice(), "at least one"),
            (empty.as_slice(), invalid_row.as_slice(), "same number"),
            (invalid_row.as_slice(), two_rows.as_slice(), "same number"),
        ] {
            let result = rowwise(first, second, &metric, options);
            assert!(
                matches!(&result, Err(TrajDistError::InvalidParams(message)) if message.contains(reason)),
                "expected collection-level {reason:?}, got {result:?}"
            );
        }
    }
}

fn row_source(
    result: Result<Vec<f64>, TrajDistError>,
    expected_row: usize,
    expected_side: RowwiseSide,
) -> TrajDistError {
    let TrajDistError::RowwiseFailure { row, side, source } = result.unwrap_err() else {
        panic!("expected RowwiseFailure at row {expected_row} ({expected_side:?})");
    };
    assert_eq!((row, side), (expected_row, expected_side), "{source:?}");
    *source
}

fn assert_trajectory_error(
    result: Result<Vec<f64>, TrajDistError>,
    row: usize,
    side: RowwiseSide,
    expected: TrajectoryIssue,
) {
    let source = row_source(result, row, side);
    let TrajDistError::InvalidTrajectory { location, issue } = source else {
        panic!("expected InvalidTrajectory, got {source:?}");
    };
    assert_eq!(
        location,
        match side {
            RowwiseSide::First => TrajectoryLocation::FirstInput,
            RowwiseSide::Second => TrajectoryLocation::SecondInput,
            _ => unreachable!(),
        }
    );
    match (issue, expected) {
        (
            TrajectoryIssue::NonFiniteCoordinate { index, value },
            TrajectoryIssue::NonFiniteCoordinate {
                index: expected_index,
                value: expected_value,
            },
        ) => assert_eq!(
            (index, value.to_bits()),
            (expected_index, expected_value.to_bits())
        ),
        _ => assert_eq!(issue, expected),
    }
}

#[test]
fn trajectory_errors_preserve_row_side_location_and_issue() {
    use TrajectoryIssue::*;
    let dtw = euclidean(DistanceAlgorithm::Dtw);
    let spherical = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Spherical).unwrap();
    let sowd = Metric::sowd(7, SowdLatticeScope::Auto).unwrap();
    let good = vec![[0.0, 0.0], [1.0, 1.0]];
    let cases = [
        (dtw, vec![], Empty),
        (
            euclidean(DistanceAlgorithm::Sspd),
            vec![[1.0, 0.0]],
            TooFewPoints {
                required: 2,
                actual: 1,
            },
        ),
        (
            euclidean(DistanceAlgorithm::Edwp),
            vec![[1.0, 0.0]],
            TooFewPoints {
                required: 2,
                actual: 1,
            },
        ),
        (
            dtw,
            vec![[0.0, 0.0], [f64::NAN, 1.0]],
            NonFiniteCoordinate {
                index: 1,
                value: f64::NAN,
            },
        ),
        (
            dtw,
            vec![[0.0, 0.0], [1.0, f64::NEG_INFINITY]],
            NonFiniteCoordinate {
                index: 1,
                value: f64::NEG_INFINITY,
            },
        ),
        (
            spherical,
            vec![[0.0, 0.0], [1.0, 91.0]],
            LatitudeOutOfRange {
                index: 1,
                value: 91.0,
            },
        ),
        (
            sowd,
            vec![[0.0, 0.0], [1.0, -91.0]],
            LatitudeOutOfRange {
                index: 1,
                value: -91.0,
            },
        ),
        (
            sowd,
            vec![[0.0, 0.0], [181.0, 1.0]],
            LongitudeOutOfRange {
                index: 1,
                value: 181.0,
            },
        ),
    ];
    for (metric, invalid, issue) in cases {
        let valid = [&good, &good];
        let invalid = [&good, &invalid];
        for options in execution_modes() {
            assert_trajectory_error(
                rowwise(&invalid, &valid, &metric, options),
                1,
                RowwiseSide::First,
                issue,
            );
            assert_trajectory_error(
                rowwise(&valid, &invalid, &metric, options),
                1,
                RowwiseSide::Second,
                issue,
            );
        }
    }
}

#[test]
fn trajectory_validation_has_row_major_first_then_second_precedence() {
    let metric = euclidean(DistanceAlgorithm::Dtw);
    let good = [[0.0, 0.0]];
    let bad_first = [[f64::NAN, 0.0]];
    let bad_second = [[0.0, f64::INFINITY]];
    let second = [good, bad_second, good];
    for options in execution_modes() {
        assert_trajectory_error(
            rowwise(&[good, good, bad_first], &second, &metric, options),
            1,
            RowwiseSide::Second,
            TrajectoryIssue::NonFiniteCoordinate {
                index: 0,
                value: f64::INFINITY,
            },
        );
        assert_trajectory_error(
            rowwise(&[good, bad_first, good], &second, &metric, options),
            1,
            RowwiseSide::First,
            TrajectoryIssue::NonFiniteCoordinate {
                index: 0,
                value: f64::NAN,
            },
        );
    }
}

#[test]
fn oversized_logical_length_is_rejected_on_either_side_before_get() {
    enum LogicalTrack {
        Singleton,
        Oversized,
    }

    impl CoordSequence for LogicalTrack {
        type Coord = [f64; 2];

        fn len(&self) -> usize {
            match self {
                Self::Singleton => 1,
                Self::Oversized => usize::MAX,
            }
        }

        fn get(&self, _: usize) -> Self::Coord {
            match self {
                Self::Singleton => [0.0, 0.0],
                Self::Oversized => panic!("coordinates read before size preflight"),
            }
        }
    }

    let metric = euclidean(DistanceAlgorithm::Dtw);
    let normal = [[[0.0, 0.0]]; 2];
    let oversized = [LogicalTrack::Singleton, LogicalTrack::Oversized];
    for options in execution_modes() {
        for (result, side) in [
            (
                rowwise(&oversized, &normal, &metric, options),
                RowwiseSide::First,
            ),
            (
                rowwise(&normal, &oversized, &metric, options),
                RowwiseSide::Second,
            ),
        ] {
            let source = row_source(result, 1, side);
            assert!(
                matches!(&source, TrajDistError::InvalidMatrix(message) if message.contains("addressable")),
                "{source:?}"
            );
        }
    }
}

#[test]
fn late_computation_error_exposes_no_partial_output_and_allows_recovery() {
    let metric = euclidean(DistanceAlgorithm::Dtw);
    let first = [
        [[0.0, 0.0]],
        [[1.0, 0.0]],
        [[2.0, 0.0]],
        [[3.0, 0.0]],
        [[f64::MAX, 0.0]],
    ];
    let second = [
        [[1.0, 0.0]],
        [[3.0, 0.0]],
        [[5.0, 0.0]],
        [[7.0, 0.0]],
        [[f64::MAX, 0.0]],
    ];
    let mut broken = second;
    // Both inputs validate, but the final row's Euclidean distance overflows.
    broken[4][0][0] = -f64::MAX;
    let fresh = rowwise(&first, &second, &metric, RowwiseOptions::default()).unwrap();
    assert_bits(&fresh, &[1.0, 2.0, 3.0, 4.0, 0.0], "fresh aligned result");
    for options in execution_modes() {
        let source = row_source(
            rowwise(&first, &broken, &metric, options),
            4,
            RowwiseSide::Pair,
        );
        assert!(
            matches!(source, TrajDistError::NonFiniteResult(value) if value == f64::INFINITY),
            "{source:?}"
        );
        let recovered = rowwise(&first, &second, &metric, options).unwrap();
        assert_bits(&recovered, &fresh, "recovery after late error");
    }
}
