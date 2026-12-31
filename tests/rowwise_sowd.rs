use traj_dist_rs::{
    BatchOptions, DistanceAlgorithm, DistanceType, Metric, RowwiseOptions, RowwiseSide, SoACoords,
    SowdLatticeScope, TrajDistError, TrajectoryIssue, TrajectoryLocation, cdist, rowwise, sowd,
};

use SowdLatticeScope::{Auto, PerPair, Shared};

// Task 1's precision-1 discriminator, in (longitude, latitude) order.
const A: [[[f64; 2]; 1]; 2] = [[[0.0, 1.0]], [[-1.0, 1.0]]];
const B: [[[f64; 2]; 1]; 2] = [[[1.0, 1.0]], [[-1.0, 1.0]]];
const CORNERS: [[[f64; 2]; 1]; 4] = [
    [[-180.0, -90.0]],
    [[180.0, 90.0]],
    [[-180.0, 90.0]],
    [[180.0, -90.0]],
];

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "row {row}: {got} != {want}");
    }
}

#[test]
fn pinned_rows_distinguish_shared_from_scalar_and_match_cdist_diagonals() {
    let per_pair = Metric::sowd(1, PerPair).unwrap();
    let pair_rows = rowwise(&A, &B, &per_pair, RowwiseOptions::default()).unwrap();
    let scalar = [0, 1].map(|i| sowd(&A[i], &B[i], 1).unwrap());
    let metric_scalar = [0, 1].map(|i| per_pair.distance(&A[i], &B[i]).unwrap());
    assert_bits(&pair_rows, &[0.0, 0.0]);
    assert_bits(&pair_rows, &scalar);
    assert_bits(&pair_rows, &metric_scalar);

    let shared = Metric::sowd(1, Shared).unwrap();
    let shared_rows = rowwise(&A, &B, &shared, RowwiseOptions::default()).unwrap();
    assert_bits(&shared_rows, &[1.0, 0.0]);
    assert_ne!(shared_rows[0], pair_rows[0]);

    let auto = Metric::sowd(1, Auto).unwrap();
    let auto_rows = rowwise(&A, &B, &auto, RowwiseOptions::default()).unwrap();
    assert_bits(&auto_rows, &shared_rows);
    for metric in [&shared, &auto] {
        let all_cells = cdist(&A, &B, metric, BatchOptions::default()).unwrap();
        assert_bits(&all_cells, &[1.0, 0.0, 1.0, 0.0]);
        assert_bits(&shared_rows, &[all_cells[0], all_cells[3]]);
    }
}

#[test]
fn singleton_point_point_and_point_line_are_valid() {
    let pt = [[0.001, 0.001]];
    let line = [[0.02, 0.011], [0.041, 0.001]];
    for scope in [Shared, PerPair] {
        let metric = Metric::sowd(5, scope).unwrap();
        for other in [pt.as_slice(), line.as_slice()] {
            let rows = rowwise(&[pt], &[other], &metric, RowwiseOptions::default()).unwrap();
            assert_bits(&rows, &[0.0]);
        }
    }
}

#[test]
fn geographic_extrema_are_inclusive_at_both_precision_limits() {
    let (first, second) = CORNERS.split_at(2);
    for (precision, expected) in [(1, 3.0), (12, 1_073_741_823.0)] {
        let shared = Metric::sowd(precision, Shared).unwrap();
        let shared_rows = rowwise(first, second, &shared, RowwiseOptions::default()).unwrap();
        assert_bits(&shared_rows, &[expected; 2]);

        let per_pair = Metric::sowd(precision, PerPair).unwrap();
        let pair_rows = rowwise(first, second, &per_pair, RowwiseOptions::default()).unwrap();
        let scalar = [0, 1].map(|i| sowd(&first[i], &second[i], precision).unwrap());
        assert!(scalar.iter().all(|&d| d.is_finite() && d > 0.0));
        assert_bits(&pair_rows, &scalar);
    }
}

#[test]
fn sowd_precision_is_validated_when_constructing_the_metric() {
    for scope in [Auto, Shared, PerPair] {
        for precision in 1..=12 {
            let metric = Metric::sowd(precision, scope).unwrap();
            assert_eq!(metric.sowd_lattice_scope(), Some(scope));
            let rows = rowwise(&A[..1], &A[..1], &metric, RowwiseOptions::default()).unwrap();
            assert_bits(&rows, &[0.0]);
        }
        for invalid in [0, 13, usize::MAX] {
            assert!(matches!(
                Metric::sowd(invalid, scope),
                Err(TrajDistError::InvalidParams(_))
            ));
        }
    }
}

#[test]
fn reordering_rows_only_permutes_scores_and_does_not_leak_lattice_state() {
    // A distant singleton pair makes the permutation observable even under PerPair.
    let first = [A[0], A[1], CORNERS[0]];
    let second = [B[0], B[1], CORNERS[1]];
    let order = [1, 2, 0];
    let opts = RowwiseOptions::default();
    for (scope, fixture) in [(Shared, [1.0, 0.0]), (PerPair, [0.0, 0.0])] {
        let metric = Metric::sowd(1, scope).unwrap();
        let original = rowwise(&first, &second, &metric, opts).unwrap();
        assert!(original[2] > original[0] && original[2] > original[1]);
        let reordered = rowwise(
            &order.map(|i| first[i]),
            &order.map(|i| second[i]),
            &metric,
            opts,
        )
        .unwrap();
        assert_bits(&reordered, &order.map(|i| original[i]));
        assert_bits(&rowwise(&A, &B, &metric, opts).unwrap(), &fixture);
        assert_bits(&rowwise(&first, &second, &metric, opts).unwrap(), &original);
    }
}

#[test]
fn chunk_sizes_never_change_scores_or_turn_the_shared_lattice_chunk_local() {
    // Five rows make an uneven tail for size 2. The first chunk alone lacks
    // the longitude minimum that distinguishes Shared from PerPair for row 0.
    // The last row is nonzero in both scopes, so dropping the tail cannot pass.
    let first = [A[0], A[0], A[1], A[0], [[-1.0, -90.0]]];
    let second = [B[0], B[0], B[1], B[0], [[-1.0, 90.0]]];
    let n = first.len();
    for (scope, expected) in [
        (Shared, [1.0, 1.0, 0.0, 1.0, 3.0]),
        (PerPair, [0.0, 0.0, 0.0, 0.0, 3.0]),
    ] {
        let metric = Metric::sowd(1, scope).unwrap();
        let serial = rowwise(&first, &second, &metric, RowwiseOptions::default()).unwrap();
        assert_bits(&serial, &expected);
        for parallel in [false, true] {
            for chunk_size in [None, Some(1), Some(2), Some(n), Some(n + 3)] {
                let opts = RowwiseOptions {
                    parallel,
                    chunk_size,
                    ..Default::default()
                };
                let rows = rowwise(&first, &second, &metric, opts).unwrap_or_else(|err| {
                    panic!("{scope:?}, parallel={parallel}, chunk={chunk_size:?}: {err}");
                });
                assert_bits(&rows, &serial);
            }
        }
    }
}

#[test]
fn owned_and_columnar_inputs_match_owned_reference_for_unequal_trajectory_lengths() {
    let first = vec![vec![[0.01, 0.01]], vec![[0.22, 0.11], [0.26, 0.17]]];
    let second = vec![
        vec![[0.11, 0.11], [0.15, 0.13], [0.18, 0.13]],
        vec![[0.12, 0.01]],
    ];
    let (ax, ay): (Vec<_>, Vec<_>) = first.iter().flatten().map(|p| (p[0], p[1])).unzip();
    let (bx, by): (Vec<_>, Vec<_>) = second.iter().flatten().map(|p| (p[0], p[1])).unzip();
    let first_soa = SoACoords::from_ranges(&ax, &ay, &[0, 1, 3]);
    let second_soa = SoACoords::from_ranges(&bx, &by, &[0, 3, 4]);
    let opts = RowwiseOptions::default();
    for scope in [Shared, PerPair] {
        let metric = Metric::sowd(5, scope).unwrap();
        let owned = rowwise(&first, &second, &metric, opts).unwrap();
        assert!(owned.iter().all(|&d| d.is_finite() && d > 0.0));
        assert_ne!(owned[0], owned[1]);
        assert_bits(
            &rowwise(&first, &second_soa, &metric, opts).unwrap(),
            &owned,
        );
        assert_bits(
            &rowwise(&first_soa, &second, &metric, opts).unwrap(),
            &owned,
        );
        if scope == PerPair {
            let scalar = [0, 1].map(|i| sowd(&first[i], &second[i], 5).unwrap());
            let metric_scalar = [0, 1].map(|i| metric.distance(&first[i], &second_soa[i]).unwrap());
            assert_bits(&owned, &scalar);
            assert_bits(&owned, &metric_scalar);
        }
    }
}

#[test]
fn invalid_sowd_coordinates_are_reported_with_row_side_and_point_index() {
    let first = [vec![[0.0, 1.0]], vec![[-1.0, 1.0]]];
    let second = [vec![[1.0, 1.0]], vec![[-1.0, 1.0]]];
    for (scope, expected) in [
        (Auto, [1.0, 0.0]),
        (Shared, [1.0, 0.0]),
        (PerPair, [0.0, 0.0]),
    ] {
        let metric = Metric::sowd(1, scope).unwrap();
        let opts = RowwiseOptions::default();
        let mut bad_first = first.clone();
        bad_first[1].push([181.0, 0.0]);
        assert!(matches!(
            rowwise(&bad_first, &second, &metric, opts),
            Err(TrajDistError::RowwiseFailure { row: 1, side: RowwiseSide::First, source })
                if matches!(*source, TrajDistError::InvalidTrajectory {
                    location: TrajectoryLocation::FirstInput,
                    issue: TrajectoryIssue::LongitudeOutOfRange { index: 1, value: 181.0 },
                })
        ));
        let mut bad_second = second.clone();
        bad_second[1].push([0.0, -91.0]);
        assert!(matches!(
            rowwise(&first, &bad_second, &metric, opts),
            Err(TrajDistError::RowwiseFailure { row: 1, side: RowwiseSide::Second, source })
                if matches!(*source, TrajDistError::InvalidTrajectory {
                    location: TrajectoryLocation::SecondInput,
                    issue: TrajectoryIssue::LatitudeOutOfRange { index: 1, value: -91.0 },
                })
        ));
        assert_bits(&rowwise(&first, &second, &metric, opts).unwrap(), &expected);
    }
}

#[test]
fn a_later_runtime_error_wraps_the_pair_and_the_next_call_succeeds() {
    // Valid bounded SOWD coordinates cannot force this failure without huge
    // allocations. DTW exercises the same rowwise pair-error path with two points.
    let first = [[[0.0, 0.0]], [[1.0, 0.0]], [[f64::MAX, 0.0]]];
    let second = [[[1.0, 0.0]], [[3.0, 0.0]], [[-f64::MAX, 0.0]]];
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
    for parallel in [false, true] {
        let opts = RowwiseOptions {
            parallel,
            chunk_size: Some(2),
            ..Default::default()
        };
        assert!(matches!(
            rowwise(&first, &second, &metric, opts),
            Err(TrajDistError::RowwiseFailure { row: 2, side: RowwiseSide::Pair, source })
                if matches!(*source, TrajDistError::NonFiniteResult(value) if value.is_infinite())
        ));
        let mut repaired = second;
        repaired[2] = first[2];
        assert_bits(
            &rowwise(&first, &repaired, &metric, opts).unwrap(),
            &[1.0, 2.0, 0.0],
        );
    }
}

#[test]
fn boundary_aligned_segments_match_in_every_sowd_scope() {
    let split: &[[f64; 2]] = &[[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]];
    let direct: &[[f64; 2]] = &[[-1.0, 1.0], [1.0, 1.0]];
    let horizontal: &[[f64; 2]] = &[[-1.0, 0.0], [1.0, 0.0]];
    let reverse: &[[f64; 2]] = &[[1.0, 0.0], [-1.0, 0.0]];
    let anchor: &[[f64; 2]] = &[[-1.0, -1.0]];
    for precision in [1, 7] {
        assert_eq!(sowd(&split, &direct, precision).unwrap(), 0.0);
        assert_eq!(sowd(&direct, &split, precision).unwrap(), 0.0);
        assert_eq!(sowd(&horizontal, &reverse, precision).unwrap(), 0.0);
    }
    for scope in [Auto, Shared, PerPair] {
        let metric = Metric::sowd(1, scope).unwrap();
        let opts = RowwiseOptions::default();
        assert_bits(
            &rowwise(&[split, horizontal], &[direct, reverse], &metric, opts).unwrap(),
            &[0.0, 0.0],
        );
        assert_bits(
            &rowwise(&[split, anchor], &[direct, anchor], &metric, opts).unwrap(),
            &[0.0, 0.0],
        );
    }
}
