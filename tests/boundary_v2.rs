use DistanceType::{Euclidean, Spherical};
use DpOutput::{DistanceOnly, WithMatrix};
use traj_dist_rs::{
    BatchOptions, DistanceAlgorithm, DistanceType, DpOutput, Metric, RowwiseOptions, Scratch,
    SoACoords, TrajDistError, TrajectoryIssue, TrajectoryLocation, cdist, dtw,
    dtw_from_cost_matrix, edr, edwp, erp, erp_from_cost_matrix, hausdorff,
    is_frechet_distance_at_most, pdist, rowwise, sowd, sspd,
};

const FIRST: [[f64; 2]; 1] = [[0.0, 0.0]];
const EMPTY: [[f64; 2]; 0] = [];

#[test]
fn checked_pair_reports_caller_side() {
    assert!(matches!(
        dtw(&FIRST, &EMPTY, Euclidean, DistanceOnly),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::SecondInput,
            issue: TrajectoryIssue::Empty
        })
    ));
    assert!(matches!(
        sspd(&FIRST, &[FIRST[0]; 2], Euclidean),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::FirstInput,
            issue: TrajectoryIssue::TooFewPoints {
                required: 2,
                actual: 1
            }
        })
    ));
}

#[test]
fn configuration_precedes_bad_input() {
    assert!(matches!(
        edr(&EMPTY, &EMPTY, f64::NAN, Euclidean, DistanceOnly),
        Err(TrajDistError::InvalidParams(_))
    ));
    assert!(matches!(
        erp(&EMPTY, &EMPTY, &[0.0, 91.0], Spherical, DistanceOnly),
        Err(TrajDistError::InvalidParams(_))
    ));
    assert!(matches!(
        edwp(&EMPTY, &EMPTY, Spherical, DistanceOnly),
        Err(TrajDistError::InvalidTrajectory { .. })
    ));
}

#[test]
fn bad_cost_shapes_do_not_index() {
    for shape in [(usize::MAX, 2), (2, 1), (0, 1), (1, 0)] {
        assert!(matches!(
            dtw_from_cost_matrix(&[], shape, WithMatrix),
            Err(TrajDistError::InvalidMatrix(_))
        ));
    }
    assert!(matches!(
        dtw_from_cost_matrix(&[-1.0], (1, 1), DistanceOnly),
        Err(TrajDistError::InvalidMatrixCell {
            index: 0,
            value: -1.0
        })
    ));
}

#[test]
fn oversized_coordinate_shape_does_not_read_points() {
    struct RepeatedOrigin(usize);
    impl traj_dist_rs::CoordSequence for RepeatedOrigin {
        type Coord = [f64; 2];
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, _: usize) -> Self::Coord {
            panic!("oversized shape must be rejected first")
        }
    }
    assert!(dtw(&RepeatedOrigin(usize::MAX), &FIRST, Euclidean, WithMatrix).is_err());
    assert!(is_frechet_distance_at_most(&FIRST, &RepeatedOrigin(usize::MAX), 0.0).is_err());
}

#[test]
fn bad_gap_data_is_rejected() {
    assert!(matches!(
        erp_from_cost_matrix(&[0.0], (1, 1), &[], &[0.0], DistanceOnly),
        Err(TrajDistError::InvalidMatrix(_))
    ));
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            erp_from_cost_matrix(&[0.0], (1, 1), &[0.0], &[bad], DistanceOnly),
            Err(TrajDistError::InvalidMatrixCell { index: 0, .. })
        ));
    }
}

#[test]
fn stationary_edwp_has_no_table() {
    let a = [FIRST[0]; 3];
    let mut scratch = Scratch::new();
    for (model, b, expected) in [
        (Euclidean, [[3., 4.]; 2], 5.0),
        (Spherical, [[0., 1.]; 2], 6_378_137.0 * 1.0_f64.to_radians()),
    ] {
        let check = |actual: f64| assert!((actual - expected).abs() < 1e-9);
        for output in [DistanceOnly, WithMatrix] {
            let out = edwp(&a, &b, model, output).unwrap();
            check(out.distance);
            assert!(out.matrix.is_none());
        }
        let metric = Metric::new(DistanceAlgorithm::Edwp, model).unwrap();
        check(metric.distance(&a, &b).unwrap());
        check(metric.distance_with_scratch(&mut scratch, &a, &b).unwrap());
        let batch = vec![a.to_vec(), b.to_vec()];
        check(pdist(&batch, &metric, BatchOptions::default()).unwrap()[0]);
        check(cdist(&batch[..1], &batch[1..], &metric, BatchOptions::default()).unwrap()[0]);
    }
}

#[test]
fn spherical_edwp_stationary_positions_ignore_equivalent_encodings() {
    let antimeridian = [[-180.0, 0.0], [180.0, 0.0]];
    let greenwich = [[0.0, 0.0]; 2];
    let north_pole = [[30.0, 90.0], [-120.0, 90.0]];
    let metric = Metric::new(DistanceAlgorithm::Edwp, Spherical).unwrap();
    let mut scratch = Scratch::new();
    let half_circumference = std::f64::consts::PI * 6_378_137.0;
    for (first, second, expected) in [
        (antimeridian, greenwich, half_circumference),
        (antimeridian, [[180.0, 0.0]; 2], 0.0),
        (north_pole, [[180.0, 90.0]; 2], 0.0),
        (north_pole, [[0.0, -90.0]; 2], half_circumference),
    ] {
        let check = |distance: f64| assert_eq!(distance, expected);
        for output in [DistanceOnly, WithMatrix] {
            let result = edwp(&first, &second, Spherical, output).unwrap();
            check(result.distance);
            assert!(result.matrix.is_none());
        }
        check(metric.distance(&first, &second).unwrap());
        check(
            metric
                .distance_with_scratch(&mut scratch, &first, &second)
                .unwrap(),
        );
    }
}

#[test]
fn spherical_edwp_does_not_treat_rounded_longitude_difference_as_stationary() {
    // Adjacent to 180, not equivalent to -180, even if subtraction rounds to 360.
    let near_antimeridian = f64::from_bits(180.0_f64.to_bits() - 1);
    let moving = [[-180.0, 0.0], [near_antimeridian, 0.0]];
    let fixed = [[0.0, 0.0]; 2];
    assert!(
        edwp(&moving, &fixed, Spherical, WithMatrix)
            .unwrap()
            .matrix
            .is_some()
    );
}

#[test]
fn edwp_preserves_tiny_moving_paths_without_underflow() {
    let fixed = [[0.0, 0.0]; 2];
    let moving = [[0.0, 0.0], [1e-200, 0.0]];
    let mut scratch = Scratch::new();
    for model in [Euclidean, Spherical] {
        for output in [DistanceOnly, WithMatrix] {
            let result = edwp(&fixed, &moving, model, output).unwrap();
            assert!(
                result.distance.is_finite() && result.distance > 0.0,
                "{model:?}/{output:?}: {result:?}"
            );
        }
        let metric = Metric::new(DistanceAlgorithm::Edwp, model).unwrap();
        let distance = metric
            .distance_with_scratch(&mut scratch, &fixed, &moving)
            .unwrap();
        assert!(distance.is_finite() && distance > 0.0, "{model:?}");
        assert_eq!(
            metric
                .distance_with_scratch(&mut scratch, &fixed, &fixed)
                .unwrap(),
            0.0
        );
    }
}

#[test]
fn predicate_validates_before_answering_threshold() {
    assert!(matches!(
        is_frechet_distance_at_most(&FIRST, &EMPTY, f64::INFINITY),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::SecondInput,
            issue: TrajectoryIssue::Empty
        })
    ));
    assert!(matches!(
        is_frechet_distance_at_most(&FIRST, &FIRST, f64::NAN),
        Err(TrajDistError::InvalidParams(_))
    ));
    assert!(is_frechet_distance_at_most(&FIRST, &FIRST, f64::INFINITY).unwrap());
    assert!(!is_frechet_distance_at_most(&FIRST, &FIRST, -1.0).unwrap());
}

#[test]
fn spherical_and_geohash_bounds_differ() {
    assert!(matches!(
        dtw(&FIRST, &[[0.0, 91.0]], Spherical, DistanceOnly),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::SecondInput,
            issue: TrajectoryIssue::LatitudeOutOfRange {
                index: 0,
                value: 91.0
            }
        })
    ));
    assert!(matches!(
        sowd(&[[181.0, 0.0]], &FIRST, 7),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::FirstInput,
            issue: TrajectoryIssue::LongitudeOutOfRange {
                index: 0,
                value: 181.0
            }
        })
    ));
    assert!(dtw(&FIRST, &[[181.0, 0.0]], Spherical, DistanceOnly).is_ok());
    assert!(sowd(&FIRST, &FIRST, 7).is_ok());
    assert!(matches!(
        dtw(&FIRST, &[[f64::NAN, 0.0]], Euclidean, DistanceOnly),
        Err(TrajDistError::InvalidTrajectory {
            issue: TrajectoryIssue::NonFiniteCoordinate { index: 0, .. },
            ..
        })
    ));
}

#[test]
fn mixed_views_preserve_duplicate_and_zero_distances() {
    let soa = SoACoords::new(&[0.0, 0.0], &[0.0, 0.0]);
    let aos = vec![FIRST[0]; 2];
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    assert_eq!(metric.distance(&soa, &aos).unwrap(), 0.0);
    assert_eq!(
        metric
            .distance_with_scratch(&mut Scratch::new(), &aos, &soa)
            .unwrap(),
        0.0
    );
    assert_eq!(sspd(&aos, &soa, Euclidean).unwrap(), 0.0);
    assert_eq!(
        dtw_from_cost_matrix(&[0.0], (1, 1), WithMatrix)
            .unwrap()
            .distance,
        0.0
    );
}

#[test]
fn scalar_and_batch_propagate_nonfinite_results() {
    let first = [[f64::MAX, 0.0]];
    let second = [[-f64::MAX, 0.0]];
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    assert!(matches!(
        dtw(&first, &second, Euclidean, WithMatrix),
        Err(TrajDistError::NonFiniteResult(_))
    ));
    assert!(matches!(
        metric.distance(&first, &second),
        Err(TrajDistError::NonFiniteResult(_))
    ));
    for parallel in [false, cfg!(feature = "parallel")] {
        let opts = BatchOptions {
            parallel,
            ..BatchOptions::default()
        };
        assert!(matches!(
            pdist(&[first, second], &metric, opts),
            Err(TrajDistError::NonFiniteResult(_))
        ));
        assert!(matches!(
            cdist(&[first, second], &[first, second], &metric, opts),
            Err(TrajDistError::NonFiniteResult(_))
        ));
    }
}

#[test]
fn segment_measures_do_not_turn_overflow_into_legacy_sentinel() {
    let first = [[f64::MAX, 0.0]; 2];
    let second = [[-f64::MAX, 0.0]; 2];
    assert!(matches!(
        traj_dist_rs::hausdorff(&first, &second, Euclidean),
        Err(TrajDistError::NonFiniteResult(_))
    ));
    // Each curve has finite length, but neither endpoint distance fits f64.
    let first = [[f64::MAX, 0.0], [f64::MAX, 1.0]];
    let second = [[-f64::MAX, 0.0], [-f64::MAX, 1.0]];
    for output in [DistanceOnly, WithMatrix] {
        assert!(matches!(
            edwp(&first, &second, Euclidean, output),
            Err(TrajDistError::NonFiniteResult(_))
        ));
    }
}

#[test]
fn batch_validates_cardinality_then_collection_order() {
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    let bad = vec![vec![[0.0, 0.0]], vec![], vec![[f64::NAN, 0.0]]];
    let opts = BatchOptions::default();
    assert!(matches!(
        pdist(&bad[1..2], &metric, opts),
        Err(TrajDistError::InvalidParams(_))
    ));
    assert!(matches!(
        cdist(&bad, &[], &metric, opts),
        Err(TrajDistError::InvalidParams(_))
    ));
    assert!(matches!(
        pdist(&bad, &metric, opts),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::Collection { index: 1 },
            ..
        })
    ));
    assert!(matches!(
        cdist(&bad, &bad[2..], &metric, opts),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::CdistFirst { index: 1 },
            ..
        })
    ));
    assert!(matches!(
        cdist(&bad[..1], &bad, &metric, opts),
        Err(TrajDistError::InvalidTrajectory {
            location: TrajectoryLocation::CdistSecond { index: 1 },
            ..
        })
    ));
}

#[test]
fn precision_twelve_sowd_handles_a_wide_lattice_without_allocating_its_axes() {
    // Centres of the first and last cells, away from exact domain-boundary ties.
    let axis_cells = (1u64 << 30) as f64;
    let dx = 180.0 / axis_cells;
    let dy = 90.0 / axis_cells;
    let lower = [[-180.0 + dx, -90.0 + dy]];
    let upper = [[180.0 - dx, 90.0 - dy]];
    let last_cell = axis_cells - 1.0;
    let expected = last_cell.hypot(last_cell);
    assert_eq!(sowd(&lower, &upper, 12).unwrap(), expected);
    let metric = Metric::new(DistanceAlgorithm::Sowd { precision: 12 }, Spherical).unwrap();
    assert_eq!(
        pdist(&[lower, upper], &metric, BatchOptions::default()).unwrap(),
        [expected]
    );
}

#[test]
fn sowd_positive_limits_preserve_cell_paths() {
    let axis_cells = (1u64 << 30) as f64;
    let dx = 180.0 / axis_cells;
    let dy = 90.0 / axis_cells;
    let metric = Metric::new(DistanceAlgorithm::Sowd { precision: 12 }, Spherical).unwrap();
    for (first, second) in [
        (
            [[180.0 - 3.0 * dx, 0.01], [180.0 - dx, 0.01]],
            [[180.0, 0.01]],
        ),
        ([[0.01, 90.0 - 3.0 * dy], [0.01, 90.0 - dy]], [[0.01, 90.0]]),
    ] {
        // The two-cell path [0,1] and singleton [1] have directional
        // mean distances 0.5 and 0, giving SOWD 0.25.
        assert_eq!(sowd(&first, &second, 12).unwrap(), 0.25);
        let rows: [&[[f64; 2]]; 2] = [&first, &second];
        for parallel in [false, cfg!(feature = "parallel")] {
            let opts = BatchOptions {
                parallel,
                ..BatchOptions::default()
            };
            assert_eq!(pdist(&rows, &metric, opts).unwrap(), [0.25]);
            assert_eq!(
                cdist(&rows[..1], &rows[1..], &metric, opts).unwrap(),
                [0.25]
            );
        }
    }
}

#[test]
fn sowd_exact_opposite_corners_are_not_adjacent() {
    let corners = [[[-180.0, -90.0]], [[180.0, 90.0]]];
    let span = ((1u64 << 30) - 1) as f64;
    let expected = span.hypot(span);
    assert_eq!(sowd(&corners[0], &corners[1], 12).unwrap(), expected);
    let metric = Metric::new(DistanceAlgorithm::Sowd { precision: 12 }, Spherical).unwrap();
    assert_eq!(
        pdist(&corners, &metric, BatchOptions::default()).unwrap(),
        [expected]
    );
}

#[test]
fn oversized_batch_shape_does_not_read_trajectories() {
    #[derive(Clone, Copy)]
    struct Unread;
    impl traj_dist_rs::CoordSequence for Unread {
        type Coord = [f64; 2];
        fn len(&self) -> usize {
            panic!("check output shape before trajectories")
        }
        fn get(&self, _: usize) -> Self::Coord {
            unreachable!()
        }
    }
    // A zero-sized element gives a huge logical slice without allocating.
    let huge = [Unread; isize::MAX as usize / 2];
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    assert!(matches!(
        pdist(&huge, &metric, BatchOptions::default()),
        Err(TrajDistError::InvalidMatrix(_))
    ));
    assert!(matches!(
        cdist(&huge, &[Unread], &metric, BatchOptions::default()),
        Err(TrajDistError::InvalidMatrix(_))
    ));
}

#[test]
fn batch_coordinate_scan_is_once_per_entry() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct CountedPoint<'a>(&'a AtomicUsize);
    impl traj_dist_rs::CoordSequence for CountedPoint<'_> {
        type Coord = [f64; 2];
        fn len(&self) -> usize {
            1
        }
        fn get(&self, index: usize) -> Self::Coord {
            assert_eq!(index, 0);
            self.0.fetch_add(1, Ordering::Relaxed);
            [0.0, 0.0]
        }
    }
    let reads = AtomicUsize::new(0);
    let rows = std::array::from_fn::<_, 20, _>(|_| CountedPoint(&reads));
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    for parallel in [false, cfg!(feature = "parallel")] {
        let opts = BatchOptions {
            parallel,
            ..BatchOptions::default()
        };
        let condensed = pdist(&rows, &metric, opts).unwrap();
        assert_eq!(
            reads.swap(0, Ordering::Relaxed),
            rows.len() + 2 * condensed.len()
        );
        let cross = cdist(&rows[..8], &rows[8..], &metric, opts).unwrap();
        assert_eq!(
            reads.swap(0, Ordering::Relaxed),
            rows.len() + 2 * cross.len()
        );
    }
}

#[test]
fn batch_preserves_condensed_and_row_major_order() {
    let metric = Metric::new(DistanceAlgorithm::Dtw, Euclidean).unwrap();
    let rows = [FIRST, [[1.0, 0.0]], [[4.0, 0.0]], [[9.0, 0.0]]];
    for parallel in [false, cfg!(feature = "parallel")] {
        let opts = BatchOptions {
            parallel,
            ..BatchOptions::default()
        };
        assert_eq!(
            pdist(&rows, &metric, opts).unwrap(),
            [1.0, 4.0, 9.0, 3.0, 8.0, 5.0]
        );
        assert_eq!(
            cdist(&rows[..2], &rows[2..], &metric, opts).unwrap(),
            [4.0, 9.0, 3.0, 8.0]
        );
    }
}

#[test]
fn euclidean_projection_handles_subnormal_and_overflowing_segments() {
    // A nonzero tiny segment whose squared length underflows: its midpoint is
    // on the segment, not outside it at the start endpoint.
    let sparse = [[0.0, 0.0], [2e-162, 0.0]];
    let dense = [[0.0, 0.0], [1e-162, 0.0], [2e-162, 0.0]];
    assert_eq!(hausdorff(&sparse, &dense, Euclidean).unwrap(), 0.0);
    assert_eq!(sspd(&sparse, &dense, Euclidean).unwrap(), 0.0);

    // Endpoint subtraction itself overflows (`1e308 - (-1e308)`), yet the
    // midpoint lies exactly on the segment.
    let huge = [[-1e308, 0.0], [1e308, 0.0]];
    let midpoint = [[-1e308, 0.0], [0.0, 0.0], [1e308, 0.0]];
    assert_eq!(hausdorff(&huge, &midpoint, Euclidean).unwrap(), 0.0);
    assert_eq!(sspd(&huge, &midpoint, Euclidean).unwrap(), 0.0);

    // EDwP's projection branch must not treat a subnormal-squared segment as
    // zero length (which would keep its probe and report 0).
    let s = 1e-200;
    let base = [[0.0, 0.0], [2.0 * s, 0.0]];
    let apex = [[0.0, 0.0], [s, s], [2.0 * s, 0.0]];
    for output in [DistanceOnly, WithMatrix] {
        let d = edwp(&base, &apex, Euclidean, output).unwrap().distance;
        assert!(d > 0.0 && (d - s).abs() < s * 1e-12, "{output:?}: {d:e}");
    }
}

#[test]
fn spherical_zero_length_arcs_behave_as_their_endpoint_point() {
    // Each case has a trajectory whose segment endpoints are the same physical
    // point (exact duplicate, ±180 alias, or pole with different longitudes),
    // so the path distance must equal the point distance from the other side.
    type Case = (&'static str, Vec<[f64; 2]>, Vec<[f64; 2]>);
    let cases: Vec<Case> = vec![
        (
            "repeated_stationary",
            vec![[10.0, 20.0], [10.0, 20.0]],
            vec![[11.0, 21.0], [11.0, 21.0]],
        ),
        (
            "millimetre_offset",
            vec![[0.0, 0.0], [0.0, 0.0]],
            vec![[1e-8, 0.0], [1e-8, 0.0]],
        ),
        (
            "antimeridian_alias",
            vec![[180.0, 0.0], [-180.0, 0.0]],
            vec![[0.0, 0.0], [0.0, 0.0]],
        ),
        (
            "north_pole_different_longitudes",
            vec![[30.0, 90.0], [-120.0, 90.0]],
            vec![[0.0, 0.0], [0.0, 0.0]],
        ),
        (
            "south_pole_different_longitudes",
            vec![[0.0, -90.0], [90.0, -90.0]],
            vec![[45.0, 0.0], [45.0, 0.0]],
        ),
    ];

    let hausdorff_metric = Metric::new(DistanceAlgorithm::Hausdorff, Spherical).unwrap();
    let sspd_metric = Metric::new(DistanceAlgorithm::Sspd, Spherical).unwrap();
    let mut scratch = Scratch::new();

    for (label, path, probe) in cases {
        let point_distance = hausdorff(&[path[0]], &[probe[0]], Spherical).unwrap();
        assert!(point_distance.is_finite(), "{label}: {point_distance}");

        let h_scalar = hausdorff(&path, &probe, Spherical).unwrap();
        let h_scratch = hausdorff_metric
            .distance_with_scratch(&mut scratch, &path, &probe)
            .unwrap();
        let h_row = rowwise(
            &[path.as_slice()],
            &[probe.as_slice()],
            &hausdorff_metric,
            RowwiseOptions::default(),
        )
        .unwrap();
        assert!(
            (h_scalar - point_distance).abs() <= 1e-6,
            "{label}: h={h_scalar} point={point_distance}"
        );
        assert_eq!(h_scratch.to_bits(), h_scalar.to_bits(), "{label} h scratch");
        assert_eq!(h_row[0].to_bits(), h_scalar.to_bits(), "{label} h rowwise");

        let s_scalar = sspd(&path, &probe, Spherical).unwrap();
        let s_scratch = sspd_metric
            .distance_with_scratch(&mut scratch, &path, &probe)
            .unwrap();
        let s_row = rowwise(
            &[path.as_slice()],
            &[probe.as_slice()],
            &sspd_metric,
            RowwiseOptions::default(),
        )
        .unwrap();
        assert!(
            (s_scalar - point_distance).abs() <= 1e-9 * point_distance.max(1.0),
            "{label}: sspd={s_scalar} point={point_distance}"
        );
        assert_eq!(s_scratch.to_bits(), s_scalar.to_bits(), "{label} s scratch");
        assert_eq!(s_row[0].to_bits(), s_scalar.to_bits(), "{label} s rowwise");
    }

    // Ordinary trajectories with a repeated vertex must still match their
    // geometry (a zero-length segment contributes no displacement).
    let repeated_vertex = [[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]];
    let dense = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
    assert!(hausdorff(&repeated_vertex, &dense, Spherical).unwrap() <= 1e-6);
    assert!(sspd(&repeated_vertex, &dense, Spherical).unwrap() <= 1e-6);
    assert!(hausdorff(&dense, &repeated_vertex, Spherical).unwrap() <= 1e-6);
    assert!(sspd(&dense, &repeated_vertex, Spherical).unwrap() <= 1e-6);
}

#[test]
fn spherical_huge_finite_longitudes_are_finite_and_paths_agree() {
    let half_circumference = std::f64::consts::PI * 6_378_137.0;
    let dtw_metric = Metric::new(DistanceAlgorithm::Dtw, Spherical).unwrap();
    for (lon1, lon2) in [(-1e308, 1e308), (1e308, -1e308), (-f64::MAX, f64::MAX)] {
        let first = [[lon1, 0.0], [lon1, 0.0]];
        let second = [[lon2, 0.0], [lon2, 0.0]];

        // Hausdorff/SSPD/DTW use the cached spherical path; EDwP's stationary
        // shortcut uses the uncached point kernel. Both must be finite and
        // agree on the point distance.
        let cached = hausdorff(&first, &second, Spherical).unwrap();
        let uncached = edwp(&first, &second, Spherical, DistanceOnly)
            .unwrap()
            .distance;
        assert!(
            cached.is_finite() && !cached.is_nan(),
            "cached({lon1:e}, {lon2:e}) = {cached}"
        );
        assert!(
            uncached.is_finite() && !uncached.is_nan(),
            "uncached({lon1:e}, {lon2:e}) = {uncached}"
        );
        assert!((0.0..=half_circumference + 1.0).contains(&cached));
        assert!((0.0..=half_circumference + 1.0).contains(&uncached));
        assert_eq!(
            cached.to_bits(),
            uncached.to_bits(),
            "cached/uncached mismatch for ({lon1:e}, {lon2:e})"
        );

        let s = sspd(&first, &second, Spherical).unwrap();
        assert!(s.is_finite() && !s.is_nan(), "sspd = {s}");
        let d = dtw_metric.distance(&first, &second).unwrap();
        assert!(d.is_finite() && !d.is_nan(), "dtw = {d}");
    }
}
