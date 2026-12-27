use traj_dist_rs::{DistanceAlgorithm, DistanceType, DpResult, Metric, Scratch};

#[test]
fn edr_and_lcss_expected_values_through_scratch_and_batch() {
    use traj_dist_rs::{BatchOptions, cdist, pdist};
    let mut scratch = Scratch::new();
    for (model, a, b, eps, expected_edr, expected_lcss) in [
        (
            DistanceType::Euclidean,
            [[0., 0.], [10., 0.]],
            [[0.8, 0.8], [11., 0.]],
            1.,
            0.,
            0.5,
        ),
        // At the equator the diagonal costs are ~111 m and ~334 m.
        (
            DistanceType::Spherical,
            [[0., 0.], [0.01, 0.]],
            [[0.001, 0.], [0.013, 0.]],
            120.,
            1.,
            0.5,
        ),
    ] {
        for (algo, expected) in [
            (DistanceAlgorithm::Edr { eps }, expected_edr),
            (DistanceAlgorithm::Lcss { eps }, expected_lcss),
        ] {
            let metric = Metric::new(algo, model).unwrap();
            assert_eq!(
                metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
                expected
            );
            for parallel in [false, cfg!(feature = "parallel")] {
                let options = BatchOptions {
                    parallel,
                    show_progress: false,
                };
                assert_eq!(pdist(&[a, b], &metric, options).unwrap(), [expected]);
                assert_eq!(
                    cdist(&[a, b], &[a, b], &metric, options).unwrap(),
                    [0., expected, expected, 0.]
                );
            }
        }
    }
}

fn assert_bits_eq(actual: f64, expected: f64, context: &str) {
    if actual.is_nan() && expected.is_nan() {
        return;
    }
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{context}: {actual:?} != {expected:?}"
    );
}

fn dp_metrics() -> Vec<Metric> {
    let mut metrics = Vec::new();
    for distance_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        let eps = if distance_type == DistanceType::Spherical {
            50_000.0
        } else {
            1.5
        };
        let algorithms = [
            DistanceAlgorithm::Dtw,
            DistanceAlgorithm::Lcss { eps },
            DistanceAlgorithm::Edr { eps },
            DistanceAlgorithm::EdrCompatTrajDist { eps },
            DistanceAlgorithm::Erp { g: [0.0, 0.0] },
            DistanceAlgorithm::ErpCompatTrajDist { g: [0.0, 0.0] },
            DistanceAlgorithm::DiscreteFrechet,
        ];
        for algorithm in algorithms {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics
}

fn sspd_hausdorff_metrics() -> Vec<Metric> {
    let mut metrics = Vec::new();
    for distance_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        for algorithm in [DistanceAlgorithm::Sspd, DistanceAlgorithm::Hausdorff] {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics
}

fn remaining_metrics() -> Vec<Metric> {
    vec![
        Metric::new(DistanceAlgorithm::Edwp, DistanceType::Euclidean).unwrap(),
        Metric::new(DistanceAlgorithm::Edwp, DistanceType::Spherical).unwrap(),
        Metric::new(DistanceAlgorithm::Frechet, DistanceType::Euclidean).unwrap(),
        Metric::new(
            DistanceAlgorithm::Sowd { precision: 5 },
            DistanceType::Spherical,
        )
        .unwrap(),
    ]
}

fn all_metrics() -> Vec<Metric> {
    let mut metrics = dp_metrics();
    metrics.extend(sspd_hausdorff_metrics());
    metrics.extend(remaining_metrics());
    metrics
}

fn small_trajectory(len: usize, seed: usize) -> Vec<[f64; 2]> {
    (0..len)
        .map(|i| {
            let a =
                i as f64 * 0.0015 + seed as f64 * 0.002 + ((i * 7 + seed * 11) % 5) as f64 * 0.0007;
            [0.001 + a % 0.05, 0.001 + (a * 0.6) % 0.04]
        })
        .collect()
}

fn metric_trajectory(metric: &Metric, len: usize, seed: usize) -> Vec<[f64; 2]> {
    if matches!(metric.algorithm(), DistanceAlgorithm::Sowd { .. }) {
        small_trajectory(len, seed)
    } else {
        trajectory(len, seed, metric.distance_type() == DistanceType::Spherical)
    }
}

fn trajectory(len: usize, seed: usize, spherical: bool) -> Vec<[f64; 2]> {
    (0..len)
        .map(|i| {
            let a =
                i as f64 * 0.13 + seed as f64 * 0.71 + ((i * 17 + seed * 31) % 11) as f64 * 0.07;
            if spherical {
                [-120.0 + (a % 30.0) * 0.4, 30.0 + ((a * 0.7) % 20.0) * 0.5]
            } else {
                [a, a * 0.37 + seed as f64 * 0.11]
            }
        })
        .collect()
}

#[test]
fn dp_metrics_reuse_scratch_bit_identically() {
    for metric in dp_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let rows = [
            (24usize, 24usize, 1usize, 2usize),
            (13, 31, 3, 4),
            (31, 13, 5, 6),
            (5, 5, 7, 8),
            (40, 40, 9, 10),
            (7, 9, 11, 12),
        ];
        let mut scratch = Scratch::new();
        for (row, &(n, m, s1, s2)) in rows.iter().enumerate() {
            let a = trajectory(n, s1, spherical);
            let b = trajectory(m, s2, spherical);
            let expected = metric.distance(&a, &b).unwrap();
            if row == 0 {
                let fresh = metric
                    .distance_with_scratch(&mut Scratch::new(), &a, &b)
                    .unwrap();
                assert_bits_eq(fresh, expected, &format!("{metric:?} fresh row {row}"));
            }
            let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} reused row {row}"));
            if row == 3 {
                scratch.shrink();
            }
        }

        let a = trajectory(24, 1, spherical);
        let b = trajectory(24, 2, spherical);
        let expected = metric.distance(&a, &b).unwrap();
        let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
        assert_bits_eq(got, expected, &format!("{metric:?} repeated pair"));
    }
}

#[test]
fn dp_metrics_degenerate_inputs_match_distance() {
    for metric in dp_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let normal = trajectory(4, 1, spherical);
        let one = trajectory(1, 2, spherical);
        let mut nan = trajectory(4, 3, spherical);
        nan[2][0] = f64::NAN;
        let mut inf = trajectory(4, 4, spherical);
        inf[1][1] = f64::INFINITY;

        type Case = (Vec<[f64; 2]>, Vec<[f64; 2]>, &'static str);
        let cases: Vec<Case> = vec![
            (Vec::new(), normal.clone(), "empty first"),
            (normal.clone(), Vec::new(), "empty second"),
            (one.clone(), normal.clone(), "one point first"),
            (normal.clone(), one.clone(), "one point second"),
            (nan, normal.clone(), "nan"),
            (inf, normal, "inf"),
        ];
        let mut scratch = Scratch::new();
        for (a, b, label) in cases {
            let expected = metric.distance(&a, &b);
            let got = metric.distance_with_scratch(&mut scratch, &a, &b);
            match (got, expected) {
                (Ok(got), Ok(expected)) => {
                    assert_bits_eq(got, expected, &format!("{metric:?} {label}"))
                }
                (Err(got), Err(expected)) => {
                    assert_eq!(got.to_string(), expected.to_string(), "{metric:?} {label}")
                }
                both => panic!("{metric:?} {label}: mismatched outcomes {both:?}"),
            }
        }
    }
}

#[test]
fn sspd_hausdorff_reuse_scratch_bit_identically() {
    for metric in sspd_hausdorff_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let rows = [
            (30usize, 18usize, 1usize, 2usize),
            (18, 30, 3, 4),
            (6, 6, 5, 6),
            (45, 20, 7, 8),
            (4, 7, 9, 10),
        ];
        let mut scratch = Scratch::new();
        for (row, &(n, m, s1, s2)) in rows.iter().enumerate() {
            let a = trajectory(n, s1, spherical);
            let b = trajectory(m, s2, spherical);
            let expected = metric.distance(&a, &b).unwrap();
            if row == 0 {
                let fresh = metric
                    .distance_with_scratch(&mut Scratch::new(), &a, &b)
                    .unwrap();
                assert_bits_eq(fresh, expected, &format!("{metric:?} fresh row {row}"));
            }
            let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} reused row {row}"));
            if row == 2 {
                scratch.shrink();
            }
        }
        let a = trajectory(30, 1, spherical);
        let b = trajectory(18, 2, spherical);
        let expected = metric.distance(&a, &b).unwrap();
        let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
        assert_bits_eq(got, expected, &format!("{metric:?} repeated pair"));
    }
}

#[test]
fn sspd_hausdorff_degenerate_inputs_match_distance() {
    for metric in sspd_hausdorff_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let normal = trajectory(5, 1, spherical);
        let one = trajectory(1, 2, spherical);
        let mut nan = trajectory(5, 3, spherical);
        nan[2][0] = f64::NAN;
        let mut inf = trajectory(5, 4, spherical);
        inf[1][1] = f64::INFINITY;

        type Case = (Vec<[f64; 2]>, Vec<[f64; 2]>, &'static str);
        let cases: Vec<Case> = vec![
            (Vec::new(), normal.clone(), "empty first"),
            (normal.clone(), Vec::new(), "empty second"),
            (one.clone(), normal.clone(), "one point first"),
            (normal.clone(), one.clone(), "one point second"),
            (nan, normal.clone(), "nan"),
            (inf, normal, "inf"),
        ];
        let mut scratch = Scratch::new();
        for (a, b, label) in cases {
            let expected = metric.distance(&a, &b);
            let got = metric.distance_with_scratch(&mut scratch, &a, &b);
            match (got, expected) {
                (Ok(got), Ok(expected)) => {
                    assert_bits_eq(got, expected, &format!("{metric:?} {label}"))
                }
                (Err(got), Err(expected)) => {
                    assert_eq!(got.to_string(), expected.to_string(), "{metric:?} {label}")
                }
                both => panic!("{metric:?} {label}: mismatched outcomes {both:?}"),
            }
        }
    }
}

#[test]
fn remaining_metrics_reuse_scratch_bit_identically() {
    for metric in remaining_metrics() {
        let rows = [
            (24usize, 24usize, 1usize, 2usize),
            (13, 31, 3, 4),
            (31, 13, 5, 6),
            (5, 5, 7, 8),
            (20, 20, 9, 10),
            (7, 9, 11, 12),
        ];
        let mut scratch = Scratch::new();
        for (row, &(n, m, s1, s2)) in rows.iter().enumerate() {
            let a = metric_trajectory(&metric, n, s1);
            let b = metric_trajectory(&metric, m, s2);
            let expected = metric.distance(&a, &b).unwrap();
            if row == 0 {
                let fresh = metric
                    .distance_with_scratch(&mut Scratch::new(), &a, &b)
                    .unwrap();
                assert_bits_eq(fresh, expected, &format!("{metric:?} fresh row {row}"));
            }
            let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} reused row {row}"));
            if row == 3 {
                scratch.shrink();
            }
        }
        let a = metric_trajectory(&metric, 24, 1);
        let b = metric_trajectory(&metric, 24, 2);
        let expected = metric.distance(&a, &b).unwrap();
        let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
        assert_bits_eq(got, expected, &format!("{metric:?} repeated pair"));
    }
}

#[test]
fn remaining_metrics_degenerate_inputs_match_distance() {
    for metric in remaining_metrics() {
        let normal = metric_trajectory(&metric, 5, 1);
        let one = metric_trajectory(&metric, 1, 2);
        let mut nan = metric_trajectory(&metric, 5, 3);
        nan[2][0] = f64::NAN;
        let mut inf = metric_trajectory(&metric, 5, 4);
        inf[1][1] = f64::INFINITY;
        let mut out_of_domain = metric_trajectory(&metric, 5, 5);
        if matches!(metric.algorithm(), DistanceAlgorithm::Sowd { .. }) {
            out_of_domain[0] = [200.0, 0.0];
        }

        type Case = (Vec<[f64; 2]>, Vec<[f64; 2]>, &'static str);
        let cases: Vec<Case> = vec![
            (Vec::new(), normal.clone(), "empty first"),
            (normal.clone(), Vec::new(), "empty second"),
            (one.clone(), normal.clone(), "one point first"),
            (normal.clone(), one.clone(), "one point second"),
            (nan, normal.clone(), "nan"),
            (inf, normal, "inf"),
            (
                out_of_domain,
                metric_trajectory(&metric, 5, 1),
                "out of domain",
            ),
        ];
        let mut scratch = Scratch::new();
        for (a, b, label) in cases {
            let expected = metric.distance(&a, &b);
            let got = metric.distance_with_scratch(&mut scratch, &a, &b);
            match (got, expected) {
                (Ok(got), Ok(expected)) => {
                    assert_bits_eq(got, expected, &format!("{metric:?} {label}"))
                }
                (Err(got), Err(expected)) => {
                    assert_eq!(got.to_string(), expected.to_string(), "{metric:?} {label}")
                }
                both => panic!("{metric:?} {label}: mismatched outcomes {both:?}"),
            }
        }
    }
}

#[test]
fn frechet_known_case_matches_distance() {
    let metric = Metric::new(DistanceAlgorithm::Frechet, DistanceType::Euclidean).unwrap();
    let a = vec![[0.0, 0.0], [10.0, 0.0]];
    let b = vec![[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
    let expected = metric.distance(&a, &b).unwrap();
    let mut scratch = Scratch::new();
    let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
    assert_bits_eq(got, expected, "known Frechet pair");
}

#[test]
fn all_metric_variants_reuse_scratch() {
    for metric in all_metrics() {
        let a1 = metric_trajectory(&metric, 24, 1);
        let b1 = metric_trajectory(&metric, 24, 2);
        let a2 = metric_trajectory(&metric, 10, 3);
        let b2 = metric_trajectory(&metric, 17, 4);
        let mut scratch = Scratch::new();
        for (a, b, label) in [
            (&a1, &b1, "first"),
            (&a2, &b2, "second"),
            (&a1, &b1, "repeat"),
        ] {
            let expected = metric.distance(a, b).unwrap();
            let got = metric.distance_with_scratch(&mut scratch, a, b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} {label}"));
        }
        scratch.shrink();
        let expected = metric.distance(&a1, &b1).unwrap();
        let got = metric
            .distance_with_scratch(&mut scratch, &a1, &b1)
            .unwrap();
        assert_bits_eq(got, expected, &format!("{metric:?} after shrink"));
    }
}

#[test]
fn scratch_does_not_alias_dp_result() {
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
    let mut scratch = Scratch::new();
    let a = trajectory(6, 1, false);
    let b = trajectory(5, 2, false);
    let d1: f64 = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
    let d2: DpResult = traj_dist_rs::dtw(
        &a,
        &b,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_eq!(d1, d2.distance);
}
