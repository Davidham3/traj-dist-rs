use traj_dist_rs::{DistanceAlgorithm, DistanceType, DpResult, Metric, Scratch};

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
            DistanceAlgorithm::DTW,
            DistanceAlgorithm::LCSS { eps },
            DistanceAlgorithm::EDR { eps },
            DistanceAlgorithm::EDRCompatTrajDist { eps },
            DistanceAlgorithm::ERP { g: [0.0, 0.0] },
            DistanceAlgorithm::ERPCompatTrajDist { g: [0.0, 0.0] },
            DistanceAlgorithm::DiscretFrechet,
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
        for algorithm in [DistanceAlgorithm::SSPD, DistanceAlgorithm::Hausdorff] {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics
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
            let expected = metric.distance(&a, &b).unwrap();
            let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} {label}"));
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
            let expected = metric.distance(&a, &b).unwrap();
            let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
            assert_bits_eq(got, expected, &format!("{metric:?} {label}"));
        }
    }
}

#[test]
fn scratch_does_not_alias_dp_result() {
    let metric = Metric::new(DistanceAlgorithm::DTW, DistanceType::Euclidean).unwrap();
    let mut scratch = Scratch::new();
    let a = trajectory(6, 1, false);
    let b = trajectory(5, 2, false);
    let d1: f64 = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
    let d2: DpResult = traj_dist_rs::dtw(
        &traj_dist_rs::TrajectoryCalculator::new(&a, &b, DistanceType::Euclidean),
        false,
    );
    assert_eq!(d1, d2.distance);
}
