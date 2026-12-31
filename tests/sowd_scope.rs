use traj_dist_rs::{
    BatchOptions, DistanceAlgorithm, DistanceType, Metric, SowdLatticeScope, cdist, pdist, sowd,
};

// Task 1's pinned 2.0 discriminator, in spherical (longitude, latitude) order.
const PRECISION: usize = 1;
const A: [[[f64; 2]; 1]; 2] = [[[0.0, 1.0]], [[-1.0, 1.0]]];
const B: [[[f64; 2]; 1]; 2] = [[[1.0, 1.0]], [[-1.0, 1.0]]];
const U: [[[f64; 2]; 1]; 4] = [A[0], A[1], B[0], B[1]];
const CDIST_2_0: [f64; 4] = [1.0, 0.0, 1.0, 0.0];
const PDIST_2_0: [f64; 6] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];

fn auto(precision: usize) -> Metric {
    Metric::new(
        DistanceAlgorithm::Sowd { precision },
        DistanceType::Spherical,
    )
    .unwrap()
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "cell {i}: {got} != {want}");
    }
}

fn execution_options() -> impl Iterator<Item = BatchOptions> {
    [false, cfg!(feature = "parallel")]
        .into_iter()
        .map(|parallel| BatchOptions {
            parallel,
            show_progress: false,
        })
}

#[test]
fn omitted_scope_and_explicit_shared_preserve_2_0_discriminator() {
    let auto = auto(PRECISION);
    let shared = Metric::sowd(PRECISION, SowdLatticeScope::Shared).unwrap();
    for options in execution_options() {
        let c = cdist(&A, &B, &auto, options).unwrap();
        let p = pdist(&U, &auto, options).unwrap();
        assert_bits(&c, &CDIST_2_0);
        assert_bits(&p, &PDIST_2_0);
        assert_bits(&cdist(&A, &B, &shared, options).unwrap(), &c);
        assert_bits(&pdist(&U, &shared, options).unwrap(), &p);
        assert_bits(&[c[0], c[3]], &[1.0, 0.0]);
        assert_bits(&[p[1], p[4]], &[1.0, 0.0]);
    }
}

#[test]
fn per_pair_cdist_matches_scalar_for_every_cell() {
    let per_pair = Metric::sowd(PRECISION, SowdLatticeScope::PerPair).unwrap();
    let scalar: Vec<_> = A
        .iter()
        .flat_map(|a| B.iter().map(move |b| sowd(a, b, PRECISION).unwrap()))
        .collect();
    assert_bits(&[scalar[0], scalar[3]], &[0.0, 0.0]);
    for options in execution_options() {
        let c = cdist(&A, &B, &per_pair, options).unwrap();
        assert_bits(&[c[0], c[3]], &[0.0, 0.0]);
        assert_bits(&c, &scalar);
    }
}

#[test]
fn per_pair_pdist_matches_scalar_for_every_cell() {
    let per_pair = Metric::sowd(PRECISION, SowdLatticeScope::PerPair).unwrap();
    let auto = auto(PRECISION);
    let mut scalar = Vec::new();
    for (i, a) in U.iter().enumerate() {
        for b in &U[i + 1..] {
            scalar.push(auto.distance(a, b).unwrap());
        }
    }
    assert_bits(&[scalar[1], scalar[4]], &[0.0, 0.0]);
    for options in execution_options() {
        let p = pdist(&U, &per_pair, options).unwrap();
        assert_bits(&[p[1], p[4]], &[0.0, 0.0]);
        assert_bits(&p, &scalar);
    }
}

#[test]
fn omitted_and_shared_scopes_preserve_all_2_0_set_goldens() {
    let expected: [(_, &[f64], &[f64]); 4] = [
        (3, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]),
        (
            5,
            &[
                0.25,
                0.3414213562373095,
                0.42677669529663687,
                0.2,
                0.25,
                0.0,
            ],
            &[0.42677669529663687, 0.25, 0.0],
        ),
        (3, &[0.0, 0.0, 0.0], &[0.0, 0.0]),
        (5, &[0.25, 0.25, 0.0], &[0.25, 0.0]),
    ];
    let sets: Vec<_> = include_str!("fixtures/sowd/sowd_golden.txt")
        .split("@set ")
        .skip(1)
        .collect();
    assert_eq!(sets.len(), expected.len());
    for (set, (precision, p, c)) in sets.into_iter().zip(expected) {
        let trajectories: Vec<Vec<[f64; 2]>> = set
            .lines()
            .filter_map(|line| line.strip_prefix("t "))
            .map(|points| {
                points
                    .split_whitespace()
                    .map(|coord| {
                        let (lon, lat) = coord.split_once(',').unwrap();
                        [lon.parse().unwrap(), lat.parse().unwrap()]
                    })
                    .collect()
            })
            .collect();
        let (a, b) = trajectories.split_at(trajectories.len() - 1);
        for metric in [
            auto(precision),
            Metric::sowd(precision, SowdLatticeScope::Shared).unwrap(),
        ] {
            for options in execution_options() {
                assert_bits(&pdist(&trajectories, &metric, options).unwrap(), p);
                assert_bits(&cdist(a, b, &metric, options).unwrap(), c);
            }
        }
    }
}

#[test]
fn singleton_trajectories_are_rasterized_in_all_scopes() {
    let pt = [[0.001, 0.001]];
    let line = [[0.02, 0.011], [0.041, 0.001]];
    assert_bits(
        &[sowd(&pt, &line, 5).unwrap(), sowd(&pt, &pt, 5).unwrap()],
        &[0.0, 0.0],
    );
    let pt = pt.as_slice();
    let line = line.as_slice();
    for scope in [
        SowdLatticeScope::Auto,
        SowdLatticeScope::Shared,
        SowdLatticeScope::PerPair,
    ] {
        let metric = Metric::sowd(5, scope).unwrap();
        let options = BatchOptions::default();
        assert_bits(&cdist(&[pt], &[pt], &metric, options).unwrap(), &[0.0]);
        assert_bits(&cdist(&[pt], &[line], &metric, options).unwrap(), &[0.0]);
        assert_bits(&pdist(&[pt, line], &metric, options).unwrap(), &[0.0]);
    }
}

#[test]
fn shared_lattice_accepts_inclusive_geographic_extrema() {
    let c = [
        [[-180.0, -90.0]],
        [[180.0, 90.0]],
        [[-180.0, 90.0]],
        [[180.0, -90.0]],
    ];
    let options = BatchOptions::default();
    for (precision, d, y, x) in [
        (1, 7.615773105863909, 3.0, 7.0),
        (12, 1518500248.5738113, 1073741823.0, 1073741823.0),
    ] {
        assert_bits(&[sowd(&c[0], &c[1], precision).unwrap()], &[d]);
        let shared = Metric::sowd(precision, SowdLatticeScope::Shared).unwrap();
        assert_bits(&pdist(&c, &shared, options).unwrap(), &[d, y, x, x, y, d]);
        assert_bits(
            &cdist(&c[..2], &c[2..], &shared, options).unwrap(),
            &[y, x, x, y],
        );
    }
}

#[test]
fn shared_lattice_reordering_only_permutes_scores() {
    let shared = Metric::sowd(PRECISION, SowdLatticeScope::Shared).unwrap();
    let options = BatchOptions::default();
    let p = pdist(&[U[2], U[0], U[3], U[1]], &shared, options).unwrap();
    // Map the reordered condensed positions back to the original order.
    assert_bits(&[p[4], p[0], p[3], p[2], p[5], p[1]], &PDIST_2_0);
    let c = cdist(&[A[1], A[0]], &[B[1], B[0]], &shared, options).unwrap();
    assert_bits(&[c[3], c[2], c[1], c[0]], &CDIST_2_0);
}

#[test]
fn non_sowd_batches_have_no_lattice_scope() {
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
    let options = BatchOptions::default();
    assert_eq!(metric.sowd_lattice_scope(), None);
    assert_bits(
        &pdist(&U, &metric, options).unwrap(),
        &[1.0, 1.0, 1.0, 2.0, 0.0, 2.0],
    );
    assert_bits(
        &cdist(&A, &B, &metric, options).unwrap(),
        &[1.0, 1.0, 2.0, 0.0],
    );
}
