//! Continuous Fréchet decision predicate and exact `frechet` regression
//! tests (P3 rewrite).

#[path = "common/float.rs"]
mod float;

use float::adjacent;
use traj_dist_rs::{DistanceType, discrete_frechet, frechet, is_frechet_distance_at_most};

#[test]
fn decision_is_monotone_in_eps() {
    // A ladder over a fixed random-ish pair must flip exactly once.
    let a: Vec<[f64; 2]> = vec![
        [1.0, 2.0],
        [8.0, 1.0],
        [3.0, 9.0],
        [7.0, 7.0],
        [9.0, 3.0],
        [2.0, 6.0],
    ];
    let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [5.0, 8.0], [9.0, 1.0], [4.0, 4.0], [8.0, 9.0]];
    let mut prev = false;
    let mut flips = 0;
    for k in 0..41 {
        let eps = k as f64 * 0.5;
        let cur = is_frechet_distance_at_most(&a, &b, eps).unwrap();
        if cur != prev {
            flips += 1;
        }
        prev = cur;
    }
    assert!(flips <= 1, "decision flipped {flips} times over the ladder");
    assert!(prev, "decision must accept at large eps");
}

#[test]
fn decision_on_known_counterexample() {
    // Legacy buggy kernel said ~8.944; the true continuous distance is 10.
    let p = vec![[0.0_f64, 0.0], [10.0, 0.0]];
    let q = vec![[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
    assert!(!is_frechet_distance_at_most(&p, &q, 9.999999).unwrap());
    assert!(is_frechet_distance_at_most(&p, &q, 10.0).unwrap());
}

#[test]
fn decision_on_parallel_polylines() {
    // Vertex-aligned parallel polylines: Fd is exactly 1.0 (vertical pairing
    // is optimal; anything less separates the endpoints).
    let a = vec![[0.0_f64, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    let b = vec![[0.0_f64, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]];
    assert!(!is_frechet_distance_at_most(&a, &b, 0.999999).unwrap());
    assert!(is_frechet_distance_at_most(&a, &b, 1.0).unwrap());
}

#[test]
fn frechet_exact_on_counterexample_and_parallel_fixture() {
    let p = vec![[0.0, 0.0], [10.0, 0.0]];
    let q = vec![[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
    // Bisection of the exact predicate lands within 1e-9 of the exact
    // point-segment critical value.
    assert!((frechet(&p, &q).unwrap() - 10.0).abs() < 1e-9);
    let a = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    let b = vec![[0.0, 1.0], [3.0, 1.0]];
    let d = frechet(&a, &b).unwrap();
    assert!((d - 1.0).abs() < 1e-9, "got {d}");
}

#[test]
fn frechet_degenerate_repeated_points() {
    // A: zero-length edge then x-axis 0->4; B: repeated point (2,1).
    // B collapses to a single point => Frechet = max distance from (2,1) to
    // the endpoints of A = max(sqrt(5), sqrt(5)) = sqrt(5).
    let a = vec![[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]];
    let b = vec![[2.0, 1.0], [2.0, 1.0]];
    let d = frechet(&a, &b).unwrap();
    assert!((d - 5.0f64.sqrt()).abs() < 1e-10, "got {d}");
    // self-attestation through the decision predicate on both sides
    assert!(is_frechet_distance_at_most(&a, &b, adjacent(d, true)).unwrap());
    assert!(!is_frechet_distance_at_most(&a, &b, adjacent(5.0f64.sqrt(), false)).unwrap());
}

#[test]
fn finite_threshold_does_not_become_infinite() {
    // Matching equal heights attains the endpoint lower bound, exactly 1e200.
    let a = [[0.0, 0.0], [0.0, 1.0]];
    let b = [[1e200, 0.0], [1e200, 1.0]];
    for (a, b) in [(&a, &b), (&b, &a)] {
        for (eps, expected) in [(1e155, false), (1e200, true), (2e200, true)] {
            assert_eq!(
                is_frechet_distance_at_most(a, b, eps).unwrap(),
                expected,
                "eps={eps:e}"
            );
        }
    }
}

#[test]
fn tiny_threshold_distinguishes_parallel_segments() {
    // Offsetting a segment by the least positive float has exactly that leash.
    let tiny = f64::from_bits(1);
    let a = [[0.0, 0.0], [1.0, 0.0]];
    let b = [[0.0, tiny], [1.0, tiny]];
    for (a, b) in [(&a, &b), (&b, &a)] {
        assert!(!is_frechet_distance_at_most(a, b, 0.0).unwrap());
        assert!(is_frechet_distance_at_most(a, b, tiny).unwrap());
    }
    let c = [[0.0, 2.0 * tiny], [1.0, 2.0 * tiny]];
    assert!(!is_frechet_distance_at_most(&a, &c, tiny).unwrap());
}

#[test]
fn endpoint_tail_can_exceed_finite_threshold() {
    // The last link has components (eps, tail), so it exceeds eps even when
    // tail² disappears in the norm. Testing only rounded hypot also misses it.
    for eps in [1.0, 1e200] {
        let a = [[0.0, 0.0], [0.0, 0.0]];
        let b = [[eps, 0.0], [eps, 1e-200]];
        assert!(
            !is_frechet_distance_at_most(&a, &b, eps).unwrap(),
            "eps={eps:e}"
        );
        // The subtraction itself can also round away an outward tail.
        let a = [[-1e-200, 0.0]; 2];
        let b = [[eps, 0.0]; 2];
        assert!(!is_frechet_distance_at_most(&a, &b, eps).unwrap());
        assert!(!is_frechet_distance_at_most(&b, &a, eps).unwrap());
    }
}

#[test]
fn extreme_thresholds_still_check_interior_vertices() {
    // Both endpoints coincide; the
    // apex must be paired with the x-axis at a distance of at least 2*h.
    for h in [2f64.powi(650), f64::from_bits(2)] {
        let a = [[0.0, 0.0], [2.0 * h, 0.0]];
        let b = [[0.0, 0.0], [h, 2.0 * h], [2.0 * h, 0.0]];
        assert!(!is_frechet_distance_at_most(&a, &b, 0.0).unwrap());
        assert!(!is_frechet_distance_at_most(&a, &b, h).unwrap());
        assert!(is_frechet_distance_at_most(&a, &b, 2.0 * h).unwrap());
    }
}

#[test]
fn tiny_coordinate_does_not_force_uncertainty_at_an_ordinary_leash() {
    let a = [[0.0, 0.0], [2.0, 0.0]];
    // Matching equal x attains each apex height. For the last case a
    // collinear subdivision does not change the curve at all.
    let cases = [
        ([1.0, 1e-200], 1.0),
        ([1e-200, 1.0], 0.5),
        ([1e-200, 0.0], 0.0),
    ];
    let got = cases.map(|(apex, eps)| {
        let b = [[0.0, 0.0], apex, [2.0, 0.0]];
        [
            is_frechet_distance_at_most(&a, &b, eps),
            is_frechet_distance_at_most(&b, &a, eps),
        ]
    });
    assert!(
        matches!(
            got,
            [
                [Ok(true), Ok(true)],
                [Ok(false), Ok(false)],
                [Ok(true), Ok(true)]
            ]
        ),
        "{got:?}"
    );
}

#[test]
fn exceptional_thin_tent_does_not_lose_its_apex_height() {
    let s = 2f64.powi(600);
    let h = 2f64.powi(560);
    let a = [[0.0, 0.0], [s, 0.0]];
    let b = [[0.0, 0.0], [s / 2.0, h], [s, 0.0]];
    // At the apex every point on A is >= h away; matching x attains h.
    let got = [
        is_frechet_distance_at_most(&a, &b, h / 4.0),
        is_frechet_distance_at_most(&b, &a, h / 4.0),
    ];
    assert!(matches!(got, [Ok(false), Ok(false)]), "{got:?}");
    assert!(is_frechet_distance_at_most(&a, &b, h).unwrap());
    assert!(is_frechet_distance_at_most(&b, &a, h).unwrap());
}

#[test]
fn huge_leash_can_accept_curves_with_different_vertex_counts() {
    let a = [[-1.0, -2.0], [1.0, 2.0]];
    let b = [[1.0, 0.0], [0.0, 1.0], [2.0, -2.0]];
    // Every point lies in a 4x4 box; any link has length less than 6.
    assert!(is_frechet_distance_at_most(&a, &b, 1e155).unwrap());
}

#[test]
fn mixed_scale_uncertainty_is_not_a_boolean() {
    // With coincident endpoint heights but a middle vertex above the other
    // curve, endpoint links alone do not certify the traversal. Never turn
    // an unresolved mixed-scale interval into a completely free side.
    let a = [[0.0, 0.0], [0.0, 1.0]];
    let b = [[1e200, 0.0], [1e200, 2.0], [1e200, 1.0]];
    for (a, b) in [(a.as_slice(), b.as_slice()), (b.as_slice(), a.as_slice())] {
        assert!(matches!(
            is_frechet_distance_at_most(&a, &b, 1e200),
            Err(traj_dist_rs::TrajDistError::UncertainFrechetDecision)
        ));
    }
}

#[test]
fn large_threshold_for_point_curve() {
    let a = [[0.0, 1.0]];
    let b = [[0.0, 1.0], [1e200, 1.0]];
    for (eps, expected) in [(1e155, false), (1e200, true), (2e200, true)] {
        assert_eq!(is_frechet_distance_at_most(&a, &b, eps).unwrap(), expected);
        assert_eq!(is_frechet_distance_at_most(&b, &a, eps).unwrap(), expected);
    }
}

#[test]
fn subnormal_point_norm_distinguishes_exact_equality_from_rounding() {
    let tiny = f64::from_bits(1);
    let a = [[0.0, 0.0]];
    let b = [[0.0, 0.0], [3.0 * tiny, 3.0 * tiny]];
    let c = [[0.0, 0.0], [3.0 * tiny, 4.0 * tiny]];
    // In units of tiny, 3²+3² > 4² while 3²+4² == 5².
    assert!(!is_frechet_distance_at_most(&a, &b, 4.0 * tiny).unwrap());
    assert!(is_frechet_distance_at_most(&a, &c, 5.0 * tiny).unwrap());
}

struct Rng(u64);
impl Rng {
    fn next_f64(&mut self, scale: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64 / (1u64 << 31) as f64) * scale
    }
}

#[test]
fn randomized_certificate_properties() {
    let mut rng = Rng(987654321);
    for case in 0..300 {
        let n = 2 + (rng.next_f64(6.0).floor() as usize);
        let m = 2 + (rng.next_f64(6.0).floor() as usize);
        let a: Vec<[f64; 2]> = (0..n)
            .map(|_| [rng.next_f64(10.0), rng.next_f64(10.0)])
            .collect();
        let b: Vec<[f64; 2]> = (0..m)
            .map(|_| [rng.next_f64(10.0), rng.next_f64(10.0)])
            .collect();
        let d = frechet(&a, &b).unwrap();
        assert!(d.is_finite() && d >= 0.0, "case {case}: bad {d}");
        // certificate: decision accepts at the returned value...
        assert!(
            is_frechet_distance_at_most(&a, &b, d).unwrap(),
            "case {case}: reject at d={d}"
        );
        // ...and rejects clearly below it
        assert!(
            !is_frechet_distance_at_most(&a, &b, d * 0.999).unwrap(),
            "case {case}: accept below d={d}"
        );
        // continuous <= discrete
        let disc = discrete_frechet(
            &a,
            &b,
            DistanceType::Euclidean,
            traj_dist_rs::DpOutput::DistanceOnly,
        )
        .unwrap()
        .distance;
        assert!(d <= disc + 1e-9, "case {case}: cont {d} > disc {disc}");
        // symmetry (bitwise: the transposed call replays identical interval
        // arithmetic through mirrored tables and mirrored sweep rules)
        assert_eq!(d, frechet(&b, &a).unwrap(), "case {case}: asymmetric");
    }
}

#[test]
fn randomized_tangent_heavy_grid_coordinates() {
    // Small integer/half-integer coordinates maximize exact ties and tangential
    // contacts: every d must be certified by the predicate and sit at the
    // threshold where the predicate starts accepting.
    let mut rng = Rng(24680);
    for case in 0..400 {
        let n = 2 + (rng.next_f64(4.0).floor() as usize);
        let m = 2 + (rng.next_f64(4.0).floor() as usize);
        let snap = |x: f64| (x * 4.0).round() / 4.0;
        let a: Vec<[f64; 2]> = (0..n)
            .map(|_| [snap(rng.next_f64(4.0)), snap(rng.next_f64(4.0))])
            .collect();
        let b: Vec<[f64; 2]> = (0..m)
            .map(|_| [snap(rng.next_f64(4.0)), snap(rng.next_f64(4.0))])
            .collect();
        let d = frechet(&a, &b).unwrap();
        assert!(d.is_finite() && d >= 0.0, "case {case}: bad {d}");
        assert!(
            is_frechet_distance_at_most(&a, &b, d).unwrap(),
            "case {case}: reject at d={d}"
        );
        if d > 0.0 {
            assert!(
                !is_frechet_distance_at_most(&a, &b, d * 0.999).unwrap(),
                "case {case}: accept below d={d}"
            );
        }
        assert_eq!(d, frechet(&b, &a).unwrap(), "case {case}: asymmetric");
    }
}

#[test]
fn batch_metric_matches_bare_frechet_bitwise() {
    use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, cdist, pdist};

    let mut rng = Rng(555);
    let trajs: Vec<Vec<[f64; 2]>> = (0..5)
        .map(|_| {
            let n = 2 + (rng.next_f64(5.0).floor() as usize);
            (0..n)
                .map(|_| [rng.next_f64(10.0), rng.next_f64(10.0)])
                .collect()
        })
        .collect();
    let metric = Metric::new(DistanceAlgorithm::Frechet, DistanceType::Euclidean).unwrap();

    let flat = pdist(&trajs, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
    let mut k = 0;
    for i in 0..trajs.len() {
        for j in i + 1..trajs.len() {
            assert_eq!(
                flat[k],
                frechet(&trajs[i], &trajs[j]).unwrap(),
                "pdist[{k}] ({i},{j}) diverged from bare frechet"
            );
            k += 1;
        }
    }
    let par = pdist(
        &trajs,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: false,
        },
    )
    .unwrap();
    assert_eq!(flat, par);

    let mat = cdist(
        &trajs,
        &trajs,
        &metric,
        traj_dist_rs::BatchOptions::default(),
    )
    .unwrap();
    for i in 0..trajs.len() {
        for j in 0..trajs.len() {
            assert_eq!(
                mat[i * trajs.len() + j],
                frechet(&trajs[i], &trajs[j]).unwrap()
            );
        }
    }
}
