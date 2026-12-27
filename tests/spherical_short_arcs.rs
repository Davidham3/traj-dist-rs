use traj_dist_rs::{
    DistanceAlgorithm, DistanceType, DpOutput, Metric, Scratch, edwp, hausdorff, sspd,
};

const RADIUS: f64 = 6_378_137.0;
const SPHERICAL: DistanceType = DistanceType::Spherical;

fn degrees(metres: f64) -> f64 {
    (metres / RADIUS).to_degrees()
}

fn equatorial_detour(length: f64, x: f64, y: f64) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let a = [0.0, 0.0];
    let b = [degrees(length), 0.0];
    (vec![a, b], vec![a, [degrees(x), degrees(y)], b])
}

fn assert_metres(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "got {actual:.17} m, expected {expected:.17} m (tolerance {tolerance} m)"
    );
}

#[test]
fn spherical_hausdorff_uses_nearest_endpoint_outside_short_arc() {
    let (a, b) = equatorial_detour(0.1, -0.005, 0.05);
    // Equatorial right-triangle haversine: h(y/R) + cos(y/R) h(dx/R).
    let expected = 0.050249378105604446;
    assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-12);
    let metric = Metric::new(DistanceAlgorithm::Hausdorff, SPHERICAL).unwrap();
    assert_metres(metric.distance(&a, &b).unwrap(), expected, 1e-12);
    let mut scratch = Scratch::new();
    for _ in 0..2 {
        assert_metres(
            metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
            expected,
            1e-12,
        );
    }
}

#[test]
fn spherical_sspd_uses_nearest_endpoint_outside_short_arc() {
    let (a, b) = equatorial_detour(0.1, -0.005, 0.05);
    // Only the apex has nonzero distance: mean over three points, then two directions.
    let expected = 0.050249378105604446 / 6.0;
    assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected, 1e-12);
    let metric = Metric::new(DistanceAlgorithm::Sspd, SPHERICAL).unwrap();
    assert_metres(metric.distance(&a, &b).unwrap(), expected, 1e-12);
    let mut scratch = Scratch::new();
    for _ in 0..2 {
        assert_metres(
            metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
            expected,
            1e-12,
        );
    }
}

#[test]
fn spherical_edwp_inserts_at_the_interior_foot_of_a_metre_arc() {
    let (a, b) = equatorial_detour(1.0, 0.5, 0.05);
    // Shared endpoints cost zero. Insert the apex at the same longitude on the
    // equator; its two coverage weights sum to one, so the cost is the height.
    let expected = 0.05;
    for output in [DpOutput::DistanceOnly, DpOutput::WithMatrix] {
        assert_metres(
            edwp(&a, &b, SPHERICAL, output).unwrap().distance,
            expected,
            1e-12,
        );
    }
    let metric = Metric::new(DistanceAlgorithm::Edwp, SPHERICAL).unwrap();
    assert_metres(metric.distance(&a, &b).unwrap(), expected, 1e-12);
    let mut scratch = Scratch::new();
    for _ in 0..2 {
        assert_metres(
            metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
            expected,
            1e-12,
        );
    }
}

#[test]
fn spherical_point_to_arc_interior_controls() {
    let meridian_degree = RADIUS * 1.0_f64.to_radians();
    for (base, apex, height, tolerance) in [
        (degrees(0.1), [degrees(0.095), degrees(0.05)], 0.05, 1e-12),
        (10.0, [5.0, 1.0], meridian_degree, 1e-7),
    ] {
        let a = vec![[0.0, 0.0], [base, 0.0]];
        let b = vec![a[0], apex, a[1]];
        assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), height, tolerance);
        assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), height / 6.0, tolerance);
        if base >= 10.0 {
            assert_metres(
                edwp(&a, &b, SPHERICAL, DpOutput::DistanceOnly)
                    .unwrap()
                    .distance,
                height,
                tolerance,
            );
        }
    }
}

#[test]
fn spherical_point_to_arc_clamps_past_the_end() {
    let (a, b) = equatorial_detour(10.0, 10.001, 0.05);
    // The exterior foot is just past the end, not before the start.
    let expected = 0.05000999900019994;
    assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-12);
    assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected / 6.0, 1e-12);
    assert_metres(
        edwp(&a, &b, SPHERICAL, DpOutput::DistanceOnly)
            .unwrap()
            .distance,
        expected,
        1e-12,
    );
}

#[test]
fn spherical_point_to_arc_resolves_nearly_normal_probe() {
    let a = vec![[0.0, 0.0], [10.0, 0.0]];
    let latitude = 89.999_999_5_f64;
    let b = vec![a[0], [5.0, latitude], a[1]];
    // The foot is [5°, 0°], so its distance to the apex is the meridian arc.
    let expected = RADIUS * latitude.to_radians();
    assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-6);
    assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected / 6.0, 1e-6);
}

#[test]
fn spherical_long_minor_arc_rejects_foot_on_complement() {
    // For 170°, the nearest endpoint is 30° of longitude away; use the
    // spherical cosine rule for a right triangle with the 1° meridian leg.
    let cos_distance = 30.0_f64.to_radians().cos() * 1.0_f64.to_radians().cos();
    for (end, apex, expected) in [
        (170.0, [-160.0, 1.0], RADIUS * cos_distance.acos()),
        // The arc is ~11 m shorter than a half circle, well outside Haversine
        // saturation. The nearest endpoint is the start, exactly 90° away;
        // the legacy unsigned projection would accept this exterior foot.
        (
            179.999_9,
            [-90.0, 1.0],
            RADIUS * std::f64::consts::FRAC_PI_2,
        ),
    ] {
        let a = vec![[0.0, 0.0], [end, 0.0]];
        let b = vec![a[0], apex, a[1]];
        assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-6);
        assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected / 6.0, 1e-6);
        // For this shared-endpoint detour EDwP can insert at the clamped
        // endpoint with zero endpoint replacement cost and unit coverage.
        assert_metres(
            edwp(&a, &b, SPHERICAL, DpOutput::DistanceOnly)
                .unwrap()
                .distance,
            expected,
            1e-6,
        );
    }
}

#[test]
fn spherical_antipodal_segment_controls() {
    let meridian_degree = RADIUS * 1.0_f64.to_radians();
    for end in [179.999_999, 180.0] {
        let a = vec![[0.0, 0.0], [end, 0.0]];
        let b = vec![a[0], [90.0, 1.0], a[1]];
        assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), meridian_degree, 1e-7);
        assert_metres(
            sspd(&a, &b, SPHERICAL).unwrap(),
            meridian_degree / 6.0,
            1e-7,
        );
        // Existing equatorial bearing choice, not a unique geodesic between
        // antipodes. The nearly antipodal 2x3 EDwP costs differ by 0.31 mm.
        assert_metres(
            edwp(&a, &b, SPHERICAL, DpOutput::DistanceOnly)
                .unwrap()
                .distance,
            meridian_degree,
            1e-3,
        );
    }
}

#[test]
fn spherical_antipodal_bearing_is_preserved_when_haversine_rounds_down() {
    let a = vec![[0.0, 40.0], [180.0, -40.0]];
    let b = vec![a[0], [90.0, 1.0], a[1]];
    // The existing eastward bearing picks a plane tilted by 40°. At lon=90°
    // the apex's component normal to that plane has magnitude cos(40°)sin(1°).
    let expected = RADIUS * (40.0_f64.to_radians().cos() * 1.0_f64.to_radians().sin()).asin();
    assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-7);
    assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected / 6.0, 1e-7);
    assert_metres(
        edwp(&a, &b, SPHERICAL, DpOutput::DistanceOnly)
            .unwrap()
            .distance,
        expected,
        1e-3,
    );
}

#[test]
fn spherical_shared_vertices_remain_exactly_zero() {
    let a = vec![[-153.0, -42.0], [162.0, 60.0]];
    assert_eq!(hausdorff(&a, &a, SPHERICAL).unwrap(), 0.0);
    assert_eq!(sspd(&a, &a, SPHERICAL).unwrap(), 0.0);
}

#[test]
fn spherical_coincident_segment_controls() {
    let a = vec![[0.0, 0.0]; 2];
    let b = vec![[0.0, 1.0]; 2];
    let expected = RADIUS * 1.0_f64.to_radians();
    assert_metres(hausdorff(&a, &b, SPHERICAL).unwrap(), expected, 1e-7);
    assert_metres(sspd(&a, &b, SPHERICAL).unwrap(), expected, 1e-7);
    let stationary = edwp(&a, &b, SPHERICAL, DpOutput::WithMatrix).unwrap();
    assert_metres(stationary.distance, expected, 1e-7);
    assert!(stationary.matrix.is_none());
}
