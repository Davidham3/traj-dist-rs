//! Integration tests for the struct-of-arrays (SoA) coordinate views
//!
//! These tests pin the contract of `SoACoords`: a borrowed trajectory view
//! over separated x/y buffers (the Arrow / GeoArrow columnar layout), so
//! consumers like GeoPolars can feed trajectories without copying points
//! into `Vec<[f64; 2]>`.

use traj_dist_rs::{
    AsCoord, CoordSequence, DistanceAlgorithm, DistanceType, Metric, SoACoords, cdist, dtw,
    hausdorff, pdist, sspd,
};

/// Shared buffer mimicking a GeoArrow chunk: several lines share one
/// x/y buffer pair, each line owns a half-open vertex range.
fn sample_buffers() -> (Vec<f64>, Vec<f64>) {
    // line 0: (0,0) (1,1) (2,2)   line 1: (0,1) (1,0) (2,3)   line 2: (5,5) (6,6)
    let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 5.0, 6.0];
    let y = vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 5.0, 6.0];
    (x, y)
}

fn aos_equivalent(idx: usize) -> Vec<[f64; 2]> {
    let (x, y) = sample_buffers();
    let ranges = [0..3, 3..6, 6..8];
    ranges[idx].clone().map(|i| [x[i], y[i]]).collect()
}

#[test]
fn soa_view_len_and_get() {
    let (x, y) = sample_buffers();
    let view = SoACoords::new(&x[3..6], &y[3..6]);
    assert_eq!(view.len(), 3);
    assert!(!view.is_empty());
    assert_eq!(view.get(0).x(), 0.0);
    assert_eq!(view.get(0).y(), 1.0);
    assert_eq!(view.get(2).x(), 2.0);
    assert_eq!(view.get(2).y(), 3.0);
}

#[test]
fn soa_view_from_ranges() {
    let (x, y) = sample_buffers();
    let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 8]);
    assert_eq!(views.len(), 3);
    assert_eq!(views[0].len(), 3);
    assert_eq!(views[1].len(), 3);
    assert_eq!(views[2].len(), 2);
    assert_eq!(views[2].get(1).x(), 6.0);
    assert_eq!(views[2].get(1).y(), 6.0);
}

#[test]
#[should_panic]
fn soa_view_mismatched_buffer_lengths() {
    let x = vec![1.0, 2.0];
    let y = vec![1.0];
    let _ = SoACoords::new(&x, &y);
}

#[test]
#[should_panic]
fn soa_view_out_of_bounds_range() {
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![1.0, 2.0, 3.0];
    let _ = SoACoords::from_ranges(&x, &y, &[0, 2, 5]);
}

#[test]
fn soa_view_from_ranges_preserves_empty_rows_and_ignores_unused_ends() {
    let x = [99.0, 1.0, 2.0, 3.0, 88.0];
    let views = SoACoords::from_ranges(&x, &x, &[1, 3, 3, 4]);
    assert_eq!(views.len(), 3);
    assert_eq!(
        views.iter().map(CoordSequence::len).collect::<Vec<_>>(),
        [2, 0, 1]
    );
    assert_eq!(views[0].get(0).x(), 1.0);
    assert_eq!(views[2].get(0).x(), 3.0);
}

#[test]
fn soa_view_unused_suffix() {
    // The last offset can leave the final vertex outside all views.
    let (x, y) = sample_buffers();
    let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 8]);
    let sparse = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 7]);
    let dist_views = dtw(
        &views[0],
        &sparse[2],
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    let ref_traj: Vec<[f64; 2]> = vec![[5.0, 5.0]];
    let dist_ref = dtw(
        &aos_equivalent(0),
        &ref_traj,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    assert_eq!(dist_views.distance, dist_ref.distance);
}

#[test]
fn soa_distances_match_aos() {
    let (x, y) = sample_buffers();
    let v0 = SoACoords::new(&x[0..3], &y[0..3]);
    let v1 = SoACoords::new(&x[3..6], &y[3..6]);
    let a0 = aos_equivalent(0);
    let a1 = aos_equivalent(1);

    for dt in [DistanceType::Euclidean, DistanceType::Spherical] {
        assert_eq!(sspd(&v0, &v1, dt).unwrap(), sspd(&a0, &a1, dt).unwrap());
        assert_eq!(
            hausdorff(&v0, &v1, dt).unwrap(),
            hausdorff(&a0, &a1, dt).unwrap()
        );
        let d_soa = dtw(&v0, &v1, dt, traj_dist_rs::DpOutput::DistanceOnly).unwrap();
        let d_aos = dtw(&a0, &a1, dt, traj_dist_rs::DpOutput::DistanceOnly).unwrap();
        assert_eq!(d_soa.distance, d_aos.distance);
    }
}

#[test]
fn soa_pdist_cdist_match_aos() {
    let (x, y) = sample_buffers();
    let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 8]);
    let aos: Vec<Vec<[f64; 2]>> = (0..3).map(aos_equivalent).collect();

    for type_d in [DistanceType::Euclidean, DistanceType::Spherical] {
        let metric = Metric::new(DistanceAlgorithm::Dtw, type_d).unwrap();

        let p_soa = pdist(&views, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
        let p_aos = pdist(&aos, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
        assert_eq!(p_soa, p_aos);

        let c_soa = cdist(
            &views,
            &views,
            &metric,
            traj_dist_rs::BatchOptions::default(),
        )
        .unwrap();
        let c_aos = cdist(&aos, &aos, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
        assert_eq!(c_soa, c_aos);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn soa_pdist_parallel_matches_serial() {
    let (x, y) = sample_buffers();
    let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 8]);
    let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Euclidean).unwrap();
    let serial = pdist(&views, &metric, traj_dist_rs::BatchOptions::default()).unwrap();
    let parallel = pdist(
        &views,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: false,
        },
    )
    .unwrap();
    assert_eq!(serial, parallel);
}

#[test]
fn soa_view_empty_slice() {
    let x: Vec<f64> = vec![];
    let y: Vec<f64> = vec![];
    let view = SoACoords::new(&x, &y);
    assert_eq!(view.len(), 0);
    assert!(view.is_empty());
}
