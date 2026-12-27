//! Zero-copy trajectory distances from columnar (struct-of-arrays) storage
//!
//! Columnar geometry formats such as Arrow / GeoArrow (and therefore
//! GeoPolars) keep line vertices in one flat x buffer and one flat y buffer,
//! with each line owning a half-open vertex range described by an offset
//! array. `SoACoords` borrows those ranges directly: no point is ever copied
//! into an owned `Vec<[f64; 2]>` before the distance is computed.
//!
//! Run with:
//! ```bash
//! cargo run --example soa_columnar --features parallel
//! ```

use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, SoACoords, cdist, pdist};

fn main() {
    // Four trajectories sharing one coordinate buffer pair, exactly as a
    // GeoArrow chunk would store them. Offsets mark line boundaries:
    // line 0 = points 0..3, line 1 = 3..6, line 2 = 6..8, line 3 = 8..12
    // (line 3 is a duplicate of line 0, its distance must be 0).
    let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 5.0, 6.0, 10.0, 0.0, 1.0, 2.0];
    let y = vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 5.0, 6.0, 10.0, 0.0, 1.0, 2.0];
    let offsets = [0, 3, 6, 8, 12];

    // Borrow one view per line: O(num_lines) small views, zero point copies.
    let trajectories: Vec<SoACoords> = SoACoords::from_ranges(&x, &y, &offsets);
    println!(
        "borrowed {} trajectories from shared buffers",
        trajectories.len()
    );

    // Every batch entry point accepts the views as-is.
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();

    let pairwise = pdist(
        &trajectories,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: false,
        },
    )
    .unwrap();
    println!("pdist (condensed matrix): {:?}", pairwise);

    // One trajectory against the whole set (cdist against_one pattern):
    // this is what a "query vs corpus" candidate re-ranking loop looks like.
    let query = &trajectories[..1];
    let corpus = &trajectories[1..];
    let against = cdist(
        query,
        corpus,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: false,
        },
    )
    .unwrap();
    println!("cdist(query, corpus): {:?}", against);

    // The views still borrow x/y, so the buffers are untouched and reusable.
    assert_eq!(x.len(), 12);
    assert_eq!(y.len(), 12);
}
