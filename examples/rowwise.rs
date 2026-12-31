//! Compute aligned distances, then inspect a row-specific error.
//!
//! Run with `cargo run --locked --example rowwise`. Add `--features parallel`
//! to enable Rayon execution and use the explicit chunk size.

use traj_dist_rs::{
    DistanceAlgorithm, DistanceType, Metric, RowwiseOptions, RowwiseSide, TrajDistError, rowwise,
};

fn main() -> Result<(), TrajDistError> {
    let first = [[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]];
    let second = [[[0.0, 1.0], [1.0, 2.0]], [[2.0, 2.0], [3.0, 3.0]]];
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean)?;
    let options = RowwiseOptions {
        parallel: cfg!(feature = "parallel"),
        show_progress: false,
        chunk_size: Some(1), // At most one row per parallel chunk.
    };

    let distances = rowwise(&first, &second, &metric, options)?;
    assert_eq!(distances, vec![2.0, 0.0]); // One value per aligned pair.
    println!("Distances: {distances:?}");

    // Both collections still have two rows, but the second trajectory in
    // row 1 is empty. The row index is zero-based.
    let invalid_second = [&second[0][..], &second[1][..0]];
    match rowwise(&first, &invalid_second, &metric, options) {
        Err(TrajDistError::RowwiseFailure {
            row: 1,
            side: RowwiseSide::Second,
            source,
        }) => println!("Row 1, second input: {source}"),
        other => panic!("expected a rowwise failure for row 1, second input; got {other:?}"),
    }
    Ok(())
}
