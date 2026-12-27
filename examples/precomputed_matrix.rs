//! Reuse borrowed, row-major point costs across several distance algorithms.

use traj_dist_rs::{
    DpOutput, discrete_frechet_from_cost_matrix, dtw_from_cost_matrix, edr_from_cost_matrix,
    erp_from_cost_matrix, lcss_from_cost_matrix,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let first = [[0.0_f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let second = [[0.1_f64, 0.1], [1.1, 1.1]];
    let shape = (first.len(), second.len());
    let cells: Vec<f64> = first
        .iter()
        .flat_map(|[x, y]| second.iter().map(move |[u, v]| (x - u).hypot(y - v)))
        .collect();

    // Use the chosen gap point (0, 0) to compute both ERP gap slices.
    let first_gaps = first.map(|[x, y]| x.hypot(y));
    let second_gaps = second.map(|[x, y]| x.hypot(y));

    let only = DpOutput::DistanceOnly;
    let dtw = dtw_from_cost_matrix(&cells, shape, DpOutput::WithMatrix)?;
    println!("DTW: {}", dtw.distance);
    // This is DP output, not the point costs used as input.
    assert_eq!(dtw.matrix.unwrap().len(), (shape.0 + 1) * (shape.1 + 1));
    println!(
        "Discrete Fréchet: {}",
        discrete_frechet_from_cost_matrix(&cells, shape, only)?.distance
    );
    println!(
        "LCSS: {}",
        lcss_from_cost_matrix(&cells, shape, 0.25, only)?.distance
    );
    // Matrix EDR uses the supplied scalar costs. Here those are Euclidean;
    // for planar coordinate EDR parity supply max(|dx|, |dy|) instead.
    println!(
        "EDR: {}",
        edr_from_cost_matrix(&cells, shape, 0.25, only)?.distance
    );
    println!(
        "ERP: {}",
        erp_from_cost_matrix(&cells, shape, &first_gaps, &second_gaps, only)?.distance
    );
    Ok(())
}
