//! Basic Distance Calculation Examples
//!
//! This example demonstrates how to calculate distances between trajectories
//! using various distance algorithms supported by traj-dist-rs.

use traj_dist_rs::{
    DistanceType, discrete_frechet, dtw, edr, erp, erp_compat_traj_dist, frechet, hausdorff, lcss,
    sspd,
};

fn main() {
    println!("============================================================");
    println!("Basic Distance Calculation Examples");
    println!("============================================================");

    // Define sample trajectories
    let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];

    let traj2 = vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1], [3.1, 3.1]];

    let traj3 = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];

    // SSPD (Symmetric Segment-Path Distance)
    println!("\n1. SSPD (Symmetric Segment-Path Distance)");
    println!("{}", "-".repeat(40));
    let dist_euclidean = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
    let dist_spherical = sspd(&traj1, &traj2, DistanceType::Spherical).unwrap();
    println!("  Euclidean: {:.6}", dist_euclidean);
    println!("  Spherical: {:.6}", dist_spherical);

    // DTW (Dynamic Time Warping)
    println!("\n2. DTW (Dynamic Time Warping)");
    println!("{}", "-".repeat(40));

    // DTW without matrix
    let result_no_matrix = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    println!("  Distance (no matrix): {:.6}", result_no_matrix.distance);

    // DTW with matrix
    let result_with_matrix = dtw(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    println!(
        "  Distance (with matrix): {:.6}",
        result_with_matrix.distance
    );
    if let Some(matrix) = &result_with_matrix.matrix {
        let rows = traj1.len() + 1;
        let cols = traj2.len() + 1;
        println!("  Matrix shape: {}x{}", rows, cols);
        println!("  Matrix length: {}", matrix.len());
    }

    // Hausdorff Distance
    println!("\n3. Hausdorff Distance");
    println!("{}", "-".repeat(40));
    let dist_euclidean = hausdorff(&traj1, &traj3, DistanceType::Euclidean).unwrap();
    let dist_spherical = hausdorff(&traj1, &traj3, DistanceType::Spherical).unwrap();
    println!("  Euclidean: {:.6}", dist_euclidean);
    println!("  Spherical: {:.6}", dist_spherical);

    // LCSS (Longest Common Subsequence)
    println!("\n4. LCSS (Longest Common Subsequence)");
    println!("{}", "-".repeat(40));
    // LCSS with epsilon parameter (similarity threshold)

    let result = lcss(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    println!("  Distance (epsilon=0.1): {:.6}", result.distance);
    if let Some(matrix) = &result.matrix {
        let rows = traj1.len() + 1;
        let cols = traj2.len() + 1;
        println!("  Matrix shape: {}x{}", rows, cols);
        println!("  Matrix length: {}", matrix.len());
    }

    // LCSS with different epsilon

    let result = lcss(
        &traj1,
        &traj3,
        0.5,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    println!("  Distance (epsilon=0.5): {:.6}", result.distance);

    // EDR (Edit Distance on Real sequence)
    println!("\n5. EDR (Edit Distance on Real sequence)");
    println!("{}", "-".repeat(40));

    let result = edr(
        &traj1,
        &traj2,
        0.1,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    println!("  Distance (epsilon=0.1): {:.6}", result.distance);
    if let Some(matrix) = &result.matrix {
        let rows = traj1.len() + 1;
        let cols = traj2.len() + 1;
        println!("  Matrix shape: {}x{}", rows, cols);
        println!("  Matrix length: {}", matrix.len());
    }

    // Frechet Distance (Continuous)
    println!("\n6. Frechet Distance (Continuous)");
    println!("{}", "-".repeat(40));
    // Frechet considers all continuous points along curve segments
    // Only supports Euclidean distance
    let dist_frechet = frechet(&traj1, &traj2).unwrap();
    println!("  Distance: {:.6}", dist_frechet);

    // Discret Frechet Distance
    println!("\n7. Discret Frechet Distance");
    println!("{}", "-".repeat(40));

    let result = discrete_frechet(
        &traj1,
        &traj2,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    println!("  Distance: {:.6}", result.distance);
    if let Some(matrix) = &result.matrix {
        let rows = traj1.len() + 1;
        let cols = traj2.len() + 1;
        println!("  Matrix shape: {}x{}", rows, cols);
        println!("  Matrix length: {}", matrix.len());
    }
    // Continuous Frechet is always <= Discrete Frechet
    println!(
        "  Continuous <= Discrete: {}",
        dist_frechet <= result.distance + 1e-10
    );

    // ERP (Edit distance with Real Penalty)
    println!("\n8. ERP (Edit distance with Real Penalty)");
    println!("{}", "-".repeat(40));
    // Standard ERP implementation

    let gap_point = [0.0, 0.0]; // Gap point for ERP
    let result_standard = erp(
        &traj1,
        &traj2,
        &gap_point,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::WithMatrix,
    )
    .unwrap();
    println!("  Standard ERP distance: {:.6}", result_standard.distance);
    if let Some(matrix) = &result_standard.matrix {
        let rows = traj1.len() + 1;
        let cols = traj2.len() + 1;
        println!("  Standard ERP matrix shape: {}x{}", rows, cols);
        println!("  Standard ERP matrix length: {}", matrix.len());
    }

    // ERP compatible with traj-dist

    let result_compat = erp_compat_traj_dist(
        &traj1,
        &traj2,
        &gap_point,
        DistanceType::Euclidean,
        traj_dist_rs::DpOutput::DistanceOnly,
    )
    .unwrap();
    println!("  Compatible ERP distance: {:.6}", result_compat.distance);

    println!("\n============================================================");
    println!("All distance calculations completed successfully!");
    println!("============================================================");
}
