//! Batch Computation Examples
//!
//! This example demonstrates how to use batch computation functions (pdist and cdist)
//! to efficiently calculate distances between multiple trajectories.

use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, cdist, pdist};

fn main() {
    println!("============================================================");
    println!("Batch Computation Examples");
    println!("============================================================");

    // Create a set of sample trajectories
    let num_trajectories = 10;
    let trajectories: Vec<Vec<[f64; 2]>> = (0..num_trajectories)
        .map(|_| {
            (0..20)
                .map(|_| [rand::random::<f64>() * 10.0, rand::random::<f64>() * 10.0])
                .collect()
        })
        .collect();

    println!(
        "\nCreated {} trajectories with 20 points each",
        num_trajectories
    );

    // Method 1: Using pdist (pairwise distances in compressed format)
    println!("\n1. pdist - Pairwise Distance Matrix (Compressed)");
    println!("{}", "-".repeat(60));

    // Calculate pairwise distances using pdist
    let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Euclidean).unwrap();
    match pdist(
        &trajectories,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: false,
            show_progress: true,
        },
    ) {
        Ok(compressed_distances) => {
            println!(
                "  Number of pairwise distances: {}",
                compressed_distances.len()
            );
            println!(
                "  Expected: {}",
                num_trajectories * (num_trajectories - 1) / 2
            );
            println!("  First 5 distances:");
            for (i, &dist) in compressed_distances.iter().take(5).enumerate() {
                println!("    [{}]: {:.6}", i, dist);
            }

            let min_dist = compressed_distances
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            let max_dist = compressed_distances
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            println!("  Min distance: {:.6}", min_dist);
            println!("  Max distance: {:.6}", max_dist);
        }
        Err(e) => {
            println!("  Error: {}", e);
        }
    }

    // Method 2: Using pdist with different algorithms
    println!("\n2. pdist with Different Algorithms");
    println!("{}", "-".repeat(60));

    let algorithms = vec![
        (DistanceAlgorithm::Sspd, "SSPD"),
        (DistanceAlgorithm::Dtw, "DTW"),
        (DistanceAlgorithm::Hausdorff, "Hausdorff"),
        (DistanceAlgorithm::Lcss { eps: 0.1 }, "LCSS"),
        (DistanceAlgorithm::Edr { eps: 0.1 }, "EDR"),
        (DistanceAlgorithm::Erp { g: [0.0, 0.0] }, "ERP"),
        (DistanceAlgorithm::Frechet, "Frechet"),
        (DistanceAlgorithm::DiscreteFrechet, "Discret Frechet"),
        (DistanceAlgorithm::Edwp, "EDwP"),
    ];

    for (algorithm, name) in algorithms {
        let metric = Metric::new(algorithm, DistanceType::Euclidean).unwrap();
        match pdist(
            &trajectories,
            &metric,
            traj_dist_rs::BatchOptions {
                parallel: false,
                show_progress: true,
            },
        ) {
            Ok(distances) => {
                let mean = distances.iter().sum::<f64>() / distances.len() as f64;
                println!(
                    "  {:20}: {} distances, mean={:.6}",
                    name,
                    distances.len(),
                    mean
                );
            }
            Err(e) => {
                println!("  {:20}: Error - {}", name, e);
            }
        }
    }

    // Method 3: Using cdist (full distance matrix)
    println!("\n3. cdist - Full Distance Matrix");
    println!("{}", "-".repeat(60));

    // Create two sets of trajectories
    let traj_set_a: Vec<_> = trajectories.iter().take(5).cloned().collect();
    let traj_set_b: Vec<_> = trajectories.iter().skip(5).cloned().collect();

    // Calculate distance matrix using cdist
    let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Euclidean).unwrap();
    match cdist(
        &traj_set_a,
        &traj_set_b,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: false,
            show_progress: true,
        },
    ) {
        Ok(distance_matrix) => {
            let rows = traj_set_a.len();
            let cols = traj_set_b.len();
            println!("  Distance matrix shape: {}x{}", rows, cols);
            println!("  Expected: {}x{}", rows, cols);
            println!("  Full matrix:");
            for row in 0..rows {
                print!("    [");
                for col in 0..cols {
                    let idx = row * cols + col;
                    if col > 0 {
                        print!(", ");
                    }
                    print!("{:.6}", distance_matrix[idx]);
                }
                println!("]");
            }
        }
        Err(e) => {
            println!("  Error: {}", e);
        }
    }

    // Method 4: cdist with spherical distance
    println!("\n4. cdist with Spherical Distance");
    println!("{}", "-".repeat(60));

    // Create trajectories with geographic coordinates, in the traj-dist
    // convention: [longitude, latitude] pairs in degrees
    let geo_trajectories = vec![
        vec![
            [-74.0060, 40.7128],
            [-73.9352, 40.7306],
            [-73.7781, 40.6413],
        ], // New York
        vec![
            [-118.2437, 34.0522],
            [-118.2437, 34.0522],
            [-118.4081, 33.9425],
        ], // Los Angeles
        vec![[-0.1278, 51.5074], [-0.4543, 51.4700], [-0.2799, 51.5055]], // London
    ];

    let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Spherical).unwrap();
    match cdist(
        &geo_trajectories,
        &geo_trajectories,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: false,
            show_progress: true,
        },
    ) {
        Ok(distance_matrix) => {
            let rows = geo_trajectories.len();
            let cols = geo_trajectories.len();
            println!("  Distance matrix (Haversine, in kilometers):");
            for row in 0..rows {
                print!("    [");
                for col in 0..cols {
                    let idx = row * cols + col;
                    if col > 0 {
                        print!(", ");
                    }
                    print!("{:.3}", distance_matrix[idx] / 1000.0); // Convert to kilometers
                }
                println!("]");
            }
        }
        Err(e) => {
            println!("  Error: {}", e);
        }
    }

    // Method 5: pdist with parallel processing
    println!("\n5. pdist with Parallel Processing");
    println!("{}", "-".repeat(60));

    let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Euclidean).unwrap();

    // Sequential
    match pdist(
        &trajectories,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: false,
            show_progress: true,
        },
    ) {
        Ok(distances) => {
            println!("  Sequential: {} distances computed", distances.len());
        }
        Err(e) => {
            println!("  Sequential error: {}", e);
        }
    }

    // Parallel
    match pdist(
        &trajectories,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: true,
        },
    ) {
        Ok(distances) => {
            println!("  Parallel: {} distances computed", distances.len());
        }
        Err(e) => {
            println!("  Parallel error: {}", e);
        }
    }

    // Method 6: cdist with parallel processing
    println!("\n6. cdist with Parallel Processing");
    println!("{}", "-".repeat(60));

    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();

    // Sequential
    match cdist(
        &traj_set_a,
        &traj_set_b,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: false,
            show_progress: true,
        },
    ) {
        Ok(_matrix) => {
            let rows = traj_set_a.len();
            let cols = traj_set_b.len();
            println!("  Sequential: {}x{} matrix computed", rows, cols);
        }
        Err(e) => {
            println!("  Sequential error: {}", e);
        }
    }

    // Parallel
    match cdist(
        &traj_set_a,
        &traj_set_b,
        &metric,
        traj_dist_rs::BatchOptions {
            parallel: true,
            show_progress: true,
        },
    ) {
        Ok(_matrix) => {
            let rows = traj_set_a.len();
            let cols = traj_set_b.len();
            println!("  Parallel: {}x{} matrix computed", rows, cols);
        }
        Err(e) => {
            println!("  Parallel error: {}", e);
        }
    }

    println!("\n============================================================");
    println!("All batch computations completed successfully!");
    println!("============================================================");
}

// Note: This example requires the `rand` crate for random number generation.
// Add this to your Cargo.toml:
// [dependencies]
// rand = "0.8"
// traj-dist-rs = { path = "..", features = ["parallel", "progress"] }
