"""
Batch Computation Examples

This example demonstrates how to use batch computation functions (pdist and cdist)
to efficiently calculate distances between multiple trajectories.
"""

import sys

import numpy as np
import traj_dist_rs

print("=" * 60)
print("Batch Computation Examples")
print("=" * 60)

# Create a set of sample trajectories
num_trajectories = 10
trajectories = [
    np.random.rand(20, 2) * 10  # Each trajectory has 20 points in [0, 10] range
    for _ in range(num_trajectories)
]

print(f"\nCreated {num_trajectories} trajectories with 20 points each")

# Method 1: Using pdist (pairwise distances in compressed format)
print("\n1. pdist - Pairwise Distance Matrix (Compressed)")
print("-" * 60)

# Create a Metric object for pdist
metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")

# Calculate pairwise distances using pdist
# Returns compressed distance matrix (upper triangle in row-major order)
compressed_distances = traj_dist_rs.pdist(trajectories, metric)

print(f"  Number of pairwise distances: {len(compressed_distances)}")
print(f"  Expected: {num_trajectories * (num_trajectories - 1) // 2}")
print(f"  First 5 distances: {compressed_distances[:5]}")
print(f"  Min distance: {compressed_distances.min():.6f}")
print(f"  Max distance: {compressed_distances.max():.6f}")

# Method 2: Using pdist with different algorithms
print("\n2. pdist with Different Algorithms")
print("-" * 60)

# Create metrics using factory methods
metrics = [
    ("SSPD", traj_dist_rs.Metric.sspd(distance_type="euclidean")),
    ("DTW", traj_dist_rs.Metric.dtw(distance_type="euclidean")),
    ("Hausdorff", traj_dist_rs.Metric.hausdorff(distance_type="euclidean")),
    ("LCSS", traj_dist_rs.Metric.lcss(eps=0.1, distance_type="euclidean")),
    ("EDR", traj_dist_rs.Metric.edr(eps=0.1, distance_type="euclidean")),
    ("ERP", traj_dist_rs.Metric.erp(g=[0.0, 0.0], distance_type="euclidean")),
    ("Frechet", traj_dist_rs.Metric.frechet()),
    (
        "Discret Frechet",
        traj_dist_rs.Metric.discrete_frechet(distance_type="euclidean"),
    ),
    ("EDwP", traj_dist_rs.Metric.edwp(distance_type="euclidean")),
]

failures = []
for name, metric in metrics:
    try:
        distances = traj_dist_rs.pdist(trajectories, metric)
        print(f"  {name:20s}: {len(distances)} distances, mean={distances.mean():.6f}")
    except Exception as e:
        # Keep going so one unsupported metric does not hide the rest, but remember
        # it: this example is part of the build gate, so a swallowed error here would
        # silently pass while printing "success" at the end.
        failures.append((name, e))
        print(f"  {name:20s}: Error - {e}")

# Method 3: Using cdist (full distance matrix)
print("\n3. cdist - Full Distance Matrix")
print("-" * 60)

# Create two sets of trajectories
traj_set_a = trajectories[:5]  # First 5 trajectories
traj_set_b = trajectories[5:]  # Last 5 trajectories

# Calculate distance matrix using cdist
metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")
distance_matrix = traj_dist_rs.cdist(traj_set_a, traj_set_b, metric)

print(f"  Distance matrix shape: {distance_matrix.shape}")
print(f"  Expected: ({len(traj_set_a)}, {len(traj_set_b)})")
print("  Full matrix:")
print(distance_matrix)

# Method 4: cdist with spherical distance
print("\n4. cdist with Spherical Distance")
print("-" * 60)

# Geographic trajectories, each point stored as [longitude, latitude] (x, y).
# The order matters: the spherical kernels read column 0 as the longitude and
# column 1 as the latitude. Feeding them [latitude, longitude] is accepted without
# a word -- both values are inside the other's valid range -- and returns a
# plausible but wrong distance (it inflates New York <-> Los Angeles by ~25%).
geo_trajectories = [
    np.array(
        [
            [-74.0060, 40.7128],  # New York
            [-73.9352, 40.7306],  # LaGuardia
            [-73.7781, 40.6413],  # JFK
        ]
    ),
    np.array(
        [
            [-118.2437, 34.0522],  # Los Angeles
            [-118.2437, 34.0522],  # repeated: a duplicated point is legal input
            [-118.4081, 33.9425],  # LAX
        ]
    ),
    np.array(
        [
            [-0.1278, 51.5074],  # London
            [-0.4543, 51.4700],  # Heathrow
            [-0.2799, 51.5055],  # Another London area point
        ]
    ),
]

metric = traj_dist_rs.Metric.sspd(distance_type="spherical")
distance_matrix = traj_dist_rs.cdist(geo_trajectories, geo_trajectories, metric)

print("  Distance matrix (Haversine, in kilometers):")
print(distance_matrix / 1000)  # Convert to kilometers
# Expect New York <-> Los Angeles near 3 950 km and New York <-> London near
# 5 550 km. SSPD averages point-to-path distances over both trajectories, so it
# differs by a few km from a single point-to-point great-circle measurement.

# Method 5: Using Metric with parameters
print("\n5. pdist with Metric Parameters")
print("-" * 60)

# LCSS with epsilon parameter
metric_lcss = traj_dist_rs.Metric.lcss(eps=0.1, distance_type="euclidean")
distances_lcss = traj_dist_rs.pdist(trajectories, metric_lcss)
print(f"  LCSS (epsilon=0.1): {distances_lcss.mean():.6f}")

# EDR with epsilon parameter
metric_edr = traj_dist_rs.Metric.edr(eps=0.2, distance_type="euclidean")
distances_edr = traj_dist_rs.pdist(trajectories, metric_edr)
print(f"  EDR (epsilon=0.2): {distances_edr.mean():.6f}")

# Method 6: Using show_progress for long-running computations
print("\n6. pdist with Progress Bar")
print("-" * 60)

# show_progress=True displays a real-time progress bar to stderr
# Useful for large datasets where computation takes a while
metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
distances = traj_dist_rs.pdist(trajectories, metric, parallel=True, show_progress=True)
print(f"  Computed {len(distances)} distances with progress bar")

# cdist also supports show_progress
distance_matrix = traj_dist_rs.cdist(
    traj_set_a, traj_set_b, metric, parallel=True, show_progress=True
)
print(f"  cdist matrix shape: {distance_matrix.shape}")

print("\n" + "=" * 60)
if failures:
    print(f"{len(failures)} of {len(metrics)} metrics failed:")
    for name, error in failures:
        print(f"  {name}: {error}")
    print("=" * 60)
    sys.exit(1)
print("All batch computations completed successfully!")
print("=" * 60)
