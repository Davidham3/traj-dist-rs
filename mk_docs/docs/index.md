# traj-dist-rs

Compute distances between 2D trajectories in Python or Rust. Use a scalar measure for one pair or request a dynamic-programming table to inspect an alignment. For collections, use `pdist`/`cdist` for all pairs or [`rowwise`](architecture.md#aligned-batches-with-rowwise) to compare only aligned pairs `(a[i], b[i])`. `rowwise` requires the 2.1 API; until 2.1 is published, [install from a 2.1 checkout](installation.md#from-source). The [algorithm reference](algorithm_coverage.md) describes how the measures differ.

## Quickstart

```python
import traj_dist_rs as td

first = [[0.0, 0.0], [1.0, 1.0]]
second = [[0.0, 1.0], [1.0, 2.0]]
assert td.dtw(first, second, distance_type="euclidean").distance == 2.0
```

Pick `"euclidean"` for planar XY or `"spherical"` for longitude/latitude in degrees. The library does not manage CRS, reproject data, or accept a third coordinate. Invalid input produces [a structured error](known_limitations.md), not a numeric sentinel.

- [Installation](installation.md) · [Python guide](usage_for_python.ipynb) · [Rust guide](usage_for_rust.ipynb)
- [Upgrade from traj-dist-rs 1.x](migrating_from_1_x.md) or [switch from Python/Cython traj-dist](migrating_from_traj_dist.md)
- 2.0 benchmarks: [external comparison](performance.md) and [Scratch row-loop benchmark](scratch_benchmark.md). The [reproduction guide](benchmark_guide.md) also covers the separate 2.1 aligned-row harnesses.
