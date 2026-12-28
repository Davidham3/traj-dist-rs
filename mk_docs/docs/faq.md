# FAQ & Recipes

## Which measure should I use?

For alignment with irregular sampling, start with DTW; for a bottleneck rather than a sum, use discrete or continuous Fréchet. For shape without monotone alignment, consider SSPD for average vertex-to-path deviation or Hausdorff for the worst deviation. EDR, LCSS and ERP let you decide how substitutions, unmatched points or gaps should count. SOWD compares coverage on a geohash lattice. Use the [algorithm reference](algorithm_coverage.md) to choose based on the score's definition, geometry and units.

## Coordinates: degrees or metres?

Use `distance_type="spherical"` on `[longitude, latitude]` in degrees for spherical distance-based scores. Use `distance_type="euclidean"` on data in a common planar CRS; values are in your coordinate units. The library does not make incompatible CRSs comparable, and not every score is a length. In particular, SOWD produces cell units, LCSS is normalized, and EDR returns an edit count.

## Choosing `eps` for LCSS and EDR

Use the units of the point comparison, not those of the final score. For GPS measurements an `eps` of `25.0` with spherical geometry means a 25 m Haversine threshold. In Euclidean space LCSS uses a radius, while standard EDR accepts a point inside an axis-aligned square at the same threshold. Both include equality. Use labeled pairs to calibrate `eps`; read the [matching conventions](algorithm_coverage.md#capability-matrix) before reusing a threshold across measures or versions.

## Preparing trajectories

Start with finite XY pairs in a common frame. Decide how to handle missing rows, ordering, resampling and alternate geometries before calling the library. Some measures depend strongly on sample density. Do not silently replace a rejected row with an empty or zero trajectory. See [minimum sizes and restrictions](known_limitations.md#input-rejection-and-resource-limits).

## Clustering trajectories

```python
from traj_dist_rs import Metric, pdist

trajectories = [
    [[0.0, 0.0], [1.0, 1.0]],
    [[0.0, 0.0], [1.0, 2.0]],
    [[3.0, 3.0], [4.0, 4.0]],
]
metric = Metric.dtw(distance_type="euclidean")
distances = pdist(trajectories, metric, parallel=False)
assert distances.shape == (3,)
```

The resulting `pdist` vector uses SciPy's condensed order. For example, pass it to `scipy.cluster.hierarchy.linkage(distances, method="average")` if SciPy is installed. Do not use Ward linkage with an arbitrary trajectory dissimilarity. `cdist` instead gives the rectangular matrix between query and reference collections.

## Scaling

Batch output is quadratic for `pdist` and has one cell per cross pair for `cdist`. Chunk query/reference collections with `cdist` if you cannot store the entire result. **For SOWD**, changing batch membership can change the lattice and thus the score; see the [SOWD reference](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges) before chunking. In Rust, borrow coordinate views and reuse `Scratch` when computing independent rows; request a DP table only when you need it.

## Batch functions or joblib?

For a simple collection of scores, start with `pdist` or `cdist`. Use an outer pool for application-specific per-row work or failures, and disable inner batch parallelism if the pools would oversubscribe the same cores. Measure your own workload; the 2.0 [external](performance.md) and [Scratch](scratch_benchmark.md) reports describe the measured scope, comparability caveats and provenance.

## What happens on invalid input?

Rust returns `TrajDistError` in `Result`; Python library validation raises `traj_dist_rs.TrajDistError`. Use the [input contract](known_limitations.md) for details or the [1.x upgrade guide](migrating_from_1_x.md) to replace sentinel checks.
