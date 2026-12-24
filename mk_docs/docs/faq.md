# FAQ & Recipes

Practical guidance for getting traj-dist-rs to do the right thing: which measure
to pick, how to wire a clustering pipeline, and what to watch out for at scale.
API surface lives in [Algorithm Coverage](algorithm_coverage.md), numerical
contracts in [Known Limitations](known_limitations.md), and migration from
traj-dist in [Migrating from traj-dist](migrating_from_traj_dist.md).

## Which measure should I use?

All measures compare whole trajectories; they differ in what "similar" means.

| Measure | Sensitive to point order | Ignores speed / sampling | Tolerates noise / partial overlap | Typical use |
|---|---|---|---|---|
| **DTW** | yes | yes | no (accumulates all mismatch) | general purpose; the usual default |
| **SSPD** | no | yes | partially (averages) | shape overlap; less outlier-dominated than Hausdorff |
| **Hausdorff** | no | yes | no (one stray vertex dominates) | shape proximity, direction-blind |
| **Discrete Fréchet** | yes | yes | no (maximum dominates) | "same route?" on GPS paths |
| **Fréchet (continuous)** | yes | yes | no | the strict curve-to-curve notion |
| **LCSS** | yes | yes | yes (`eps` radius) | shared sections under a positional tolerance |
| **EDR** | yes | yes | yes (`eps` radius) | edit distance on noisy, partially overlapping tracks |
| **ERP** | yes | yes | yes (`g` gap penalty) | like EDR with an explicit gap cost |
| **EDwP** | yes | yes | partially | inconsistent sampling rates (projection-based matching) |
| **SOWD** | no (cell set) | yes | yes (grid resolution `precision`) | coverage similarity on a geohash lattice |

Three distinctions that matter more than the choice between DTW variants:

- **Alignment-aware vs point-set.** A quantile of nearest-neighbour point
  distances is *not* a trajectory measure: it cannot tell an out-and-back
  A→B→A from a one-way A→B along the same corridor, because both cover the same
  set of locations. DTW, Fréchet and the edit-distance family all respect the
  order in which points are visited; SSPD and Hausdorff (symmetric max/min over
  segments) deliberately ignore it.
- **Max vs mean.** Discrete Fréchet and Hausdorff take a *maximum*, so a single
  GPS multipath spike can separate two otherwise identical paths. DTW and SSPD
  average the mismatch over the alignment and are more forgiving; if your
  clusters look unstable, move from the max-family to the mean-family, not to a
  different library.
- **Discrete vs continuous Fréchet.** `shapely.frechet_distance`, PostGIS
  `ST_FrechetDistance` and `traj_dist_rs.discret_frechet` compute the **discrete**
  variant: vertex-to-vertex DP, an upper bound that can be arbitrarily far off on
  coarsely sampled polylines. `traj_dist_rs.frechet` computes the **continuous**
  distance (exact decision procedure over the free-space diagram, bisected to
  machine precision). The two are different quantities — for
  `[[0, 0], [10, 0]]` vs `[[0, 0], [5, 10], [10, 0]]` the true value is 10.0, and
  several published implementations return `5*sqrt(2) = 8.944…`, which is *below*
  the provable lower bound. The continuous kernel is by a wide margin the most
  expensive measure in the library; if you only need a threshold answer, use the
  decision predicate `is_frechet_distance_at_most(t1, t2, eps)` directly.

## Coordinates: degrees or metres?

`type_d="spherical"` computes great-circle distances in **metres** from
`[longitude, latitude]` pairs in degrees. `type_d="euclidean"` treats the numbers
as planar coordinates in whatever unit they are in.

- For GPS data prefer `spherical`: euclidean on `(lon, lat)` is measured in
  degrees, a degree of longitude changes length with latitude, and a cluster
  threshold silently means different things in different regions.
- Alternatively project to a local CRS (e.g. a UTM zone) and use `euclidean` in
  metres. Do not use EPSG:3857 (Web Mercator) for distances: it stretches
  distances by up to ~2x at mid-latitudes.
- SOWD is the exception: it has no distance type at all — its lattice is a
  geohash over lon/lat, and its output is in cell-index units, not metres.

## Choosing `eps` for LCSS and EDR

`eps` is a distance threshold, not a similarity score: two points match when their
distance is within it, in the same units as the result (metres for `spherical`,
coordinate units for `euclidean`; see [Algorithm Coverage](algorithm_coverage.md)).
There is no universal default - traj-dist's old `200` is a legacy number, not a
recommendation - and for both measures the output can change abruptly around values
where many point pairs sit just below and just above the threshold.

Practical starting points:

- Scale `eps` to the measurement noise plus the sampling spacing. For GPS traces at
  1 Hz a few metres; at 10-30 s sampling, tens of metres (roughly the distance moved
  between samples). For a road network, the road width is a natural tolerance.
- Use the unit of the distance type you selected: metres for `spherical`, the CRS unit
  for `euclidean` after projecting to a local coordinate system.
- Look at the distribution of distances between consecutive samples (or between a
  track and a slightly shifted copy of itself) and start near its median.
- Sweep a few values (0.5x, 1x, 2x of your candidate) and check that the ranking or
  clustering is stable.
- `edr()` matches on `<= eps` (paper convention); LCSS and the traj-dist-compatible
  `edr_compat_traj_dist()` match on `< eps`.

## Preparing trajectories

Distance values are only comparable across pairs when the inputs are:

- **Split into real trajectories.** A flat GPS table is not a set of
  trajectories. Group by device/person, sort by time, and start a new trajectory
  when the time gap or the implied speed becomes implausible. `movingpandas`
  ships both rules: `ObservationGapSplitter` (time gaps) and `SpeedSplitter`
  (speed jumps).
- **Resampled to a fixed number of points** (e.g. 50) along the arc length. Raw
  DTW is a *sum* over the warping path, so tracks of different lengths land on
  different scales; resampling removes the asymmetry and makes the matrix
  meaningful. It also fixes the vertex-density mismatch that otherwise makes a
  sparsely sampled straight segment look different from a densely sampled copy of
  the same line to LCSS/DTW. (Ramer–Douglas–Peucker is the alternative when
  shapes, not point counts, must be preserved.)
- **Free of holes.** A NaN coordinate makes every distance involving that
  trajectory NaN — by contract, so garbage announces itself instead of quietly
  becoming a low distance. Drop or interpolate missing coordinates first.

A minimal resampler:

```python
import numpy as np

def resample(track, k=50):
    track = np.asarray(track, dtype=float)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(track[:, 0]), np.diff(track[:, 1])))]
    u = np.linspace(0.0, s[-1], k)
    return np.ascontiguousarray(np.column_stack([
        np.interp(u, s, track[:, 0]),
        np.interp(u, s, track[:, 1]),
    ]))
```

## Clustering trajectories

The standard pipeline: measure every pair, hand the condensed matrix to
hierarchical clustering. `pdist` returns exactly the layout
`scipy.cluster.hierarchy.linkage` expects (same order as
`scipy.spatial.distance.pdist`):

```python
import traj_dist_rs
from scipy.cluster.hierarchy import linkage, fcluster

# trajectories: list of [[lon, lat], ...], one entry per trajectory
metric = traj_dist_rs.Metric.dtw(type_d="spherical")   # metres
d = traj_dist_rs.pdist(trajectories, metric=metric)    # parallel by default

Z = linkage(d, method="average")
labels = fcluster(Z, t=1000, criterion="distance")     # merge within ~1 km
```

For scikit-learn (`AgglomerativeClustering(metric="precomputed",
linkage="average")`) or anything expecting a full square matrix, convert with
`scipy.spatial.distance.squareform(d)`.

Assigning a **new** trajectory to existing clusters does not need a matrix
rebuild: compute its distances to the stored tracks with
`traj_dist_rs.cdist([new], tracks, metric=metric)` and take the nearest cluster.

Keep the prefilter cutoff and the dendrogram cut consistent when you use both
(see Scaling below): pairs the prefilter discards should be pairs the cut would
not join either.

## Scaling

The matrix is n(n-1)/2 distance computations and each DP is O(|a|·|b|). Beyond a
few thousand trajectories, reduce the work in one (or both) of two ways — they
are not interchangeable:

- **Provable pruning.** Compute cheap invariants first (bounding box, length,
  endpoints). For Hausdorff, Fréchet and SSPD, two tracks whose bounding boxes
  are more than `c` apart cannot be closer than `c`, so those pairs can be
  skipped without loss — an `STRtree` over the boxes does the lookup. DTW
  behaves differently: it accumulates a sum along the warping path, so a box gap
  lower-bounds the distance only after multiplying by the number of steps (at
  least `n + m - 1`), which is too loose to be useful unless DTW itself is
  normalised by path length.
- **Candidate recall (approximate).** Turn each resampled track into a short
  fixed-size descriptor (a few resampled points, or centroid plus moments), fetch
  neighbours with a KD-tree / ball tree / LSH, and verify only the candidates
  with the real distance. The descriptor's distance is *not* a bound on the
  trajectory distance, so this can miss true neighbours; the candidate count
  controls the recall. Error-bounded curve simplification (keeping each polyline
  within ε of the original) is the variant that does carry a guarantee.

If the objective can change to a coverage similarity — the set of grid cells each
track visits — SOWD measures exactly that on a geohash lattice, and cell-set
sketches (MinHash + LSH) give expected sublinear candidate retrieval.

There is no general exact `O(n log n)` nearest-neighbour structure for DTW or
Fréchet; anyone claiming one is selling an approximation.

## Batch functions or joblib?

`pdist` / `cdist` compute the whole matrix inside the Rust library (Rayon
thread pool, `parallel=True` by default) and are the right choice whenever the
whole collection fits in memory. Use `joblib` / `multiprocessing` instead when:

- the matrix is too large to hold at once — shard it yourself, e.g. run
  `cdist` per row-block, or map single-pair calls over a task list;
- distances are computed incrementally as data arrives;
- you want per-task scheduling on a cluster (`DpResult` is picklable precisely
  so it can cross process boundaries).

Both compose: the batch functions release the GIL, so they also work *inside* a
joblib worker — just avoid oversubscribing the CPU (a `parallel=True` batch call
inside each of `n_jobs` processes multiplies thread counts).

Progress reporting: `show_progress=True` draws a bar on stderr; stdout stays
clean.

## Performance notes

- Speedups on record (1.3.0 benchmark, see [Performance](performance.md)):
  ~24.3x mean over the traj-dist Cython implementations, ~295x over the
  pure-Python fallbacks (SOWD at precision 7 is 227x / 402x on its own); the
  batch path gains further with cores for long trajectories, while tiny
  workloads (length-10 segments) can be dominated by dispatch overhead.
  For row-at-a-time Rust reuse, see the [Scratch Benchmark](scratch_benchmark.md).
- `frechet()` is an exact-first kernel (roughly 50 calls to an `O(n·m)` decision
  predicate) and is by a wide margin the most expensive measure; benchmark tables
  exclude it because the traj-dist kernel computes a different quantity, and
  spherical discrete Fréchet / spherical EDwP have no upstream counterpart to
  race against.
- Measurements are machine state, not constants: the host's power/frequency
  profile moves absolute medians by 10-25% and speedup ratios by a few percent,
  so compare rows within one run, not absolute milliseconds across reports.
  Treat the ratios in the docs as orders of magnitude.
- A full-matrix request above a 4 GiB pre-flight budget raises `ValueError`
  instead of OOM-aborting; split the computation in chunks.

## Degenerate inputs at a glance

One policy, all algorithms (full contract, table of sentinels and the reasoning:
[Known Limitations](known_limitations.md)):

| Input | Result |
|---|---|
| any NaN coordinate | `NaN` (dominates everything) |
| any infinite coordinate | `Infinity` |
| empty trajectory (other side non-empty) | `f64::MAX` sentinel, except LCSS/EDR family at `1.0` when nothing is within `eps` |
| segment-based measure with no segments (e.g. single-point for SSPD, EDwP) | `f64::MAX` |
| identical trajectories | exact `0.0` |

The sentinel is finite: test `d == sys.float_info.max`, not `math.isinf(d)`.

## The matching itself

If you need *which* point corresponds to *which* (not just a score), pass
`use_full_matrix=True`: the `DpResult.matrix` is a flat row-major array of the DP
table — `(n+1) x (n+1)` for the DTW/LCSS/EDR/ERP/Fréchet-discrete family,
`n0 x n1` for EDwP — and the alignment is the usual traceback over it. For the
continuous Fréchet distance the certificate is `is_frechet_distance_at_most`,
which is the exact predicate the value is produced from.
