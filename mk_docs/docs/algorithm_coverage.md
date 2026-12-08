# Algorithm Coverage

This page states exactly what `traj-dist-rs` implements: which distance types each
algorithm accepts, which hyperparameters it requires, what it returns, and how every
entry point relates to the original [traj-dist](https://github.com/bguillouet/traj-dist)
library. It is written for two readers: someone picking a measure, and someone porting
code off traj-dist.

Everything here is checked against the shipped implementation. Degenerate inputs,
sentinel values, and the conventions this library deliberately keeps (or drops) from the
papers are covered in [Known Limitations](known_limitations.md).

## Capability matrix

| Algorithm | Euclidean | Spherical | Required hyperparameter | `Metric` factory | `pdist` / `cdist` |
|-----------|-----------|-----------|-------------------------|------------------|-------------------|
| SSPD | yes | yes | none | `Metric.sspd(type_d=...)` | yes |
| DTW | yes | yes | none | `Metric.dtw(type_d=...)` | yes |
| Hausdorff | yes | yes | none | `Metric.hausdorff(type_d=...)` | yes |
| LCSS | yes | yes | `eps` | `Metric.lcss(eps, type_d=...)` | yes |
| EDR (paper definition) | yes | yes | `eps` | `Metric.edr(eps, type_d=...)` | yes |
| EDR (traj-dist compatible) | yes | yes | `eps` | `Metric.edr_compat_traj_dist(eps, type_d=...)` | yes |
| ERP (standard) | yes | yes | `g` | `Metric.erp(g, type_d=...)` | yes |
| ERP (traj-dist compatible) | yes | yes | `g` | `Metric.erp_compat_traj_dist(g, type_d=...)` | yes |
| Discrete Fréchet | yes | no | none | `Metric.discret_frechet(type_d=...)` | yes |
| Fréchet (continuous) | yes | no | none | `Metric.frechet()` | yes |
| EDwP | yes | no | none | `Metric.edwp()` | yes |
| SOWD | not implemented | not implemented | n/a | none | no |

There are no other algorithms in the library. The Rust batch enum
(`traj_dist_rs::distance::batch::DistanceAlgorithm`) has exactly eleven variants:
`SSPD`, `DTW`, `Hausdorff`, `LCSS { eps }`, `EDR { eps }`, `EDRCompatTrajDist { eps }`,
`ERP { g }`, `ERPCompatTrajDist { g }`, `DiscretFrechet`, `EDwP`, `Frechet`.

Continuous Fréchet has one more public entry point besides `frechet()`:
`is_frechet_distance_at_most(t1, t2, eps) -> bool`, the exact decision predicate the value
is produced from. It is Euclidean-only, takes no distance-type argument, accepts one-point
curves, and raises `ValueError` if either curve is empty. See
[Known Limitations](known_limitations.md#the-continuous-frechet-kernel) for what it
certifies and where its rounding envelope starts.

## Euclidean-only algorithms

Continuous Fréchet, Discrete Fréchet and EDwP have no spherical variant. Each of the
three rejects `spherical` where a distance type can be named at all:

| Call | Result |
|------|--------|
| `discret_frechet(t1, t2, "spherical")` | `ValueError: Invalid distance type 'Spherical'. Only 'euclidean' is supported for discret_frechet` |
| `discret_frechet(t1, t2)` | `TypeError: discret_frechet() missing 1 required positional argument: 'dist_type'` |
| `Metric.discret_frechet(type_d="spherical")` | `ValueError: Discrete Frechet only supports Euclidean distance` |
| `frechet(t1, t2)` | Returns a `float`. No distance-type parameter: `frechet(t1, t2, "euclidean")` raises `TypeError: frechet() takes 2 positional arguments but 3 were given` |
| `is_frechet_distance_at_most(t1, t2, eps)` | Returns a `bool`. Same Euclidean-only rule; no distance-type parameter |
| `edwp(t1, t2)` | Returns a `DpResult`. No distance-type parameter at all |
| `Metric.frechet()`, `Metric.edwp()` | No `type_d` parameter; `Metric.frechet(type_d="spherical")` raises `TypeError: Metric.frechet() takes no keyword arguments` |
| Rust `Metric::new(DistanceAlgorithm::Frechet, DistanceType::Spherical)` (same for `EDwP`, `DiscretFrechet`) | `Err(TrajDistError::InvalidParams)`, message `"<algorithm> only supports Euclidean distance"` with algorithm one of `Frechet`, `EDwP`, `Discret Frechet` |

So `frechet()` takes no distance type while `discret_frechet(t1, t2, dist_type)` requires
one: the two Fréchet variants do not share a signature.

The combination is checked in three places, so it cannot be reached by any path: at
`Metric::new` construction, again in `Metric::distance`, and again inside the batch
entry points. Before 1.0.0-rc.6 the `Metric` factories did not check it and ran the
Discrete Fréchet DP over haversine distances.

Note that traj-dist restricts itself the same way: `frechet` and `discret_frechet` in
traj-dist accept only `type_d="euclidean"` and raise `ValueError` otherwise.

### Cost of the exact continuous Fréchet

`frechet()` is an exact-first kernel: roughly 50 calls to an `O(n*m)` decision predicate.
It is by a wide margin the most expensive measure here. On a pair of random 100-point
trajectories in this project's development environment it measured about 28 ms, against
0.11 ms for `discret_frechet()`, 0.47 ms for `sspd()` and 0.06 ms for `dtw()`.
[Performance](performance.md) leaves it out of the speedup tables because the traj-dist
kernel computes a different quantity, not because it is fast. Precision contract and
certification: [The continuous Frechet kernel](known_limitations.md#the-continuous-frechet-kernel).

## Return types

| Algorithm | Python entry point | Returns | `DpResult.matrix` with `use_full_matrix=True` | Precomputed-matrix entry point |
|-----------|--------------------|---------|-----------------------------------------------|--------------------------------|
| SSPD | `sspd(t1, t2, dist_type)` | `float` | n/a | none |
| DTW | `dtw(t1, t2, dist_type, use_full_matrix=False)` | `DpResult` | flat row-major, `(n0+1) x (n1+1)` values | `dtw_with_matrix` |
| Hausdorff | `hausdorff(t1, t2, dist_type)` | `float` | n/a | none |
| LCSS | `lcss(t1, t2, dist_type, eps, use_full_matrix=False)` | `DpResult` | flat row-major, `(n0+1) x (n1+1)` LCS counts | `lcss_with_matrix` |
| EDR | `edr(t1, t2, dist_type, eps, use_full_matrix=False)` | `DpResult` | flat row-major, `(n0+1) x (n1+1)` | `edr_with_matrix` |
| EDR (compatible) | `edr_compat_traj_dist(...)` | `DpResult` | same | `edr_compat_traj_dist_with_matrix` |
| ERP (standard) | `erp_standard(t1, t2, dist_type, g, use_full_matrix=False)` | `DpResult` | flat row-major, `(n0+1) x (n1+1)` | `erp_standard_with_matrix` |
| ERP (compatible) | `erp_compat_traj_dist(...)` | `DpResult` | same | `erp_compat_traj_dist_with_matrix` |
| Discrete Fréchet | `discret_frechet(t1, t2, dist_type, use_full_matrix=False)` | `DpResult` | flat row-major, `(n0+1) x (n1+1)` | `discret_frechet_with_matrix` |
| Fréchet (continuous) | `frechet(t1, t2)` | `float` | n/a | none; there is also `is_frechet_distance_at_most(t1, t2, eps) -> bool` |
| EDwP | `edwp(t1, t2, use_full_matrix=False)` | `DpResult` | flat row-major, `n0 x n1` values | none |

Two details worth remembering:

- `matrix` is a **flat, row-major 1-D array**, not a 2-D array. Reshape it with
  `result.matrix.reshape(n0 + 1, n1 + 1)` (or `n0, n1` for EDwP).
- The two ERP `*_with_matrix` functions need the gap distances as separate arguments:
  `erp_standard_with_matrix(distance_matrix, seq0_gap_dists, seq1_gap_dists)`, where
  `seq0_gap_dists[i]` is the distance from point `i` of the first trajectory to the gap
  point. Their lengths must match the matrix shape or the call raises `ValueError`.

All `*_with_matrix` inputs are 2-D `float64` numpy arrays.

## Relationship to traj-dist

| Algorithm | traj-dist entry point | Relationship in traj-dist-rs |
|-----------|-----------------------|------------------------------|
| SSPD | `sspd(traj_1, traj_2, type_d)` | Euclidean values match. Spherical is an intentional divergence: this library returns the **mean** of the two directional spd distances, traj-dist returns their **sum** (2x). No compatible twin |
| DTW | `dtw(traj_1, traj_2, type_d)` | Same accumulated-cost DP, both distance types, no normalisation |
| Hausdorff | `hausdorff(traj_1, traj_2, type_d)` | Same symmetric Hausdorff, both distance types |
| LCSS | `lcss(traj_1, traj_2, type_d, eps=200)` | Same recurrence and normalisation. `eps` is required here; traj-dist defaults it to `200` |
| EDR | `edr(traj_1, traj_2, type_d, eps=200)` | Two entry points: `edr_compat_traj_dist()` is bit-exact with traj-dist, `edr()` follows the paper and can be larger |
| ERP | `erp(traj_1, traj_2, type_d, g=None)` | `erp_compat_traj_dist()` is bit-exact with traj-dist for the same `g`; `erp_standard()` is the standard form. `g` is required here |
| Discrete Fréchet | `discret_frechet(traj_1, traj_2, type_d="euclidean")` | Same DP; traj-dist is Euclidean-only here too |
| Fréchet (continuous) | `frechet(traj_1, traj_2, type_d="euclidean")` | Values are not comparable. The traj-dist kernel is an approximation that can undershoot the true distance (`8.94427190999916` for `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]`, below the lower bound of `10.0`). This library computes the true value, within a few ULP. Deliberately no `frechet_compat_traj_dist()`: the old numbers were errors, not an alternative convention |
| EDwP | none | Not in traj-dist. Implemented from the definition and validated against the [TrajCL](https://github.com/changyanchuan/TrajCL) reference implementation |
| SOWD | `sowd_grid(...)` | Not implemented in traj-dist-rs |

`erp_compat_traj_dist` and `edr_compat_traj_dist` are names this project added; no
version of traj-dist has functions by those names. In traj-dist the compatible
behaviour *is* the only behaviour, so `edr_compat_traj_dist()` /
`erp_compat_traj_dist()` are what you call to reproduce traj-dist numbers.

### Not implemented: SOWD

traj-dist ships one measure that has no counterpart here: **SOWD** (Symmetrized
One-Way Distance), exposed as `traj_dist.distance.sowd_grid(traj_1, traj_2, type_d,
converted, precision)` (kernel `traj_dist/cydist/sowd.pyx`) and selectable as
`traj_dist.distance.pdist(traj_list, metric="sowd_grid")`. It compares trajectories in a
grid/cell representation rather than as polylines; for `type_d="spherical"` the cells are
geohashes (`traj_dist.pydist.linecell.trajectory_set_grid`).

In traj-dist-rs there is no `sowd()` or `sowd_grid()` function, no `Metric` factory and
no `DistanceAlgorithm` variant. `traj_dist_rs.sowd_grid(...)` raises `AttributeError`.

Two notes if you depend on SOWD:

- Keep traj-dist installed for that one measure. Nothing here reproduces it, and the
  supported measures are not equivalent to it: SOWD is a one-way distance over a grid
  discretisation, not over the raw polylines.
- The traj-dist entry point is itself fragile: with the default `converted=None` it
  raises `Buffer dtype mismatch, expected 'long' but got 'double'` (upstream issue
  [bguillouet/traj-dist#15](https://github.com/bguillouet/traj-dist/issues/15),
  reproducible on the patched fork used as this project's baseline). Passing a grid
  converted with `dtype=np.int_` works around it. Its kernels also still carry float32
  constants (`cdef float PI` in `segment_distance.pyx`), so treat SOWD values as a
  coarse measure rather than a precision baseline.

### Migration notes for the API itself

Beyond algorithm coverage, the Python API is not a drop-in replacement:

| traj-dist | traj-dist-rs |
|-----------|--------------|
| `type_d="euclidean"` everywhere, with a default | Single-pair functions take a **required** `dist_type` argument; `Metric` factories take `type_d`. The two keywords are not interchangeable |
| `lcss(t1, t2, type_d, eps=200)`, `edr(..., eps=200)` | `lcss(t1, t2, dist_type, eps, ...)`, `edr(...)`: same positional order, `eps` required |
| `erp(..., g=None)` substitutes `g = (0, 0)` and warns | `erp_standard` / `erp_compat_traj_dist` take `g` as a required positional argument. Passing `g=None` is accepted and resolves **per entry point**: `erp_compat_traj_dist` uses `(0, 0)` (matching traj-dist's default), `erp_standard` uses the centroid of both trajectories. `Metric.erp(g=...)` does not accept `None` at all. To compare against traj-dist with the default gap point, pass `g=[0.0, 0.0]` explicitly |
| Distance returned as a plain `float` | DP algorithms return a `DpResult`; read `.distance` |
| `pdist(traj_list, metric="dtw", type_d=..., n_jobs=...)` | `pdist(trajectories, metric=Metric.dtw(type_d=...), parallel=..., show_progress=...)` |

## Hyperparameters: units and ranges

- `eps` (LCSS, EDR, EDR-compatible) is in the same unit as the resulting distance:
  coordinate units for `type_d="euclidean"`, **metres** for `type_d="spherical"` (the
  Haversine uses `R = 6378137.0` m, the WGS84 equatorial radius, the same value
  traj-dist uses).
- `g` (both ERP variants) is a coordinate pair in the same coordinate system as the
  trajectories, not a distance.
- Validation at the Python boundary: `eps` must be finite and non-negative, `g` must be
  exactly two finite numbers. Anything else raises `ValueError` before any work is done.
- Output scale: LCSS (`1 - LCS / min(n, m)`) and both EDR variants (`edits / max(n, m)`)
  are normalised to `[0, 1]`. SSPD, DTW, Hausdorff, both ERP variants, both Fréchet
  variants and EDwP are unnormalised costs in the distance unit above.
- Geographic input follows the traj-dist convention: `[longitude, latitude]` pairs in
  degrees (`x` = longitude, `y` = latitude).

## Rust entry points

| Algorithm | Rust function |
|-----------|---------------|
| SSPD | `distance::sspd::sspd(t1, t2, DistanceType) -> f64` |
| DTW | `distance::dtw::dtw(&TrajectoryCalculator, use_full_matrix) -> DpResult` |
| Hausdorff | `distance::hausdorff::hausdorff(t1, t2, DistanceType) -> f64` |
| LCSS | `distance::lcss::lcss(&calculator, eps, use_full_matrix) -> DpResult` |
| EDR | `distance::edr::edr(...) -> DpResult`, `distance::edr::edr_compat_traj_dist(...)` |
| ERP | `distance::erp::erp_standard(&calculator, &g, use_full_matrix)`, `distance::erp::erp_compat_traj_dist(...)`; precomputed-matrix forms `erp_standard_with_distances` / `erp_compat_traj_dist_with_distances` |
| Discrete Fréchet | `distance::discret_frechet::discret_frechet(&calculator, use_full_matrix) -> DpResult` |
| Fréchet (continuous) | `distance::frechet::frechet(t1, t2) -> f64`, `distance::frechet::is_frechet_distance_at_most(t1, t2, eps) -> bool` |
| EDwP | `distance::edwp::edwp(t1, t2, use_full_matrix) -> DpResult` |
| Batch | `distance::batch::{pdist, cdist}` with `distance::batch::{Metric, DistanceAlgorithm, DistanceType}` |

All of these are also re-exported at the crate root (`traj_dist_rs::sspd`,
`traj_dist_rs::Metric`, ...) and in `traj_dist_rs::prelude`. The algorithms without a
distance-type parameter in Python (`frechet`, `edwp`) have none in Rust either.

## See also

- [Known Limitations](known_limitations.md): degenerate-input contract, sentinel values,
  the traj-dist migration warning, and the paper conventions this library keeps or drops.
- [Performance](performance.md): which algorithms are benchmarked and why continuous
  Fréchet is excluded.
- [Python User Guide](usage_for_python.ipynb) and [Rust User Guide](usage_for_rust.ipynb).
