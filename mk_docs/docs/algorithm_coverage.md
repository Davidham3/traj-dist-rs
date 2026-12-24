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
| Discrete Fréchet | yes | yes | none | `Metric.discret_frechet(type_d=...)` | yes |
| Fréchet (continuous) | yes | no | none | `Metric.frechet()` | yes |
| EDwP | yes | yes | none | `Metric.edwp(type_d=...)` | yes |
| SOWD | no | yes | `precision` (1..=12, default 7) | `Metric.sowd(precision=7)` | yes |

There are no other algorithms in the library. The Rust batch enum
(`traj_dist_rs::distance::batch::DistanceAlgorithm`) has exactly twelve variants:
`SSPD`, `DTW`, `Hausdorff`, `LCSS { eps }`, `EDR { eps }`, `EDRCompatTrajDist { eps }`,
`ERP { g }`, `ERPCompatTrajDist { g }`, `DiscretFrechet`, `EDwP`, `Frechet`,
`SOWD { precision }`.

Continuous Fréchet has one more public entry point besides `frechet()`:
`is_frechet_distance_at_most(t1, t2, eps) -> bool`, the exact decision predicate the value
is produced from. It is Euclidean-only, takes no distance-type argument, accepts one-point
curves, and raises `ValueError` if either curve is empty. See
[Known Limitations](known_limitations.md#the-continuous-frechet-kernel) for what it
certifies and where its rounding envelope starts.

## Euclidean-only algorithms

Continuous Fréchet is the only algorithm with no spherical variant. It rejects
`spherical` wherever a distance type can be named at all:
| Call | Result |
|------|--------|
| `frechet(t1, t2)` | Returns a `float`. No distance-type parameter: `frechet(t1, t2, "euclidean")` raises `TypeError: frechet() takes 2 positional arguments but 3 were given` |
| `is_frechet_distance_at_most(t1, t2, eps)` | Returns a `bool`. Same Euclidean-only rule; no distance-type parameter |
| `Metric.frechet()` | No `type_d` parameter; `Metric.frechet(type_d="spherical")` raises `TypeError: Metric.frechet() takes no keyword arguments` |
| Rust `Metric::new(DistanceAlgorithm::Frechet, DistanceType::Spherical)` | `Err(TrajDistError::InvalidParams)`, message `"Frechet only supports Euclidean distance"` |

So `frechet()` takes no distance type while `discret_frechet(t1, t2, dist_type)` requires
one: the two Fréchet variants do not share a signature. Discrete Fréchet accepts both
distance types since 1.1.0: its DP consumes only the pairwise point-distance matrix, so
`dist_type="spherical"` runs the same DP over the same Haversine kernel every other
spherical measure uses. traj-dist has no spherical `discret_frechet` (it raises
`ValueError`), so this is a new capability, not a divergence in a shared one.

EDwP gained its spherical branch in 1.1.0: `edwp(t1, t2, dist_type="spherical")` and
`Metric.edwp(type_d="spherical")` run every kernel of the DP — edge lengths, point-to-point
scores and the point-to-segment projection (along/cross-track foot point on the arc, clamped
to the arc exactly like the Euclidean `t < 0 || t > 1` rule) — on great-circle geometry, in
metres. The two-argument call `edwp(t1, t2)` keeps the Euclidean behaviour bit-for-bit.
traj-dist has no EDwP at all, so there is no upstream counterpart to match; the branch is
pinned by the published recurrence re-run as a manual reference DP, by agreement with the
Euclidean branch scaled by the shared radius on sub-kilometre equatorial inputs (relative
deviation ~1e-8), and by the degenerate contract being branch-independent.

SOWD is the mirror case: it has **no Euclidean variant**, because its lattice is a
geohash over lon/lat. The single-pair `sowd(t1, t2, precision)` takes no distance type and
`Metric.sowd(precision=...)` is Spherical-only; Rust `Metric::new(DistanceAlgorithm::SOWD { .. },
DistanceType::Euclidean)` returns `Err(TrajDistError::InvalidParams)` with guidance toward
the cell-path API.

The combination is checked in three places, so it cannot be reached by any path: at
`Metric::new` construction, again in `Metric::distance`, and again inside the batch
entry points. Before 1.0.0-rc.6 the `Metric` factories did not check it and ran the
continuous Fréchet and EDwP kernels on lon/lat data that assumed Cartesian coordinates.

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
| EDwP | `edwp(t1, t2, use_full_matrix=False, dist_type="euclidean")` | `DpResult` | flat row-major, `n0 x n1` values | none |
| SOWD | `sowd(t1, t2, precision=7)` | `float` | n/a | none |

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
| Discrete Fréchet | `discret_frechet(traj_1, traj_2, type_d="euclidean")` | Same DP and same values on `euclidean`; traj-dist is Euclidean-only here, this library additionally accepts `type_d="spherical"` (Haversine point distances, no upstream counterpart) |
| Fréchet (continuous) | `frechet(traj_1, traj_2, type_d="euclidean")` | Values are not comparable. The traj-dist kernel is an approximation that can undershoot the true distance (`8.94427190999916` for `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]`, below the lower bound of `10.0`). This library computes the true value, within a few ULP. Deliberately no `frechet_compat_traj_dist()`: the old numbers were errors, not an alternative convention |
| EDwP | none | Not in traj-dist. Implemented from the definition and validated against the [TrajCL](https://github.com/changyanchuan/TrajCL) reference implementation (Euclidean); the spherical branch added in 1.1.0 has no counterpart on either side |
| SOWD | `sowd_grid(traj_1, traj_2, type_d="spherical", converted=False, precision)` | `sowd(t1, t2, precision)` is the equivalent pairwise call; values are bit-identical to traj-dist on every golden pair (see below) |

`erp_compat_traj_dist` and `edr_compat_traj_dist` are names this project added; no
version of traj-dist has functions by those names. In traj-dist the compatible
behaviour *is* the only behaviour, so `edr_compat_traj_dist()` /
`erp_compat_traj_dist()` are what you call to reproduce traj-dist numbers.

### SOWD: what it measures and where it diverges

**SOWD** (Symmetrized One-Way Distance) is the one measure that compares
trajectories in a grid/cell representation instead of as polylines. Both
trajectories are rasterized onto a geohash-aligned lattice built from their joint
extremes at `precision`: every polyline segment is walked cell by cell, producing a
*path* of integer cell indices (a cell visited twice contributes twice). `sowd` then
returns the mean nearest-cell Euclidean distance in cell-index space, symmetrized over
both directions. Units caveat: the result is in **cell-index units** — not metres,
dependent on `precision` and latitude, and not comparable across precisions or with any
polyline-space measure.

`sowd(t1, t2, precision)` matches traj-dist's
`sowd_grid(t1, t2, type_d="spherical", converted=False, precision=precision)` bit-for-bit
on the project's golden corpus (pairs drawn from the benchmark trajectories at
precisions 3/5/7, generated by `scripts/generate_sowd_golden.py`). `pdist` / `cdist` with
`Metric.sowd()` rasterize the whole batch onto **one shared lattice** — upstream's
intended batch flow, which upstream itself never delivered (its
`pdist(metric="sowd_grid")` raises in every mode). Because the pairwise function builds
its lattice from the two trajectories alone, the same pair can score differently between
the two modes; both lattice modes exist upstream (per-pair `converted=False` vs shared
pre-converted cells) and the difference is inherent to the definition, not a bug.

Deliberate divergences from traj-dist, all validated against the upstream kernels:

- **Exact kernel.** This library implements the mean-of-min definition directly.
  Upstream's default incremental kernel agrees with it on every path the rasterizer can
  produce (verified on real and synthetic data), but returns `inf` on hand-supplied cell
  paths containing consecutive duplicate cells; the exact kernel stays finite there.
- **Unified degenerate contract replaces upstream's crashes.** Any NaN coordinate →
  `NaN`, any infinite coordinate → `Infinity`, empty trajectory → the `f64::MAX` sentinel
  (upstream: `ValueError`/`IndexError`); a single-point trajectory grids to a one-cell
  path (upstream raises `IndexError`); finite coordinates outside the geohash domain
  (`|lat| > 90` or `|lon| > 180`) → `NaN` (geohash2 clamps silently).
- **No `converted` parameter.** Conversion is explicit: `sowd(t1, t2, precision)` converts
  internally, `pdist`/`cdist` convert the batch; integer cell paths are scored directly
  through the Rust API (`distance::sowd::sowd_grid_cells`). Upstream's
  `converted=None` fragility (issue [bguillouet/traj-dist#15](https://github.com/bguillouet/traj-dist/issues/15))
  has no counterpart here.
- **No float32 constants.** Upstream's SOWD kernels still carry `cdef float PI`-style
  constants; this implementation is double-precision throughout.

The geohash codec is implemented in-tree (`distance::geohash`, private); its hashes, cell
centers and half-widths agree bit-for-bit with `geohash2` for in-range coordinates. Two corners cannot agree and
are pinned by the contract above instead: exact geohash-boundary ties (encode direction
differs; real GPS data effectively never hits it) and out-of-range coordinates (silent
clamp upstream, `NaN` here). `precision` is validated to `1..=12` at the Python boundary.

### Migration notes for the API itself

Beyond algorithm coverage, the Python API is not a drop-in replacement:

| traj-dist | traj-dist-rs |
|-----------|--------------|
| `type_d="euclidean"` everywhere, with a default | Single-pair functions take a **required** `dist_type` argument; `Metric` factories take `type_d`. The two keywords are not interchangeable |
| `lcss(t1, t2, type_d, eps=200)`, `edr(..., eps=200)` | `lcss(t1, t2, dist_type, eps, ...)`, `edr(...)`: same positional order, `eps` required |
| `erp(..., g=None)` substitutes `g = (0, 0)` and warns | `erp_standard` / `erp_compat_traj_dist` take `g` as a required positional argument. Passing `g=None` is accepted and resolves **per entry point**: `erp_compat_traj_dist` uses `(0, 0)` (matching traj-dist's default), `erp_standard` uses the centroid of both trajectories. `Metric.erp(g=...)` does not accept `None` at all. To compare against traj-dist with the default gap point, pass `g=[0.0, 0.0]` explicitly |
| Distance returned as a plain `float` | DP algorithms return a `DpResult`; read `.distance` |
| `pdist(traj_list, metric="dtw", type_d=..., n_jobs=...)` | `pdist(trajectories, metric=Metric.dtw(type_d=...), parallel=..., show_progress=...)` |

## Distance models and coordinate assumptions

`traj-dist-rs` takes two-dimensional coordinates as supplied. It does not read
CRS metadata, check that both inputs share a CRS, or reproject coordinates.

| Model | Point coordinates | Point-distance unit |
|---|---|---|
| `euclidean` | Planar `[x, y]` in a common coordinate system | Input coordinate units |
| `spherical` | `[longitude, latitude]` in degrees (`x` = longitude, `y` = latitude) | Metres |

Euclidean distance on raw longitude and latitude is a planar distance in degree
space, not a ground distance. The spherical model uses Haversine great-circle
distance with a fixed radius of `6_378_137 m` (the WGS84 equatorial radius),
not an ellipsoidal geodesic. See the [capability matrix](#capability-matrix) for
which algorithms accept each model.

LCSS and both EDR variants return normalized values in `[0, 1]`. SOWD uses
longitude/latitude but returns cell-index units. The other measures return
unnormalized distances or costs in the point-distance unit above.

## Hyperparameters: units and ranges

- `eps` (LCSS, EDR, EDR-compatible) is a point-matching threshold in the
  point-distance unit above, even though the final result is normalized.
- `g` (both ERP variants) is a coordinate pair in the same coordinate system as the
  trajectories, not a distance.
- `precision` (SOWD) is the geohash precision, an integer in `1..=12`; larger values mean
  finer cells. The distance it produces is in cell-index units (see the SOWD section
  above), never a coordinate or metre scale.
- Validation at the Python boundary: `eps` must be finite and non-negative, `g` must be
  exactly two finite numbers. Anything else raises `ValueError` before any work is done.
- LCSS reports `1 - LCS / min(n, m)` and both EDR variants report
  `edits / max(n, m)` for nonempty input.

## Rust entry points

| Algorithm | Rust function |
|-----------|---------------|
| SSPD | `distance::sspd::sspd(t1, t2, DistanceType) -> f64` |
| DTW | `distance::dtw::dtw(&TrajectoryCalculator, use_full_matrix) -> DpResult` |
| Hausdorff | `distance::hausdorff::hausdorff(t1, t2, DistanceType) -> f64` |
| LCSS | `distance::lcss::lcss(&calculator, eps, use_full_matrix) -> DpResult` |
| EDR | `distance::edr::edr(...) -> DpResult`, `distance::edr::edr_compat_traj_dist(...)` |
| ERP | `distance::erp::erp_standard(&calculator, &g, use_full_matrix)`, `distance::erp::erp_compat_traj_dist(...)` — both accept any `DistanceCalculator`, so the precomputed-matrix form is `erp_standard(&PrecomputedDistanceCalculator::with_extra_distances(matrix, n0, n1, Some(gt0), Some(gt1)), &g, use_full_matrix)` (same for the compat entry point) |
| Discrete Fréchet | `distance::discret_frechet::discret_frechet(&calculator, use_full_matrix) -> DpResult` |
| Fréchet (continuous) | `distance::frechet::frechet(t1, t2) -> f64`, `distance::frechet::is_frechet_distance_at_most(t1, t2, eps) -> bool` |
| EDwP | `distance::edwp::edwp(t1, t2, use_full_matrix) -> DpResult` (Euclidean), `distance::edwp::edwp_with_distance_type(t1, t2, use_full_matrix, DistanceType) -> DpResult` |
| SOWD | `distance::sowd::sowd_grid(t1, t2, precision) -> f64`; converters and cell-path kernels: `distance::sowd::{trajectories_to_grid, owd_grid, sowd_grid_cells}` |
| Batch | `distance::batch::{pdist, cdist}` with `distance::batch::{Metric, DistanceAlgorithm, DistanceType}` |

All single-pair algorithm entry points (including `edwp_with_distance_type` and
`sowd_grid`), the batch API and the calculator types are also re-exported at the crate
root (`traj_dist_rs::sspd`, `traj_dist_rs::Metric`, ...) and in
`traj_dist_rs::prelude`; SOWD's cell-path helpers stay in `distance::sowd`. The
algorithms without a distance-type parameter in Python (`frechet`) have none in Rust
either; `edwp()` keeps its Euclidean form and the distance type is the extra argument
of `edwp_with_distance_type`.

## See also

- [Known Limitations](known_limitations.md): degenerate-input contract, sentinel values,
  the traj-dist migration warning, and the paper conventions this library keeps or drops.
- [Performance](performance.md): which algorithms are benchmarked and why continuous
  Fréchet is excluded.
- [Python User Guide](usage_for_python.ipynb) and [Rust User Guide](usage_for_rust.ipynb).
