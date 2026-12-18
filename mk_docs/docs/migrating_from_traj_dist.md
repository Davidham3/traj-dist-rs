# Migrating from traj-dist

[traj-dist](https://github.com/bguillouet/traj-dist) has been the default Python
library for trajectory distances for years: SSPD, DTW, Hausdorff, LCSS, EDR, ERP,
Fréchet, all in one import. traj-dist-rs is a rewrite of the same algorithm set in
Rust with Python bindings, much faster (about 17.5x over the Cython implementations
on average, about 251x over the pure-Python fallbacks, measured on the 1.1.0
[benchmark](performance.md)), and API-compatible in spirit but not identical.
Several numbers also change **on purpose**, because the old values were bugs.

This page is the complete list of differences, with tested code. Every behaviour
named here is pinned by regression tests; the measurement tables live on
[Known Limitations](known_limitations.md), and per-version deltas on the
[CHANGELOG](https://github.com/Davidham3/traj-dist-rs/blob/main/CHANGELOG.md).

## Install and import

```bash
pip install traj-dist-rs
```

Prebuilt wheels cover CPython 3.10-3.14 on Linux/macOS/Windows, including
free-threaded (3.14t) builds. The import name is different:

```python
# old
import traj_dist.distance as tdist

# new
import traj_dist_rs
```

## 1. The distance type is a required argument

traj-dist defaulted `type_d` to `"euclidean"`. traj-dist-rs has no default: the
third positional argument (named `dist_type`) is required on nearly every
function.

The old library also demanded NumPy arrays of shape `(n, 2)`; passing plain Python
lists crashed with `AttributeError: 'list' object has no attribute 'shape'`.
traj-dist-rs takes lists as well:

```python
tdist.sspd(np.array(t1), np.array(t2))      # old: works, euclidean (arrays only)

traj_dist_rs.sspd(t1, t2)                   # TypeError: missing 1 required positional argument: 'dist_type'
traj_dist_rs.sspd(t1, t2, "euclidean")      # new: lists or arrays
```

One naming inconsistency to know up front: the single-pair functions call this
argument `dist_type`, while the `Metric` factories used for batch computation
call it `type_d`. Both spellings are load-bearing.

## 2. Most algorithms return a `DpResult`, not a float

Only a few functions return a plain float: `sspd`, `hausdorff`, `frechet`, `sowd`.
The DP-based ones return a `DpResult` object, and old float comparisons need
`.distance`:

```python
d = traj_dist_rs.dtw(t1, t2, "euclidean").distance
```

The object exists because these algorithms can also hand back their intermediate
data (the DP matrix, the gap distances) when you pass `use_full_matrix=True`, and
because `DpResult` is picklable for multiprocessing. Full call map:

| traj-dist call | traj-dist-rs call | returns |
|---|---|---|
| `tdist.sspd(a, b)` | `traj_dist_rs.sspd(a, b, "euclidean")` | `float` |
| `tdist.hausdorff(a, b)` | `traj_dist_rs.hausdorff(a, b, "euclidean")` | `float` |
| `tdist.frechet(a, b)` | `traj_dist_rs.frechet(a, b)` | `float` |
| `tdist.dtw(a, b)` | `traj_dist_rs.dtw(a, b, "euclidean")` | `DpResult` |
| `tdist.discret_frechet(a, b)` | `traj_dist_rs.discret_frechet(a, b, "euclidean")` | `DpResult` |
| `tdist.lcss(a, b, eps=200)` | `traj_dist_rs.lcss(a, b, "euclidean", eps=200.0)` | `DpResult` |
| `tdist.edr(a, b, eps=200)` | `traj_dist_rs.edr_compat_traj_dist(a, b, "euclidean", eps=200.0)` | `DpResult` |
| `tdist.erp(a, b)` | `traj_dist_rs.erp_compat_traj_dist(a, b, "euclidean", g=[0.0, 0.0])` | `DpResult` |
| `tdist.sowd_grid(a, b, precision=p)` | `traj_dist_rs.sowd(a, b, precision=p)` | `float` |
| (none) | `traj_dist_rs.edwp(a, b)` | `DpResult` |

Two rows need footnotes. traj-dist has no EDwP; traj-dist-rs adds it (Euclidean
first, spherical since 1.1.0), and because it has no mandatory distance type, its
third positional argument is `use_full_matrix`, not a string. The `sowd` row is
bit-for-bit with `sowd_grid(..., type_d="spherical", converted=False)`: same
geohash lattice, same distance, and it does not depend on `traj-dist`'s buggy
fast/slow kernel switch (see the [SOWD section of Algorithm
Coverage](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges)).

## 3. Hyperparameter defaults are gone

`lcss` and `edr` defaulted `eps` to 200 in traj-dist (and quietly to 100 inside
its own `pdist`, a small upstream inconsistency you no longer inherit). `erp`
defaulted `g` to `(0, 0)` with a warning. In traj-dist-rs these are required
arguments. Spelling out the old defaults reproduces the old behaviour:

```python
traj_dist_rs.lcss(t1, t2, "euclidean", eps=200.0)
traj_dist_rs.edr_compat_traj_dist(t1, t2, "euclidean", eps=200.0)
traj_dist_rs.erp_compat_traj_dist(t1, t2, "euclidean", g=[0.0, 0.0])
```

Note which ERP and EDR were picked above. `erp_compat_traj_dist` and
`edr_compat_traj_dist` reproduce the old library bit-for-bit. The paper-faithful
counterparts, `erp_standard` and `edr`, are separate entry points and can return
different numbers: `edr()` can be larger on unequal-length pairs, and
`erp_standard` resolves `g=None` to the centroid of the two trajectories instead
of `(0, 0)`. Nothing guesses for you.

## 4. "Not computable" now means one number

traj-dist signalled degenerate inputs inconsistently: `9e+100` for Hausdorff with
an empty side, `inf` for spherical SSPD, an `IndexError` from `frechet`, a
`ZeroDivisionError` from `lcss`, and one answer worse than any of these:
`edr(traj, [])` returned `0.0`, reporting the empty trajectory as identical to a
full one.

traj-dist-rs returns exactly one sentinel for "not computable": `f64::MAX`. The
`[0, 1]`-normalised measures (LCSS, EDR) return `1.0` instead when no point pair
lies within `eps`, since that is a real value on their scale, not a failure.

```python
import sys
SENTINEL = sys.float_info.max   # 1.7976931348623157e+308

d = traj_dist_rs.sspd(t1, [], "euclidean")
d == SENTINEL                   # True
```

Careful: the old checks all miss the new sentinel. `math.isinf(d)` is `False`
(`f64::MAX` is finite), `d == 9e100` is `False`, and `math.isfinite(d)` is `True`.
If your pipeline tested for `inf` before clustering, rewrite the check. The full
contract, including NaN and infinite coordinates, is on
[Known Limitations](known_limitations.md).

## 5. Numbers that change on purpose

These are not migration bugs; they are the reason to migrate. Each is pinned by
regression tests and listed with measurements in the
[CHANGELOG](https://github.com/Davidham3/traj-dist-rs/blob/main/CHANGELOG.md) and
[Known Limitations](known_limitations.md).

**Spherical SSPD is halved.** traj-dist's spherical branch returns the *sum* of
the two directional spd distances while its own docstring, its euclidean branch,
and the paper all define the mean (upstream PR #23, never merged). traj-dist-rs
returns the mean. A value computed with the old spherical SSPD equals twice what
you get now, and was inconsistent with your own euclidean numbers.

**Continuous Fréchet is exact now.** traj-dist's kernel is an approximation that
can return values *below* the provable lower bound. For a straight segment against
a two-sided tent:

```python
a = [[0.0, 0.0], [10.0, 0.0]]
b = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]
traj_dist_rs.frechet(a, b)   # 9.999999999999995  (true value: 10.0)
```

traj-dist returns 8.94427190999916 for the same pair (the endpoints of `b` alone
force any curve-to-curve distance to be at least 10.0). Expect Fréchet values to
move, usually upward, within a few ULP of the true value. There is deliberately no
`frechet_compat_traj_dist`: the old numbers were errors, not a convention.

**Near-antipodal spherical coordinates stop returning garbage.** For ordinary
in-range coordinates with `|lat| >= 80` and a longitude difference near 180
degrees, traj-dist's Haversine argument rounds to `1.0000000000000002`,
`sqrt(1 - a)` becomes NaN, and the NaN surfaces as `inf`, `9e+100`, NaN, or a
silently skipped cell depending on the algorithm. traj-dist-rs clamps the
argument. Measured, with `A = [[0, -87.5], [0, -87.5]]` and
`B = [[180, 87.5], [180, 87.5]]`: SSPD and Hausdorff move from `inf` and
`9e+100` to the half-circumference, `20037508.342789244` metres. (DTW returns
twice that, because it is an accumulated cost over a path of two cells, one per
point pair; that is normal for DTW, not a defect.)

**NaN propagates.** traj-dist's Cython kernels reduce with `fmin`, which skips
NaN, so a single NaN point degraded quietly instead of failing. Measured on one
trajectory pair containing one NaN coordinate, the old library returned `inf` from
DTW, `9e+100` from Hausdorff, `6.75e+100` from SSPD, and a bogus finite `1.0`
from continuous Fréchet, discrete Fréchet, LCSS and EDR. Seven algorithms, four
different wrong answers for the same undefined input. In traj-dist-rs, any NaN
input coordinate makes every algorithm return NaN. Garbage now announces itself
instead of quietly becoming a low distance.

**Identical trajectories are exactly 0.** All measures, both distance types, at
coordinate scales from 1e-8 to 1e300. The old euclidean SSPD/Hausdorff kernels
could return a relative residual around 1e-15 of the coordinate scale for a
trajectory compared against itself, which reads as ~1e140 at scale 1e155. If your
code has an `== 0.0` identity check, it is now valid.

## 6. The batch API takes objects, not strings

```python
# old: computes condensed pairwise distances
D = tdist.pdist(trajs, metric="dtw")

# new: same condensed layout (n*(n-1)/2, scipy order)
metric = traj_dist_rs.Metric.dtw(type_d="euclidean")
D = traj_dist_rs.pdist(trajs, metric=metric)          # parallel by default
```

The output feeds `scipy.spatial.distance.squareform` and
`scipy.cluster.hierarchy.linkage` directly. `cdist` works the same way for two
collections. `parallel=True` is the default; pass `show_progress=True` for a
progress bar on stderr. Algorithms that need hyperparameters have factories with
required parameters (`Metric.lcss(eps=200.0)`), so an unconfigured call fails at
construction, not deep inside a matrix.

The batch path also goes beyond the old library in two places: `Metric.sowd`
rasterizes the whole batch onto one shared geohash lattice (upstream's
`pdist(metric="sowd_grid")` raises in every mode), and the spherical branches of
discrete Fréchet and EDwP exist only here — traj-dist restricts discrete Fréchet
to `euclidean` and has no EDwP at all.

## 7. One input got stricter: arrays must be C-contiguous

NumPy arrays are read through their raw pointer, so F-ordered input is rejected
(`ValueError: DataConvertionError: Numpy array must be contiguous (C-order)`).
This catches people because `DataFrame.to_numpy()` on a small frame often returns
an F-ordered buffer:

```python
arr = df.to_numpy()
arr.flags["F_CONTIGUOUS"]          # True, suspiciously often
arr = np.ascontiguousarray(arr)    # one-line fix
```

Plain lists always work (they are copied), so this only bites pipelines built on
NumPy arrays.

## A migration recipe that keeps you honest

1. Install both libraries side by side (they import under different names, so
   this is safe).
2. Rewrite calls mechanically per the table above. For `edr` and `erp`, use the
   `*_compat_traj_dist` entry points at this stage. Spell out `eps=200.0` and
   `g=[0.0, 0.0]` to match the old defaults.
3. Diff the two libraries on your real data:

   ```python
   import traj_dist.distance as old
   import traj_dist_rs as new

   for a, b in pairs:   # pairs of numpy float64 arrays, shape (n, 2)
       assert old.dtw(a, b) == new.dtw(a, b, "euclidean").distance   # euclidean: bit-for-bit
   ```

   Euclidean numbers for SSPD, DTW, Hausdorff, LCSS, discrete Fréchet, SOWD and
   the compat entry points reproduce the old library on ordinary input (both
   libraries do the same arithmetic in float64; a check across 7 algorithms and 28
   random trajectory pairs matched bit-for-bit, 196/196). The cells that disagree
   are exactly the intentional changes from section 5 — which is your chance to
   review them on your data before anyone downstream is surprised.
4. When you are ready to prefer the corrected numbers, switch
   `edr_compat_traj_dist` to `edr` and `erp_compat_traj_dist` to `erp_standard`,
   and remember that spherical SSPD values from dashboards or stored models built
   with traj-dist are off by a factor of 2.
5. Pin the exact traj-dist-rs version you validated until you have a reason to
   move.

## Where to look things up

- [Algorithm Coverage](algorithm_coverage.md): every entry point, return type,
  hyperparameter and the full traj-dist relationship table.
- [Known Limitations](known_limitations.md): the degenerate-input contract,
  sentinel values and the precision envelopes, with measurements.
- [FAQ](faq.md): choosing a measure, clustering pipelines, performance notes.
- The [repository](https://github.com/Davidham3/traj-dist-rs), whose README
  carries the same call map and whose CHANGELOG records every behaviour change.
