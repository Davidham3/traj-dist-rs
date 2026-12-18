# Known Limitations

This page records the behaviour boundaries of `traj-dist-rs`: what the algorithms return
for degenerate input, what changes when you migrate off traj-dist, and which conventions
deliberately differ from the original papers. It is not a bug list; these are documented,
tested behaviours, most of them decisions.

For per-algorithm capabilities (distance types, hyperparameters, return shapes, what is
not implemented at all) see [Algorithm Coverage](algorithm_coverage.md).

## The degenerate-input contract

Every trajectory-pair algorithm follows the same coordinate-level policy, uniform
since 1.0.0-rc.6. Before that release each algorithm had its own mix of sentinels.
The shape rules (empty / one-point inputs) and the caller-supplied-matrix surfaces are
carve-outs, listed below the table, not covered by the NaN-dominates row.

| Input | Result |
|-------|--------|
| Any coordinate is `NaN` | `NaN`. NaN dominates: a NaN coordinate anywhere in either trajectory wins over infinite coordinates and over every sentinel — except the empty-curve rule of `frechet` (see the carve-outs below) |
| Any coordinate is ±`Inf`, no `NaN` | `Infinity` (the maximum over non-finite pairwise distances) |
| One trajectory empty, other non-empty | Exactly `f64::MAX` = `1.7976931348623157e308`, the "no similarity" sentinel. LCSS, EDR and EDR-compatible return exactly `1.0` instead: they are normalised to `[0, 1]`, and an empty sequence has nothing to match, so their maximum is the honest answer |
| Both trajectories empty | Same sentinel rule as above (`f64::MAX`, or `1.0` for LCSS / EDR / EDR-compatible). It is not treated as distance 0 |
| One-point trajectory against a non-empty trajectory | The exact value the algorithm computes; no sentinel. Only SSPD and EDwP opt out: they are segment-path measures, so with fewer than 2 points on either side there is no segment and they return exactly `f64::MAX` |
| LCSS / EDR / EDR-compatible with a one-point trajectory | The exact DP value: `1.0` when no point pair lies within `eps`, otherwise a value from the DP |
| Identical trajectories | Exactly `0` for every algorithm, in either distance type and at coordinate scales from `1e-8` to `1e300`. `sspd` and `hausdorff` needed an explicit endpoint guard in 1.0.0-rc.7 to join the other eight; see [Exact zero for identical inputs](#exact-zero-for-identical-inputs) |

The table covers the ten polyline measures. SOWD follows the same shape: NaN coordinate →
`NaN`, infinite coordinate → `Infinity`, empty side → `f64::MAX`, identical inputs →
exactly `0`, and a one-point trajectory is a legal one-cell path (upstream traj-dist
raises `IndexError` there). Its extra row: finite coordinates outside the geohash domain
(`|lat| > 90` or `|lon| > 180`) → `NaN`.

Additional details of the same contract:

- `frechet(point, curve)` returns the distance from the point to the farthest vertex of
  the curve, which is the exact continuous Fréchet distance for a degenerate curve.
  `is_frechet_distance_at_most` accepts one-point curves and raises `ValueError`
  (`"is_frechet_distance_at_most requires trajectories with at least 1 point"`) on empty
  ones; `frechet` with an empty curve returns the `f64::MAX` sentinel.
- The empty-curve rule of `frechet` takes precedence over the coordinate rules: if one
  curve is empty, `frechet` returns the `f64::MAX` sentinel without examining the other
  curve's coordinates, so `frechet(empty, traj_with_NaN)` returns `f64::MAX`, not `NaN`.
  Every other algorithm screens for NaN first and answers `NaN` for that combination.
- Longitude and latitude ranges are not validated. Out-of-range latitudes (finite values
  outside `[-90, 90]`) are treated as plain arguments to the trigonometric functions and
  yield silently wrong finite distances. One consequence of the 1.0.0-rc.7 Haversine
  clamp (see the near-antipodal entry under [Migrating from
  traj-dist](#migrating-from-traj-dist)): for some out-of-range finite latitudes the
  Haversine argument `a` becomes negative, and clamping it to `0` turns what used to be
  `NaN` (`sqrt` of a negative) into a finite distance — including exactly `0` for some
  *distinct* coordinate pairs that mix an out-of-range latitude, e.g. `(lon=0, lat=80)`
  against `(lon=180, lat=100)`, where `a ≈ -6.9e-18`. Identical points always had
  `a = 0` and were never affected by this. The failure of this input moved from loud to
  quiet; it was never defined behavior in either library.
- Coordinates around ±`1e155` and above are handled with scaled kernels (hypot-style
  point distance, scaled projection parameters, power-of-two scaled quadratics in the
  Fréchet predicate), so results stay finite whenever the true distance fits in `f64`.
  Finite coordinates up to ~`1e150` and `eps` up to ~`1e154` are resolved correctly by
  the continuous Fréchet decision predicate.
- Caller-supplied distance matrices are screened in Python and consumed verbatim in
  Rust. The Python `*_with_matrix` entry points reject a cell that is NaN, infinite, or
  negative, with a `ValueError` naming the flat index (finite cells of any magnitude —
  including `f64::MAX` — pass). The Rust `PrecomputedDistanceCalculator::new` performs
  no validation: the matrix values *are* the input there, and a `NaN` you put in is
  absorbed by the DP `min`/`max` reductions like any other cell. Coordinate-level
  screening does not apply on either side of this surface.
- `pdist` / `cdist` do not screen the collection. A list containing an empty or
  one-point trajectory is not rejected; that pair silently gets the sentinel or the exact
  degenerate value described above. If your collection may contain such trajectories,
  filter it yourself before calling.

### Detecting "not computable" in your code

```python
import math
import numpy as np

F64_MAX = float(np.finfo(np.float64).max)   # 1.7976931348623157e+308

def not_computable(d: float) -> bool:
    return math.isnan(d) or d == F64_MAX
```

`math.isinf(d)` does **not** mean "not computable" here: `Infinity` means some coordinate
was infinite. Equality against `f64::MAX` is exact by construction, so `==` is safe; so is
`d > 1e308`.

## Migrating from traj-dist

!!! warning "Sentinel checks break silently"

    traj-dist signals the same situations with `inf`, with the magic number `9e100`, or
    by raising. None of those checks match what `traj-dist-rs` returns, and they do not
    fail loudly: `math.isinf(1.7976931348623157e308)` is `False`, and
    `1.7976931348623157e308 == 9e100` is `False`. Code that used them to detect
    "not computable" starts reporting every degenerate pair as a legitimate large
    distance.

Measured on the traj-dist baseline used by this project (a `[[1,2],[3,4]]` trajectory, an
empty one, a one-point one, and one with a NaN coordinate), with `eps=1.0`:

| Call | traj-dist | traj-dist-rs |
|------|-----------|--------------|
| `sspd` with an empty side | `4.5e+100` (euclidean), `inf` (spherical) | `f64::MAX` |
| `sspd` with a one-point side | `4.5e+100` (euclidean), `inf` (spherical) | `f64::MAX` |
| `dtw` with an empty side | `inf` | `f64::MAX` |
| `hausdorff` with an empty side | `9e+100` | `f64::MAX` |
| `hausdorff` with a one-point side | `9e+100` | exact value, no sentinel (`[[1,2]]` vs `[[4,6]]` gives `5.0`) |
| `discret_frechet` with an empty side | `inf` | `f64::MAX` |
| `frechet` with an empty side | raises `IndexError: Out of bounds on buffer access (axis 0)` | `f64::MAX` |
| `lcss` with an empty side | raises `ZeroDivisionError: float division` | `1.0` |
| `edr` with an empty side | `0.0`, i.e. it reports "identical" | `1.0` |
| both sides empty | `0.0` for every algorithm measured | `f64::MAX` (`1.0` for LCSS / EDR) |
| one `NaN` coordinate | varies by algorithm and is often wrong: `dtw` `inf`, `hausdorff` `9e+100`, `sspd` a finite value with the NaN point skipped, `frechet` and `discret_frechet` `0.0`, `lcss` / `edr` `0.5` | `NaN` for every algorithm |

Two of those rows deserve a comment. traj-dist's `edr` returning `0.0` for
`edr(traj, [])` means an empty trajectory is reported as identical to a full one. And
traj-dist skips `NaN` coordinates instead of propagating them (its Cython kernels reduce
with `fmin`, which ignores NaN), so a trajectory containing a NaN point yields a finite,
plausible-looking, too-small distance. `traj-dist-rs` propagates NaN in every algorithm;
this is a deliberate divergence from the baseline.

### Numeric differences that are not sentinel-related

- **Spherical SSPD is halved on purpose.** This library returns the mean of the two
  directional spd distances, as the algorithm definition and traj-dist's own docstrings
  say; unpatched traj-dist returns their sum. See CHANGELOG 1.0.0-rc.6.
- **`edr()` follows the paper**, `edr_compat_traj_dist()` follows traj-dist bit-for-bit.
  Values from `edr()` can be larger for unequal-length pairs.
- **Continuous Fréchet values changed in rc.6, usually upward.** The traj-dist kernel is an
  approximation: for `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]` it returns
  `8.94427190999916`, below the provable lower bound of `10.0`, and its results can
  violate `d_cont <= d_discrete`. This library computes the true value, within a few ULP
  (about `1e-15` relative, either side). Unlike EDR and ERP, **there is no
  `frechet_compat_traj_dist()`**: the old numbers were errors, not an alternative
  convention worth pinning. If you need to reproduce a pre-rc.6 number, you have to keep
  traj-dist installed for it. See [The continuous Frechet kernel](#the-continuous-frechet-kernel).
- **Near-antipodal spherical coordinates were fixed here, not in traj-dist.** The Haversine
  argument is mathematically at most `1`, but for an ordinary pair of valid coordinates in
  the band `|lat| >~ 80` with `delta-lon` near `180` it rounds to `1.0000000000000002`, and
  `sqrt(1 - a)` then yields `NaN`. traj-dist has the same unclamped formula, and because its
  reductions use min/max (which return the non-`NaN` operand), one `NaN` cell surfaces as
  several different wrong answers for the same input. For
  `A = [[0, -87.5], [0, -87.5]]`, `B = [[180, 87.5], [180, 87.5]]` (true distance
  `20037508.3` m, the half circumference):

  | call | traj-dist | traj-dist-rs before rc.7 | traj-dist-rs rc.7 |
  |------|-----------|--------------------------|-------------------|
  | `sspd` | `inf` | `inf` | `20037508.342789244` |
  | `hausdorff` | `9e+100` (its sentinel) | `1.7976931348623157e+308` (this library's sentinel) | `20037508.342789244` |
  | `dtw` | `nan` | `nan` | `40075016.68557849` |
  | `erp_standard` | `40075016.685578495` | `40075016.685578495` | `40075016.68557849` |
  | `lcss` (eps=1 m) / `edr` (eps=1 m) | `1.0` (saturated) | `1.0` (saturated) | `1.0`, and now for the right reason: `2e7 m >> eps`, so the pair genuinely is maximally dissimilar at that threshold |

  Two readings of that table. `dtw` and `erp_standard` return twice the point distance
  because they are *accumulated* costs: the optimal path crosses two cells, one per point
  pair, and neither normalises. `erp_standard` looks unchanged because its `NaN` cell was
  already being skipped by a `min` reduction and the surviving border path happened to
  carry the right cost; only its last digits move. The two measures that report a distance
  per point, `sspd` and `hausdorff`, are the ones whose answer changed from unusable to
  correct.

  The defect class is a wrong answer, not an undefined-input case: coordinates were finite
  and in range. That is why this library clamps where traj-dist does not, breaking
  bug-for-bug parity here on purpose. The exact antipode (`lat = ±90`) was never affected,
  in either library. See CHANGELOG 1.0.0-rc.7.
- **`eps` and `g` defaults are gone.** traj-dist defaults `eps` to `200` in `lcss` and
  `edr` and `g` to `(0, 0)` in `erp` (with a warning). Here `eps` and `g` are required,
  so a comparison against traj-dist defaults needs `eps=200` / `g=[0.0, 0.0]` spelled out.
  Passing `g=None` explicitly to `erp_compat_traj_dist` also gives `(0, 0)` as of rc.7;
  `erp_standard` resolves `g=None` to the centroid instead, deliberately.

## Coordinates are two-dimensional

Every trajectory point is an `[x, y]` pair: the `AsCoord` trait exposes `x()` and `y()`
only, the Python bindings require shape `(n, 2)`, and `spherical` interprets the pair
as `[longitude, latitude]`. There is no z coordinate, timestamp or extra feature
channel; time is encoded by point order. The upstream project has the same restriction
(its unmerged high-dimensional PR #27 touches the pure-Python kernels only), so this
is a shared scope limit, not a regression.

For high-dimensional trajectories the calculator-based DP measures (DTW, LCSS, EDR,
ERP, discrete Fréchet) can still be used through precomputed distance matrices: build
the `n0 x n1` point-distance matrix in any embedding and pass it to the corresponding
`*_with_matrix` function (or `PrecomputedDistanceCalculator` in Rust; ERP additionally
needs the two gap-distance vectors). The geometry-based measures (SSPD, Hausdorff,
EDwP, continuous Fréchet) and SOWD have no matrix form and require 2-D coordinates.

## Input rejection and resource limits

These raise instead of computing something:

| Condition | Error |
|-----------|-------|
| `eps` negative, NaN or infinite (LCSS, EDR, EDR-compatible, both single-pair and `Metric` factories) | `ValueError: eps must be non-negative, got -1` / `eps must be finite, got NaN`. Via a `Metric` factory the same message carries the Rust error prefix, e.g. `ValueError: InvalidParams: eps must be finite, got NaN` |
| `g` with a length other than 2 | `ValueError: gap point g must have exactly 2 coordinates, got 3` |
| `g` with a non-finite component | `ValueError: gap point g must be finite, got [...]` |
| Unrecognised distance type string | `ValueError: Invalid distance type '...'. ...` (`spherical` became a valid `discret_frechet` argument in 1.1.0) |
| `type_d=` passed to `Metric.frechet()`, which takes no arguments | `TypeError: Metric.frechet() takes no keyword arguments` (`Metric.edwp()` gained `type_d` in 1.1.0; a bad string there raises `ValueError` instead) |
| `use_full_matrix=True` on a pair whose DP table exceeds the 4 GiB budget (`4 << 30` bytes of `f64`) | `ValueError: DP matrix of R x C f64 would need N bytes, above the 4294967296 byte limit; split the computation or compute distances in chunks` |
| Gap-distance arrays whose lengths do not match the matrix shape (`erp_*_with_matrix`) | `ValueError` naming the expected shape |
| Non-2-D or non-`float64` matrix input to any `*_with_matrix` function | `ValueError` |
| Distance matrix that is not in C order: Fortran-ordered, a `.T` view, a broadcast view, a strided slice | `ValueError: distance_matrix must be contiguous (C-order)` |
| A `(N, 2)` `float64` trajectory that is not in C order, same list of views | `ValueError: DataConvertionError: Numpy array must be contiguous (C-order)` |
| A pickled `DpResult` declaring an absurd matrix (> 1 TiB allocation limit) or carrying trailing bytes | `RuntimeError: Deserialization failed: ...` |

Both C-order messages come from reading the caller's buffer in place: the bindings are zero-copy,
so a view whose strides are not C order is rejected rather than copied. `np.ascontiguousarray(a)`
(or `a.copy()`) is the fix. Note what the check is *not*: NumPy's own `is_contiguous()` also
accepts Fortran order, and using it would turn the two rows above into silently wrong numbers,
because the buffer would be read in memory order. `py_tests/test_c_order_contract.py` keeps the
rejection and the reason for it together.

One asymmetry to be aware of: a one-row or one-column array is C- **and** F-contiguous to NumPy
(a length-1 axis does not constrain stride order), so `np.asfortranarray([[1., 2., 3.]])` is
accepted, computes, and a `(1, 2)` trajectory is too. That is today's contract; tightening it would
be a breaking change, and the same test file pins it open.

The matrix budget is a per-call budget, not exact accounting of every transient copy, and
it exists so that an oversized request raises instead of aborting the process inside the
allocator. The Rust API has no such cap; Rust callers own their memory.

Memory used as scratch is a separate matter, and one trade is worth naming. `sspd` and
`hausdorff` read their geometry out of the n x m table of point-to-point distances, twice
over: `sspd` builds one table per direction, `hausdorff` builds one plus an explicit
transpose of it. A call on trajectories of n and m points therefore touches about
`16 n m` bytes of scratch - roughly 1.6 GB for a 10 000 x 10 000 point pair - in addition to
whatever the DP costs. `sspd` did not do this before 1.0.0-rc.7, where each distance was
recomputed per segment instead; the two functions now behave alike, and that memory is what
buys the speed. Neither allocation falls under the budget above, which covers the DP table
and the batch output only.

## Free-threaded Python

Wheels for the free-threaded CPython builds (`cp314t` and friends) are published. `src/lib.rs`
declares `#[pymodule(gil_used = false)]`, pyo3 fills the module's `Py_mod_gil` slot with
`Py_MOD_GIL_NOT_USED`, and CPython loads the extension without re-arming the GIL, so the import is
silent and the interpreter's default policy is left alone:

```console
$ python -c 'import sys, traj_dist_rs; print(sys._is_gil_enabled())'   # free-threaded interpreter
False
```

The wheel metadata states how far that reaches: the classifier is
`Programming Language :: Python :: Free Threading :: 2 - Beta`, not `3 - Stable`, because of the
one hazard below that does not live in this repository. The tier was skipped by name until this
declaration existed, and the reason had been measured rather than assumed; the sections below keep
that record together, because it says both what the line of code was for and what it did not fix.

`PYTHON_GIL=0` remains available on any free-threaded interpreter and is silent, but it is a
different kind of promise: it is the user overriding the policy for every module in the process,
whereas the declaration is this library answering for its own. The two numbers that matter here are
the speed-up it buys and the hazard it does not remove.

### What the declaration is worth

`scripts/benchmark/free_threaded_scaling.py` runs a fixed number of identical tasks on 1, 2, 4 and
8 threads and keeps the best wall clock of each. The table is the speed-up at 8 threads over 1
thread on one 20-core machine, medians with that column's min-max in parentheses. The two left
columns are three runs each, taken before the declaration existed; the right column is six runs of
the wheel that ships with it. Nothing else about the build or the machine changed.

| Workload (8 tasks)                             | GIL build, 3.10   | 3.14t without the declaration | 3.14t as shipped   |
|------------------------------------------------|-------------------|-------------------------------|--------------------|
| `dtw`, 400 x 400 points, 120 calls per task    | 0.94x (0.87-0.97) | 0.98x (0.83-1.01)             | **3.98x** (2.94-4.99) |
| `sspd`, 20 x 22 points, 2000 calls per task    | 0.98x (0.95-1.01) | 0.93x (0.65-1.17)             | **2.96x** (2.76-3.22) |
| pure-Python float sum, 4e6 additions (control) | 0.95x (0.94-0.96) | 0.97x (0.94-0.99)             | **2.73x** (1.81-4.15) |
| `pdist(parallel=True)`, 12 x 300 points        | 0.73x (0.70-0.76) | 0.80x (0.76-1.36)             | 0.82x (0.75-1.03)  |

The middle column says the obvious thing about a free-threaded interpreter whose GIL got re-armed:
eight threads buy nothing. The right column is the same interpreter with its default policy left
alone, and there both this library and a pure-Python control scale, which is the whole argument for
the declaration. Read the control before the Rust rows: it medians 2.73x here against 3.28x in the
three runs that forced the GIL off past the missing declaration, so this session's machine was the
noisier one and the honest claim is "roughly 3x instead of roughly 1x", not the second digit. The
last row is flat in every column, and its spread is wider than the difference between columns, as it
should be: `parallel=True` already releases the GIL and hands the work to a Rayon pool, so it was
never waiting on the interpreter - a row where it *did* scale would mean the measurement was wrong.
Four threads instead of eight reach 3.24x (2.53-3.78) on the first row, against the 2.0x floor
`py_tests/test_free_threaded.py` holds there so that shipping these wheels cannot quietly stop
meaning what they say.

### What the declaration promises

`#[pymodule(gil_used = false)]` is one line in `src/lib.rs`, and it is a promise about every entry
point, present and future, on every platform we ship. Two parts of it are held by tests rather than
by this paragraph:

- `DpResult` and `Metric` are `Send + Sync`, asserted at compile time in `tests/thread_safety.rs`,
  along with the property that makes sharing one cheap: a `&Metric` cannot be reconfigured, so no
  lock stands between two callers. The two `#[pyclass]` types are newtypes over them. The crate
  keeps no global mutable state beyond one `AtomicBool` that exists to print a warning once, and
  the batch progress handle - the only Rust object shared across worker threads - derives `Sync`
  rather than asserting it.
- With the GIL genuinely off, the Python suite passes in full: 431 tests on CPython 3.14.4t under
  the interpreter's own default policy, with the wheel this tree builds, nothing skipped and no
  override set. Those tests cover the shapes where a race could live: eight `Metric` objects each
  serving ten concurrent batch calls, `DpResult.matrix` reads (every read clones), concurrent
  `pickle` decoding of one payload, `show_progress=True` combined with `parallel=True`, and caller
  arrays that come back bit-identical after 50 overlapping batch calls.

### The hazard that outlives the declaration

The bindings read caller arrays in place (see the C-order rows above), so a call holds a pointer
into your buffer for as long as it runs. Two probes, each against both a GIL build and a
free-threaded one with the GIL off:

- **Writing an element mid-call changes the answer, on both builds.** A thread landing
  `traj[0, 0] = 12345.0` while `pdist` was in flight moved the reported distance from `327.29` to
  `12671.08`, identically on CPython 3.10 and on `PYTHON_GIL=0`. Nothing raised, and nothing
  could: `pdist` and `cdist` release the GIL to run Rayon, so a GIL build lets that writer through
  as well.
- **Reshaping the array mid-call is refused, unless you insist.** `ndarray.resize` has a
  refcount-based guard, and every one of 971,240 attempts during a call hit `ValueError: cannot
  resize an array that may be referenced by another object`. With `refcheck=False`, which turns that
  guard off, the free-threaded run aborted inside rust-numpy 0.26's borrow bookkeeping while the GIL
  run came out clean, and the asymmetry is not luck. That bookkeeping is a table keyed by the buffer
  address plus a stride-derived key, recorded when the borrow is taken and looked up again when it is
  released; a buffer that moved in between makes an `unwrap()` on a missing key fire in a function
  that cannot unwind. A mutex already guards the table, so the missing protection is not a lock. It
  is the invariant that nobody moves the buffer while a borrowed view is alive, and under the GIL
  another thread cannot even start the `resize` while a call is running.

That is where the Beta tier earns its name. The declaration covers this library's own code, and that
probe fails one level down: what `rust-numpy` does not survive is a borrow whose buffer was
reallocated underneath it, and nothing in this repository can stop that once the caller has switched
off numpy's own guard. Reaching `3 - Stable` means either that the panic upstream becomes a
recoverable error, or this library refusing the zero-copy path by default behind an option.

That is what the declaration really changes, and it is narrower than "everything gets faster". Only
the two batch functions used to be observable in parallel, because they were the only ones that
released the GIL; with the GIL off, every call is concurrently observable, including the ones that
never detach. Copy an input that may move under you, and treat `refcheck=False` on an array some
call is reading as what it is: opting out.

### Where it is tested

Three places, at three costs:

- Every push and pull request runs `py_tests/test_free_threaded.py` on a CPython 3.14t interpreter
  built from this tree: the `Test free-threaded Python` job in `.github/workflows/ci.yml`. It uses
  `--noconftest`, because the shared fixtures of the data-driven suite import polars at module level
  and polars publishes no free-threaded wheel. That is a resolver fact, not an opinion: `packaging.tags.sys_tags()`
  on CPython 3.14.4t returns 1102 compatible tags, 455 of them `abi3t` and not one plain `abi3`,
  while every `polars-runtime-32` wheel on PyPI - across all 30 versions it has ever published - is
  an `abi3` wheel (cp39, cp310 or cp311) or pure Python.
- The wheel matrix builds the `cp314t` identifiers (30 build identifiers, up from 25) and now tests
  four of the five. `[[tool.cibuildwheel.overrides]]` selects `cp3*t-*` and replaces the test command
  with `pytest --noconftest py_tests/test_free_threaded.py -m "not timing"`, no extras and `pytest` as
  its only test dependency: the `test` extra would pull the polars source build described above, and
  this file is the one part of the suite that needs nothing beyond numpy and pytest. The `timing` test
  is deselected because its bar is a property of the host - under a best-performance CPU profile, pinned
  to 4 CPUs, the same workload reaches 3.2x - 3.7x when the machine is idle and 1.30x - 1.52x with six
  CPU-bound processes sharing those four CPUs, and a matrix runner is four shared cores on hardware this
  project does not choose.
  `cp314t-macosx_x86_64` runs no tests, in line with every other Intel macOS cell.
- The whole suite, by hand, on a free-threaded interpreter. Measured with the wheel built from this
  tree on CPython 3.14.4t and no `PYTHON_GIL` set: 431 passed, nothing skipped. On the GIL builds the
  same tree reports 420 passed and 11 skipped, because those 11 need calls that overlap. Getting to
  431 needs the polars source build above; the other test dependencies are not a problem, they
  publish free-threaded wheels (`numpy` 10, `pyarrow` 7, `pydantic-core` 15, counted on the PyPI
  JSON API for the versions this tree resolves).

Until the upstream panic becomes a recoverable error, the two probes in the section above are the
regressions to re-run whenever `rust-numpy` is upgraded, and they are the reason the advice in this
section is a sentence rather than a footnote.

## Conventions kept from the papers, and kept away from them

These are library-level conventions, chosen and consistent across entry points. They are
the main reason a value here may not equal a value you computed from a reference
implementation.

### EDR: two conventions, both first-class

`edr_compat_traj_dist()` (and the traj-dist baseline it reproduces) zero-initialises the
first row and column of the DP table instead of using the paper's base cases
`pi[i][0] = i`, `pi[0][j] = j`. The consequence is that **a trajectory prefix can be
discarded for free**, so unequal-length pairs score systematically low. Measured in the
audit behind this release: 45 of 50 random unequal-length pairs deviated from the paper
value at `eps=0.3`. The extreme case is exact rather than statistical:

```python
t1 = [[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]]
t2 = [[10.0, 0.0], [11.0, 0.0], [12.0, 0.0]]
traj_dist_rs.edr_compat_traj_dist(t1, t2, "euclidean", 0.5).distance  # 0.0
traj_dist_rs.edr(t1, t2, "euclidean", 0.5).distance                   # 0.25
```

`edr()` implements Definition 2 of Chen et al. (SIGMOD 2005) and is validated against an
executable reference for that definition; `edr_compat_traj_dist()` is validated against
the traj-dist Cython samples and is bit-exact with it. If you compare EDR numbers with a
third-party library, use `edr()`; if you compare them with traj-dist, use
`edr_compat_traj_dist()`.

### Match predicate: strict `<` where the papers use `<=`

LCSS and the traj-dist-compatible EDR match a point pair on `dist < eps`; the LCSS and EDR
papers use `<= eps`. The paper-faithful `edr()` uses `<= eps`, like the paper. Only a point
distance exactly equal to `eps` distinguishes the two, which is rare in floating point and
did not occur in the baseline samples; where it does occur, `edr()` and
`edr_compat_traj_dist()` disagree by design.

### EDR/LCSS matching distance: Euclidean, not per-dimension

The EDR paper matches two points when each coordinate difference is within `eps`
(a per-dimension, Chebyshev-style test). Both this library and traj-dist compare the
Euclidean point distance (or the Haversine distance for `type_d="spherical"`). With
`dx = dy = 0.8 * eps` the paper matches (`0.8 <= 1`) and this library does not
(`1.13 * eps > eps`). Same convention for LCSS.

### DTW is the accumulated cost, unnormalised

`dtw()` returns the plain accumulated alignment cost, like the traj-dist baseline and the
textbook formulation. It is not divided by path length and not normalised by trajectory
length, so it grows with the number of points. Differences against libraries that
normalise are a preprocessing convention, not an implementation gap.

There is also a definitional difference behind the frequent "traj-dist DTW is ~10x
larger than tslearn" reports (upstream issue #7). `tslearn.metrics.dtw` computes
`sqrt(sum of squared point distances)` along the warping path, while traj-dist and this
library accumulate the Euclidean point distances themselves (`sum of point distances`).
For path steps `d_k` the two are `sqrt(sum d_k^2)` versus `sum d_k`, equal only when one
step is non-zero. To reproduce the tslearn number from a precomputed matrix, feed
squared point distances into `dtw_with_matrix` and take the square root of the result
(square root is monotone, so minimising the sum of squares is equivalent).

### Normalisation of LCSS and EDR

LCSS is `1 - LCS / min(n, m)` and both EDR conventions are `edits / max(n, m)`, so both
land in `[0, 1]`. Everything else is an unnormalised cost.

## The continuous Frechet kernel

Since 1.0.0-rc.6 `frechet()` computes the true continuous Fréchet distance, not an
estimate of it. The precise claim matters, so here it is in both directions.

**What it guarantees.** `frechet()` bisects the decision predicate
`is_frechet_distance_at_most(t1, t2, eps)` over double-precision `eps` until adjacent
doubles meet, and returns the accepting end. The bisection starts from two analytically
valid brackets - the endpoint leash `max(d(t1[0], t2[0]), d(t1[-1], t2[-1]))` below, the
largest vertex-vertex distance above - and converges until the two bounds are consecutive
doubles. So the result is the smallest double the predicate accepted, within a few ULP of
the true optimum, about `1e-15` relative, **on either side**. That is not "approximate", and
it is also not "exact to the last bit".
Measured on `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]`: `frechet()` returns
`9.999999999999995`, i.e. the true `10.0` minus 3 ULP. The predicate accepts `10.0` and
rejects `8.94427190999916`, the value the pre-rc.6 kernel returned for this pair (below
the provable lower bound of `10.0`); `d_cont <= d_discrete` holds here
(`9.999999999999995 <= 11.180339887498949`).

**The predicate is a public, independent certificate.** You can check any distance value
without recomputing it:

```python
import math
import numpy as np
import traj_dist_rs as m

t1 = [[0.0, 0.0], [10.0, 0.0]]
t2 = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]

d = m.frechet(t1, t2)
assert m.is_frechet_distance_at_most(t1, t2, d)                      # self-certifying
assert m.is_frechet_distance_at_most(t1, t2, float(np.nextafter(d, math.inf)))
```

One deliberate edge, which you have to know before writing tests around it: the predicate is
the exact procedure plus a rounding envelope around critical values, and the bisection never
tests its own lower seed, so the returned distance is the smallest double the predicate
accepted **during the bisection**, not a threshold after which every larger value behaves
differently. In particular the predicate **may also accept a value 1 ULP below the returned
distance**. Measured on 200 random pairs of 4- and 5-point curves:
`is_frechet_distance_at_most(t1, t2, nextafter(d, -inf))` was `True` for 90 of them, and in
every one of those 90 that value equalled the endpoint leash `max(d(t1[0], t2[0]),
d(t1[-1], t2[-1]))`, the untested lower seed; a value 2 ULP below was still accepted in 5 of
400 pairs, i.e. inside the predicate's rounding envelope. Treat "1 ULP below must be
rejected" as not part of the contract; treat "meaningfully below must be rejected" (say,
`d * (1 - 1e-9)`) as the test.

**Precision envelope.** All predicate arithmetic is scale-normalised, so finite
coordinates up to about `1e150` and `eps` up to about `1e154` are resolved exactly. Beyond
about `1.34e154`, `eps * eps` overflows and the predicate degrades to always-accept. A
one-point curve is measured exactly, as the farthest distance from the point to the other
curve. Degenerate inputs follow the [contract](#the-degenerate-input-contract) above: the
`f64::MAX` sentinel for an empty curve, `NaN` for a NaN coordinate, `Infinity` for infinite
coordinates that admit no finite traversal.

**Why not enumerate critical values.** The exact optimum is a critical value of the link
function, but the critical-value families include *two-link equilibria* that no
vertex/edge element distance produces, so no cheap candidate list can contain the answer.
The vendored fixtures `fr_rand_12` (true value `10.732262478579123893`) and `fr_rand_13`
(`12.236395180270713134`) are exactly of this kind; the frog/refinement oracle
`frechetlib` overshoots both by about `4e-5` / `8e-5` because it realises those events only
in the limit. Bisection of an exact predicate is what scales here.

**Cost.** This is deliberately an exact-first kernel: about 50 predicate calls, each an
`O(n*m)` sweep. It is by a wide margin the most expensive measure in the library. On a
pair of random 100-point trajectories in this project's development environment, `frechet()`
measured about 28 ms against 0.11 ms for `discret_frechet()`, 0.47 ms for `sspd()` and
0.06 ms for `dtw()`. [Performance](performance.md) leaves continuous Fréchet out of the
speedup tables for a different reason: the traj-dist kernel computes a different quantity,
so its runtime is not comparable. Budget for the exact kernel, not for the old numbers.

## Numerical notes

- **The clamp fixes `NaN`, and what remains near the antipode is centimetre-scale, not
  large.** The kernel computes `a = sin^2(dlat/2) + cos(lat1)*cos(lat2)*sin^2(dlon/2)` and then
  `d = R * 2 * atan2(sqrt(a), sqrt(1 - a))`. As `a` approaches `1` (the antipode), an absolute
  error `e` in `a` moves the distance by about `R * e / sqrt(1 - a)`: the square root amplifies
  rounding, and once `1 - a` falls below what the argument can represent the answer saturates at
  `pi * R`. Measured against a closed form for the same geometry (`lat2 = -lat1`,
  `delta-lon = 180 - eps`, so `d = R * (pi - 2*asin(cos(phi) * sin(eps/2)))`, which has no
  cancellation because its `asin` argument is small):

  | `|lat|` | `delta-lon` | this library | closed form | absolute error |
  |---|---|---|---|---|
  | `87.5` | exactly `180` | `20037508.342789244` | `pi * R` exactly | `0` |
  | `87.5` | `180 - 1e-4` | `20037507.8771821596` | `20037507.8572204411` | `2.0e-2` m |
  | `89.9` | `180 - 1e-4` | `20037508.3427892439` | `20037508.3233603351` | `1.9e-2` m |
  | `89.99999` | `180 - 1e-6` | `20037508.3427892439` | `20037508.3427892216` | `2.2e-8` m |

  Worst observed over the probes: **2 cm** (`1e-9` relative) - the plateau reached by a pair whose
  true distance is within a few centimetres of the half circumference. traj-dist carries the same
  formula without the clamp, so the same pair returns `NaN` there instead. If you need
  sub-centimetre accuracy near the antipode, use a proper geodesic formula (Vincenty or Karney):
  a great-circle distance on a sphere is the wrong model for that, clamp or not.

- **The euclidean point-to-segment kernel snaps the closest point to a segment start inside a thin
  band, and so does traj-dist.** The interior branch is taken for `1e-5 < t < 1.0`; a point whose
  projection lands within the first one hundred-thousandth of a segment is scored as its distance to
  that segment's *start*, not as the perpendicular distance. Measured with a point placed exactly on
  a 1000 km segment at along-track offset `a` = 5 m, using the construction in [Checking your own
  assumptions](#checking-your-own-assumptions) so that the reading is the kernel's own answer for
  that point:

  | perpendicular offset | kernel's answer | true | error | predicted `hypot(p, a) - p` |
  |---|---|---|---|---|
  | 0 m | 5 m | 0 m | 5 m | 5 m |
  | 1 m | 5.099 m | 1 m | 4.099 m | 4.099 m |
  | 1 km | 1000.0125 m | 1000 m | 0.0125 m | 0.0125 m |

  The answer is the distance to the start endpoint, so the error is bounded by the
  along-track offset (`<= 1e-5 * segment_length`) and decays as `a*a / (2p)` once the
  perpendicular offset is no longer small: centimetres on GPS-scale legs, up to 10 m on a
  1000 km leg. It reaches `sspd` and `hausdorff` in euclidean; `edwp` uses a separate
  projection with a plain `t < 0 || t > 1` clamp and has no band (its spherical branch likewise clamps with no band). The baseline has the same
  band, so this is not a cross-library difference, except exactly at `t == 1e-5` where this
  library snaps and traj-dist does not. Changing the band would move every SSPD and Hausdorff
  number, so it is kept.
- **Along-track spherical projection is the weak link of the spherical kernels.** The
  endpoint-versus-interior test for a perpendicular foot uses
  `acos(cos(d13/R) / cos(crt/R))`, which suffers catastrophic cancellation on metre-scale
  segments: the derived `d1p` / `d2p` can carry close to 100% relative error there. It is
  only ever used in a `> d12` comparison, and the audit observed no branch flips across
  its samples, so the practical exposure is limited to cases whose foot lands almost
  exactly on a segment endpoint. traj-dist has the identical formula, so this does not
  create a cross-library difference. `R = 6378137.0` m is used by both. The spherical EDwP
  branch (1.1.0) projects through this same along-track formula, with the same limited
  exposure; its foot-point coordinates themselves are computed with the standard
  destination-point formula and agree with a planar projection to sub-micrometre on
  sub-kilometre segments.
- **Spherical directed Hausdorff direction in the baseline is reversed.** traj-dist's
  `_g_directed_hausdorff` documents "from t1 to t2" but computes `h(t2 -> t1)` (its
  euclidean namesake has the opposite direction). This library mirrors the baseline in a
  private function and labels the direction in a source comment. The public symmetric
  `hausdorff()` takes the max of both directions, so it is unaffected: all 1225 baseline
  sample pairs agree. There is no public directed-Hausdorff entry point.
- **Continuous Fréchet precision.** See [The continuous Frechet kernel](#the-continuous-frechet-kernel)
  above: the result is within a few ULP of the true value on either side, the decision
  predicate is public and self-certifying, and 1-ULP-below acceptance is expected
  behaviour rather than a defect.
- **`pdist` assumes symmetry.** All supported measures are symmetric, so this is safe
  today; a hypothetical asymmetric measure would need `cdist`.

## Checking your own assumptions

The snippet below pins every part of the contract above. If a future release changes one
of them, this stops being true and the [CHANGELOG](https://github.com/Davidham3/traj-dist-rs/blob/main/CHANGELOG.md)
should say so.

```python
import math
import numpy as np
import traj_dist_rs

F64_MAX = float(np.finfo(np.float64).max)
T = [[1.0, 2.0], [3.0, 4.0]]
EMPTY: list[list[float]] = []
ONE = [[1.0, 2.0]]

# NaN dominates, everywhere.
nan_traj = [[float("nan"), 1.0], [3.0, 4.0]]
assert math.isnan(traj_dist_rs.dtw(nan_traj, T, "euclidean").distance)
assert math.isnan(traj_dist_rs.sspd(nan_traj, T, "spherical"))

# Infinite coordinate -> Infinity, not the sentinel.
inf_traj = [[float("inf"), 1.0], [3.0, 4.0]]
assert math.isinf(traj_dist_rs.hausdorff(inf_traj, T, "euclidean"))

# Empty side -> sentinel, except the [0, 1]-normalised family.
assert traj_dist_rs.dtw(T, EMPTY, "euclidean").distance == F64_MAX
assert traj_dist_rs.sspd(T, EMPTY, "euclidean") == F64_MAX
assert traj_dist_rs.hausdorff(T, EMPTY, "euclidean") == F64_MAX
assert traj_dist_rs.lcss(T, EMPTY, "euclidean", 1.0).distance == 1.0
assert traj_dist_rs.edr(T, EMPTY, "euclidean", 1.0).distance == 1.0

# Segment-based measures need a segment on both sides.
assert traj_dist_rs.sspd(ONE, T, "euclidean") == F64_MAX
assert traj_dist_rs.edwp(ONE, T).distance == F64_MAX

# Identical trajectories are exactly 0 for every algorithm, on the overflow-hardened
# paths and at absurd scale. `sspd`/`hausdorff` need the 1.0.0-rc.7 endpoint guard for
# this: a probe point that coincides bit-for-bit with a segment endpoint scores exactly 0,
# so `== 0.0` IS a valid identity test for them too.
skew = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
assert traj_dist_rs.sspd(skew, skew, "euclidean") == 0.0
assert traj_dist_rs.hausdorff(skew, skew, "euclidean") == 0.0
assert traj_dist_rs.sspd(skew, skew, "spherical") == 0.0
big = [[0.0, 0.0], [1e200, 0.0], [1e200, 1e200]]
assert traj_dist_rs.sspd(big, big, "euclidean") == 0.0
assert traj_dist_rs.frechet(big, big) == 0.0

# The euclidean kernel snaps the closest point to a segment's start inside a thin
# band (t <= 1e-5), an approximation inherited from traj-dist. Here a point sits
# exactly ON a 1000 km segment, 5 m from its start, and is scored as 5 m away.
on_path = [[0.0, 0.0], [1e6, 0.0], [5.0, 0.0], [5.0, 0.0]]
segment = [[0.0, 0.0], [1e6, 0.0]]
assert traj_dist_rs.sspd(on_path, segment, "euclidean") == 5.0 / 4  # (0+0+5+5)/4, then averaged with the 0 the other direction gives
# Move past the band (1e-5 * 1e6 m = 10 m) and the same query returns the true 0:
past_band = [[0.0, 0.0], [1e6, 0.0], [10.001, 0.0], [10.001, 0.0]]
assert traj_dist_rs.sspd(past_band, segment, "euclidean") == 0.0
```

### Exact zero for identical inputs

Measured on 400 random trajectories (2-6 points, coordinates uniform in ±10 scaled by
`1e-8`, `1`, `1e8` or `1e155`), each compared against itself.

**Every algorithm returns exactly `0`: 400/400**, at every one of those scales and in both
distance types. The `1e155` and larger scales are where this is non-trivial: `dx*dx + dy*dy`
overflows there, so the answer depends on the overflow-hardened `hypot` paths (the segment
kernel) and on the exact-zero DP paths (the other algorithms). traj-dist has no such hardening
and leaks its `9e+100` sentinel or a garbage magnitude at those scales.

`sspd` and `hausdorff` got their exactness in **1.0.0-rc.7**, from a guard in the euclidean
point-to-segment kernel: a point that coincides bit-for-bit with one of the segment's
endpoints returns `0` before any arithmetic. Without it, the projection parameter
`dot / (seg_len * seg_len)` rounds to `1.0 - 1 ulp` for the segment's own end vertex often
enough to take the interior branch, whose perpendicular residual is `~1e-15` of the
coordinate scale - so identical trajectories came back **96/400 non-zero** (`1.8e-15` worst
for `sspd`, `5.6e-15` for `hausdorff`), reading out as `~1e140` at scale `1e155`.

- **`== 0.0` is now a valid identity test for every measure.** It was not before rc.7.
- **The guard is bit-equality, not proximity**, so it does not soften anything else: an
  on-path point that is not a vertex still gets the [snap band](#numerical-notes), and
  because `NaN != NaN` the "NaN dominates" policy cannot route through it.
- **This widens the deliberate divergence from traj-dist, in one direction.** On the same
  corpus (`400` trajectories x `2` measures = `800` measurements) the split is now `328`
  cells where both return `0` and `472` where only this library returns `0` (the baseline
  keeps its residual); before rc.7 that second class was `280`, with `148` cells agreeing
  bit-for-bit on a non-zero value. No cell went the other way, before or after.
- **Nothing else moves.** The change is unreachable unless a probe point is bit-identical to
  a segment endpoint: a 312-cell golden baseline (52 trajectory pairs x 3 algorithms x 2
  distance types) came back 310/312 identical, the 2 exceptions being exactly the euclidean
  `sspd` / `hausdorff` cells of the one identical pair in the corpus. 600 non-identical pairs
  (2.2M segment evaluations, including pairs sharing exact vertices) stayed bit-identical.

## See also

- [Algorithm Coverage](algorithm_coverage.md): distance types, hyperparameters, return
  shapes, the SOWD port and its deliberate divergences from traj-dist.
- [Performance](performance.md).
- The Python and Rust user guides for intended usage.
