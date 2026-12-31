# traj-dist-rs

[![PyPI](https://img.shields.io/pypi/v/traj-dist-rs)](https://pypi.org/project/traj-dist-rs/)
[![crates.io](https://img.shields.io/crates/v/traj-dist-rs)](https://crates.io/crates/traj-dist-rs)
[![Documentation](https://img.shields.io/badge/docs-traj--dist--rs-blue)](https://davidham3.github.io/traj-dist-rs/)

Compute distances between 2D trajectories in Rust or Python. Choose a [measure](mk_docs/docs/algorithm_coverage.md) for alignment, shape similarity, or grid coverage. Compute one distance, request a dynamic-programming table, or run a batch. The core does not infer a coordinate reference system or transform coordinates.

These examples target the **2.1 API**. If 2.1 is not yet available from your package registry, use a 2.1 checkout and [install from source](mk_docs/docs/installation.md#from-source). See [upgrading from traj-dist-rs 1.x](mk_docs/docs/migrating_from_1_x.md) or [switching from Python/Cython traj-dist](mk_docs/docs/migrating_from_traj_dist.md).

## Python

```bash
pip install traj-dist-rs
```

```python
import numpy as np
import traj_dist_rs as td

first = np.array([[0.0, 0.0], [1.0, 1.0]])
second = [[0.0, 1.0], [1.0, 2.0]]

assert td.sspd(first, second, distance_type="euclidean") > 0
result = td.dtw(first, second, distance_type="euclidean", use_full_matrix=True)
assert result.distance == 2.0
assert result.matrix is not None

metric = td.Metric.dtw(distance_type="euclidean")
assert td.pdist([first, second], metric, parallel=False).tolist() == [2.0]

try:
    td.dtw([], second, distance_type="euclidean")
except td.TrajDistError:  # a ValueError subclass
    pass
else:
    raise AssertionError("empty trajectory accepted")
```

Use `distance_type="spherical"` for `[longitude, latitude]` in degrees when the measure supports both models. Only single-model operations and precomputed-cost operations omit the selector. See the [Python guide](mk_docs/docs/usage_for_python.ipynb) and [installation guide](mk_docs/docs/installation.md) for platform and input details.

## Rust

```bash
cargo add traj-dist-rs
```

```rust
use traj_dist_rs::{pdist, BatchOptions, DistanceAlgorithm, DistanceType, Metric, Scratch, SoACoords};

fn main() -> Result<(), traj_dist_rs::TrajDistError> {
    let first = [[0.0, 0.0], [1.0, 1.0]];
    let second = [[0.0, 1.0], [1.0, 2.0]];
    let x = [0.0, 1.0];
    let y = [1.0, 2.0];
    let borrowed = SoACoords::new(&x, &y);

    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean)?;
    let mut scratch = Scratch::new();
    assert_eq!(metric.distance_with_scratch(&mut scratch, &first, &borrowed)?, 2.0);
    assert_eq!(pdist(&[first, second], &metric, BatchOptions::default())?, vec![2.0]);
    Ok(())
}
```

The default Rust build has no optional features. Opt into `parallel`, `progress`, or `serialize` as needed. See the [Rust guide](mk_docs/docs/usage_for_rust.ipynb) and [API reference on docs.rs](https://docs.rs/traj-dist-rs/).

## Aligned batches with `rowwise`

Use `rowwise` to compute just `(a[i], b[i])` for each row, in input order. Both
collections must have the same nonzero length. There is no broadcasting, no
null output, and no `on_row_error` option. Python returns a `float64` NumPy array
of shape `(n,)`; Rust returns a `Vec<f64>` of length `n` on success.

```python
import numpy as np
import traj_dist_rs as td

first = [np.array([[0.0, 0.0], [1.0, 1.0]]), [[2.0, 2.0], [3.0, 3.0]]]
second = [[[0.0, 1.0], [1.0, 2.0]], first[1]]
metric = td.Metric.dtw(distance_type="euclidean")
distances = td.rowwise(first, second, metric, parallel=True, chunk_size=1)
assert distances.shape == (2,) and distances.dtype == np.float64
assert distances.tolist() == [2.0, 0.0]
```

The [Python example](examples/python/rowwise.py) also catches a conversion error.
The [Rust example](examples/rowwise.rs) shows `RowwiseOptions` and matches a
`TrajDistError::RowwiseFailure` by row and side.

- **Inputs and precedence.** Python checks call options, collects each finite outer
  iterable once, and checks collection sizes before converting trajectories. Each
  trajectory must be a Python list of XY point sequences (copied) or a native-endian,
  aligned, C-contiguous `float64` NumPy array of shape `(L, 2)` (borrowed without
  copying). Type annotations use nested `Sequence` types as a documented
  approximation so lists of tuples type-check; an outer tuple is not accepted as
  a single trajectory at runtime. Conversion and validation are interleaved in row order: `a[0]`,
  `b[0]`, `a[1]`, `b[1]`, and so on, before pair-level checks and computation.
  Do not pass the same one-shot generator as both inputs. The outer iterables are materialized as object references before row conversion; yielded trajectories and their point objects must remain stable until the call returns. A generator that reuses a mutable buffer must yield independent snapshots.
- **Errors.** `RowwiseError` subclasses `TrajDistError` and has read-only `row`
  (zero-based), `side` (`"first"`, `"second"`, or `"pair"`), and `category`
  properties. Python conversion/borrow errors have category `"conversion"` and
  chain the original exception as `__cause__`. Rust `InvalidTrajectory`,
  `InvalidParams`, `InvalidMatrix`/`InvalidMatrixCell`, `DataConversionError`, and
  `NonFiniteResult` map to `"invalid_trajectory"`, `"invalid_params"`,
  `"invalid_matrix"`, `"data_conversion"`, and `"non_finite_result"`, respectively.
  Other Rust errors map to `"other"`. Batch-wide failures such as unequal
  lengths raise plain `TrajDistError`; argument type errors and exceptions from
  outer iterators are not wrapped as row errors. `MemoryError` and control-flow
  `BaseException` subclasses such as `KeyboardInterrupt`, `SystemExit` and
  `GeneratorExit` raised during coordinate conversion propagate unchanged instead
  of being wrapped in `RowwiseError`. Parallel compute may report
  any observed failure, and no partial result is returned.
- **Chunking.** Python defaults to `parallel=True`, `show_progress=False`, and
  `chunk_size=None`. Automatic parallel sizing uses
  `ceil(n / (4 * max(1, threads)))`, clamped to `[1, 128]`, with `threads` from
  the active Rayon pool (the multiplication saturates in Rust). An explicit
  `chunk_size` is a maximum number of rows per chunk, not a thread count or a
  task count; it is capped at `n`. It must be a positive Python `int` fitting
  Rust's `usize`; zero, negative, and out-of-range integers raise `TrajDistError`,
  while `bool` and other non-`int` values raise `TypeError`. Serial execution
  validates the option but does not use it.
- **Borrowed arrays.** Native computation releases the GIL on GIL-enabled
  Python. On both regular and free-threaded builds, keep borrowed array data and
  metadata unchanged for the entire call, including through aliases: do not
  write, resize, or reshape them in place. Concurrent read-only use is supported.
- **SOWD.** `Metric.sowd(precision=7, *, lattice_scope="auto")` accepts
  `"auto"`, `"shared"`, or `"per_pair"` (Rust: `Metric::sowd` with
  `SowdLatticeScope`). In `rowwise`, `"auto"` and `"shared"` use one lattice
  across both collections. `"per_pair"` uses each pair's own lattice, matching
  scalar SOWD semantics; scores may differ from shared-lattice scores. Splitting
  a batch across calls can change shared scores; changing `chunk_size` within a
  call cannot. The scope API may be revisited in 3.0; GeoPolars SOWD is not
  currently supported.

## Further reading

- [Input contract and numerical limitations](mk_docs/docs/known_limitations.md)
- [Architecture and feature flags](mk_docs/docs/architecture.md)
- 2.0 benchmarks: [external comparison](mk_docs/docs/performance.md), [Scratch row-loop benchmark](mk_docs/docs/scratch_benchmark.md), and [reproduction guide](mk_docs/docs/benchmark_guide.md). See the reports for measured scope, comparability caveats and provenance.
- [Changelog](CHANGELOG.md) · [MIT license](LICENSE)

For local development, install the dev, test and docs dependencies with `uv sync --dev --extra test --extra docs --no-install-project`, then run `bash scripts/pre_build.sh`.
