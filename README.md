# traj-dist-rs

[![PyPI](https://img.shields.io/pypi/v/traj-dist-rs)](https://pypi.org/project/traj-dist-rs/)
[![crates.io](https://img.shields.io/crates/v/traj-dist-rs)](https://crates.io/crates/traj-dist-rs)
[![Documentation](https://img.shields.io/badge/docs-traj--dist--rs-blue)](https://davidham3.github.io/traj-dist-rs/)

Compute distances between 2D trajectories in Rust or Python. Choose a [measure](mk_docs/docs/algorithm_coverage.md) for alignment, shape similarity, or grid coverage. Compute one distance, request a dynamic-programming table, or run a batch. The core does not infer a coordinate reference system or transform coordinates.

These examples target the **2.0 API**. Until 2.0 is published, use a 2.0 checkout and [install from source](mk_docs/docs/installation.md#from-source). See [upgrading from traj-dist-rs 1.x](mk_docs/docs/migrating_from_1_x.md) or [switching from Python/Cython traj-dist](mk_docs/docs/migrating_from_traj_dist.md).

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

## Further reading

- [Input contract and numerical limitations](mk_docs/docs/known_limitations.md)
- [Architecture and feature flags](mk_docs/docs/architecture.md)
- 2.0 benchmarks: [external comparison](mk_docs/docs/performance.md), [Scratch row-loop benchmark](mk_docs/docs/scratch_benchmark.md), and [reproduction guide](mk_docs/docs/benchmark_guide.md). See the reports for measured scope, comparability caveats and provenance.
- [Changelog](CHANGELOG.md) · [MIT license](LICENSE)

For local development, install the dev, test and docs dependencies with `uv sync --dev --extra test --extra docs --no-install-project`, then run `bash scripts/pre_build.sh`.
