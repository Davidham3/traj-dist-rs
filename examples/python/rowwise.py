"""Compute aligned trajectory distances and inspect a conversion failure.

Run with `.venv/bin/python examples/python/rowwise.py`. The two aligned
pairs produce `[2.0, 0.0]`; the malformed trajectory fails at row 1.
"""

import numpy as np
import traj_dist_rs as td


def main():
    first = [np.array([[0.0, 0.0], [1.0, 1.0]]), [[2.0, 2.0], [3.0, 3.0]]]
    second = [[[0.0, 1.0], [1.0, 2.0]], first[1]]
    metric = td.Metric.dtw(distance_type="euclidean")
    distances = td.rowwise(first, second, metric, parallel=True, chunk_size=1)
    assert distances.shape == (2,) and distances.dtype == np.float64
    assert distances.tolist() == [2.0, 0.0]
    print(f"Distances: {distances.tolist()}")

    invalid_second = [second[0], np.zeros((2, 2), dtype=np.float32)]
    try:
        td.rowwise(first, invalid_second, metric)
    except td.RowwiseError as exc:
        assert (exc.row, exc.side, exc.category) == (1, "second", "conversion")
        assert exc.__cause__ is not None
        print(f"Row {exc.row}, {exc.side} input: {exc.__cause__}")
    else:
        raise AssertionError("float32 trajectory accepted")


if __name__ == "__main__":
    main()
