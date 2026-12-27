#!/usr/bin/env python
"""Generate inclusive LCSS at eps=0 from legacy sampled coordinates.

The legacy strict predicate never matches at zero. For these planar samples,
matching at zero is exact coordinate equality. Compute the longest chain of
matching indices (Hunt–Szymanski), independently of the production DP.
Update that one metadata row to select the new fixture after it is written.
"""

import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def zero_lcss(a, b):
    positions = defaultdict(list)
    for j, point in enumerate(b):
        positions[tuple(point)].append(j)
    tails = []
    for point in a:
        for j in reversed(positions[tuple(point)]):
            k = bisect_left(tails, j)
            if k == len(tails):
                tails.append(j)
            else:
                tails[k] = j
    return 1.0 - len(tails) / min(len(a), len(b))


def main():
    data = Path(__file__).resolve().parents[1] / "py_tests" / "data"
    source = data / "cython_samples/lcss_euclidean_eps_0.0.parquet"
    reference = "paper_samples/lcss_inclusive_euclidean_eps_0.0.parquet"
    out = data / reference
    metainfo = data / "metainfo" / "lcss.jsonl"
    lines = metainfo.read_text().splitlines(keepends=True)
    matches = []
    for i, line in enumerate(lines):
        if line.strip():
            row = json.loads(line)
            if (row["algorithm"], row["type_d"], row["eps"]) == (
                "lcss",
                "euclidean",
                0,
            ):
                matches.append((i, row))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one planar zero-eps LCSS row in {metainfo}")

    table = pq.read_table(source, columns=["traj1", "traj2"])
    distances = [zero_lcss(row["traj1"], row["traj2"]) for row in table.to_pylist()]
    out.parent.mkdir(exist_ok=True)
    pq.write_table(table.append_column("distance", pa.array(distances)), out)

    i, row = matches[0]
    row.update(sample_file=reference, implemented_by="reference")
    lines[i] = json.dumps(row, separators=(",", ":")) + "\n"
    metainfo.write_text("".join(lines))


if __name__ == "__main__":
    main()
