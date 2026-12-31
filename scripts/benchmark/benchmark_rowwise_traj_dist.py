#!/usr/bin/env python3
"""Measure aligned, single-pair loops in the sibling traj-dist Python environment."""

import argparse
import json
import os
import shlex
import sys
from functools import partial
from pathlib import Path
from time import gmtime, perf_counter_ns, strftime, time_ns

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_provenance import (
    _sha256_file,
    collect_traj_dist_provenance,
    write_provenance,
)
from generate_rowwise_baseline import (
    BASELINE,
    BASELINE_METADATA,
    RUN_ID_ENV,
    run_context,
)

# 2.0's kernel mapping, restricted to comparable cells. Keep Python 3.8 support
# here and in generate_rowwise_baseline.py for the sibling project's venv.
CASES = (
    ("dtw", "euclidean"),
    ("dtw", "spherical"),
    ("discrete_frechet", "euclidean"),
)
DEFAULT_WARMUPS = 2
DEFAULT_RUNS = 5
CAPTURE_FORMAT = "rowwise_external_v2"


def benchmark_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    return parser


def parse_benchmark_args(parser):
    args = parser.parse_args()
    args.started_ns = time_ns()
    if args.warmups < 1 or args.runs < 1:
        parser.error("--warmups and --runs must be positive")
    return args


def read_json(run_dir, filename):
    return json.loads((run_dir / filename).read_text(encoding="utf-8"))


def read_inputs(run_dir):
    baseline = run_dir / BASELINE
    meta = read_json(run_dir, BASELINE_METADATA)
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id or any(
        meta.get(key) != value for key, value in run_context(run_id).items()
    ):
        raise ValueError(
            "Baseline run ID, hostname or conditions do not match this invocation; use run_rowwise_benchmark.sh"
        )
    if _sha256_file(baseline) != meta["baseline_sha256"]:
        raise ValueError(f"Baseline checksum mismatch: {baseline}")
    columns = pq.read_table(baseline, columns=["traj1", "traj2"])
    if columns.num_rows != meta["rows"]:
        raise ValueError(f"Baseline row count mismatch: {baseline}")
    return [
        [np.ascontiguousarray(track, dtype=np.float64) for track in column.to_pylist()]
        for column in columns.itercolumns()
    ], meta


def single_pair_loop(kernel, left, right, *, returns_dp=False):
    if returns_dp:
        values = (kernel(a, b).distance for a, b in zip(left, right))
    else:
        values = (kernel(a, b) for a, b in zip(left, right))
    return np.fromiter(values, dtype=np.float64, count=len(left))


def time_cases(args, jobs):
    # Warm every method once per pass. Rotate the first job between repetitions
    # to avoid always giving one method the same place in the timing order.
    tasks = list(jobs.values())
    samples = [[] for _ in tasks]
    for iteration in range(args.warmups + args.runs):
        for offset in range(len(tasks)):
            idx = (iteration + offset) % len(tasks)
            start = perf_counter_ns()
            result = tasks[idx]()
            elapsed = perf_counter_ns() - start
            del result  # Exclude disposal of the returned array for every method.
            if iteration >= args.warmups:
                samples[idx].append(elapsed)
    return [
        {
            "algorithm": algo,
            "distance_type": distance,
            "method": method,
            "chunk": chunk,
            "samples_ns": measured,
        }
        for (algo, distance, method, chunk), measured in zip(jobs, samples)
    ]


def utc_timestamp(epoch_ns):
    return strftime("%Y-%m-%dT%H:%M:%SZ", gmtime(epoch_ns // 1_000_000_000))


def save_measurements(args, name, meta, provenance, results, parity=None):
    finished_ns = time_ns()
    path = write_provenance(
        args.run_dir,
        f"{name}.json",
        {
            "format": CAPTURE_FORMAT,
            "run_id": meta["run_id"],
            "source_sha256": meta["source_sha256"],
            "baseline_sha256": meta["baseline_sha256"],
            "started_ns": args.started_ns,
            "finished_ns": finished_ns,
            "rows": meta["rows"],
            "runs": args.runs,
            "warmups": args.warmups,
            "provenance": {
                **provenance,
                "run_id": meta["run_id"],
                "timestamp_utc": utc_timestamp(args.started_ns),
            },
            "results": results,
            "parity": parity,
        },
    )
    print(f"Recorded {len(results)} configurations in {path}", flush=True)


def chunks(rows):
    return (None, 1, min(32, max(2, rows // 4)), rows)


def command_provenance():
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "pyarrow_version": pa.__version__,
        "thread_env": {
            name: os.environ.get(name)
            for name in (
                "RAYON_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }


def upstream_kernels(implementation):
    if implementation == "cython":
        import traj_dist.distance as td

        return td.c_e_dtw, td.c_g_dtw, td.c_discret_frechet
    from traj_dist.pydist.discret_frechet import discret_frechet
    from traj_dist.pydist.dtw import e_dtw, s_dtw

    return e_dtw, s_dtw, discret_frechet


def main():
    parser = benchmark_parser(__doc__)
    parser.add_argument("--implementation", choices=("cython", "python"), required=True)
    args = parse_benchmark_args(parser)
    (left, right), meta = read_inputs(args.run_dir)
    kernels = upstream_kernels(args.implementation)
    jobs = {
        (*case, "scalar_loop", None): partial(single_pair_loop, kernel, left, right)
        for case, kernel in zip(CASES, kernels)
    }
    # Hash the actual modules used, not just the source checkout (the upstream
    # venv may contain a previously installed Cython build or Python module).
    modules = {
        kernel.__module__: Path(sys.modules[kernel.__module__].__file__)
        for kernel in kernels
    }
    provenance = collect_traj_dist_provenance(
        args.implementation,
        "rowwise_external",
        {
            **command_provenance(),
            "kernel_modules": {
                name: {"file": str(path), "sha256": _sha256_file(path)}
                for name, path in modules.items()
            },
        },
    )
    for key, call in jobs.items():
        if not np.isfinite(call()).all():
            raise ValueError(
                f"Upstream {args.implementation} produced non-finite results for {key}"
            )
    save_measurements(
        args, args.implementation, meta, provenance, time_cases(args, jobs)
    )


if __name__ == "__main__":
    main()
