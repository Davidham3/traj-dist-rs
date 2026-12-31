#!/usr/bin/env python3
"""Benchmark the installed candidate's Python scalar loop and rowwise API."""

import subprocess
import sys
from functools import partial

import numpy as np
import traj_dist_rs as td
from benchmark_provenance import collect_rust_provenance
from benchmark_rowwise_traj_dist import (
    CASES,
    benchmark_parser,
    chunks,
    command_provenance,
    parse_benchmark_args,
    read_inputs,
    save_measurements,
    single_pair_loop,
    time_cases,
)


def require_parallel():
    # Python does not export Rust's PARALLEL_ENABLED constant. Observe the
    # binding's actual behavior for a tiny call, outside the measured process.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import traj_dist_rs as td
tracks = [[[0., 0.], [1., 1.]]]
td.rowwise(tracks, tracks, td.Metric.dtw(distance_type='euclidean'), parallel=True)
""",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if "without the `parallel` feature" in probe.stderr:
        raise RuntimeError(
            "The installed traj-dist-rs extension has no parallel support"
        )


def main():
    args = parse_benchmark_args(benchmark_parser(__doc__))
    require_parallel()
    (left, right), meta = read_inputs(args.run_dir)
    jobs = {}
    for algo, distance in CASES:
        kernel = partial(getattr(td, algo), distance_type=distance)
        scalar = partial(single_pair_loop, kernel, left, right, returns_dp=True)
        jobs[(algo, distance, "scalar_loop", None)] = scalar
        expected = scalar()
        if not np.isfinite(expected).all():
            raise ValueError(f"Non-finite scalar results for {algo}/{distance}")
        metric = getattr(td.Metric, algo)(distance_type=distance)
        for parallel in (False, True):
            method = "rowwise_parallel" if parallel else "rowwise_serial"
            for chunk in chunks(meta["rows"]):
                call = partial(
                    td.rowwise, left, right, metric, parallel=parallel, chunk_size=chunk
                )
                key = (algo, distance, method, chunk)
                actual = call()
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise ValueError(f"Unexpected output shape/dtype for {key}")
                np.testing.assert_array_equal(
                    actual.view(np.uint64), expected.view(np.uint64), err_msg=str(key)
                )
                jobs[key] = call
    print(
        "Candidate precheck passed: all rowwise results match the scalar loop bitwise",
        flush=True,
    )
    provenance = collect_rust_provenance("rowwise_external", command_provenance())
    if not provenance["extension_sha256"]:
        raise ValueError("Could not identify the loaded traj-dist-rs extension")
    save_measurements(
        args, "rust", meta, provenance, time_cases(args, jobs), parity="bitwise"
    )


if __name__ == "__main__":
    main()
