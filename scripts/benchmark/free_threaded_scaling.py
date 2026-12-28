#!/usr/bin/env python3
"""Thread-scaling measurement behind the free-threading section of the docs.

`mk_docs/docs/known_limitations.md` ("Free-threaded Python") claims that the speed-up on a
free-threaded CPython build comes from the `gil_used = false` declaration rather than from
the interpreter or the Rust code. This script is how that claim is produced and re-checked;
it is not part of the release benchmark (`run_benchmark.sh`) because it measures
*scaling across worker counts*, not one implementation against another, and it has to be run
under several interpreters to say anything at all.

What it does: runs the same fixed number of identical tasks on 1, 2, 4 and 8
threads and reports the best wall clock of each. The job count is deliberately
independent of the worker count - a common way to "measure" a speedup that is
really just extra work.

Four shapes, chosen to separate the mechanisms:

* `dtw` on 400 x 400 points: one call costs milliseconds, so interpreter overhead
  is not what is being timed.
* `sspd` on 20 x 22 points: one call is microseconds, i.e. the regime the release
  benchmark lives in. If per-call overhead dominated, this is where a
  free-threaded build would lose.
* a pure-Python loop: the control. If this does not scale either, the machine or
  the interpreter is the problem and nothing below can be believed.
* `pdist(parallel=True)`: already releases the GIL and hands work to Rayon, so it
  should be flat everywhere. If the extension *does* scale here, the measurement
  is wrong.

Run it once per interpreter, on the same machine and the same build:

    # GIL build (the baseline a normal user has)
    python scripts/benchmark/free_threaded_scaling.py

    # free-threaded build, as it ships: `gil_used = false` keeps the GIL off, so the
    # default policy is already the interesting one
    /path/to/3.14t/bin/python scripts/benchmark/free_threaded_scaling.py

The docs table also has a column for the same interpreter *without* that declaration. It
cannot be reproduced from this tree: build from the commit before the declaration landed,
or set ``PYTHON_GIL=0`` on a wheel built from it. Setting that variable on the shipped
wheel changes nothing, because the GIL is already off.

The header records which of those three you are looking at, so the rows can be
pasted into a table without guesswork.
"""

import argparse
import concurrent.futures
import os
import platform
import sys
import sysconfig
import time

import numpy as np
import traj_dist_rs

ROUNDS = 5
JOBS = 8
WORKER_COUNTS = (1, 2, 4, 8)


def make_traj(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-180.0, 180.0, size=(n, 2))


def scaling(factory, jobs: int, rounds: int) -> dict:
    """Best wall clock per worker count for `jobs` tasks built by `factory`."""
    out = {}
    for workers in WORKER_COUNTS:
        best = float("inf")
        for round_index in range(rounds):
            closures = [factory(round_index * 1000 + i) for i in range(jobs)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                start = time.perf_counter()
                futures = [pool.submit(closure) for closure in closures]
                concurrent.futures.wait(futures)
                for future in futures:
                    future.result()
                best = min(best, time.perf_counter() - start)
        out[workers] = best
    return out


def report(title: str, factory, jobs: int, rounds: int):
    timings = scaling(factory, jobs, rounds)
    base = timings[1]
    cells = " | ".join(f"{w}T {t:7.3f}s ({base / t:4.2f}x)" for w, t in timings.items())
    print(f"{title:40} jobs={jobs:2d}  {cells}")


def describe_interpreter():
    print("=" * 78)
    print("interpreter   :", " ".join(sys.version.split()[:3]))
    print("executable    :", sys.executable)
    print("Py_GIL_DISABLED :", sysconfig.get_config_var("Py_GIL_DISABLED"))
    print("PYTHON_GIL env  :", os.environ.get("PYTHON_GIL", "(unset)"))
    if hasattr(sys, "_is_gil_enabled"):
        state = "disabled" if not sys._is_gil_enabled() else "ENABLED"
        print("GIL once traj_dist_rs is imported:", state)
    else:
        print("GIL once traj_dist_rs is imported: always enabled (GIL build)")
    print("machine       :", platform.machine(), "| cpu_count:", os.cpu_count())
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rounds",
        type=int,
        default=ROUNDS,
        help=f"rounds per worker count (default {ROUNDS})",
    )
    parser.add_argument(
        "--jobs", type=int, default=JOBS, help=f"tasks per measurement (default {JOBS})"
    )
    args = parser.parse_args()

    describe_interpreter()

    long_a, long_b = make_traj(7, 400), make_traj(8, 400)
    report(
        "dtw(400x400) x120 per task",
        lambda tag: (
            lambda: sum(
                traj_dist_rs.dtw(long_a, long_b, distance_type="euclidean").distance
                for _ in range(120)
            )
        ),
        args.jobs,
        args.rounds,
    )

    short_a, short_b = make_traj(9, 20), make_traj(10, 22)
    report(
        "sspd(20x22) x2000 per task",
        lambda tag: (
            lambda: sum(
                traj_dist_rs.sspd(short_a, short_b, distance_type="euclidean")
                for _ in range(2000)
            )
        ),
        args.jobs,
        args.rounds,
    )

    report(
        "pure-Python float sum x4e6 (control)",
        lambda tag: lambda: sum(i * 1.000001 for i in range(4_000_000)),
        args.jobs,
        args.rounds,
    )

    trajectories = [make_traj(200 + i, 300) for i in range(12)]
    metric = traj_dist_rs.Metric.dtw(distance_type="euclidean")
    report(
        "pdist(12x300) parallel=True x3",
        lambda tag: (
            lambda: traj_dist_rs.pdist(trajectories, metric=metric, parallel=True).sum()
        ),
        args.jobs,
        args.rounds,
    )


if __name__ == "__main__":
    main()
