#!/usr/bin/env python3
"""
traj-dist performance benchmark script

Runs the installed upstream traj-dist baseline (Cython or Python kernels) for
the canonical 2.0 benchmark configuration. The upstream function names and
selectors are mapped explicitly so the Rust 2.0 adapters can use the current
API while the baseline keeps its own upstream call spellings.

Supports command-line arguments to specify warmup runs and test runs.
Saves results as parquet files plus a JSON provenance file for the loaded
baseline installation.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_provenance import collect_traj_dist_provenance, write_provenance

# Add extra_algos directory to path for the TrajCL EDwP Python implementation.
sys.path.insert(0, str(Path(__file__).parent / "extra_algos"))


def parse_args():
    parser = argparse.ArgumentParser(
        description="traj-dist performance benchmark script"
    )
    parser.add_argument(
        "--baseline-file",
        type=str,
        default="output/baseline_trajectories.parquet",
        help="Baseline trajectory file path",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default="algorithms_config.json",
        help="Algorithm configuration file path",
    )
    parser.add_argument(
        "--implementation",
        type=str,
        required=True,
        choices=["cython", "python"],
        help="Implementation type: cython or python",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Number of warmup runs, default 5",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=10,
        help="Number of test runs, default 10",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load algorithm configuration"""
    with open(config_path, "r") as f:
        config = json.load(f)
    return config


def load_baseline_trajectories(baseline_path: Path) -> pl.DataFrame:
    """Load baseline trajectory data"""
    print(f"Loading baseline trajectory data: {baseline_path}")
    df = pl.read_parquet(baseline_path)
    print(f"Loaded {len(df)} trajectory pairs")
    return df


def get_traj_dist_functions(implementation: str):
    """Map canonical benchmark names to upstream traj-dist call spellings.

    The canonical config names describe the 2.0 comparison (``discrete_frechet``,
    ``edr_compat_traj_dist``, ``erp_compat_traj_dist``, ``sowd``). Upstream
    traj-dist keeps its historical names/selectors (its historical Discrete
    Frechet spelling, ``edr``, ``erp``, ``sowd_grid`` with its upstream
    spherical selector), which are mapped here explicitly. EDR/ERP are the
    upstream convention, so the 2.0 side selects its named compat entry points.
    """
    if implementation == "cython":
        import traj_dist.distance as tdist

        functions = {
            "sspd": {
                "euclidean": tdist.c_e_sspd,
                "spherical": tdist.c_g_sspd,
            },
            "dtw": {
                "euclidean": tdist.c_e_dtw,
                "spherical": tdist.c_g_dtw,
            },
            "hausdorff": {
                "euclidean": tdist.c_e_hausdorff,
                "spherical": tdist.c_g_hausdorff,
            },
            # Upstream traj-dist uses its historical spelling for this entry point.
            "discrete_frechet": {
                "euclidean": tdist.c_discret_frechet,
            },
            # Continuous FRECHET is excluded from the benchmark: the upstream
            # c_frechet kernel is a defective approximation (see traj-dist-rs
            # Known Limitations), so its runtime is not comparable to the
            # continuous free-space solver in traj-dist-rs.
            "lcss": {
                "euclidean": tdist.c_e_lcss,
                "spherical": tdist.c_g_lcss,
            },
            # Upstream EDR/ERP are mapped to the 2.0 named compat entry points.
            "edr_compat_traj_dist": {
                "euclidean": tdist.c_e_edr,
                "spherical": tdist.c_g_edr,
            },
            "erp_compat_traj_dist": {
                "euclidean": tdist.c_e_erp,
                "spherical": tdist.c_g_erp,
            },
            # Upstream SOWD is spherical-only; converted=False builds the geohash
            # grid from the two trajectories (Python rasterizer) then runs the
            # Cython kernel.
            "sowd": {
                "spherical": lambda t1, t2, precision=7: tdist.sowd_grid(
                    t1, t2, type_d="spherical", converted=False, precision=precision
                ),
            },
            # EDwP has no Cython implementation - will be skipped.
        }
    else:  # python
        import traj_dist.pydist.discret_frechet as py_discret_frechet
        import traj_dist.pydist.dtw as py_dtw
        import traj_dist.pydist.edr as py_edr
        import traj_dist.pydist.erp as py_erp
        import traj_dist.pydist.hausdorff as py_hausdorff
        import traj_dist.pydist.lcss as py_lcss
        import traj_dist.pydist.sspd as py_sspd
        from edwp import edwp as edwp_python
        from traj_dist.pydist import sowd as py_sowd
        from traj_dist.pydist.linecell import trajectory_set_grid

        def _py_sowd(traj1, traj2, precision=7):
            # `pydist.sowd.sowd(converted=False)` unpacks the wrong number of
            # values from trajectory_set_grid in this traj-dist fork, so build
            # the grid here and call the Python kernel directly (same work as
            # the Cython branch, whose sowd_grid wrapper also rasterizes in
            # Python).
            cells_list_, *_ = trajectory_set_grid([traj1, traj2], precision)
            cells = [
                np.array(cells_list_[0])[:, :2],
                np.array(cells_list_[1])[:, :2],
            ]
            return py_sowd.sowd_grid(cells[0], cells[1])

        functions = {
            "sspd": {
                "euclidean": py_sspd.e_sspd,
                "spherical": py_sspd.s_sspd,
            },
            "dtw": {
                "euclidean": py_dtw.e_dtw,
                "spherical": py_dtw.s_dtw,
            },
            "hausdorff": {
                "euclidean": py_hausdorff.e_hausdorff,
                "spherical": py_hausdorff.s_hausdorff,
            },
            # Upstream module/function uses its historical spelling.
            "discrete_frechet": {
                "euclidean": py_discret_frechet.discret_frechet,
            },
            "lcss": {
                "euclidean": py_lcss.e_lcss,
                "spherical": py_lcss.s_lcss,
            },
            "edr_compat_traj_dist": {
                "euclidean": py_edr.e_edr,
                "spherical": py_edr.s_edr,
            },
            "erp_compat_traj_dist": {
                "euclidean": py_erp.e_erp,
                "spherical": py_erp.s_erp,
            },
            "sowd": {
                "spherical": _py_sowd,
            },
            # The pure-Python frechet implementation has a Python 2/3 bug
            # (len(cc) / 2 returns float in Python 3, cannot be used as a list
            # index), and continuous Fréchet is excluded from the comparison.
            "edwp": {
                "euclidean": edwp_python,
            },
        }
    return functions


# Algorithms that require list input instead of numpy arrays
ALGORITHMS_REQUIRING_LIST_INPUT = {"edwp"}


def benchmark_algorithm(
    algorithm_config: Dict[str, Any],
    distance_type: str,
    baseline_df: pl.DataFrame,
    functions: Dict[str, Dict[str, Any]],
    warmup_runs: int,
    num_runs: int,
    implementation: str,
) -> List[Dict[str, Any]]:
    """
    Benchmark a single algorithm with specific configuration

    Returns:
        List of test results, each containing algorithm name, distance type, hyperparameters, time list, etc.
    """
    algorithm_name = algorithm_config["name"]
    has_hyperparameters = algorithm_config["has_hyperparameters"]

    # Get distance function
    if algorithm_name not in functions:
        print(
            f"Warning: {algorithm_name} is not available in {implementation} implementation, skipping"
        )
        return []

    if distance_type not in functions[algorithm_name]:
        print(
            f"Warning: {algorithm_name} does not support {distance_type} distance, skipping"
        )
        return []

    dist_func = functions[algorithm_name][distance_type]

    # Build call parameters
    call_params: Dict[str, Any] = {}
    hyperparameter_value = None

    if has_hyperparameters:
        hyperparam = algorithm_config["hyperparameter"]
        hyperparam_name = hyperparam["name"]
        hyperparam_type = hyperparam["type"]
        hyperparameter_value = hyperparam["values"][
            0
        ]  # Only take the first hyperparameter value

        if hyperparam_type == "list":
            # Upstream Cython ERP expects a NumPy array for g.
            call_params[hyperparam_name] = np.array(
                hyperparameter_value, dtype=np.float64
            )
        else:
            call_params[hyperparam_name] = hyperparameter_value

    results = []

    print(f"\nTesting: {algorithm_name} ({distance_type}) - {implementation}")
    if hyperparameter_value is not None:
        print(f"  Hyperparameter: {hyperparam_name} = {hyperparameter_value}")

    requires_list_input = algorithm_name in ALGORITHMS_REQUIRING_LIST_INPUT

    for row_idx in range(len(baseline_df)):
        row = baseline_df[row_idx]
        traj1 = row["traj1"].item().to_numpy()
        traj2 = row["traj2"].item().to_numpy()

        # EDwP Python implementation requires list input
        if requires_list_input:
            traj1_input = traj1.tolist()
            traj2_input = traj2.tolist()
        else:
            traj1_input = traj1
            traj2_input = traj2

        # Warmup
        for _ in range(warmup_runs):
            dist_func(traj1_input, traj2_input, **call_params)

        # Measure time
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            dist_func(traj1_input, traj2_input, **call_params)
            end = time.perf_counter()
            times.append(end - start)

        # Store results
        result_dict = {
            "algorithm": algorithm_name,
            "distance_type": distance_type,
            "implementation": implementation,
            "traj_index": row_idx,
        }

        if has_hyperparameters:
            hyperparam = algorithm_config["hyperparameter"]
            hyperparam_name = hyperparam["name"]
            hyperparam_type = hyperparam["type"]
            hyperparameter_value = hyperparam["values"][0]
            if hyperparam_type == "list":
                result_dict[f"hyperparam_{hyperparam_name}"] = json.dumps(
                    hyperparameter_value
                )
            else:
                result_dict[f"hyperparam_{hyperparam_name}"] = str(hyperparameter_value)

        result_dict["times"] = times

        results.append(result_dict)

    return results


def save_results(results: List[Dict[str, Any]], output_path: Path):
    """Save results as parquet file"""
    # Prepare data
    data = {}

    # Extract all possible column names
    columns = set()
    for result in results:
        columns.update(result.keys())
        columns.discard("times")

    # Add times column
    columns.add("times")

    # Organize data by column
    for col in columns:
        if col == "times":
            data[col] = [r.get(col, []) for r in results]
        else:
            data[col] = [r.get(col, None) for r in results]

    # Define schema
    schema_fields = []
    for col in sorted(columns):
        if col == "times":
            schema_fields.append((col, pa.list_(pa.float64())))
        elif col.startswith("hyperparam_"):
            schema_fields.append(
                (col, pa.string())
            )  # Hyperparameters stored as strings
        elif col == "algorithm":
            schema_fields.append((col, pa.string()))
        elif col == "distance_type":
            schema_fields.append((col, pa.string()))
        elif col == "implementation":
            schema_fields.append((col, pa.string()))
        elif col == "traj_index":
            schema_fields.append((col, pa.int64()))
        else:
            schema_fields.append((col, pa.float64()))

    schema = pa.schema(schema_fields)

    # Create table
    table = pa.table(data, schema=schema)

    # Save
    pq.write_table(table, output_path)
    print(f"Saved {len(results)} results to: {output_path}")


def main():
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load configuration
    config_path = Path(args.config_file)
    if not config_path.exists():
        config_path = Path(__file__).parent / args.config_file

    config = load_config(config_path)

    # Load baseline trajectories
    baseline_path = Path(args.baseline_file)
    if not baseline_path.exists():
        baseline_path = output_dir / args.baseline_file

    baseline_df = load_baseline_trajectories(baseline_path)

    # Get distance functions
    functions = get_traj_dist_functions(args.implementation)

    # Run all algorithm tests
    all_results = []

    for algorithm_config in config["algorithms"]:
        for distance_type in algorithm_config["distance_types"]:
            results = benchmark_algorithm(
                algorithm_config,
                distance_type,
                baseline_df,
                functions,
                args.warmup_runs,
                args.num_runs,
                args.implementation,
            )
            all_results.extend(results)

    # Save results
    output_file = f"traj_dist_{args.implementation}_benchmark.parquet"
    output_path = output_dir / output_file
    save_results(all_results, output_path)

    provenance = collect_traj_dist_provenance(
        args.implementation,
        "single_pair",
        extra={
            "config_file": str(config_path.resolve()),
            "baseline_file": str(baseline_path.resolve()),
            "num_pairs": len(baseline_df),
            "warmup_runs": args.warmup_runs,
            "num_runs": args.num_runs,
            "algorithms": [algorithm["name"] for algorithm in config["algorithms"]],
        },
    )
    write_provenance(
        output_dir,
        f"traj_dist_{args.implementation}_provenance.json",
        provenance,
    )

    print(f"\nTesting complete! Tested {len(all_results)} test cases")


if __name__ == "__main__":
    main()
