#!/usr/bin/env bash
# Independent of run_benchmark.sh: never deletes or replaces existing raw artifacts.
# Set ROWWISE_ROWS/SEED/WARMUPS/RUNS, ROWWISE_PORTO_PKL (trusted local pickle),
# ROWWISE_UPSTREAM_ROOT, ROWWISE_{UPSTREAM,CANDIDATE}_PYTHON or ROWWISE_OUTPUT_ROOT
# to override defaults. Relative paths are resolved from the invocation directory.
# Default output is a verification report inside the new run directory.
# For publication, set ROWWISE_REPORT_KIND=publication, use the default seed/rows,
# and record the uncontended window/power via BENCHMARK_CONDITIONS and candidate
# build identity via TRAJ_DIST_RS_SOURCE_COMMIT (include dirty-tree identity if any).
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/../.." && pwd)
upstream=${ROWWISE_UPSTREAM_ROOT:-"$root/../traj-dist"}
candidate_python=${ROWWISE_CANDIDATE_PYTHON:-"$root/.venv/bin/python"}
upstream_python=${ROWWISE_UPSTREAM_PYTHON:-"$upstream/.venv/bin/python"}
source=${ROWWISE_PORTO_PKL:-"$upstream/data/benchmark_trajectories.pkl"}
output_root=${ROWWISE_OUTPUT_ROOT:-"$root/benchmark_output/rowwise_external"}
kind=${ROWWISE_REPORT_KIND:-verification}

case "$kind" in
    verification) ;;
    publication)
        : "${BENCHMARK_CONDITIONS:?Describe the uncontended measurement window and power settings}"
        : "${TRAJ_DIST_RS_SOURCE_COMMIT:?Record the source identity of the installed candidate build}"
        ;;
    *) echo 'ROWWISE_REPORT_KIND must be verification or publication' >&2; exit 2 ;;
esac

for python in "$candidate_python" "$upstream_python"; do
    if [[ ! -x "$python" ]]; then
        echo "Missing Python environment: $python" >&2
        exit 1
    fi
done
if [[ ! -r "$source" ]]; then
    echo "Missing trusted input pickle: $source" >&2
    exit 1
fi

# Use an absolute path so Python CLI options also accept a leading-dash root.
if [[ "$output_root" != /* ]]; then
    output_root="$PWD/$output_root"
fi
mkdir -p -- "$output_root"
run_dir=$(mktemp -d -- "$output_root/run.XXXXXXXX")
ROWWISE_RUN_ID=$("$candidate_python" -c 'import uuid; print(uuid.uuid4().hex)')
export ROWWISE_RUN_ID
report="$run_dir/rowwise_performance.md"
if [[ "$kind" == publication ]]; then
    report="$root/mk_docs/docs/rowwise_performance.md"
fi
args=(--run-dir "$run_dir" --warmups "${ROWWISE_WARMUPS:-2}" --runs "${ROWWISE_RUNS:-5}")

# Run in sequence and propagate any command failure through tee. Keeping the
# failed run directory makes failures auditable without mixing unrelated runs.
run_pipeline() {
    echo "External aligned rowwise run $ROWWISE_RUN_ID: $run_dir"
    "$candidate_python" "$script_dir/generate_rowwise_baseline.py" \
        --kind "$kind" --source "$source" --rows "${ROWWISE_ROWS:-1000}" --seed "${ROWWISE_SEED:-42}" --output-dir "$run_dir" || return
    "$upstream_python" "$script_dir/benchmark_rowwise_traj_dist.py" --implementation cython "${args[@]}" || return
    "$upstream_python" "$script_dir/benchmark_rowwise_traj_dist.py" --implementation python "${args[@]}" || return
    "$candidate_python" "$script_dir/benchmark_rowwise_traj_dist_rs.py" "${args[@]}" || return
    "$candidate_python" "$script_dir/analyze_rowwise_benchmark_results.py" \
        --run-dir "$run_dir" --kind "$kind" --output "$report"
}
run_pipeline 2>&1 | tee -- "$run_dir/run.log"
