#!/bin/bash
# Performance testing main script (traj-dist-rs 2.0 external comparison)
#
# Expects a sibling layout:
#   <workspace>/traj-dist/     (upstream traj-dist checkout with .venv)
#   <workspace>/traj-dist-rs/  (this 2.0 checkout with .venv built via maturin)
#
# Optional environment variables recorded in the generated provenance:
#   BENCHMARK_CONDITIONS       operator-supplied host power/AC description
#   TRAJ_DIST_RS_SOURCE_COMMIT source commit identifier for the built tree

# Set script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TRAJ_DIST_ROOT="$PROJECT_ROOT/traj-dist"
TRAJ_DIST_RS_ROOT="$PROJECT_ROOT/traj-dist-rs"

# Number of trajectory pairs (K value)
K=${K:-50}

# Number of warmup runs
WARMUP_RUNS=${WARMUP_RUNS:-5}

# Number of test runs
NUM_RUNS=${NUM_RUNS:-10}

# Output directory (placed in traj-dist-rs root directory)
OUTPUT_DIR="$TRAJ_DIST_RS_ROOT/benchmark_output"

# Run one step inside the virtualenv of the given project root.
#
# Each step used to activate a venv, run python, deactivate, and only then
# check $?, which tested deactivate's exit code instead of the step's - a
# crashed analysis step still printed "completed!". Running the step in a
# subshell makes its exit code the subshell's exit code, and a missing or
# broken virtualenv fails the step instead of leaving python to resolve to
# whatever is on PATH.
run_step() {
    local root="$1"
    shift
    (
        cd "$root" || exit 1
        source .venv/bin/activate || exit 1
        cd "$SCRIPT_DIR" || exit 1
        "$@"
    )
}

# Clean old output
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Performance Testing Main Script"
echo "=========================================="
echo "Number of trajectory pairs (K): $K"
echo "Warmup runs: $WARMUP_RUNS"
echo "Test runs: $NUM_RUNS"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# Step 1: Generate baseline trajectory data
echo "=========================================="
echo "Step 1: Generate baseline trajectory data"
echo "=========================================="
if ! run_step "$TRAJ_DIST_RS_ROOT" python generate_baseline_trajectories.py \
    --pkl-file "../traj-dist/data/benchmark_trajectories.pkl" \
    --k "$K" \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: Baseline trajectory data generation failed"
    exit 1
fi
echo ""

# Step 2: Test traj-dist (Cython implementation)
echo "=========================================="
echo "Step 2: Test traj-dist (Cython implementation)"
echo "=========================================="
if ! run_step "$TRAJ_DIST_ROOT" python benchmark_traj_dist.py \
    --baseline-file "$OUTPUT_DIR/baseline_trajectories.parquet" \
    --config-file "$SCRIPT_DIR/algorithms_config.json" \
    --implementation cython \
    --warmup-runs "$WARMUP_RUNS" \
    --num-runs "$NUM_RUNS" \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: traj-dist (Cython) performance test failed"
    exit 1
fi
echo ""

# Step 3: Test traj-dist (Python implementation)
echo "=========================================="
echo "Step 3: Test traj-dist (Python implementation)"
echo "=========================================="
if ! run_step "$TRAJ_DIST_ROOT" python benchmark_traj_dist.py \
    --baseline-file "$OUTPUT_DIR/baseline_trajectories.parquet" \
    --config-file "$SCRIPT_DIR/algorithms_config.json" \
    --implementation python \
    --warmup-runs "$WARMUP_RUNS" \
    --num-runs "$NUM_RUNS" \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: traj-dist (Python) performance test failed"
    exit 1
fi
echo ""

# Step 4: Test traj-dist-rs (Rust implementation)
echo "=========================================="
echo "Step 4: Test traj-dist-rs (Rust implementation)"
echo "=========================================="
if ! run_step "$TRAJ_DIST_RS_ROOT" python benchmark_traj_dist_rs.py \
    --baseline-file "$OUTPUT_DIR/baseline_trajectories.parquet" \
    --config-file "$SCRIPT_DIR/algorithms_config.json" \
    --warmup-runs "$WARMUP_RUNS" \
    --num-runs "$NUM_RUNS" \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: traj-dist-rs (Rust) performance test failed"
    exit 1
fi
echo ""

# Step 5: Test batch computation (pdist/cdist) - Cython implementation
echo "=========================================="
echo "Step 5: Test batch computation - Cython implementation"
echo "=========================================="
if ! run_step "$TRAJ_DIST_ROOT" python benchmark_batch_traj_dist.py \
    --config-file "$SCRIPT_DIR/algorithms_config.json" \
    --warmup-runs 1 \
    --num-runs 1 \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: Batch computation (Cython) performance test failed"
    exit 1
fi
echo ""

# Step 6: Test batch computation (pdist/cdist) - Rust implementation
echo "=========================================="
echo "Step 6: Test batch computation - Rust implementation"
echo "=========================================="
if ! run_step "$TRAJ_DIST_RS_ROOT" python benchmark_batch_traj_dist_rs.py \
    --config-file "$SCRIPT_DIR/algorithms_config.json" \
    --warmup-runs 1 \
    --num-runs 1 \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: Batch computation (Rust) performance test failed"
    exit 1
fi
echo ""

# Step 7: Analyze results and generate report directly to docs directory
echo "=========================================="
echo "Step 7: Analyze results"
echo "=========================================="
if ! run_step "$TRAJ_DIST_RS_ROOT" python analyze_benchmark_results.py \
    --output-dir "$OUTPUT_DIR"; then
    echo "Error: Result analysis failed"
    exit 1
fi

# Complete
echo "=========================================="
echo "Performance testing completed!"
echo "=========================================="
echo "Report location: $TRAJ_DIST_RS_ROOT/mk_docs/docs/performance.md"
echo "Figure directory: $TRAJ_DIST_RS_ROOT/mk_docs/docs/assets"
echo ""
echo "Generated files:"
ls -lh "$OUTPUT_DIR"
echo ""
