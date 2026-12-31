#!/bin/bash
# Pre-build script: Code formatting, compilation, and full-chain testing
# This script should be run after any code changes

set -e  # Exit immediately on error

# Switch to parent directory of script location (i.e., project root)
cd "$(dirname "$0")/.."

# Activate virtual environment
source .venv/bin/activate

echo "=========================================="
echo "Starting pre-build process"
echo "=========================================="

# ==========================================
# Step 1: Rust code formatting
# ==========================================
echo ""
echo "[1/13] Rust code formatting (cargo fmt)..."
cargo fmt

# ==========================================
# Step 2: Rust code checking
# ==========================================
echo ""
echo "[2/13] Rust code checking (cargo clippy)..."
# Lint the features the wheel actually ships with. `default = []` in Cargo.toml,
# so a bare `cargo clippy -- -D warnings` skips all of src/binding/ plus the
# parallel and progress code paths, and reports success on code never checked.
# `cargo test` stays on default features: the binding is compiled and linted
# above, and its runtime behaviour is covered by the wheel plus the pytest steps.
# A binding link check is possible, but only from the activated venv: pyo3 then
# picks the 3.10 interpreter, which ships a shared libpython (Py_ENABLE_SHARED=1,
# libpython3.10.so.1.0 in the loader cache) and `cargo test --features
# python-binding,parallel,progress --lib` passes 111 tests. From a shell without
# the venv, pyo3 picks a 3.12 whose libpython sits outside the loader cache, so
# the test harness builds but fails to load at run time - a confusing failure, so
# the gate does not depend on it.
cargo clippy --features python-binding,parallel,progress --all-targets -- -D warnings

# ==========================================
# Step 3: Rust unit tests
# ==========================================
echo ""
echo "[3/13] Rust unit tests (cargo test)..."
cargo test

# `parallel` and `progress` are off by default, so the run above never compiles
# src/distance/batch.rs's threaded paths or the progress handle shared across
# them. Clippy builds that code at step 2; this step executes it.
cargo test --features parallel,progress

# The default run excludes bincode. Exercise the opt-in Rust codec separately.
cargo test --features serialize --test serialize_feature

# ==========================================
# Step 3.5: README Rust examples test
# ==========================================
echo ""
echo "[3.5/13] README Rust examples test..."
cargo test --test readme_examples

# ==========================================
# Step 3.6: Rust notebook compile check
# (the docs build executes this notebook; without this it can only fail
#  during a release docs deploy)
# ==========================================
echo ""
echo "[3.6/13] Rust notebook compile check (docs)..."
python scripts/check_rust_notebook.py

# ==========================================
# Step 4: Generate Python stub files
# ==========================================
echo ""
echo "[4/13] Generate Python stub files (stub_gen)..."
# If stub_gen build fails, continue (stub files may already exist)
cargo run --features python-binding --bin stub_gen

# ==========================================
# Step 5: Remove interfering _lib directory
# ==========================================
echo ""
echo "[5/13] Remove interfering _lib directory..."
rm -rf python/traj_dist_rs/_lib

# ==========================================
# Step 6: Python binding build
# ==========================================
echo ""
echo "[6/13] Python binding build (maturin develop --release)..."
maturin develop --release

# ==========================================
# Step 7: Python code checking and fixing
# (lint + autofix: replaces isort via the "I" rules, and replaces
# autoflake's unused-import removal via F401)
# ==========================================
echo ""
echo "[7/13] Python code checking and fixing (ruff check --fix)..."
ruff check --fix python/ py_tests/ examples/python/ scripts/

# ==========================================
# Step 8: Python code formatting
# (formatting: replaces black)
# ==========================================
echo ""
echo "[8/13] Python code formatting (ruff format)..."
ruff format python/ py_tests/ examples/python/ scripts/

# ==========================================
# Step 9: Python integration tests
# ==========================================
echo ""
echo "[9/13] Python integration tests (pytest)..."
pytest py_tests/

echo ""
echo "[9b/13] Rowwise benchmark and release validation tooling tests..."
pytest scripts/benchmark/test_rowwise_benchmark_validation.py scripts/test_release_validation.py -q

# ==========================================
# Step 10: README Python examples test
# ==========================================
echo ""
echo "[10/13] README Python examples test..."
pytest py_tests/test_readme_examples.py -v

# ==========================================
# Step 11: Run all Python examples
# ==========================================
echo ""
echo "[11/13] Running all Python examples..."
cd examples/python

echo "  Running basic_distance.py..."
python basic_distance.py

echo "  Running batch_computation.py..."
python batch_computation.py

echo "  Running metric_api.py..."
python metric_api.py

echo "  Running parallel_processing.py..."
python parallel_processing.py

echo "  Running rowwise.py..."
python rowwise.py

cd ../..

# ==========================================
# Step 12: Run all Rust examples
# ==========================================
echo ""
echo "[12/13] Running Rust examples..."

echo "  Running basic_distance example..."
cargo run --example basic_distance

echo "  Running batch_computation example..."
cargo run --example batch_computation --features parallel

echo "  Running precomputed_matrix example..."
cargo run --example precomputed_matrix

echo "  Running rowwise example..."
cargo run --example rowwise

echo "  Running rowwise example with parallel..."
cargo run --example rowwise --features parallel

# ==========================================
# Step 13: Compile-check all Rust examples
# ==========================================
echo ""
echo "[13/13] Compile-checking all Rust examples (cargo build --examples)..."
cargo build --examples --features parallel

# ==========================================
# Step 14: Complete
# ==========================================
echo ""
echo "=========================================="
echo "Pre-build process completed successfully!"
echo "=========================================="