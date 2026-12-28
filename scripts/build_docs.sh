#!/bin/bash
# Build the traj-dist-rs MkDocs documentation site (mk_docs/) in strict mode.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DOCS_DIR="$PROJECT_ROOT/mk_docs"
DOCS_CONFIG="$DOCS_DIR/mkdocs.yml"
DOCS_BUILD_DIR="$DOCS_DIR/site"

print_status() {
    echo ">>> $1"
}

if [ ! -f "$PROJECT_ROOT/pyproject.toml" ] || [ ! -f "$PROJECT_ROOT/Cargo.toml" ]; then
    echo "Error: Could not find project root. This script should be run from the traj-dist-rs directory." >&2
    exit 1
fi

if [ ! -f "$DOCS_CONFIG" ]; then
    echo "Error: MkDocs configuration not found at $DOCS_CONFIG" >&2
    exit 1
fi

CLEAN=0
for arg in "$@"; do
    case "$arg" in
        --clean|-c)
            CLEAN=1
            ;;
        *)
            echo "Error: unknown argument: $arg" >&2
            echo "Usage: $0 [--clean]" >&2
            exit 2
            ;;
    esac
done

print_status "Starting documentation build for traj-dist-rs (MkDocs, strict mode)..."

# Locate MkDocs in the active environment, the project virtualenv, or the
# current Python environment. Do not install dependencies from this script.
MKDOCS_CMD=()
if [ -n "${MKDOCS_BIN:-}" ]; then
    # Resolve to an absolute path before the build subshell changes directory.
    if [ -x "$MKDOCS_BIN" ]; then
        case "$MKDOCS_BIN" in
            /*) ;;
            *) MKDOCS_BIN="$(cd "$(dirname "$MKDOCS_BIN")" && pwd)/$(basename "$MKDOCS_BIN")" ;;
        esac
    elif command -v "$MKDOCS_BIN" > /dev/null 2>&1; then
        RESOLVED_MKDOCS_BIN="$(command -v "$MKDOCS_BIN")"
        case "$RESOLVED_MKDOCS_BIN" in
            /*) MKDOCS_BIN="$RESOLVED_MKDOCS_BIN" ;;
            *) MKDOCS_BIN="$(cd "$(dirname "$RESOLVED_MKDOCS_BIN")" && pwd)/$(basename "$RESOLVED_MKDOCS_BIN")" ;;
        esac
    else
        echo "Error: MKDOCS_BIN is not executable or on PATH: $MKDOCS_BIN" >&2
        exit 1
    fi
    MKDOCS_CMD=("$MKDOCS_BIN")
elif command -v mkdocs > /dev/null 2>&1; then
    MKDOCS_CMD=(mkdocs)
elif [ -x "$PROJECT_ROOT/.venv/bin/mkdocs" ]; then
    MKDOCS_CMD=("$PROJECT_ROOT/.venv/bin/mkdocs")
elif command -v python3 > /dev/null 2>&1 && python3 -c "import mkdocs" > /dev/null 2>&1; then
    MKDOCS_CMD=(python3 -m mkdocs)
elif command -v python > /dev/null 2>&1 && python -c "import mkdocs" > /dev/null 2>&1; then
    MKDOCS_CMD=(python -m mkdocs)
else
    cat >&2 <<'EOF'
Error: MkDocs is not installed in the active environment or at .venv/bin/mkdocs.
The docs build executes both guides as notebooks, so the environment needs:
  - the project installed (usage_for_python.ipynb imports traj_dist_rs);
  - a registered Rust Jupyter kernel from evcxr_jupyter (usage_for_rust.ipynb).
From the repository root, mirroring .github/workflows/deploy-docs.yml:
  uv sync --dev --all-extras
  cargo install evcxr_jupyter --version 0.23.0 --locked  # CI uses Rust 1.98.0
  source .venv/bin/activate
  evcxr_jupyter --install
  bash scripts/build_docs.sh
Note: `uv sync --dev --extra docs --no-install-project` is not sufficient on a
clean checkout; it leaves traj_dist_rs uninstalled and does not register the
evcxr kernel. Alternatively, point MKDOCS_BIN at an executable (relative path
or command name) whose environment already has the docs dependencies, the
installed package, and a registered rust kernel.
EOF
    exit 1
fi

if [ "$CLEAN" -eq 1 ]; then
    print_status "Cleaning previous site output at $DOCS_BUILD_DIR..."
    rm -rf "$DOCS_BUILD_DIR"
fi

print_status "Building MkDocs site with --strict..."
(
    cd "$DOCS_DIR"
    "${MKDOCS_CMD[@]}" build --strict
)

print_status "Documentation build completed successfully!"
print_status "HTML documentation is available at: $DOCS_BUILD_DIR/index.html"
print_status "Build completed at $(date)"
