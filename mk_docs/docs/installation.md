# Installation

You can install `traj-dist-rs` using pip:

## From PyPI

```bash
pip install traj-dist-rs
```

Wheels cover CPython 3.10-3.14. A free-threaded interpreter (`cp314t`) finds none, so an install
there compiles the crate instead; the extension then works, but importing it switches the GIL back
on and CPython prints a `RuntimeWarning` saying so. The measurements behind that gap, and what
`PYTHON_GIL=0` changes, are in
[Known Limitations](known_limitations.md#free-threaded-python).

## From crates.io

```bash
cargo add traj-dist-rs --features parallel
```

## From Source

uv and rustup are required.

```bash
git clone https://github.com/Davidham3/traj-dist-rs.git
cd traj-dist-rs
uv pip install .
```

## Development Setup

To set up a development environment, uv and rustup are required:

```bash
git clone https://github.com/Davidham3/traj-dist-rs.git
cd traj-dist-rs
uv sync --dev --all-extras
```

This will build the Rust extension and install the package in development mode.
