# Installation

You can install `traj-dist-rs` using pip:

## From PyPI

```bash
pip install traj-dist-rs
```

Wheels cover CPython 3.10-3.14, including the free-threaded build of 3.14 (`cp314t`, in each arch
slot the matrix has): the extension declares that it is safe to import with the GIL switched off,
so a free-threaded interpreter gets a wheel rather than a source build, and `sys._is_gil_enabled()`
stays `False` after the import. An older free-threaded interpreter such as `cp313t` matches no wheel
and gets the sdist, which builds the same declaration in. What that promise covers, what it
deliberately leaves out, and the measured
thread-scaling numbers are in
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
