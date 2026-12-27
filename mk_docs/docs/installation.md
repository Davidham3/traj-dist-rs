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
deliberately leaves out are in
[Known Limitations](known_limitations.md#free-threaded-python).

## From crates.io

```bash
cargo add traj-dist-rs
```

Rust 1.85 or later is required. The base crate has no optional features enabled.
Use `--features parallel,progress` for Rayon batch work and progress bars, or
`--features serialize` if you use the Rust `DpResult` bincode codec.

## From Source

Use uv and rustup, and select a checkout with the API version you want. From its repository root:

```bash
uv venv
uv pip install .
```

For a Rust consumer testing this checkout before publication, use a local Cargo dependency such as `traj-dist-rs = { path = "../traj-dist-rs", default-features = false }` instead of fetching the published crate.

## Development Setup

To set up a development environment, uv and rustup are required:

```bash
git clone https://github.com/Davidham3/traj-dist-rs.git
cd traj-dist-rs
uv sync --dev --all-extras
```

This will build the Rust extension and install the package in development mode.
