# Architecture

The repository uses a flat Python package layout. The implementation lives
in `lcp_error_bounds/` at the repository root; there is deliberately no
single-purpose `src/` wrapper directory.

```text
lcp_error_bounds/
  matrix.py       Comparison-matrix construction and matrix data
  refinement.py   Certified Jacobi and Gauss--Seidel refinement
  bounds.py       Classical and comparison-matrix inverse bounds
  lcp.py          LCP majorants and fixed-point iteration
  generators.py   Random and structured matrices for experiments
  examples.py     Small deterministic verification matrices
  core.py         Backward-compatible pre-0.2 API exports
```

The top-level `lcp_error_bounds` API re-exports the stable public functions.
Importing from a focused module is preferable when an application has a
specific dependency. For example, applications that only need matrix data
can import from `lcp_error_bounds.matrix` without importing experiment
helpers.

## Design boundaries

`matrix.py` validates square, finite matrices with nonzero diagonals and
builds the comparison-matrix data shared across the package. `refinement.py`
contains only certified iterate construction. `bounds.py` contains inverse
norm and known-bound calculations, while `lcp.py` keeps LCP-specific
fixed-point and vertex-search routines separate from linear refinement.

The `core.py` module is intentionally small. It lets existing users retain
older imports while new code migrates gradually to the public top-level API
or the focused modules.
