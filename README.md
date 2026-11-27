# LCP error bounds

[![License: MIT](https://img.shields.io/badge/license-MIT-c8ff4d?style=flat-square)](LICENSE)
[![Portfolio](https://img.shields.io/badge/portfolio-ayush--thakur02.github.io-67e8f9?style=flat-square)](https://ayush-thakur02.github.io)

Reproducible reference implementation for monotone refinement of max-norm bounds for inverse \(H\)-matrices and linear complementarity problem (LCP) error constants.

The package starts from an admissible upper-bound vector and applies Jacobi or Gauss--Seidel refinement. Every intermediate iterate remains a valid bound while converging to the sharp comparison-matrix bound. A corresponding nonsmooth iteration computes an LCP majorant.

## Highlights

- Bounds for \(\lVert A^{-1}\rVert_\infty\) based on the comparison matrix.
- Monotone Jacobi and Gauss--Seidel refinement sequences.
- Reference implementations of Varah, Kolotilina, Chen--Xiang, and García-Esnaola--Peña bounds.
- Deterministic verification and experiment scripts.

## Installation

The core library requires Python 3.10+ and NumPy. Install the development dependencies to run the test suite and reproduce the experiments:

```bash
git clone https://github.com/ayush-thakur02/lcp-error-bounds.git
cd lcp-error-bounds
python3.10 -m venv .venv  # or another Python 3.10+ executable
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev,experiments]"
```

## Quick start

```python
import numpy as np
from lcp_error_bounds import (
    bound_sequence,
    exact_comparison_bound,
    gauss_seidel_sequence,
    varah_vector,
)

A = np.array([[4.0, -1.0], [-1.0, 3.0]])
w0 = varah_vector(A)
upper_bounds = bound_sequence(gauss_seidel_sequence(A, w0, sweeps=5))
optimal_comparison_bound, _ = exact_comparison_bound(A)
```

`upper_bounds[k]` is a certified upper bound after \(k\) Gauss--Seidel sweeps. The refinement routines assume an \(H\)-matrix and an admissible initial vector; `varah_vector` supplies one for strictly diagonally dominant matrices.

## Development checks

```bash
./.venv/bin/python -m ruff format --check .
./.venv/bin/python -m ruff check .
./.venv/bin/python -m pytest
```

## Reproducibility

```bash
# Fast theorem-oriented numerical checks
./.venv/bin/python scripts/verify.py

# Full tables and figures; outputs go to artifacts/ by default
./.venv/bin/python scripts/reproduce.py

# Extended numerical tables
./.venv/bin/python scripts/extended_tables.py
```

The full experiment script requires the `experiments` extra (Matplotlib) and can take several minutes because it includes dense linear solves and brute-force LCP checks. Random seeds are fixed. To direct generated files elsewhere, set `LCP_ERROR_BOUNDS_OUTPUT` to an output directory.

## Repository layout

```text
lcp_error_bounds/      Installable package
  matrix.py             Comparison-matrix data and matrix utilities
  refinement.py         Certified Jacobi and Gauss--Seidel refinement
  bounds.py             Inverse-matrix reference bounds
  lcp.py                LCP majorants and fixed-point iteration
  generators.py         Random and structured example matrices
  examples.py           Small matrices for verification scripts
tests/                 Fast automated tests
scripts/               Numerical verification and reproduction scripts
docs/                  Architecture, API, and reproducibility guides
```

The public API is available directly from `lcp_error_bounds`. The former
`lcp_error_bounds.core` module remains as a compatibility layer for older
code; new projects should import the focused modules or the top-level API.

## Documentation

- [Architecture](docs/architecture.md)
- [API guide](docs/api.md)
- [Reproducibility](docs/reproducibility.md)
- [Contributing](CONTRIBUTING.md)

## Citation

If you use this software, please cite the repository. A machine-readable citation record is available in [`CITATION.cff`](CITATION.cff).

## License

This project is released under the [MIT License](LICENSE).
