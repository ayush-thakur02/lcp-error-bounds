# API guide

All public functions can be imported directly from `lcp_error_bounds`.

```python
import numpy as np
from lcp_error_bounds import (
    bound_sequence,
    gauss_seidel_sequence,
    varah_vector,
)

matrix = np.array([[4.0, -1.0], [-1.0, 3.0]])
initial = varah_vector(matrix)
bounds = bound_sequence(gauss_seidel_sequence(matrix, initial, sweeps=5))
```

## Matrix and refinement functions

- `matrix_parts(matrix)` returns a `MatrixParts` dataclass with absolute
  diagonal entries, absolute off-diagonal entries, row sums, and dominance
  gaps.
- `comparison_matrix(matrix)` constructs the comparison matrix.
- `is_strictly_diagonally_dominant(matrix)` checks row strict diagonal
  dominance.
- `jacobi_sequence(...)` and `gauss_seidel_sequence(...)` return every
  certified iterate, including the initial vector.
- `is_admissible(matrix, vector)` checks the certificate
  `M(A) @ vector >= 1`.
- `lower_sequence(matrix, sweeps)` produces lower brackets for the sharp
  comparison-matrix quantity.

The compact legacy names (`parts`, `JC`, `gs_sequence`, `bound_seq`, and
`lower_seq`) remain available for existing scripts.

## Bounds and LCP functions

- `varah_bound(matrix)` and `varah_vector(matrix)` require a strictly
  diagonally dominant matrix and raise `ValueError` otherwise.
- `exact_comparison_bound(matrix)` returns the sharp comparison-matrix
  bound and the corresponding vector.
- `inverse_infinity_norm(matrix)` computes the exact inverse infinity norm
  using a linear solve rather than an explicit `numpy.linalg.inv` call.
- `lcp_fixed_point(matrix, ...)` computes the LCP fixed point from an
  LCP-admissible initial vector, or automatically chooses one for SDD input.
- `lcp_brute_force(matrix, ...)` enumerates binary vertices and is intended
  only for small matrices.

Every matrix input must be finite, nonempty, square, and have a nonzero
diagonal. Numerical routines can raise `numpy.linalg.LinAlgError` when a
required system is singular.
