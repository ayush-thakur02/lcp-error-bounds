"""Reference bounds for inverse H-matrices."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_square_matrix
from .matrix import comparison_matrix, matrix_parts


def exact_comparison_bound(matrix: ArrayLike) -> tuple[float, FloatArray]:
    r"""Return \(\lVert\mathcal{M}(A)^{-1}\rVert_\infty\) and its row-sum vector."""
    comparison = comparison_matrix(matrix)
    solution = np.linalg.solve(comparison, np.ones(comparison.shape[0]))
    return float(np.max(solution)), solution


def inverse_infinity_norm(matrix: ArrayLike) -> float:
    """Return the infinity norm of the inverse of *matrix*."""
    array = as_square_matrix(matrix)
    inverse = np.linalg.solve(array, np.eye(array.shape[0]))
    return float(np.linalg.norm(inverse, np.inf))


def true_norm_inv(matrix: ArrayLike) -> float:
    """Compatibility alias for :func:`inverse_infinity_norm`."""
    return inverse_infinity_norm(matrix)


def _minimum_dominance_gap(matrix: ArrayLike) -> tuple[float, int]:
    data = matrix_parts(matrix)
    minimum = float(np.min(data.dominance_gaps))
    return minimum, data.diagonal.size


def varah_bound(matrix: ArrayLike) -> float:
    """Return Varah's bound for a strictly diagonally dominant matrix."""
    minimum_gap, _ = _minimum_dominance_gap(matrix)
    if minimum_gap <= 0.0:
        raise ValueError("Varah's bound requires a strictly diagonally dominant matrix")
    return 1.0 / minimum_gap


def varah(matrix: ArrayLike) -> float:
    """Compatibility alias for :func:`varah_bound`."""
    return varah_bound(matrix)


def varah_vector(matrix: ArrayLike) -> FloatArray:
    """Return the constant admissible vector induced by Varah's bound."""
    minimum_gap, size = _minimum_dominance_gap(matrix)
    if minimum_gap <= 0.0:
        raise ValueError("Varah's bound requires a strictly diagonally dominant matrix")
    return np.full(size, 1.0 / minimum_gap)


def kolotilina_z_bound(matrix: ArrayLike) -> tuple[float, FloatArray, FloatArray]:
    """Return Kolotilina's Nekrasov-matrix bound and its ``h`` and ``z`` vectors."""
    data = matrix_parts(matrix)
    size = data.diagonal.size
    h = np.zeros(size)
    z = np.zeros(size)
    h[0] = data.off_diagonal[0].sum()
    z[0] = 1.0
    for index in range(1, size):
        lower = slice(None, index)
        h[index] = (
            data.off_diagonal[index, lower] @ (h[lower] / data.diagonal[lower])
            + data.off_diagonal[index, index + 1 :].sum()
        )
        z[index] = data.off_diagonal[index, lower] @ (z[lower] / data.diagonal[lower]) + 1.0
    denominator = data.diagonal - h
    if np.any(denominator <= 0.0):
        raise ValueError("Kolotilina's bound requires a Nekrasov matrix in this ordering")
    return float(np.max(z / denominator)), h, z


def nekrasov_scaling_vector(
    matrix: ArrayLike,
    t: float = 0.5,
) -> tuple[FloatArray | None, FloatArray | None, FloatArray | None]:
    """Construct a scaling-based admissible vector for a Nekrasov matrix.

    ``t`` must lie in ``(0, 1]``. ``(None, None, None)`` is returned when
    the construction cannot form a positive admissible vector.
    """
    if not 0.0 < t <= 1.0:
        raise ValueError("t must lie in (0, 1]")
    data = matrix_parts(matrix)
    try:
        _, h, _ = kolotilina_z_bound(matrix)
    except ValueError:
        return None, None, None
    epsilon = np.zeros(data.diagonal.size)
    epsilon[-1] = t * (data.diagonal[-1] - h[-1])
    scaling = (h + epsilon) / data.diagonal
    residual = data.diagonal * scaling - data.off_diagonal @ scaling
    if np.any(residual <= 0.0) or np.any(scaling <= 0.0):
        return None, None, None
    return scaling / residual.min(), scaling, residual
