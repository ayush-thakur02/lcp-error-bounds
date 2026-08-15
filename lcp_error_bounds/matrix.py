"""Comparison-matrix construction and matrix-derived quantities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_square_matrix


@dataclass(frozen=True, slots=True)
class MatrixParts:
    """Nonnegative data derived from a matrix's comparison matrix.

    Attributes:
        diagonal: Absolute diagonal entries of the source matrix.
        off_diagonal: Absolute off-diagonal entries, with a zero diagonal.
        row_sums: Row sums of ``off_diagonal``.
        dominance_gaps: ``diagonal - row_sums``.
    """

    diagonal: FloatArray
    off_diagonal: FloatArray
    row_sums: FloatArray
    dominance_gaps: FloatArray


def matrix_parts(matrix: ArrayLike) -> MatrixParts:
    """Return the data used to construct the comparison matrix of *matrix*."""
    array = as_square_matrix(matrix)
    absolute = np.abs(array)
    diagonal = np.abs(np.diag(array)).astype(float)
    off_diagonal = absolute.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    row_sums = off_diagonal.sum(axis=1)
    return MatrixParts(
        diagonal=diagonal,
        off_diagonal=off_diagonal,
        row_sums=row_sums,
        dominance_gaps=diagonal - row_sums,
    )


def parts(matrix: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return comparison-matrix data as ``(alpha, N, r, gamma)``.

    This compatibility helper preserves the tuple-based API used by the
    original research scripts. New code should prefer :func:`matrix_parts`.
    """
    data = matrix_parts(matrix)
    return data.diagonal, data.off_diagonal, data.row_sums, data.dominance_gaps


def comparison_matrix(matrix: ArrayLike) -> FloatArray:
    r"""Construct the comparison matrix \(\mathcal{M}(A)\) of *matrix*."""
    data = matrix_parts(matrix)
    return np.diag(data.diagonal) - data.off_diagonal


def is_strictly_diagonally_dominant(matrix: ArrayLike) -> bool:
    """Return whether *matrix* is strictly diagonally dominant by rows."""
    return bool(np.all(matrix_parts(matrix).dominance_gaps > 0.0))


def is_sdd(matrix: ArrayLike) -> bool:
    """Compatibility alias for :func:`is_strictly_diagonally_dominant`."""
    return is_strictly_diagonally_dominant(matrix)


def contraction_modulus(matrix: ArrayLike) -> float:
    r"""Return \(\lVert J\rVert_\infty\) for the Jacobi refinement operator."""
    data = matrix_parts(matrix)
    return float(np.max(data.row_sums / data.diagonal))


def nu(matrix: ArrayLike) -> float:
    """Compatibility alias for :func:`contraction_modulus`."""
    return contraction_modulus(matrix)


def jacobi_components(matrix: ArrayLike) -> tuple[FloatArray, FloatArray]:
    r"""Return ``(J, c)`` for the map \(w \mapsto Jw + c\)."""
    data = matrix_parts(matrix)
    return data.off_diagonal / data.diagonal[:, None], 1.0 / data.diagonal


def JC(matrix: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Compatibility alias for :func:`jacobi_components`."""
    return jacobi_components(matrix)
