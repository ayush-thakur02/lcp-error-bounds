"""Input validation shared by the numerical routines."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def as_square_matrix(matrix: ArrayLike) -> FloatArray:
    """Convert *matrix* to a finite, non-empty square floating-point array."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] == 0:
        raise ValueError("matrix must be a non-empty square array")
    if not np.all(np.isfinite(array)):
        raise ValueError("matrix must contain only finite values")
    if np.any(np.diag(array) == 0.0):
        raise ValueError("matrix must have nonzero diagonal entries")
    return array


def as_vector(vector: ArrayLike, size: int, *, name: str = "vector") -> FloatArray:
    """Convert *vector* to a finite one-dimensional array of the requested size."""
    array = np.asarray(vector, dtype=float)
    if array.ndim != 1 or array.shape[0] != size:
        raise ValueError(f"{name} must be a one-dimensional array with length {size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def check_nonnegative_integer(value: int, *, name: str) -> int:
    """Validate and return a non-negative integer argument."""
    if not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def check_positive_integer(value: int, *, name: str) -> int:
    """Validate and return a positive integer argument."""
    if not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
