"""Certified monotone refinement of comparison-matrix bounds."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_vector, check_nonnegative_integer
from .matrix import comparison_matrix, jacobi_components, matrix_parts


def is_admissible(
    matrix: ArrayLike,
    vector: ArrayLike,
    *,
    lcp: bool = False,
    tolerance: float = -1e-12,
) -> bool:
    """Return whether *vector* is an admissible bound for *matrix*.

    Linear admissibility means ``M(A) @ vector >= 1`` and strictly positive
    entries. LCP admissibility additionally requires ``vector >= 1``.
    """
    if not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite")
    data = matrix_parts(matrix)
    candidate = as_vector(vector, data.diagonal.size, name="vector")
    is_valid = np.all(candidate > 0.0) and np.all(
        comparison_matrix(matrix) @ candidate - 1.0 >= tolerance
    )
    if lcp:
        is_valid = is_valid and np.all(candidate - 1.0 >= tolerance)
    return bool(is_valid)


def admissible(
    matrix: ArrayLike,
    vector: ArrayLike,
    lcp: bool = False,
    tol: float = -1e-12,
) -> bool:
    """Compatibility wrapper for :func:`is_admissible`."""
    return is_admissible(matrix, vector, lcp=lcp, tolerance=tol)


def jacobi_sequence(
    matrix: ArrayLike,
    initial: ArrayLike,
    sweeps: int,
    lcp: bool = False,
) -> list[FloatArray]:
    """Return simultaneous-refinement iterates from sweep zero through *sweeps*."""
    sweeps = check_nonnegative_integer(sweeps, name="sweeps")
    transition, constant = jacobi_components(matrix)
    current = as_vector(initial, constant.size, name="initial").copy()
    sequence = [current.copy()]
    for _ in range(sweeps):
        current = transition @ current + constant
        if lcp:
            current = np.maximum(current, 1.0)
        sequence.append(current.copy())
    return sequence


def gauss_seidel_sequence(
    matrix: ArrayLike,
    initial: ArrayLike,
    sweeps: int,
    lcp: bool = False,
) -> list[FloatArray]:
    """Return successive-refinement iterates from sweep zero through *sweeps*."""
    sweeps = check_nonnegative_integer(sweeps, name="sweeps")
    data = matrix_parts(matrix)
    current = as_vector(initial, data.diagonal.size, name="initial").copy()
    sequence = [current.copy()]
    for _ in range(sweeps):
        for index in range(current.size):
            value = (1.0 + data.off_diagonal[index] @ current) / data.diagonal[index]
            current[index] = max(value, 1.0) if lcp else value
        sequence.append(current.copy())
    return sequence


def gs_sequence(
    matrix: ArrayLike,
    initial: ArrayLike,
    sweeps: int,
    lcp: bool = False,
) -> list[FloatArray]:
    """Compatibility alias for :func:`gauss_seidel_sequence`."""
    return gauss_seidel_sequence(matrix, initial, sweeps, lcp=lcp)


def bound_sequence(sequence: list[ArrayLike]) -> FloatArray:
    """Return the infinity norm of each vector in *sequence*."""
    if not sequence:
        raise ValueError("sequence must contain at least one vector")
    return np.asarray([float(np.max(vector)) for vector in sequence], dtype=float)


def bound_seq(sequence: list[ArrayLike]) -> FloatArray:
    """Compatibility alias for :func:`bound_sequence`."""
    return bound_sequence(sequence)


def lower_sequence(matrix: ArrayLike, sweeps: int) -> list[FloatArray]:
    r"""Return computable lower brackets for \(\mathcal{M}(A)^{-1}\mathbf{1}\)."""
    sweeps = check_nonnegative_integer(sweeps, name="sweeps")
    transition, constant = jacobi_components(matrix)
    partial_sum = np.zeros_like(constant)
    term = constant.copy()
    sequence = []
    for _ in range(sweeps + 1):
        sequence.append(partial_sum.copy())
        partial_sum += term
        term = transition @ term
    return sequence


def lower_seq(matrix: ArrayLike, sweeps: int) -> list[FloatArray]:
    """Compatibility alias for :func:`lower_sequence`."""
    return lower_sequence(matrix, sweeps)
