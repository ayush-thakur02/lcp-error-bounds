"""LCP majorants and reference error bounds."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_square_matrix, as_vector, check_nonnegative_integer
from .matrix import comparison_matrix, matrix_parts
from .refinement import gauss_seidel_sequence, is_admissible


def chen_xiang_lcp(matrix: ArrayLike) -> tuple[float, FloatArray]:
    """Return the Chen--Xiang comparison-matrix LCP bound and its vector."""
    array = as_square_matrix(matrix)
    comparison = comparison_matrix(array)
    right_hand_side = np.maximum(np.abs(np.diag(array)), 1.0)
    solution = np.linalg.solve(comparison, right_hand_side)
    return float(np.max(solution)), solution


def gep_lcp_sdd(matrix: ArrayLike) -> float:
    """Return the García-Esnaola--Peña SDD LCP bound with identity scaling."""
    minimum_gap = float(np.min(matrix_parts(matrix).dominance_gaps))
    if minimum_gap <= 0.0:
        raise ValueError("the SDD LCP bound requires a strictly diagonally dominant matrix")
    return 1.0 / min(1.0, minimum_gap)


def lcp_fixed_point(
    matrix: ArrayLike,
    initial: ArrayLike | None = None,
    tolerance: float = 1e-14,
    max_iterations: int = 200_000,
    **legacy_kwargs: object,
) -> tuple[FloatArray, int]:
    """Compute the LCP fixed point by monotone Gauss--Seidel iteration.

    Args:
        matrix: A strictly diagonally dominant matrix.
        initial: An LCP-admissible starting vector. If omitted, the
            García-Esnaola--Peña bound is used.
        tolerance: Relative infinity-norm stopping threshold.
        max_iterations: Maximum number of Gauss--Seidel sweeps.

    The legacy keywords ``w0``, ``tol``, and ``maxit`` remain accepted for
    backward compatibility.
    """
    initial, tolerance, max_iterations = _resolve_legacy_arguments(
        initial, tolerance, max_iterations, legacy_kwargs
    )
    if tolerance <= 0.0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive")
    max_iterations = check_nonnegative_integer(max_iterations, name="max_iterations")
    if max_iterations == 0:
        raise ValueError("max_iterations must be positive")

    data = matrix_parts(matrix)
    if initial is None:
        minimum_gap = float(np.min(data.dominance_gaps))
        if minimum_gap <= 0.0:
            raise ValueError("an initial vector is required for a non-SDD matrix")
        initial_vector = np.full(data.diagonal.size, 1.0 / min(1.0, minimum_gap))
    else:
        initial_vector = as_vector(initial, data.diagonal.size, name="initial")

    if not is_admissible(matrix, initial_vector, lcp=True):
        raise ValueError("initial must be LCP-admissible")

    current = initial_vector.copy()
    for iteration in range(1, max_iterations + 1):
        updated = gauss_seidel_sequence(matrix, current, 1, lcp=True)[-1]
        if np.max(np.abs(updated - current)) <= tolerance * max(1.0, np.max(updated)):
            return updated, iteration
        current = updated
    raise RuntimeError(f"LCP fixed-point iteration did not converge in {max_iterations} sweeps")


def _resolve_legacy_arguments(
    initial: ArrayLike | None,
    tolerance: float,
    max_iterations: int,
    legacy_kwargs: dict[str, object],
) -> tuple[ArrayLike | None, float, int]:
    """Map legacy LCP keyword names to the modern signature."""
    allowed = {"w0", "tol", "maxit"}
    unexpected = set(legacy_kwargs) - allowed
    if unexpected:
        names = ", ".join(sorted(unexpected))
        raise TypeError(f"unexpected keyword argument(s): {names}")
    if "w0" in legacy_kwargs:
        if initial is not None:
            raise TypeError("initial and w0 cannot both be provided")
        initial = legacy_kwargs["w0"]
    if "tol" in legacy_kwargs:
        tolerance = float(legacy_kwargs["tol"])
    if "maxit" in legacy_kwargs:
        max_iterations = int(legacy_kwargs["maxit"])
    return initial, tolerance, max_iterations


def lcp_brute_force(
    matrix: ArrayLike,
    include_random: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[float, FloatArray]:
    r"""Maximize the LCP inverse norm over binary vertices and optional samples.

    This exhaustive routine is intended only for small matrices: it evaluates
    all \(2^n\) binary vertices of the unit hypercube.
    """
    array = as_square_matrix(matrix)
    include_random = check_nonnegative_integer(include_random, name="include_random")
    generator = rng if rng is not None else np.random.default_rng(0)
    size = array.shape[0]
    identity = np.eye(size)
    best_value = -np.inf
    best_vertex = np.zeros(size)

    def evaluate(vertex: FloatArray) -> float:
        diagonal = np.diag(vertex)
        system = identity - diagonal + diagonal @ array
        inverse = np.linalg.solve(system, identity)
        return float(np.linalg.norm(inverse, np.inf))

    for mask in range(1 << size):
        vertex = np.array([(mask >> index) & 1 for index in range(size)], dtype=float)
        value = evaluate(vertex)
        if value > best_value:
            best_value, best_vertex = value, vertex

    for _ in range(include_random):
        vertex = generator.random(size)
        value = evaluate(vertex)
        if value > best_value:
            best_value, best_vertex = value, vertex
    return float(best_value), best_vertex
