"""Tests for monotone bound refinement."""

import numpy as np

from lcp_error_bounds import (
    admissible,
    bound_sequence,
    exact_comparison_bound,
    gauss_seidel_sequence,
    jacobi_sequence,
    lower_sequence,
    random_sdd,
    varah_vector,
)


def test_refinement_is_monotone_and_certified() -> None:
    matrix = random_sdd(12, density=0.5, rng=np.random.default_rng(8))
    initial = varah_vector(matrix)
    exact, exact_vector = exact_comparison_bound(matrix)

    for sequence in (
        jacobi_sequence(matrix, initial, 10),
        gauss_seidel_sequence(matrix, initial, 10),
    ):
        values = bound_sequence(sequence)
        assert np.all(np.diff(values) <= 1e-12)
        assert np.all(values >= exact - 1e-12)
        for iterate in sequence:
            assert admissible(matrix, iterate)
            assert np.all(iterate >= exact_vector - 1e-12)


def test_gauss_seidel_dominates_jacobi() -> None:
    matrix = random_sdd(10, density=0.7, rng=np.random.default_rng(13))
    initial = varah_vector(matrix)
    jacobi = bound_sequence(jacobi_sequence(matrix, initial, 8))
    gauss_seidel = bound_sequence(gauss_seidel_sequence(matrix, initial, 8))
    assert np.all(gauss_seidel <= jacobi + 1e-12)


def test_lower_sequence_brackets_the_exact_bound() -> None:
    matrix = random_sdd(8, density=0.6, rng=np.random.default_rng(19))
    exact, _ = exact_comparison_bound(matrix)
    lower = bound_sequence(lower_sequence(matrix, 10))
    assert np.all(np.diff(lower) >= -1e-12)
    assert np.all(lower <= exact + 1e-12)
