"""Tests for inverse-matrix reference bounds."""

import numpy as np
import pytest

from lcp_error_bounds import (
    comparison_matrix,
    inverse_infinity_norm,
    nekrasov_scaling_vector,
    varah_bound,
    varah_vector,
)


def test_varah_vector_is_admissible_for_an_sdd_matrix() -> None:
    matrix = np.array([[4.0, -1.0], [-1.0, 3.0]])
    expected = 0.5
    assert varah_bound(matrix) == pytest.approx(expected)
    np.testing.assert_allclose(varah_vector(matrix), [expected, expected])


def test_varah_rejects_non_sdd_matrices() -> None:
    with pytest.raises(ValueError, match="strictly diagonally dominant"):
        varah_bound(np.array([[1.0, 1.0], [1.0, 1.0]]))


def test_inverse_norm_uses_a_stable_linear_solve() -> None:
    matrix = np.array([[3.0, -1.0], [-0.5, 2.0]])
    expected = np.linalg.norm(np.linalg.solve(matrix, np.eye(2)), np.inf)
    assert inverse_infinity_norm(matrix) == pytest.approx(expected)


def test_nekrasov_scaling_returns_none_when_its_conditions_fail() -> None:
    matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    vector, scaling, residual = nekrasov_scaling_vector(matrix)
    assert vector is scaling is residual is None


def test_comparison_matrix_is_used_for_known_bounds() -> None:
    matrix = np.array([[-3.0, 0.5], [0.25, 2.0]])
    np.testing.assert_allclose(comparison_matrix(matrix), [[3.0, -0.5], [-0.25, 2.0]])
