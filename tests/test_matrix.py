"""Tests for comparison-matrix utilities and input validation."""

import numpy as np
import pytest

from lcp_error_bounds import (
    comparison_matrix,
    contraction_modulus,
    is_strictly_diagonally_dominant,
    matrix_parts,
)


def test_matrix_parts_construct_the_comparison_matrix() -> None:
    matrix = np.array([[-4.0, 1.5], [-0.5, 3.0]])
    data = matrix_parts(matrix)

    np.testing.assert_allclose(data.diagonal, [4.0, 3.0])
    np.testing.assert_allclose(data.row_sums, [1.5, 0.5])
    np.testing.assert_allclose(data.dominance_gaps, [2.5, 2.5])
    np.testing.assert_allclose(comparison_matrix(matrix), [[4.0, -1.5], [-0.5, 3.0]])
    assert is_strictly_diagonally_dominant(matrix)
    assert contraction_modulus(matrix) == pytest.approx(0.375)


@pytest.mark.parametrize(
    "matrix",
    [np.array([1.0, 2.0]), np.empty((0, 0)), np.array([[1.0, np.nan]]), np.eye(2) * [1, 0]],
)
def test_matrix_validation_rejects_invalid_inputs(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError):
        matrix_parts(matrix)
