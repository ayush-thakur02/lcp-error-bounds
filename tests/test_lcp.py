"""Tests for LCP majorant routines."""

import numpy as np
import pytest

from lcp_error_bounds import chen_xiang_lcp, comparison_matrix, lcp_brute_force, lcp_fixed_point


def test_lcp_fixed_point_matches_vertex_search_for_an_m_matrix() -> None:
    matrix = np.array([[3.0, -1.0], [-0.5, 2.0]])
    fixed_point, iterations = lcp_fixed_point(matrix)
    brute_force, vertex = lcp_brute_force(matrix)
    assert iterations > 0
    assert vertex.shape == (2,)
    assert np.max(fixed_point) == pytest.approx(brute_force, rel=1e-11)


def test_lcp_fixed_point_accepts_legacy_keywords() -> None:
    matrix = np.array([[3.0, -1.0], [-0.5, 2.0]])
    modern, _ = lcp_fixed_point(matrix, tolerance=1e-12, max_iterations=10_000)
    legacy, _ = lcp_fixed_point(matrix, tol=1e-12, maxit=10_000)
    np.testing.assert_allclose(legacy, modern)


def test_chen_xiang_uses_diagonal_magnitudes() -> None:
    matrix = np.array([[-3.0, 0.5], [0.25, 2.0]])
    bound, _ = chen_xiang_lcp(matrix)
    expected = np.max(np.linalg.solve(comparison_matrix(matrix), np.array([3.0, 2.0])))
    assert bound == pytest.approx(expected)
