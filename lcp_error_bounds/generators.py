"""Deterministic and randomized matrices used in examples and experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._validation import check_positive_integer

FloatArray = NDArray[np.float64]


def _generator(rng: np.random.Generator | None, *, seed: int) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


def random_sdd(
    n: int,
    density: float = 1.0,
    gamma_lo: float = 0.5,
    gamma_hi: float = 1.5,
    scale: float = 1.0,
    rng: np.random.Generator | None = None,
    sign: bool = True,
) -> FloatArray:
    """Generate a random strictly diagonally dominant matrix by rows."""
    n = check_positive_integer(n, name="n")
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must lie in [0, 1]")
    if gamma_lo <= 0.0 or gamma_hi < gamma_lo:
        raise ValueError("gamma bounds must satisfy 0 < gamma_lo <= gamma_hi")
    if scale < 0.0:
        raise ValueError("scale must be non-negative")

    generator = _generator(rng, seed=0)
    off_diagonal = generator.random((n, n)) * scale
    if density < 1.0:
        off_diagonal *= generator.random((n, n)) < density
    np.fill_diagonal(off_diagonal, 0.0)
    row_sums = off_diagonal.sum(axis=1)
    gaps = generator.uniform(gamma_lo, gamma_hi, size=n)

    matrix = off_diagonal.copy()
    if sign:
        matrix *= np.where(generator.random((n, n)) < 0.5, -1.0, 1.0)
    np.fill_diagonal(matrix, row_sums + gaps)
    return matrix


def reaction_diffusion_2d(m: int, sigma: float = 1.0) -> FloatArray:
    """Return a five-point reaction--diffusion matrix on an ``m`` by ``m`` grid."""
    m = check_positive_integer(m, name="m")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    step = 1.0 / (m + 1)
    matrix = np.zeros((m * m, m * m))

    def index(row: int, column: int) -> int:
        return row * m + column

    for row in range(m):
        for column in range(m):
            current = index(row, column)
            matrix[current, current] = 4.0 / step**2 + sigma
            for row_offset, column_offset in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor_row, neighbor_column = row + row_offset, column + column_offset
                if 0 <= neighbor_row < m and 0 <= neighbor_column < m:
                    matrix[current, index(neighbor_row, neighbor_column)] = -1.0 / step**2
    return matrix


def discounted_markov(
    n: int,
    theta: float = 0.9,
    s_lo: float = 0.5,
    s_hi: float = 1.0,
    density: float = 0.15,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Return ``I - theta P`` for a random substochastic transition matrix ``P``."""
    n = check_positive_integer(n, name="n")
    if not 0.0 <= theta < 1.0:
        raise ValueError("theta must lie in [0, 1)")
    if not 0.0 < s_lo <= s_hi <= 1.0:
        raise ValueError("row-sum bounds must satisfy 0 < s_lo <= s_hi <= 1")
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must lie in [0, 1]")

    generator = _generator(rng, seed=1)
    transition = generator.random((n, n)) * (generator.random((n, n)) < density)
    row_sums = transition.sum(axis=1)
    row_sums[row_sums == 0.0] = 1.0
    target_sums = generator.uniform(s_lo, s_hi, size=n)
    transition *= (target_sums / row_sums)[:, None]
    return np.eye(n) - theta * transition
