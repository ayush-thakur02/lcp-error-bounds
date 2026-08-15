"""Certified max-norm bounds for H-matrix inverses and LCP error constants."""

from .bounds import (
    exact_comparison_bound,
    inverse_infinity_norm,
    kolotilina_z_bound,
    nekrasov_scaling_vector,
    true_norm_inv,
    varah,
    varah_bound,
    varah_vector,
)
from .examples import TEST
from .generators import discounted_markov, random_sdd, reaction_diffusion_2d
from .lcp import chen_xiang_lcp, gep_lcp_sdd, lcp_brute_force, lcp_fixed_point
from .matrix import (
    JC,
    MatrixParts,
    comparison_matrix,
    contraction_modulus,
    is_sdd,
    is_strictly_diagonally_dominant,
    jacobi_components,
    matrix_parts,
    nu,
    parts,
)
from .refinement import (
    admissible,
    bound_seq,
    bound_sequence,
    gauss_seidel_sequence,
    gs_sequence,
    is_admissible,
    jacobi_sequence,
    lower_seq,
    lower_sequence,
)

__version__ = "0.2.0"

__all__ = [
    "JC",
    "TEST",
    "MatrixParts",
    "admissible",
    "bound_seq",
    "bound_sequence",
    "chen_xiang_lcp",
    "comparison_matrix",
    "contraction_modulus",
    "discounted_markov",
    "exact_comparison_bound",
    "gauss_seidel_sequence",
    "gep_lcp_sdd",
    "gs_sequence",
    "inverse_infinity_norm",
    "is_admissible",
    "is_sdd",
    "is_strictly_diagonally_dominant",
    "jacobi_components",
    "jacobi_sequence",
    "kolotilina_z_bound",
    "lcp_brute_force",
    "lcp_fixed_point",
    "lower_seq",
    "lower_sequence",
    "matrix_parts",
    "nekrasov_scaling_vector",
    "nu",
    "parts",
    "random_sdd",
    "reaction_diffusion_2d",
    "true_norm_inv",
    "varah",
    "varah_bound",
    "varah_vector",
]
