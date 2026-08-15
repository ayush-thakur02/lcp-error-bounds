"""Backward-compatible re-exports for the pre-0.2 single-module API.

New code should import from :mod:`lcp_error_bounds` or the focused modules:
``bounds``, ``generators``, ``lcp``, ``matrix``, and ``refinement``.
"""

from . import (
    JC,
    TEST,
    admissible,
    bound_seq,
    chen_xiang_lcp,
    comparison_matrix,
    discounted_markov,
    exact_comparison_bound,
    gep_lcp_sdd,
    gs_sequence,
    is_sdd,
    jacobi_sequence,
    kolotilina_z_bound,
    lcp_brute_force,
    lcp_fixed_point,
    lower_seq,
    nekrasov_scaling_vector,
    nu,
    parts,
    random_sdd,
    reaction_diffusion_2d,
    true_norm_inv,
    varah,
    varah_vector,
)

__all__ = [
    "JC",
    "TEST",
    "admissible",
    "bound_seq",
    "chen_xiang_lcp",
    "comparison_matrix",
    "discounted_markov",
    "exact_comparison_bound",
    "gep_lcp_sdd",
    "gs_sequence",
    "is_sdd",
    "jacobi_sequence",
    "kolotilina_z_bound",
    "lcp_brute_force",
    "lcp_fixed_point",
    "lower_seq",
    "nekrasov_scaling_vector",
    "nu",
    "parts",
    "random_sdd",
    "reaction_diffusion_2d",
    "true_norm_inv",
    "varah",
    "varah_vector",
]
