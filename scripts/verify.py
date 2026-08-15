import numpy as np

from lcp_error_bounds import (
    TEST,
    admissible,
    bound_seq,
    chen_xiang_lcp,
    comparison_matrix,
    exact_comparison_bound,
    gep_lcp_sdd,
    gs_sequence,
    is_sdd,
    jacobi_sequence,
    lcp_brute_force,
    lcp_fixed_point,
    nekrasov_scaling_vector,
    nu,
    random_sdd,
    true_norm_inv,
    varah,
    varah_vector,
)

rng = np.random.default_rng(12345)
print("=" * 70)
print("1. Monotonicity, admissibility, V0 = V1 (Jacobi), convergence")
print("=" * 70)
worst_mono, worst_adm = 0.0, 0.0
v0v1 = []
for trial in range(300):
    n = int(rng.integers(3, 25))
    A = random_sdd(
        n,
        density=float(rng.uniform(0.2, 1.0)),
        gamma_lo=float(rng.uniform(0.01, 0.5)),
        gamma_hi=float(rng.uniform(0.6, 5.0)),
        rng=rng,
    )
    w0 = varah_vector(A)
    assert admissible(A, w0), "Varah vector not admissible!"
    seqJ = jacobi_sequence(A, w0, 12)
    seqG = gs_sequence(A, w0, 12)
    ex, xstar = exact_comparison_bound(A)
    for seq in (seqJ, seqG):
        for k in range(len(seq) - 1):
            worst_mono = max(worst_mono, float(np.max(seq[k + 1] - seq[k])))
        for w in seq:
            worst_adm = min(worst_adm, float(np.min(comparison_matrix(A) @ w - 1)))
            worst_adm = min(worst_adm, float(np.min(w - xstar)))  # w >= M^{-1}e
    bJ = bound_seq(seqJ)
    v0v1.append(abs(bJ[1] - bJ[0]) / bJ[0])
    assert bJ[-1] >= ex - 1e-10, "bound fell below the exact comparison bound!"
    # a-priori error estimate  ||w^(p) - M^-1 e|| <= nu^p ||w^(0) - M^-1 e||
    e0 = float(np.max(w0 - xstar))
    ep = float(np.max(seqJ[-1] - xstar))
    assert ep <= nu(A) ** 12 * e0 + 1e-12, "a-priori rate violated!"
print(f"max componentwise increase along sequences : {worst_mono:.3e}  (must be <= 0)")
print(f"min slack in (M w - e) and (w - M^-1 e)    : {worst_adm:.3e}  (must be >= 0)")
print(f"max |V1 - V0|/V0 over 300 random matrices  : {max(v0v1):.3e}  (Thm: exactly 0)")

print()
print("=" * 70)
print("2. Strict decrease at p=2 iff every critical row has a non-critical neighbour")
print("=" * 70)
for label, A in [("all gammas equal (no gain)", None), ("heterogeneous (gain)", None)]:
    pass
n = 6
B = np.abs(rng.random((n, n)))
np.fill_diagonal(B, 0)
r = B.sum(1)
A_eq = B.copy()
np.fill_diagonal(A_eq, r + 1.0)  # gamma_i == 1 for all i
A_het = B.copy()
g = np.linspace(0.2, 2.0, n)
np.fill_diagonal(A_het, r + g)
for nm, A in (("uniform gamma", A_eq), ("heterogeneous gamma", A_het)):
    b = bound_seq(jacobi_sequence(A, varah_vector(A), 4))
    print(f"  {nm:22s} V0..V4 = {np.array2string(b, precision=5)}")

print()
print("=" * 70)
print("3. Gauss-Seidel improves already at one sweep; GS dominates Jacobi")
print("=" * 70)
dom = 0.0
for trial in range(200):
    n = int(rng.integers(4, 30))
    A = random_sdd(n, density=float(rng.uniform(0.2, 1.0)), gamma_lo=0.05, gamma_hi=3.0, rng=rng)
    w0 = varah_vector(A)
    bJ, bG = bound_seq(jacobi_sequence(A, w0, 8)), bound_seq(gs_sequence(A, w0, 8))
    dom = max(dom, float(np.max(bG - bJ)))
print(f"max_k (V_k^GS - V_k^Jac) over 200 matrices : {dom:.3e}  (<=0 means GS dominates)")

print()
print("=" * 70)
print("4. LCP: T is a contraction; fixed point == brute-force max over d in [0,1]^n")
print("=" * 70)
print(
    f"{'case':>6} {'nu':>7} {'||w*||':>10} {'brute force':>12} "
    f"{'rel.diff':>10} {'GEP':>10} {'ChenXiang':>10}"
)
rows = []
for trial in range(12):
    n = int(rng.integers(3, 9))
    # M-matrix (so that the comparison bound is attained exactly)
    B = rng.random((n, n)) * (rng.random((n, n)) < 0.7)
    np.fill_diagonal(B, 0.0)
    r = B.sum(1)
    g = rng.uniform(0.05, 1.5, size=n)
    A = -B
    np.fill_diagonal(A, r + g)
    if rng.random() < 0.5:
        A = A / rng.uniform(1.0, 3.0)  # scale diagonal magnitudes
    w0 = np.full(n, 1.0 / min(1.0, (np.diag(A) - (np.abs(A).sum(1) - np.diag(A))).min()))
    assert admissible(A, w0, lcp=True)
    wstar, it = lcp_fixed_point(A, w0)
    bf, dbest = lcp_brute_force(A, include_random=200, rng=rng)
    rel = abs(np.max(wstar) - bf) / bf
    rows.append(rel)
    print(
        f"{trial:>6} {nu(A):7.4f} {np.max(wstar):10.5f} {bf:12.5f} {rel:10.2e} "
        f"{gep_lcp_sdd(A):10.5f} {chen_xiang_lcp(A)[0]:10.5f}"
    )
print(f"max relative discrepancy: {max(rows):.3e}")

print()
print("=" * 70)
print("5. Published test matrices: SDD status, nu, bounds")
print("=" * 70)
for nm, A in TEST.items():
    ex, _ = exact_comparison_bound(A)
    print(
        f"{nm:4s} n={A.shape[0]} SDD={is_sdd(A)!s:5s} nu={nu(A):.4f} "
        f"Varah={varah(A) if is_sdd(A) else float('nan'):9.4f} "
        f"||M^-1 e||={ex:8.4f} true={true_norm_inv(A):8.4f}"
    )
    if not is_sdd(A):
        w, s, beta = nekrasov_scaling_vector(A)
        if w is not None:
            print(
                f"      Nekrasov-scaling admissible vector: ||w||={np.max(w):.4f}, "
                f"admissible={admissible(A, w)}"
            )
