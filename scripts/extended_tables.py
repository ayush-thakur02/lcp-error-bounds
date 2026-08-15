import json
import os
from pathlib import Path

import numpy as np

from lcp_error_bounds import (
    TEST,
    bound_seq,
    exact_comparison_bound,
    gs_sequence,
    jacobi_sequence,
    kolotilina_z_bound,
    nu,
    parts,
    random_sdd,
    true_norm_inv,
    varah_vector,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(os.environ.get("LCP_ERROR_BOUNDS_OUTPUT", REPOSITORY_ROOT / "artifacts"))
TABLES_DIR = OUTPUT_DIR / "tabs"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def fmt(value: float, decimals: int = 4) -> str:
    """Format a scalar for a generated LaTeX table."""
    return f"{value:.{decimals}f}"


# ---- Table 1 (extended): published SDD test matrices -----------------------
# "best published" column: sharpest value reported in Orera & Pena (2019), Table 3.
BEST_PUB = {"A1": 0.2354, "A2": 0.5260, "A3": 0.9273, "A4": 0.3168}
lines = []
for nm in ["A1", "A2", "A3", "A4"]:
    A = TEST[nm]
    w0 = varah_vector(A)
    bJ = bound_seq(jacobi_sequence(A, w0, 20))
    bG = bound_seq(gs_sequence(A, w0, 20))
    kol = kolotilina_z_bound(A)[0]
    ex, _ = exact_comparison_bound(A)
    lines.append(
        f"{nm} & {fmt(nu(A))} & {fmt(bJ[0])} & {fmt(kol)} & {fmt(BEST_PUB[nm])} & "
        f"{fmt(bJ[2])} & {fmt(bG[1])} & {fmt(bG[2])} & {fmt(bG[5])} & {fmt(bG[10])} & "
        f"{fmt(ex)} & {fmt(true_norm_inv(A))} \\\\"
    )
with (TABLES_DIR / "table1.tex").open("w") as table:
    table.write("\n".join(lines) + "\n")
print("table1 (extended):")
print("\n".join(lines))

# ---- Table 7: row-ordering heuristic ---------------------------------------
ENS = [
    ("E1", dict(n=200, density=0.10, gamma_lo=0.90, gamma_hi=1.10)),
    ("E2", dict(n=200, density=0.10, gamma_lo=0.30, gamma_hi=3.00)),
    ("E3", dict(n=200, density=0.10, gamma_lo=0.02, gamma_hi=5.00)),
    ("E4", dict(n=200, density=0.02, gamma_lo=0.02, gamma_hi=5.00)),
]
rng = np.random.default_rng(2024)
lines, store = [], {}
for tag, kw in ENS:
    R = []
    for _ in range(120):
        A = random_sdd(rng=rng, **kw)
        al, No, r, g = parts(A)
        perm = np.argsort(-g)
        Ap = A[np.ix_(perm, perm)]
        ex, _ = exact_comparison_bound(A)
        bN = bound_seq(gs_sequence(A, varah_vector(A), 6)) / ex
        bP = bound_seq(gs_sequence(Ap, varah_vector(Ap), 6)) / ex
        R.append([bN[1], bP[1], bN[3], bP[3], bN[6], bP[6]])
    R = np.array(R)
    m = np.median(R, axis=0)
    store[tag] = m.tolist()
    lines.append(
        f"{tag} & {fmt(m[0], 3)} & {fmt(m[1], 3)} & {fmt(m[2], 3)} & {fmt(m[3], 3)} & "
        f"{fmt(m[4], 3)} & {fmt(m[5], 3)} & {fmt(np.median(R[:, 2] / R[:, 3]), 3)} \\\\"
    )
with (TABLES_DIR / "table7.tex").open("w") as table:
    table.write("\n".join(lines) + "\n")
print("\ntable7 (ordering):")
print("\n".join(lines))
with (OUTPUT_DIR / "ordering.json").open("w") as output:
    json.dump(store, output, indent=1)
