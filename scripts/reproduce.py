import json
import os
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lcp_error_bounds import (
    JC,
    TEST,
    admissible,
    bound_seq,
    chen_xiang_lcp,
    comparison_matrix,
    discounted_markov,
    exact_comparison_bound,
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
    varah_vector,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(os.environ.get("LCP_ERROR_BOUNDS_OUTPUT", REPOSITORY_ROOT / "artifacts"))
FIGURES_DIR = OUTPUT_DIR / "figs"
TABLES_DIR = OUTPUT_DIR / "tabs"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "figure.dpi": 160,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
RES = {}


def w(fn, s):
    path = TABLES_DIR / fn
    with path.open("w") as f:
        f.write(s)
    print(f"  wrote {path}")


def fmt(x, d=4):
    return f"{x:.{d}f}"


# =====================================================================
# TABLE 1 : published SDD test matrices
# =====================================================================
print("Table 1: published SDD test matrices")
rows, t1 = [], []
for nm in ["A1", "A2", "A3", "A4"]:
    A = TEST[nm]
    assert is_sdd(A)
    w0 = varah_vector(A)
    bJ = bound_seq(jacobi_sequence(A, w0, 10))
    bG = bound_seq(gs_sequence(A, w0, 10))
    kol = kolotilina_z_bound(A)[0]
    ex, _ = exact_comparison_bound(A)
    tn = true_norm_inv(A)
    rows.append(
        dict(
            name=nm,
            nu=nu(A),
            varah=bJ[0],
            kol=kol,
            J2=bJ[2],
            J5=bJ[5],
            G1=bG[1],
            G2=bG[2],
            G5=bG[5],
            ex=ex,
            true=tn,
        )
    )
    t1.append(
        f"{nm} & {fmt(nu(A))} & {fmt(bJ[0])} & {fmt(kol)} & {fmt(bJ[2])} & "
        f"{fmt(bJ[5])} & {fmt(bG[1])} & {fmt(bG[2])} & {fmt(bG[5])} & "
        f"{fmt(ex)} & {fmt(tn)} \\\\"
    )
RES["table1"] = rows
w("table1.tex", "\n".join(t1) + "\n")

# =====================================================================
# TABLE 2 : non-SDD H-matrices, refinement of a published scaling bound
# =====================================================================
print("Table 2: H-matrix (Nekrasov) test matrices")
rows, t2 = [], []
for nm in ["A5", "A6", "A2h"]:
    A = TEST[nm]
    wvec, s, beta = nekrasov_scaling_vector(A, t=0.5)
    assert wvec is not None and admissible(A, wvec)
    bG = bound_seq(gs_sequence(A, wvec, 12))
    ex, _ = exact_comparison_bound(A)
    tn = true_norm_inv(A)
    kol = kolotilina_z_bound(A)[0]
    rows.append(
        dict(name=nm, start=bG[0], kol=kol, G1=bG[1], G2=bG[2], G3=bG[3], G6=bG[6], ex=ex, true=tn)
    )
    t2.append(
        f"{nm} & {fmt(kol)} & {fmt(bG[0])} & {fmt(bG[1])} & {fmt(bG[2])} & "
        f"{fmt(bG[3])} & {fmt(bG[6])} & {fmt(ex)} & {fmt(tn)} \\\\"
    )
RES["table2"] = rows
w("table2.tex", "\n".join(t2) + "\n")

# =====================================================================
# TABLE 3 : random ensembles (mean ratio bound / exact comparison bound)
# =====================================================================
print("Table 3: random ensembles")
ENS = [
    ("E1", "uniform dominance", dict(n=200, density=0.10, gamma_lo=0.90, gamma_hi=1.10)),
    ("E2", "moderate spread", dict(n=200, density=0.10, gamma_lo=0.30, gamma_hi=3.00)),
    ("E3", "wide spread", dict(n=200, density=0.10, gamma_lo=0.02, gamma_hi=5.00)),
    ("E4", "sparse, wide spread", dict(n=200, density=0.02, gamma_lo=0.02, gamma_hi=5.00)),
]
rows, t3, conv_ens = [], [], {}
rng = np.random.default_rng(7)
for tag, desc, kw in ENS:
    rats, nus, curves = [], [], []
    for k in range(120):
        A = random_sdd(rng=rng, **kw)
        w0 = varah_vector(A)
        bG = bound_seq(gs_sequence(A, w0, 20))
        ex, _ = exact_comparison_bound(A)
        rats.append(bG / ex)
        nus.append(nu(A))
        curves.append(bG / ex - 1.0)
    R = np.array(rats)
    conv_ens[tag] = np.mean(np.array(curves), axis=0)
    m = R.mean(axis=0)
    rows.append(
        dict(
            tag=tag,
            desc=desc,
            nu=float(np.mean(nus)),
            ratios={str(i): float(m[i]) for i in [0, 1, 2, 3, 5, 10, 20]},
        )
    )
    t3.append(
        f"{tag} & {desc} & {fmt(np.mean(nus), 3)} & "
        + " & ".join(fmt(m[i], 3) for i in [0, 1, 2, 3, 5, 10, 20])
        + " \\\\"
    )
RES["table3"] = rows
w("table3.tex", "\n".join(t3) + "\n")

# =====================================================================
# TABLE 4 : dimension / cost study
# =====================================================================
print("Table 4: dimension and cost study")
rows, t4 = [], []
rng = np.random.default_rng(11)
for n in [100, 200, 400, 800, 1600]:
    A = random_sdd(n, density=0.05, gamma_lo=0.02, gamma_hi=5.0, rng=rng)
    w0 = varah_vector(A)
    ex, _ = exact_comparison_bound(A)
    bG = bound_seq(gs_sequence(A, w0, 400))
    rel = bG / ex - 1.0
    k10 = int(np.argmax(rel < 0.10)) if np.any(rel < 0.10) else -1
    J, c = JC(A)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = J @ w0 + c
    t_sweep = (time.perf_counter() - t0) / 5
    M = comparison_matrix(A)
    t0 = time.perf_counter()
    np.linalg.solve(M, np.ones(n))
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    np.linalg.inv(A)
    t_inv = time.perf_counter() - t0
    rows.append(
        dict(
            n=n,
            nu=nu(A),
            r0=bG[0] / ex,
            r3=bG[3] / ex,
            r10=bG[10] / ex,
            r50=bG[50] / ex,
            k10=k10,
            t_sweep=t_sweep,
            t_k10=k10 * t_sweep,
            t_solve=t_solve,
            t_inv=t_inv,
        )
    )
    t4.append(
        f"{n} & {fmt(nu(A), 3)} & {fmt(bG[0] / ex, 2)} & {fmt(bG[3] / ex, 2)} & "
        f"{fmt(bG[10] / ex, 2)} & {fmt(bG[50] / ex, 2)} & {k10} & {t_sweep * 1e3:.2f} & "
        f"{k10 * t_sweep * 1e3:.1f} & {t_solve * 1e3:.1f} & {t_inv * 1e3:.1f} \\\\"
    )
RES["table4"] = rows
w("table4.tex", "\n".join(t4) + "\n")

# =====================================================================
# TABLE 5 : structured / application matrices
# =====================================================================
print("Table 5: application matrices")
rows, t5 = [], []
cases = [
    ("RD(16,1)", reaction_diffusion_2d(16, sigma=1.0)),
    ("RD(16,50)", reaction_diffusion_2d(16, sigma=50.0)),
    ("MK(400,.9)", discounted_markov(400, theta=0.90, rng=np.random.default_rng(3))),
    ("MK(400,.99)", discounted_markov(400, theta=0.99, rng=np.random.default_rng(4))),
]
bracket_case = None
for nm, A in cases:
    w0 = varah_vector(A)
    ex, _ = exact_comparison_bound(A)
    bG = bound_seq(gs_sequence(A, w0, 60))
    rows.append(
        dict(
            name=nm,
            n=A.shape[0],
            nu=nu(A),
            varah=bG[0],
            g1=bG[1],
            g3=bG[3],
            g10=bG[10],
            g30=bG[30],
            ex=ex,
            true=true_norm_inv(A),
        )
    )
    t5.append(
        f"{nm} & {A.shape[0]} & {fmt(nu(A), 4)} & {fmt(bG[0], 4)} & {fmt(bG[1], 4)} & "
        f"{fmt(bG[3], 4)} & {fmt(bG[10], 4)} & {fmt(bG[30], 4)} & {fmt(ex, 4)} \\\\"
    )
    if nm == "MK(400,.9)":
        bracket_case = A
RES["table5"] = rows
w("table5.tex", "\n".join(t5) + "\n")

# =====================================================================
# TABLE 6 : LCP error-bound constants
# =====================================================================
print("Table 6: LCP majorants")
rows, t6 = [], []
lcp_cases = []
for nm in ["A3", "A4"]:
    lcp_cases.append((nm, TEST[nm]))
rng = np.random.default_rng(21)
for tag, kw in [
    ("S1", dict(n=8, density=0.6, gamma_lo=0.05, gamma_hi=1.5)),
    ("S2", dict(n=8, density=0.9, gamma_lo=0.02, gamma_hi=0.5)),
]:
    B = rng.random((kw["n"], kw["n"])) * (rng.random((kw["n"], kw["n"])) < kw["density"])
    np.fill_diagonal(B, 0.0)
    g = rng.uniform(kw["gamma_lo"], kw["gamma_hi"], size=kw["n"])
    A = -B
    np.fill_diagonal(A, B.sum(1) + g)
    lcp_cases.append((tag, A))
lcp_cases.append(("MK", discounted_markov(60, theta=0.95, rng=np.random.default_rng(5))))
lcp_cases.append(("RD", reaction_diffusion_2d(6, sigma=20.0)))
for nm, A in lcp_cases:
    n = A.shape[0]
    alpha, Noff, r, gamma = parts(A)
    w0 = np.full(n, 1.0 / min(1.0, gamma.min()))
    assert admissible(A, w0, lcp=True), nm
    bG = bound_seq(gs_sequence(A, w0, 400, lcp=True))
    wstar, it = lcp_fixed_point(A, w0)
    cx = chen_xiang_lcp(A)[0]
    bf = lcp_brute_force(A, include_random=100, rng=rng)[0] if n <= 9 else None
    rows.append(
        dict(
            name=nm,
            n=n,
            gep=bG[0],
            cx=cx,
            g1=bG[1],
            g3=bG[3],
            g10=bG[10],
            star=float(np.max(wstar)),
            it=it,
            brute=bf,
        )
    )
    t6.append(
        f"{nm} & {n} & {fmt(bG[0], 4)} & {fmt(cx, 4)} & {fmt(bG[1], 4)} & "
        f"{fmt(bG[3], 4)} & {fmt(bG[10], 4)} & {fmt(np.max(wstar), 4)} & "
        + (f"{fmt(bf, 4)}" if bf is not None else "--")
        + " \\\\"
    )
RES["table6"] = rows
w("table6.tex", "\n".join(t6) + "\n")

# =====================================================================
# FIGURE 1 : convergence of the refinement (test matrices + ensembles)
# =====================================================================
print("Figure 1")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for k, nm in enumerate(["A1", "A2", "A3", "A4"]):
    A = TEST[nm]
    w0 = varah_vector(A)
    ex, _ = exact_comparison_bound(A)
    bJ = bound_seq(jacobi_sequence(A, w0, 25)) / ex - 1
    bG = bound_seq(gs_sequence(A, w0, 25)) / ex - 1
    ax[0].semilogy(np.maximum(bJ, 1e-17), "--", color=CB[k], lw=1.0)
    ax[0].semilogy(np.maximum(bG, 1e-17), "-", color=CB[k], label=nm)
ax[0].set_xlabel("refinement index $p$")
ax[0].set_ylabel(r"$V_p/\|\mathcal{M}(A)^{-1}\|_\infty-1$")
ax[0].set_title("(a) published test matrices", fontsize=9)
ax[0].legend(ncol=2, title="solid: GS  dashed: Jacobi", title_fontsize=7)
ax[0].set_ylim(1e-16, 5)
for k, (tag, curve) in enumerate(conv_ens.items()):
    ax[1].semilogy(np.maximum(curve, 1e-17), "-", color=CB[k], label=tag)
ax[1].set_xlabel("Gauss--Seidel sweep $p$")
ax[1].set_ylabel("mean relative excess")
ax[1].set_title("(b) random ensembles, $n=200$", fontsize=9)
ax[1].legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig1_convergence.pdf")
plt.close(fig)

# =====================================================================
# FIGURE 2 : improvement factor vs dominance heterogeneity
# =====================================================================
print("Figure 2")
rng = np.random.default_rng(31)
kap, imp3, imp10, impinf = [], [], [], []
for _ in range(600):
    n = int(rng.integers(30, 220))
    lo = float(10 ** rng.uniform(-2.3, 0.0))
    hi = lo * float(10 ** rng.uniform(0.0, 2.5))
    A = random_sdd(n, density=float(rng.uniform(0.02, 0.4)), gamma_lo=lo, gamma_hi=hi, rng=rng)
    alpha, Noff, r, gamma = parts(A)
    w0 = varah_vector(A)
    bG = bound_seq(gs_sequence(A, w0, 12))
    ex, _ = exact_comparison_bound(A)
    kap.append(gamma.max() / gamma.min())
    imp3.append(bG[0] / bG[3])
    imp10.append(bG[0] / bG[10])
    impinf.append(bG[0] / ex)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
ax[0].loglog(kap, impinf, ".", ms=2.5, color=CB[0], label=r"$V_0/V_\infty$")
ax[0].loglog(kap, imp10, ".", ms=2.5, color=CB[1], label=r"$V_0/V_{10}$")
ax[0].loglog(kap, imp3, ".", ms=2.5, color=CB[2], label=r"$V_0/V_3$")
ax[0].set_xlabel(r"heterogeneity $\kappa=\gamma_{\max}/\gamma_{\min}$")
ax[0].set_ylabel("improvement over Varah")
ax[0].legend()
ax[0].set_title("(a) 600 random SDD matrices", fontsize=9)
# binned medians
kap = np.array(kap)
impinf = np.array(impinf)
imp10 = np.array(imp10)
imp3 = np.array(imp3)
edges = np.logspace(np.log10(kap.min()), np.log10(kap.max()), 12)
ctr = np.sqrt(edges[1:] * edges[:-1])
for arr, c, lab in [
    (impinf, CB[0], r"$V_\infty$"),
    (imp10, CB[1], r"$V_{10}$"),
    (imp3, CB[2], r"$V_3$"),
]:
    med = [
        np.median(arr[(kap >= edges[i]) & (kap < edges[i + 1])])
        if np.any((kap >= edges[i]) & (kap < edges[i + 1]))
        else np.nan
        for i in range(len(ctr))
    ]
    ax[1].loglog(ctr, med, "o-", color=c, ms=3, label=lab)
ax[1].set_xlabel(r"heterogeneity $\kappa$")
ax[1].set_ylabel("median improvement factor")
ax[1].legend()
ax[1].set_title("(b) binned medians", fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig2_improvement.pdf")
plt.close(fig)
RES["fig2_corr"] = float(np.corrcoef(np.log(kap), np.log(impinf))[0, 1])
RES["fig2_med_impinf"] = float(np.median(impinf))

# =====================================================================
# FIGURE 3 : heat map, improvement vs (density, spread)
# =====================================================================
print("Figure 3")
rng = np.random.default_rng(41)
dens = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
spread = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
Hm = np.zeros((len(spread), len(dens)))
Hs = np.zeros_like(Hm)
for i, sp in enumerate(spread):
    for j, dd in enumerate(dens):
        vals, sw = [], []
        for _ in range(10):
            A = random_sdd(
                120, density=float(dd), gamma_lo=0.05, gamma_hi=0.05 * float(sp), rng=rng
            )
            w0 = varah_vector(A)
            ex, _ = exact_comparison_bound(A)
            bG = bound_seq(gs_sequence(A, w0, 40))
            vals.append(bG[0] / ex)
            sw.append(int(np.argmax(bG / ex - 1 < 0.05)) if np.any(bG / ex - 1 < 0.05) else 40)
        Hm[i, j] = np.median(vals)
        Hs[i, j] = np.median(sw)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
im0 = ax[0].imshow(np.log10(Hm), origin="lower", cmap="viridis", aspect="auto")
ax[0].set_xticks(range(len(dens)))
ax[0].set_xticklabels([f"{d:g}" for d in dens])
ax[0].set_yticks(range(len(spread)))
ax[0].set_yticklabels([f"{s:g}" for s in spread])
ax[0].set_xlabel("off-diagonal density")
ax[0].set_ylabel(r"spread $\gamma_{\max}/\gamma_{\min}$")
ax[0].set_title(r"(a) improvement factor $V_0/V_\infty$", fontsize=9)
ax[0].grid(False)
fig.colorbar(im0, ax=ax[0])
im1 = ax[1].imshow(Hs, origin="lower", cmap="magma", aspect="auto")
ax[1].set_xticks(range(len(dens)))
ax[1].set_xticklabels([f"{d:g}" for d in dens])
ax[1].set_yticks(range(len(spread)))
ax[1].set_yticklabels([f"{s:g}" for s in spread])
ax[1].set_xlabel("off-diagonal density")
ax[1].set_ylabel(r"spread $\gamma_{\max}/\gamma_{\min}$")
ax[1].set_title("(b) sweeps to reach 5% of optimum", fontsize=9)
ax[1].grid(False)
for i in range(len(spread)):
    for j in range(len(dens)):
        v = Hs[i, j]
        ax[1].text(
            j,
            i,
            ("40+" if v >= 40 else f"{v:.0f}"),
            ha="center",
            va="center",
            fontsize=6.5,
            color=("k" if v > 22 else "w"),
        )
        ax[0].text(
            j,
            i,
            f"{Hm[i, j]:.1f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color=("k" if np.log10(Hm[i, j]) > 1.0 else "w"),
        )
fig.colorbar(im1, ax=ax[1])
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig3_heatmap.pdf")
plt.close(fig)
RES["heat_Hm"] = Hm.tolist()
RES["heat_Hs"] = Hs.tolist()

# =====================================================================
# FIGURE 4 : LCP majorants
# =====================================================================
print("Figure 4")
names = [r["name"] for r in RES["table6"]]
x = np.arange(len(names))
wdt = 0.19
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for k, (key, lab) in enumerate(
    [
        ("gep", "Garc\u00eda-Esnaola & Pe\u00f1a"),
        ("cx", "Chen & Xiang"),
        ("g1", "ours, 1 sweep"),
        ("g3", "ours, 3 sweeps"),
        ("star", r"ours, $w^\ast$ (sharp)"),
    ]
):
    ax.bar(
        x + (k - 2) * wdt,
        [RES["table6"][i][key] for i in range(len(names))],
        wdt,
        color=CB[k],
        label=lab,
    )
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel(r"bound for $\max_D\|(I-D+DA)^{-1}\|_\infty$")
ax.set_ylim(top=ax.get_ylim()[1] * 3.0)
ax.legend(ncol=5, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig5_lcp.pdf")
plt.close(fig)

# =====================================================================
# FIGURE 5 : sharpness verification (fixed point vs brute force)
# =====================================================================
print("Figure 5")
rng = np.random.default_rng(51)
xs, ys, cols = [], [], []
for _ in range(60):
    n = int(rng.integers(3, 9))
    B = rng.random((n, n)) * (rng.random((n, n)) < rng.uniform(0.4, 1.0))
    np.fill_diagonal(B, 0.0)
    g = rng.uniform(0.02, 2.0, size=n)
    A = -B
    np.fill_diagonal(A, B.sum(1) + g)
    A = A / float(rng.uniform(1.0, 4.0))
    alpha, Noff, r, gamma = parts(A)
    w0 = np.full(n, 1.0 / min(1.0, gamma.min()))
    wstar, _ = lcp_fixed_point(A, w0)
    bf, _ = lcp_brute_force(A, include_random=150, rng=rng)
    xs.append(bf)
    ys.append(float(np.max(wstar)))
    cols.append(nu(A))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
lim = [min(xs) * 0.8, max(xs) * 1.25]
ax[0].plot(lim, lim, "k-", lw=0.7)
sc = ax[0].scatter(xs, ys, c=cols, s=14, cmap="viridis")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel(r"brute force $\max_{d\in[0,1]^n}\|(I-D+DA)^{-1}\|_\infty$")
ax[0].set_ylabel(r"$\|w^\ast\|_\infty$ (Theorem 4.3)")
fig.colorbar(sc, ax=ax[0], label=r"$\nu(A)$")
ax[0].set_title("(a) sharpness, 60 M-matrices", fontsize=9)
rel = np.abs(np.array(ys) - np.array(xs)) / np.array(xs)
ax[1].hist(np.log10(np.maximum(rel, 1e-17)), bins=18, color=CB[0])
ax[1].set_xlabel(r"$\log_{10}$ relative difference")
ax[1].set_ylabel("count")
ax[1].set_title("(b) discrepancy histogram", fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig6_sharpness.pdf")
plt.close(fig)
RES["sharp_max_rel"] = float(np.max(rel))

# =====================================================================
# FIGURE 6 : two-sided bracket + timing
# =====================================================================
print("Figure 6")
A = bracket_case
w0 = varah_vector(A)
ex, _ = exact_comparison_bound(A)
up = bound_seq(gs_sequence(A, w0, 30))
lo = bound_seq(lower_seq(A, 30))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
p = np.arange(len(up))
ax[0].plot(p, up, "-o", ms=2.5, color=CB[0], label=r"upper $V_p$")
ax[0].plot(p, lo, "-s", ms=2.5, color=CB[1], label=r"lower $\|s^{(p)}\|_\infty$")
ax[0].axhline(ex, color="k", lw=0.7, ls=":", label=r"$\|\mathcal{M}(A)^{-1}\|_\infty$")
ax[0].set_xlabel("$p$")
ax[0].set_ylabel("bound")
ax[0].legend()
ax[0].set_title("(a) two-sided bracket, MK(400,0.9)", fontsize=9)
ns = [100, 200, 400, 800, 1600, 3200]
ts, ti, tsol = [], [], []
rng = np.random.default_rng(61)
for n in ns:
    A = random_sdd(n, density=0.05, gamma_lo=0.02, gamma_hi=5.0, rng=rng)
    J, c = JC(A)
    w0 = varah_vector(A)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = J @ w0 + c
    ts.append((time.perf_counter() - t0) / 10)
    M = comparison_matrix(A)
    t0 = time.perf_counter()
    np.linalg.solve(M, np.ones(n))
    tsol.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    np.linalg.inv(A)
    ti.append(time.perf_counter() - t0)
ax[1].loglog(ns, ts, "-o", ms=3, color=CB[0], label="one refinement sweep")
ax[1].loglog(ns, tsol, "-s", ms=3, color=CB[1], label=r"solve $\mathcal{M}(A)x=e$")
ax[1].loglog(ns, ti, "-^", ms=3, color=CB[2], label=r"form $A^{-1}$")
ax[1].set_xlabel("$n$")
ax[1].set_ylabel("time (s)")
ax[1].legend()
ax[1].set_title("(b) cost per bound", fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "fig4_bracket_timing.pdf")
plt.close(fig)
RES["timing"] = dict(n=ns, sweep=ts, solve=tsol, inv=ti)

with (OUTPUT_DIR / "results.json").open("w") as f:
    json.dump(RES, f, indent=1, default=float)
print(f"\nDONE. {OUTPUT_DIR / 'results.json'} written.")
for k in ["fig2_corr", "fig2_med_impinf", "sharp_max_rel"]:
    print(f"  {k} = {RES[k]:.4g}")
