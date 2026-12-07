#!/usr/bin/env python3
"""
plot_all_budget.py -- Level A: RF-QEM (all) anggaran kecil vs besar (out_lih_v3)
================================================================================
Membaca  <main>/results/levelA.csv   (noisy, all__<mode>, dan -- opsional -- Pi-QEM max/min variance)
         <root>/results/levelA.csv   (model baru <name>__<mode>, <root> = out_lih_v3/fp_<fp>)
Menulis  <root>/figures/fig7a_all_budget_levelA.{png,pdf}       garis error vs R (panel theta* dan theta acak)
         <root>/figures/fig7b_all_budget_theta_star_bars.{png,pdf}  bar error di theta* (+ nilai)
         <root>/figures/fig7c_all_budget_theta_star_bias.{png,pdf}  bias bertanda E_mit - E_ideal di theta*
         <root>/results/all_budget_levelA_table.csv              tabel angkanya (median, mHa)
         <root>/results/all_budget_mae_table.csv                 MAE level-suku (bila term_mae_summary.csv ada di kedua folder)

Pemakaian (dari folder lih_qem/):
  python plot_all_budget.py                          # <root> = fp_* terbaru di out_lih_v3; <main> dari results/source_dir.txt
  python plot_all_budget.py --root out_lih_v3/fp_0da233708ee2 --main out_lih/fp_0da233708ee2
  python plot_all_budget.py --with-piqem             # tambah Pi-QEM max-variance dan min-variance (dari <main>)
  python plot_all_budget.py --metric exact           # |E - E_exact(R)| (tingkat VQE) alih-alih |E - E_ideal(theta)|
Hanya butuh numpy, pandas, matplotlib. Palet: warna per entitas seperti plots.py/plot_new.py; pasangan warna
yang dipakai sudah divalidasi (CVD + normal-vision) untuk permukaan terang.
================================================================================
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

SURFACE, INK, INK2, GRID, GRAY = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de", "#8a8984"
STYLE = {   # key: (color, marker, linestyle)
    "noisy":   (GRAY, "x", "--"),
    "all":     ("#2a78d6", "*", "-"),      # RF-QEM (all), anggaran lama
    "all_big": ("#c2338a", "D", "-"),      # RF-QEM (all), anggaran besar
    "max":     ("#eb6834", "o", "-"),
    "min":     ("#1baf7a", "s", "-"),
}
PANELS = (("theta_star", r"at $\theta^*_R$ (noiseless optimum)"),
          ("random", r"at random $\theta$ (median over the random points)"))


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def _json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def find_root(root, out_dir):
    if root:
        return root
    c = sorted(glob.glob(os.path.join(out_dir, "fp_*")), key=os.path.getmtime)
    if not c:
        sys.exit(f"Tidak ada fp_* di '{out_dir}'. Pakai --root.")
    return c[-1]


def find_main(main, root):
    if main:
        return main
    f = os.path.join(root, "results", "source_dir.txt")
    if os.path.exists(f):
        return open(f).read().strip()
    fp = os.path.basename(os.path.normpath(root))
    for d in ("out_lih", "out_lih_v2"):
        if os.path.exists(os.path.join(d, fp, "results", "levelA.csv")):
            return os.path.join(d, fp)
    sys.exit("Folder utama tidak ditemukan; pakai --main <out_dir>/fp_<fp>.")


def rows_per_term(folder, set_name):
    cfg = _json(os.path.join(folder, "results", "config_used.json"))
    sets = _json(os.path.join(folder, "results", "observable_sets.json"))
    if not cfg or not sets or set_name not in sets:
        return None, None
    n = cfg["data"]["n_circuits"]
    return n, n / len(sets[set_name]["terms"])


def role_model(folder, roles, mode):
    sets = _json(os.path.join(folder, "results", "observable_sets.json")) or {}
    for role in roles:
        for name, s in sets.items():
            if role in s.get("roles", []):
                return f"{name}__{mode}", s["terms"][0]
    return None, None


# ----------------------------------------------------------------------------
# Series
# ----------------------------------------------------------------------------
def build_series(main_dir, root, mode, with_piqem):
    sets_new = _json(os.path.join(root, "results", "observable_sets.json"))
    if not sets_new:
        sys.exit(f"{root}/results/observable_sets.json tidak ada")
    name = next(iter(sets_new))
    n_old, r_old = rows_per_term(main_dir, "all")
    n_new, r_new = rows_per_term(root, name)
    lab_old = f"RF-QEM (all) · {n_old:,} circuits ({r_old:.0f} rows/term)" if n_old else "RF-QEM (all) · budget lama"
    lab_new = f"RF-QEM (all) · {n_new:,} circuits ({r_new:.0f} rows/term)" if n_new else f"RF-QEM (all) · {name}"
    S = [dict(key="noisy", src="main", model="noisy", label="noisy (unmitigated)", short="noisy"),
         dict(key="all", src="main", model=f"all__{mode}", label=lab_old, short=f"all {n_old:,}" if n_old else "all"),
         dict(key="all_big", src="new", model=f"{name}__{mode}", label=lab_new, short=f"all {n_new:,}" if n_new else name)]
    if with_piqem:
        m, t = role_model(main_dir, ["max_variance"], mode)
        if m:
            S.append(dict(key="max", src="main", model=m, label=f"Pi-QEM max-variance single ({t})", short="max-var"))
        m, t = role_model(main_dir, ["min_variance_global", "min_variance"], mode)
        if m:
            S.append(dict(key="min", src="main", model=m, label=f"Pi-QEM min-variance single ({t})", short="min-var"))
    return S, name


def pick(S, dmain, dnew):
    out = {}
    for s in S:
        src = dnew if s["src"] == "new" else dmain
        g = src[src["model"] == s["model"]]
        if g.empty:
            print(f"[warn] model {s['model']} tidak ada di {s['src']}/levelA.csv; dilewati", file=sys.stderr)
            continue
        out[s["key"]] = g
    return [s for s in S if s["key"] in out], out


def med_by_R(g, ptype, col, scale=1e3):
    g = g[g["point_type"] == ptype]
    return g.groupby("R")[col].median() * scale


# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
def style_axis(ax, xlabel, ylabel, title, log=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())


def chem_line(ax, chem, where="left"):
    """left: di dalam panel, rata kiri (area kiri bebas data); outside: di margin kanan (untuk bar)."""
    ax.axhline(chem, color=INK2, linestyle=":", linewidth=1.2)
    if where == "left":
        ax.annotate(f"chemical accuracy ({chem:g} mHa)", xy=(0.015, chem), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2)
    else:
        ax.annotate(f"chem. acc.\n{chem:g} mHa", xy=(1.0, chem), xycoords=("axes fraction", "data"),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK2,
                    annotation_clip=False)


def direct_labels(ax, fig, items, x, dx_pt=8, min_gap_pt=11):
    """items: [(y, text, color)]. Label di ujung kanan kurva; digeser vertikal bila bertabrakan."""
    fig.canvas.draw()
    pts = sorted([(ax.transData.transform((x, y))[1], t, c) for y, t, c in items])
    placed, last = [], -1e9
    for py, t, c in pts:
        py = max(py, last + min_gap_pt * fig.dpi / 72)
        placed.append((py, t, c)); last = py
    for py, t, c in placed:
        ax.annotate(t, xy=(x, ax.transData.inverted().transform((0, py))[1]), xytext=(dx_pt, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK2, annotation_clip=False)


def save_fig(fig, figs, name):
    for ext in ("png", "pdf"):
        p = os.path.join(figs, f"{name}.{ext}")
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print("saved:", p)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_lines(S, G, err_col, chem, ylabel):
    Rs = sorted(set().union(*[set(g["R"].unique()) for g in G.values()]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)
    for ax, (ptype, title) in zip(axes, PANELS):
        last = []
        for s in S:
            color, marker, ls = STYLE[s["key"]]
            v = med_by_R(G[s["key"]], ptype, err_col).reindex(Rs)
            ax.plot(Rs, v.values, color=color, marker=marker, linestyle=ls, linewidth=1.8,
                    markersize=10 if marker in "*D" else 6.5, markeredgecolor=SURFACE if marker != "x" else color,
                    markeredgewidth=1.0 if marker != "x" else 1.8, label=s["label"], zorder=3)
            if np.isfinite(v.values[-1]):
                last.append((v.values[-1], s["short"], color))
        chem_line(ax, chem, "left")
        ax.set_xticks(Rs); ax.set_xticklabels([f"{r:.1f}" for r in Rs])
        ax.set_xlim(min(Rs) - 0.15, max(Rs) + 1.0)
        style_axis(ax, "bond length R (Å)", ylabel, title)
        if ptype == "theta_star":
            direct_labels(ax, fig, last, max(Rs))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK2)
    return fig


def fig_bars(S, G, err_col, chem, ylabel):
    Rs = sorted(set().union(*[set(g["R"].unique()) for g in G.values()]))
    fig, ax = plt.subplots(figsize=(9.2, 4.8), facecolor=SURFACE)
    nb = len(S); w = 0.8 / nb
    for i, s in enumerate(S):
        color = STYLE[s["key"]][0]
        v = med_by_R(G[s["key"]], "theta_star", err_col).reindex(Rs).values
        x = np.arange(len(Rs)) + (i - (nb - 1) / 2) * w
        ax.bar(x, v, w * 0.86, color=color, edgecolor=SURFACE, linewidth=1.2, label=s["label"], zorder=3)
        for xi, vi in zip(x, v):
            if np.isfinite(vi):
                ax.annotate(f"{vi:.3g}", (xi, vi), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7.5, color=INK2)
    chem_line(ax, chem, "outside")
    ax.set_xticks(range(len(Rs))); ax.set_xticklabels([f"{r:.1f}" for r in Rs])
    style_axis(ax, "bond length R (Å)", ylabel, r"Error at the noiseless optimum $\theta^*_R$ (this is where SPSA ends up)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.6)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2,
               frameon=False, fontsize=8.5, labelcolor=INK2)
    return fig


def fig_bias(S, G):
    Rs = sorted(set().union(*[set(g["R"].unique()) for g in G.values()]))
    fig, ax = plt.subplots(figsize=(9.2, 4.6), facecolor=SURFACE)
    nb = len(S); w = 0.8 / nb
    for i, s in enumerate(S):
        g = G[s["key"]]
        g = g[g["point_type"] == "theta_star"].assign(b=lambda x: (x["E_mit"] - x["E_ideal"]) * 1e3)
        v = g.groupby("R")["b"].median().reindex(Rs).values
        x = np.arange(len(Rs)) + (i - (nb - 1) / 2) * w
        ax.bar(x, v, w * 0.86, color=STYLE[s["key"]][0], edgecolor=SURFACE, linewidth=1.2, label=s["label"], zorder=3)
        for xi, vi in zip(x, v):
            if np.isfinite(vi):
                ax.annotate(f"{vi:+.3g}", (xi, vi), xytext=(0, 3 if vi >= 0 else -3), textcoords="offset points",
                            ha="center", va="bottom" if vi >= 0 else "top", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1.0, zorder=4)
    ax.set_xticks(range(len(Rs))); ax.set_xticklabels([f"{r:.1f}" for r in Rs])
    style_axis(ax, "bond length R (Å)", r"$E_{mit} - E_{ideal}(\theta^*_R)$ (mHa)",
               "Signed shift of the energy at θ*  (0 = unbiased; positive = energy too high)", log=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2,
               frameon=False, fontsize=8.5, labelcolor=INK2)
    return fig


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def levelA_table(S, G, err_col, root):
    rows = []
    for s in S:
        for ptype in ("theta_star", "random"):
            g = G[s["key"]]
            g = g[g["point_type"] == ptype].assign(err=lambda x: x[err_col] * 1e3, bias=lambda x: (x["E_mit"] - x["E_ideal"]) * 1e3)
            for R, h in g.groupby("R"):
                rows.append(dict(point_type=ptype, R=R, model=s["model"], label=s["label"],
                                 median_err_mHa=h["err"].median(), median_signed_bias_mHa=h["bias"].median(), n=len(h)))
    t = pd.DataFrame(rows).sort_values(["point_type", "R", "model"])
    f = os.path.join(root, "results", "all_budget_levelA_table.csv")
    t.to_csv(f, index=False)
    print("saved:", f)
    return t


def mae_table(main_dir, root, name, mode):
    fo, fn = (os.path.join(d, "results", "term_mae_summary.csv") for d in (main_dir, root))
    if not (os.path.exists(fo) and os.path.exists(fn)):
        print("[info] term_mae_summary.csv belum ada di salah satu folder; tabel MAE dilewati "
              "(jalankan stage mae di out_lih_v3)")
        return
    o, n = pd.read_csv(fo), pd.read_csv(fn)
    o = o[(o["set"] == "all") & (o["feature_mode"] == mode)].assign(model="all (old budget)")
    n = n[(n["set"] == name) & (n["feature_mode"] == mode)].assign(model=f"{name} (new budget)")
    t = pd.concat([o, n])[["model", "rows_per_term", "mae_noisy_all", "mae_rf_all", "improvement_all_pct"]]
    f = os.path.join(root, "results", "all_budget_mae_table.csv")
    t.to_csv(f, index=False)
    print("saved:", f); print(t.round(4).to_string(index=False))


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="folder fp_<fp> hasil run baru (default: fp_* terbaru di --out-dir)")
    ap.add_argument("--out-dir", default="out_lih_v3")
    ap.add_argument("--main", default=None, help="folder fp_<fp> utama (default: results/source_dir.txt)")
    ap.add_argument("--feature-mode", default="onehot", choices=["onehot", "none"])
    ap.add_argument("--metric", default="ideal", choices=["ideal", "exact"])
    ap.add_argument("--chem-acc", type=float, default=1.6)
    ap.add_argument("--with-piqem", action="store_true")
    a = ap.parse_args(argv)

    root = find_root(a.root, a.out_dir)
    main_dir = find_main(a.main, root)
    print(f"root = {root}\nmain = {main_dir}")
    dmain = pd.read_csv(os.path.join(main_dir, "results", "levelA.csv"))
    dnew = pd.read_csv(os.path.join(root, "results", "levelA.csv"))
    figs = os.path.join(root, "figures"); os.makedirs(figs, exist_ok=True)

    S, name = build_series(main_dir, root, a.feature_mode, a.with_piqem)
    S, G = pick(S, dmain, dnew)
    if "all_big" not in G:
        sys.exit("Model baru tidak ada di levelA.csv hasil run baru; jalankan stage levelA dulu.")
    err_col = "err_mit" if a.metric == "ideal" else "err_mit_exact"
    ylabel = r"$|E - E_{ideal}(\theta)|$ (mHa)" if a.metric == "ideal" else r"$|E - E_{exact}(R)|$ (mHa)"

    save_fig(fig_lines(S, G, err_col, a.chem_acc, ylabel), figs, "fig7a_all_budget_levelA")
    save_fig(fig_bars(S, G, err_col, a.chem_acc, ylabel), figs, "fig7b_all_budget_theta_star_bars")
    save_fig(fig_bias(S, G), figs, "fig7c_all_budget_theta_star_bias")
    t = levelA_table(S, G, err_col, root)
    print(t[t["point_type"] == "theta_star"].pivot_table(index="R", columns="model", values="median_err_mHa").round(1).to_string())
    mae_table(main_dir, root, name, a.feature_mode)


if __name__ == "__main__":
    main()
