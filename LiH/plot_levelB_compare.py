#!/usr/bin/env python3
"""
plot_levelB_compare.py -- bar plot Level B: semua method dalam satu gambar
================================================================================
Gabungkan beberapa levelB.csv (baris lama + baru), lalu gambar:
  panel kiri : median |E - E_exact| per method (bar) + titik tiap run + rentang min-max (skala log)
  panel kanan: selisih berpasangan terhadap noisy per run (E_method - E_noisy), median sebagai bar
               (negatif = lebih baik dari noisy; x0 dan benih SPSA sama per (R, run))

Pemakaian:
  python plot_levelB_compare.py --csv out_lih/fp_x/results/levelB.csv out_lih_v2/fp_x/results/levelB.csv \
         out_lih_v3/fp_x/results/levelB.csv --out figs_levelB
Keluaran: fig8_levelB_compare.{png,pdf}, levelB_merged_all.csv, levelB_all_summary.csv
================================================================================
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

SURFACE, INK, INK2, GRID, GRAY = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de", "#8a8984"
# urutan tampil -> (label, warna); warna mengikuti entitas (sama dengan fig7)
ORDER = [
    ("noisy",          "noisy (unmitigated)",         GRAY),
    ("all",            "RF-QEM all · 2,000 circuits",  "#2a78d6"),
    ("all_n23400",     "RF-QEM all · 23,400 circuits", "#c2338a"),
    ("single__IIIIIZ", "max variance (IIIIIZ)",        "#eb6834"),
    ("single__YZYYZY", "min variance (YZYYZY)",        "#1baf7a"),
    ("single__IIIYIY", "min variance global (IIIYIY)", "#7a4fd1"),
]


def load(paths):
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    dup = d.duplicated(["R", "run", "method"], keep="last")
    if dup.any():
        print(f"[info] {dup.sum()} baris duplikat (R,run,method) dibuang (dipakai yang terakhir)")
        d = d[~dup]
    for c in ("maxiter", "optimizer"):
        if d[c].nunique() > 1:
            print(f"[warn] kolom {c} tidak seragam: {sorted(d[c].astype(str).unique())}; pairing tidak sebanding")
    return d


def style(ax, ylabel, title):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="figs_levelB")
    ap.add_argument("--R", type=float, default=1.6)
    ap.add_argument("--chem-acc", type=float, default=1.6)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    d = load(a.csv)
    d = d[np.isclose(d["R"], a.R)]
    d.to_csv(os.path.join(a.out, "levelB_merged_all.csv"), index=False)
    S = [(m, lab, c) for m, lab, c in ORDER if m in set(d["method"])]
    base = d[d["method"] == "noisy"].set_index("run")["err_vs_exact_mHa"]

    rows = []
    for m, lab, _ in S:
        e = d[d["method"] == m].set_index("run")["err_vs_exact_mHa"]
        q1, med, q3 = np.percentile(e, [25, 50, 75])
        diff = (e - base).dropna()
        rows.append(dict(method=m, n_runs=len(e), median_mHa=med, q1_mHa=q1, q3_mHa=q3, min_mHa=e.min(),
                         max_mHa=e.max(), mean_mHa=e.mean(),
                         paired_median_diff_mHa=np.nan if m == "noisy" else diff.median(),
                         frac_better_than_noisy=np.nan if m == "noisy" else float((diff < 0).mean())))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(a.out, "levelB_all_summary.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), facecolor=SURFACE,
                                   gridspec_kw=dict(width_ratios=[1.15, 1]))
    x = np.arange(len(S))
    # ---- panel kiri: error absolut (log) ----
    for i, (m, lab, c) in enumerate(S):
        e = d[d["method"] == m]["err_vs_exact_mHa"].values
        med = np.median(e)
        ax1.bar(i, med, 0.62, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=lab)
        ax1.vlines(i, e.min(), e.max(), color=INK2, linewidth=1.3, zorder=4)
        jit = np.linspace(-0.12, 0.12, len(e))
        ax1.scatter(i + jit, e, s=22, color=SURFACE, edgecolor=INK2, linewidth=0.9, zorder=5)
        ax1.annotate(f"{med:.3g}", (i, e.max()), xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax1.axhline(a.chem_acc, color=INK2, linestyle=":", linewidth=1.2)
    ax1.annotate(f"chemical accuracy ({a.chem_acc:g} mHa)", xy=(0.015, a.chem_acc), xycoords=("axes fraction", "data"),
                 xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2,
                 bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=10)
    ax1.set_yscale("log")
    ax1.set_ylim(1, 900)
    ax1.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_xticks(x)
    ax1.set_xticklabels([""] * len(S))
    style(ax1, r"$|E(\theta_{final}) - E_{exact}|$ (mHa)",
          f"Full VQE (SPSA), R = {a.R:g} Å: median, tiap run (titik), min–max")
    # ---- panel kanan: selisih berpasangan vs noisy ----
    for i, (m, lab, c) in enumerate(S):
        if m == "noisy":
            continue
        e = d[d["method"] == m].set_index("run")["err_vs_exact_mHa"]
        diff = (e - base).dropna()
        med = diff.median()
        ax2.bar(i, med, 0.62, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        jit = np.linspace(-0.12, 0.12, len(diff))
        ax2.scatter(i + jit, diff.values, s=22, color=SURFACE, edgecolor=INK2, linewidth=0.9, zorder=5)
        ax2.annotate(f"{med:+.3g}", (i, max(med, diff.max())), xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax2.axhline(0, color=INK2, linewidth=1.0, zorder=4)
    ax2.set_yscale("symlog", linthresh=10)
    ax2.set_xlim(0.5, len(S) - 0.5)
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax2.set_xticks(x)
    ax2.set_xticklabels([""] * len(S))
    ax2.annotate("lebih baik dari noisy", xy=(0.99, 0.02), xycoords="axes fraction", ha="right", va="bottom",
                 fontsize=8, color=INK2)
    style(ax2, r"$E_{method} - E_{noisy}$ per run (mHa), skala symlog", "Selisih berpasangan terhadap noisy (negatif = lebih baik)")
    ax2.set_ylim(-60, 900)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in S]
    fig.legend(h, [lab for _, lab, _ in S], loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3,
               frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(a.out, f"fig8_levelB_compare.{ext}")
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print("saved:", p)
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
