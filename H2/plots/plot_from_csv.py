#!/usr/bin/env python3
"""Regenerate the 4 PRA figures (H2/LiH x Level A/Level B) from the 4 data CSVs only.

Input  (default: current folder):
  Fig_H2_LevelA_data.csv   Fig_H2_LevelB_data.csv
  Fig_LiH_LevelA_data.csv  Fig_LiH_LevelB_data.csv
Output : Fig_<mol>_Level<A|B>.{pdf,png,tiff}  (600 dpi) in outdir (created if missing)

usage:  python plot_from_csv.py [indir] [outdir]
        python plot_from_csv.py                 # indir=. , outdir=./figures
"""
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

indir = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(indir, "figures")
os.makedirs(out, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
W1 = 3.5  # APS single column (3.375 in), rounded

STY = {  # Okabe-Ito + marker/hatch (readable in grayscale)
    "noisy":  dict(c="#6e6e6e", m="x", h=None,   lab="Noisy"),
    "rf":     dict(c="#0072B2", m="o", h="////", lab="RF-QEM (all)"),
    "piqem":  dict(c="#D55E00", m="s", h=None,   lab="Pi-QEM (max variance)"),
    "global": dict(c="#009E73", m="^", h="xxxx", lab="Global observable (negative baseline)"),
}
ORDER = ["noisy", "rf", "piqem", "global"]
YMAX_A = {"H2": 20, "LiH": 40}   # y-limit Level A; mol lain -> otomatis


def tidy(ax):
    for s in ("top", "right", "bottom", "left"):   # border kotak penuh
        ax.spines[s].set_visible(True)
    ax.tick_params(which="both", top=True, right=True)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {}), ("tiff", dict(pil_kwargs={"compression": "tiff_lzw"}))):
        fig.savefig(f"{out}/{name}.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


def fmt_R(r):
    return f"{r:.1f}" if float(r).is_integer() else f"{r:g}"


def make_a(mol, d):
    fig, ax = plt.subplots(figsize=(W1, 2.95))
    series = [k for k in ORDER if k in set(d["series"])]
    Rs = sorted(d["R"].unique())
    n, dx = len(series), 0.17
    for i, k in enumerate(series):
        s = d[d["series"] == k].sort_values("R")
        x = np.arange(len(Rs)) + (i - (n - 1) / 2) * dx
        st = STY[k]
        ax.errorbar(x, s["mean_mHa"], yerr=s["sem_mHa"], fmt="none", ecolor=st["c"], elinewidth=0.7,
                    capsize=1.6, capthick=0.7, zorder=3)
        filled = st["m"] != "x"
        ax.plot(x, s["mean_mHa"], ls="none", marker=st["m"], ms=5.2 if filled else 5.8,
                mfc=st["c"] if filled else "none", mec=st["c"], mew=0.7 if filled else 1.1, zorder=4)
    ymax = YMAX_A.get(mol, float((d["mean_mHa"] + d["sem_mHa"]).max()) * 1.3)
    ax.set_xticks(range(len(Rs)))
    ax.set_xticklabels([fmt_R(r) for r in Rs])
    ax.set_xlim(-0.55, len(Rs) - 0.45)
    ax.set_yscale("log")
    ax.set_ylim(2, ymax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([2, 5, 10, 20, 40] if ymax > 20 else [2, 5, 10, 20])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"Bond length $R$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"MAE $|E-E_{\mathrm{ideal}}(\boldsymbol{\theta})|$ (mHa)")
    tidy(ax)
    handles = [Line2D([], [], color=STY[k]["c"], ls="none", marker=STY[k]["m"], ms=5,
                      mfc=STY[k]["c"] if STY[k]["m"] != "x" else "none",
                      mew=0.7 if STY[k]["m"] != "x" else 1.1, label=STY[k]["lab"]) for k in series]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02),
               columnspacing=1.0, handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    fig.subplots_adjust(top=0.84 if len(series) <= 4 else 0.79, bottom=0.17, left=0.19, right=0.985)
    save(fig, f"Fig_{mol}_LevelA")


def tick_label(k, method):
    if k == "noisy":
        return "Noisy"
    if k == "rf":
        return "RF-QEM\n(all)"
    obs = method.replace("single__", "")
    return f"{'Pi-QEM' if k == 'piqem' else 'Global Obs'}\n({obs})"


def make_b(mol, d):
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    rng = np.random.default_rng(1)
    series = [k for k in ORDER if k in set(d["series"])]
    ticks = []
    for i, k in enumerate(series):
        r = d[d["series"] == k].iloc[0]
        st = STY[k]
        c = st["c"]
        runs = np.array([float(x) for x in str(r["runs_mHa"]).split(";")])
        # box (Q1-Q3), whiskers (<=1.5 IQR), mean line: sama persis dengan matplotlib boxplot
        ax.add_patch(Rectangle((i - 0.28, r["q1_mHa"]), 0.56, r["q3_mHa"] - r["q1_mHa"], facecolor=c,
                               alpha=0.30 if st["h"] is None else 0.22, edgecolor=c, linewidth=0, hatch=st["h"], zorder=2))
        ax.add_patch(Rectangle((i - 0.28, r["q1_mHa"]), 0.56, r["q3_mHa"] - r["q1_mHa"], fill=False,
                               edgecolor=c, lw=0.8, zorder=3))
        ax.plot([i, i], [r["whisker_lo_mHa"], r["q1_mHa"]], color=c, lw=0.8, zorder=2)
        ax.plot([i, i], [r["q3_mHa"], r["whisker_hi_mHa"]], color=c, lw=0.8, zorder=2)
        for w in (r["whisker_lo_mHa"], r["whisker_hi_mHa"]):
            ax.plot([i - 0.14, i + 0.14], [w, w], color=c, lw=0.8, zorder=2)
        ax.hlines(r["mean_mHa"], i - 0.28, i + 0.28, colors=c, lw=1.0, zorder=5)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(runs)), runs, s=4.5 if len(runs) > 8 else 7, color=c,
                   edgecolor="white", linewidth=0.25, zorder=4, alpha=0.95)
        ticks.append(tick_label(k, r["method"]))
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels(ticks, linespacing=1.0)
    ax.set_xlim(-0.6, len(series) - 0.4)
    ax.set_ylim(0, None)
    ax.margins(y=0.06)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(r"Final error $|E_{\mathrm{ideal}}(\boldsymbol{\theta}_{\mathrm{final}})-E_{\mathrm{exact}}|$ (mHa)")
    ax.legend(handles=[Line2D([], [], color="0.25", lw=1.0, label="Mean"),
                       Line2D([], [], color="0.25", ls="none", marker="o", ms=2.5, label="Individual runs")],
              loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
    tidy(ax)
    fig.subplots_adjust(top=0.97, bottom=0.17, left=0.19, right=0.985)
    save(fig, f"Fig_{mol}_LevelB")


for mol in ("H2", "LiH"):
    for lvl, fn in (("A", make_a), ("B", make_b)):
        p = os.path.join(indir, f"Fig_{mol}_Level{lvl}_data.csv")
        if not os.path.exists(p):
            sys.exit(f"File tidak ditemukan: {p}\nJalankan dari folder yang berisi 4 file *_data.csv, atau beri indir sebagai argumen.")
        fn(mol, pd.read_csv(p))
print(f"Selesai -> {os.path.abspath(out)}")