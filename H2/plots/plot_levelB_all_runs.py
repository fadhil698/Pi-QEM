#!/usr/bin/env python3
"""Level B box plots (LiH and H2) showing ALL SPSA runs, without outlier removal.

Metric : E_mit,VQE - E_exact = obj_final - E_exact (mHa, signed), where
         E_exact = E_final_ideal - err_vs_exact_mHa / 1000
Input  : results/levelB.csv of the two fingerprints in FIGURES (read-only)
Output : Fig_<mol>_LevelB_all_runs.png (400 dpi) in outdir

Every run is drawn with the same marker and enters the mean, median and box.
Whiskers reach the most extreme run within 1.5 IQR, so points can lie beyond them.

usage:  python plot_levelB_all_runs.py [outdir]      # default outdir: figures/ next to this script
Needs numpy, pandas, matplotlib only.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

FIGURES = [
    dict(mol="LiH", run="LiH/out_lih/fp_169caeff7f70", title=r"LiH, $R=1.6$ Å",
         piqem="single__IIIIIZ", glob="single__YZYYZY"),
    dict(mol="H2", run="H2/out_h2_v2/fp_64051b2240f1", title=r"H$_2$, $R=0.74$ Å",
         piqem="single__IIIZ", glob="single__YYYY"),
]
COLORS = ["#6e6e6e", "#0072B2", "#D55E00", "#009E73"]      # noisy, RF-QEM, Pi-QEM, global
OFFSETS = [-.2, .07, -.07, .2, 0, -.14, .14]               # fixed horizontal spread (no randomness)

plt.rcParams.update({
    "font.family": "DejaVu Serif", "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})


def load_runs(path, methods):
    """Table run x method of the signed final energy error (mHa); stops if any run is missing."""
    d = pd.read_csv(path)
    d = d[d["method"].isin(methods)]
    if d["maxiter"].nunique() != 1:
        sys.exit(f"{path}: more than one maxiter; runs with different settings must not be mixed")
    d = d.assign(err=(d["obj_final"] - d["E_final_ideal"]) * 1e3 + d["err_vs_exact_mHa"])
    w = d.pivot(index="run", columns="method", values="err").reindex(columns=methods)
    if w.isna().any().any():
        sys.exit(f"{path}: some methods lack runs:\n{w.isna().sum()}")
    return w


def draw(cfg, outdir):
    methods = ["noisy", "all", cfg["piqem"], cfg["glob"]]
    w = load_runs(REPO / cfg["run"] / "results" / "levelB.csv", methods)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for i, (m, c) in enumerate(zip(methods, COLORS)):
        x = w[m].to_numpy()
        ax.boxplot([x], positions=[i], widths=.56, showfliers=False, patch_artist=True,   # runs drawn below
                   boxprops=dict(facecolor=c, alpha=.3, edgecolor=c), medianprops=dict(color="k", lw=1.6),
                   whiskerprops=dict(color=".2", lw=.8), capprops=dict(color=".2", lw=.8))
        off = np.empty(len(x))
        off[np.argsort(x)] = np.resize(OFFSETS, len(x))
        ax.scatter(i + off, x, s=11, color=c, alpha=.85, lw=0, zorder=4)
        ax.scatter([i], [x.mean()], marker="D", s=22, facecolor="white", edgecolor="k", lw=.9, zorder=6)
        print(f"{cfg['mol']:4s} {m:16s} n={len(x):3d}  mean={x.mean():6.1f}  median={np.median(x):6.1f} mHa")
    ax.axhline(0, color=".35", ls="--", lw=.8, zorder=1)
    name = lambda s: f"({s.replace('single__', '')})"
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Noisy", "RF-QEM\n(all)", "Pi-QEM\n" + name(cfg["piqem"]), "Global\n" + name(cfg["glob"])])
    ax.set_xlim(-.55, 3.55)
    lo, hi = w.to_numpy().min(), w.to_numpy().max()
    ax.set_ylim(min(lo, 0) - .08 * (hi - lo), hi + .12 * (hi - lo))
    ax.set_ylabel(r"$E_{\mathrm{mit,VQE}}-E_{\mathrm{exact}}$ (mHa)")
    ax.set_title(f"{cfg['title']}  ({len(w)} runs per method)")
    handles = [Line2D([], [], color="k", lw=1.6, label="Median"),
               Line2D([], [], ls="", marker="D", mfc="white", mec="k", ms=4.5, label="Mean"),
               Line2D([], [], ls="", marker="o", color=".4", ms=3.5, label="Individual run")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, -.01), ncol=3, columnspacing=1,
               handletextpad=.3, handlelength=1.1, fontsize=7)
    fig.subplots_adjust(bottom=.16, left=.17, right=.99, top=.92)
    out = outdir / f"Fig_{cfg['mol']}_LevelB_all_runs.png"
    fig.savefig(out)
    plt.close(fig)
    print("saved:", out)


if __name__ == "__main__":
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    for cfg in FIGURES:
        draw(cfg, outdir)
