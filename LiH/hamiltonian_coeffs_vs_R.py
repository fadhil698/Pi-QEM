#!/usr/bin/env python3
"""
hamiltonian_coeffs_vs_R.py -- perubahan koefisien c_k Hamiltonian (H2 dan LiH) terhadap bond length
================================================================================
Membangun Hamiltonian qubit (STO-3G, Jordan-Wigner) untuk beberapa bond length, lalu menampilkan
bagaimana koefisien c_k tiap suku Pauli berubah terhadap R.

Konvensi SAMA dengan pipeline Anda:
  H2   : PySCFDriver("H 0 0 0; H 0 0 R"), sto3g, JordanWignerMapper -> 4 qubit
         (seperti ML_QEM/qem_pipeline.py::H2HamiltonianGenerator)
  LiH  : PySCFDriver("Li 0 0 0; H 0 0 R"), sto3g, FreezeCoreTransformer, JordanWignerMapper
         6q  = freeze core + remove orbital [3, 4]  (default, seperti lih_qem/hamiltonian.py)
         10q = freeze core saja ; 12q = full space
  Koefisien identitas (I...I) dipisah dari suku non-identitas, dan "shift" (nuclear repulsion
  [+ frozen core]) dilaporkan terpisah. Label Pauli memakai urutan qiskit (qubit 0 = paling kanan).

Keluaran (di --out-dir):
  <mol>_coeffs_long.csv     R, label, weight, coeff
  <mol>_coeffs_wide.csv     baris = suku, kolom = R (urut menurut max|c|)
  <mol>_constants.csv       R, identity, shift
  <mol>_coeffs_lines.{png,pdf}     c_k(R) untuk --top-k suku dengan |c| terbesar
  <mol>_coeffs_heatmap.{png,pdf}   peta c_k (bertanda) untuk --top-n suku
  <mol>_coeffs_by_weight.{png,pdf} jumlah |c| per Pauli weight terhadap R
  Ringkasan di terminal: top-5 |c| per R, suku yang berganti tanda, perubahan peringkat teratas.

Pemakaian:
  python hamiltonian_coeffs_vs_R.py                                  # H2 dan LiH, R default
  python hamiltonian_coeffs_vs_R.py --molecule H2 --h2-R 0.5 0.735 1.5 3.0
  python hamiltonian_coeffs_vs_R.py --molecule LiH --lih-R 1.0 1.6 2.4 3.2 --top-k 10
  python hamiltonian_coeffs_vs_R.py --lih-cache-dir lih_qem/hamiltonians   # pakai cache pipeline LiH
  python hamiltonian_coeffs_vs_R.py --demo                           # data SINTETIS, hanya uji plot

Kebutuhan: numpy, pandas, matplotlib; qiskit-nature (0.7.x) + pyscf untuk membangun Hamiltonian.
Hasil build disimpan di --cache-dir (JSON per molekul/R), jadi run berikutnya tidak memanggil PySCF lagi.
================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_R = {"H2": [0.5, 0.735, 1.0, 1.5, 2.0, 2.5, 3.0], "LiH": [1.0, 1.6, 2.0, 2.4, 2.8, 3.2]}
ATOM = {"H2": "H 0 0 0; H 0 0 {r}", "LiH": "Li 0 0 0; H 0 0 {r}"}
LIH_SPACES = {"6q": dict(freeze_core=True, remove=[3, 4]),
              "10q": dict(freeze_core=True, remove=None),
              "12q": dict(freeze_core=False, remove=None)}

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#8b5cf6", "#eda100", "#d6558f", "#0aa5b8", "#52514e",
           "#7a9a01", "#a0522d"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h", "<", ">"]


# ----------------------------------------------------------------------------
# Membangun Hamiltonian
# ----------------------------------------------------------------------------
def weight_of(label: str) -> int:
    return sum(c != "I" for c in label)


def split_identity(labels, coeffs, n):
    """Pisahkan koefisien identitas dari suku non-identitas (sama dengan lih_qem/hamiltonian.py)."""
    ident = "I" * n
    coeffs = np.asarray(coeffs, float)
    keep = np.abs(coeffs) > 1e-10
    labels = [l for l, k in zip(labels, keep) if k]
    coeffs = coeffs[keep]
    id_c = float(sum(c for l, c in zip(labels, coeffs) if l == ident))
    pairs = [(l, float(c)) for l, c in zip(labels, coeffs) if l != ident]
    return [p[0] for p in pairs], [p[1] for p in pairs], id_c


def build_qiskit(mol: str, r: float, space: str) -> dict:
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.transformers import FreezeCoreTransformer
    from qiskit_nature.units import DistanceUnit

    problem = PySCFDriver(atom=ATOM[mol].format(r=r), basis="sto3g", charge=0, spin=0,
                          unit=DistanceUnit.ANGSTROM).run()
    if mol == "LiH":
        spec = LIH_SPACES[space]
        if spec["freeze_core"] or spec["remove"]:
            problem = FreezeCoreTransformer(freeze_core=spec["freeze_core"],
                                            remove_orbitals=spec["remove"]).transform(problem)
    qop = JordanWignerMapper().map(problem.hamiltonian.second_q_op()).simplify()
    shift = float(sum(problem.hamiltonian.constants.values()))   # nuclear repulsion (+ frozen core)
    n = 2 * int(problem.num_spatial_orbitals)
    labels, coeffs, id_c = split_identity(qop.paulis.to_labels(), np.real(qop.coeffs), n)
    return dict(labels=labels, coeffs=coeffs, identity=id_c, shift=shift, n_qubits=n)


def build_demo(mol: str, r: float, space: str) -> dict:
    """DATA SINTETIS (bukan fisika) -- hanya untuk menguji plot tanpa qiskit."""
    n = 4 if mol == "H2" else 6
    rng = np.random.default_rng(0)
    labels = sorted({"".join(rng.choice(list("IXYZ"), n)) for _ in range(14 if n == 4 else 70)} - {"I" * n})
    a = rng.normal(0, 0.25, len(labels))
    b = rng.uniform(0.2, 1.2, len(labels))
    ph = rng.uniform(0, 3, len(labels))
    coeffs = a * np.exp(-b * r) + 0.05 * np.sin(ph + r)
    return dict(labels=labels, coeffs=[float(c) for c in coeffs], identity=-0.2 - 0.05 * r,
                shift=1.0 / r, n_qubits=n)


def get_problem(mol, r, space, cache_dir, lih_cache_dir, demo):
    if demo:
        return build_demo(mol, r, space)
    os.makedirs(cache_dir, exist_ok=True)
    own = os.path.join(cache_dir, f"coeffs_{mol}_{space if mol == 'LiH' else 'full'}_R{r:.3f}.json")
    if os.path.exists(own):
        with open(own) as f:
            return json.load(f)
    if mol == "LiH" and lih_cache_dir:                     # format cache lih_qem/hamiltonian.py
        theirs = os.path.join(lih_cache_dir, f"problem_LiH_{space}_R{r:.3f}.json")
        if os.path.exists(theirs):
            with open(theirs) as f:
                d = json.load(f)
            return dict(labels=d["labels"], coeffs=d["coeffs"], identity=d["identity"],
                        shift=d["shift"], n_qubits=d["n_qubits"])
    print(f"[build] {mol} R={r} Å (qiskit-nature + PySCF) ...", flush=True)
    try:
        d = build_qiskit(mol, r, space)
    except ImportError as e:
        sys.exit(f"Butuh qiskit-nature dan pyscf untuk membangun Hamiltonian ({e}). "
                 f"Pasang keduanya, atau pakai --lih-cache-dir / --demo.")
    with open(own, "w") as f:
        json.dump(d, f)
    return d


# ----------------------------------------------------------------------------
# Tabel
# ----------------------------------------------------------------------------
def collect(mol, Rs, space, cache_dir, lih_cache_dir, demo):
    rows, consts = [], []
    for r in Rs:
        p = get_problem(mol, r, space, cache_dir, lih_cache_dir, demo)
        for l, c in zip(p["labels"], p["coeffs"]):
            rows.append(dict(molecule=mol, R=r, label=l, weight=weight_of(l), coeff=float(c)))
        consts.append(dict(molecule=mol, R=r, identity=p["identity"], shift=p["shift"],
                           n_qubits=p["n_qubits"], n_terms=len(p["labels"])))
    return pd.DataFrame(rows), pd.DataFrame(consts)


def wide_table(long: pd.DataFrame) -> pd.DataFrame:
    w = long.pivot_table(index="label", columns="R", values="coeff", aggfunc="sum").fillna(0.0)
    order = w.abs().max(axis=1).sort_values(ascending=False).index
    return w.loc[order]


def report(mol, long, wide, consts):
    Rs = list(wide.columns)
    print(f"\n{'=' * 78}\n{mol}: {len(wide)} suku non-identitas, R = {Rs}\n{'=' * 78}")
    print(consts[["R", "identity", "shift", "n_terms"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nTop-5 |c| per bond length (label  c  [weight]):")
    tops = []
    for r in Rs:
        s = wide[r].reindex(wide[r].abs().sort_values(ascending=False).index).head(5)
        print(f"  R={r:<6g} " + " | ".join(f"{l} {c:+.4f} [w{weight_of(l)}]" for l, c in s.items()))
        tops.append(s.index[0])
    if len(set(tops)) > 1:
        print(f"\n  Suku dengan |c| terbesar BERGANTI menurut R: " + " -> ".join(f"{r:g}:{t}" for r, t in zip(Rs, tops)))
    else:
        print(f"\n  Suku dengan |c| terbesar sama di semua R: {tops[0]}")
    flips = wide[(wide.min(axis=1) < -1e-10) & (wide.max(axis=1) > 1e-10)]
    print(f"  Suku yang berganti tanda antar-R: {len(flips)}"
          + (f"  (mis. {', '.join(flips.index[:8])})" if len(flips) else ""))
    rng = (wide.max(axis=1) - wide.min(axis=1)).sort_values(ascending=False).head(5)
    print("  Perubahan terbesar (max - min c): " + ", ".join(f"{l} {v:.4f}" for l, v in rng.items()))


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def _style(ax, xlabel, ylabel, title):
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


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"{name}.{ext}")
        fig.savefig(p, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("saved:", os.path.join(out, name + ".png"))


def plot_lines(mol, wide, top_k, out, tag):
    Rs = np.array(wide.columns, float)
    top = wide.head(top_k)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor=SURFACE)
    for i, (l, row) in enumerate(top.iterrows()):
        ax.plot(Rs, row.values, color=PALETTE[i % len(PALETTE)], marker=MARKERS[i % len(MARKERS)],
                markersize=6, linewidth=1.8, label=f"{l}  (w{weight_of(l)})", zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(Rs)
    ax.set_xticklabels([f"{r:g}" for r in Rs])
    _style(ax, "bond length R (Å)", "coefficient $c_k$ (Ha)",
           f"{mol}{tag}: coefficients of the {len(top)} Pauli terms with the largest |c| (non-identity)")
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5,
                    prop={"family": "monospace", "size": 8.5}, labelcolor=INK2)
    _save(fig, out, f"{mol}_coeffs_lines")


def plot_heatmap(mol, wide, top_n, out, tag):
    sub = wide.head(top_n)
    Rs = list(sub.columns)
    vmax = float(np.abs(sub.values).max())
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(Rs), 0.5 + 0.27 * len(sub)), facecolor=SURFACE)
    im = ax.imshow(sub.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(Rs)))
    ax.set_xticklabels([f"{r:g}" for r in Rs], fontsize=9, color=INK2)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([f"{l} (w{weight_of(l)})" for l in sub.index], fontsize=8, family="monospace", color=INK2)
    if len(sub) * len(Rs) <= 220:
        for i in range(len(sub)):
            for j in range(len(Rs)):
                v = sub.values[i, j]
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.6 * vmax else INK2)
    ax.set_xlabel("bond length R (Å)", color=INK2, fontsize=10)
    ax.set_title(f"{mol}{tag}: signed coefficient $c_k$ (Ha), top {len(sub)} by max |c|", color=INK,
                 fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, out, f"{mol}_coeffs_heatmap")


def plot_by_weight(mol, long, out, tag):
    g = long.assign(a=long["coeff"].abs()).groupby(["weight", "R"])["a"].sum().unstack("R")
    Rs = np.array(g.columns, float)
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=SURFACE)
    for i, (w, row) in enumerate(g.iterrows()):
        ax.plot(Rs, row.values, color=PALETTE[i % len(PALETTE)], marker=MARKERS[i % len(MARKERS)],
                linewidth=1.8, markersize=6, markeredgecolor=SURFACE, markeredgewidth=0.8,
                label=f"weight {w}  ({int((long[(long.weight == w) & (long.R == Rs[0])]).shape[0])} terms at R={Rs[0]:g})")
    ax.set_xticks(Rs)
    ax.set_xticklabels([f"{r:g}" for r in Rs])
    _style(ax, "bond length R (Å)", r"$\sum_k |c_k|$ over terms of that weight (Ha)",
           f"{mol}{tag}: total coefficient magnitude per Pauli weight")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5, labelcolor=INK2)
    _save(fig, out, f"{mol}_coeffs_by_weight")


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--molecule", default="both", choices=["H2", "LiH", "both"])
    ap.add_argument("--h2-R", type=float, nargs="+", default=DEFAULT_R["H2"], help="bond length H2 (Å)")
    ap.add_argument("--lih-R", type=float, nargs="+", default=DEFAULT_R["LiH"], help="bond length LiH (Å)")
    ap.add_argument("--lih-space", default="6q", choices=list(LIH_SPACES))
    ap.add_argument("--top-k", type=int, default=8, help="jumlah suku pada plot garis")
    ap.add_argument("--top-n", type=int, default=25, help="jumlah suku pada heatmap")
    ap.add_argument("--out-dir", default="coeff_vs_R")
    ap.add_argument("--cache-dir", default="coeff_cache", help="cache hasil build (JSON)")
    ap.add_argument("--lih-cache-dir", default=None,
                    help="folder cache pipeline LiH (lih_qem/hamiltonians) untuk dipakai ulang")
    ap.add_argument("--demo", action="store_true", help="data SINTETIS untuk menguji plot (bukan fisika)")
    a = ap.parse_args(argv)

    os.makedirs(a.out_dir, exist_ok=True)
    mols = ["H2", "LiH"] if a.molecule == "both" else [a.molecule]
    for mol in mols:
        Rs = sorted(set(a.h2_R if mol == "H2" else a.lih_R))
        space = a.lih_space
        tag = " [DEMO: synthetic]" if a.demo else (f" ({space})" if mol == "LiH" else "")
        long, consts = collect(mol, Rs, space, a.cache_dir, a.lih_cache_dir, a.demo)
        wide = wide_table(long)
        long.to_csv(os.path.join(a.out_dir, f"{mol}_coeffs_long.csv"), index=False)
        wide.to_csv(os.path.join(a.out_dir, f"{mol}_coeffs_wide.csv"))
        consts.to_csv(os.path.join(a.out_dir, f"{mol}_constants.csv"), index=False)
        report(mol, long, wide, consts)
        plot_lines(mol, wide, a.top_k, a.out_dir, tag)
        plot_heatmap(mol, wide, a.top_n, a.out_dir, tag)
        plot_by_weight(mol, long, a.out_dir, tag)


if __name__ == "__main__":
    main()
