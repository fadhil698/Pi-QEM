#!/usr/bin/env python3
"""
fig_scatter.py -- scatter plot prediksi vs ideal (Fig. 9 paper) dari fingerprint TERBARU
================================================================================
Jalankan dari dalam folder H2 (sama seperti run_h2.py):

    python fig_scatter.py                       # fingerprint terbaru, Pi-QEM vs ideal (+ noisy)
    python fig_scatter.py --list                # tampilkan semua fingerprint dan mana yang terbaru
    python fig_scatter.py --fp f467302ad08c     # pakai fingerprint tertentu
    python fig_scatter.py --data testpool       # pool test independen, 14 suku (generalization)
    python fig_scatter.py --models piqem,rf,global --data testpool --layout panels

Fingerprint terbaru = fp terakhir di run_history_h2.log yang foldernya (out_h2*/fp_<hash>/)
punya models/ dan pool/. Bila log tidak ada/tidak cocok: folder dengan file model paling baru.

Sumber data (--data):
  split     (default) 20% data latih yang DITAHAN saat training (train_test_split yang sama dengan
            train.fit_rf: test_size dan random_state dari config_used.json). R^2 di grafik = test_r2
            di results/train_metrics.csv. Tiap model memakai held-out split-nya sendiri; titik noisy
            diambil dari split model pertama di --models.
  testpool  pool/test (n_test_per_term per suku, tidak pernah dipakai training). --terms subset
            (default: suku latih model pertama) atau --terms all (semua suku Hamiltonian;
            menunjukkan generalization ke suku di luar subset). Semua model dievaluasi pada titik yang sama.

Model (--models, dipisah koma): piqem = role max_variance (Pi-QEM), rf = set 'all' (RF-QEM),
global = negative baseline (min_variance_global / min_variance / max_variance_maxweight),
atau nama set langsung (mis. single__IIZI).
Feature mode (--mode): default 'none' = [noisy, theta] (Eq. 21 paper) bila modelnya ada,
selain itu mode pertama di train.feature_modes.

Keluaran (default <fp>/figures/): <name>.pdf, <name>.png (600 dpi) dan <name>_data.csv (titik yang digambar).
Hanya butuh numpy, pandas, scikit-learn, joblib, matplotlib (tanpa qiskit).
================================================================================
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = "run_history_h2.log"

# gaya PRA/APS -- sama dengan plots.py (PRA_RC / PRA)
W1 = 3.5
PRA_RC = {
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
}
STYLE = {
    "noisy":  dict(c="#6e6e6e", m="x", lab="Noisy"),
    "rf":     dict(c="#0072B2", m="o", lab="RF-QEM (all)"),
    "piqem":  dict(c="#D55E00", m="s", lab="Pi-QEM (max variance)"),
    "global": dict(c="#009E73", m="^", lab="Global observable (neg. baseline)"),
    "other":  dict(c="#CC79A7", m="D", lab=None),
}
ROLE_PREF = {"piqem": ("max_variance",),
             "global": ("min_variance_global", "min_variance", "max_variance_maxweight")}
DIAG_COLOR = "#C0392B"


# ----------------------------------------------------------------------------
# Memilih fingerprint
# ----------------------------------------------------------------------------
def fp_dirs() -> dict:
    """{hash: [folder, ...]} untuk semua out_h2*/fp_<hash>/ di folder H2."""
    out = {}
    for d in sorted(glob.glob(os.path.join(HERE, "out_h2*", "fp_*"))):
        if os.path.isdir(d):
            out.setdefault(os.path.basename(d)[3:], []).append(d)
    return out


def usable(d: str) -> bool:
    return (os.path.isdir(os.path.join(d, "models")) and bool(glob.glob(os.path.join(d, "models", "*.joblib")))
            and os.path.isfile(os.path.join(d, "results", "observable_sets.json")))


def newest_model_time(d: str) -> float:
    files = glob.glob(os.path.join(d, "models", "*.joblib"))
    return max((os.path.getmtime(f) for f in files), default=0.0)


def log_order() -> list:
    """[(timestamp, fp)] dari run_history_h2.log, urut kronologis (baris terakhir = terbaru)."""
    f = os.path.join(HERE, LOG_FILE)
    if not os.path.isfile(f):
        return []
    rows = []
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^(\S+ \S+) \| stage=\S+ \| fp=([0-9a-f]+)", line)
            if m:
                rows.append((m.group(1), m.group(2)))
    return rows


def pick_dir_for_hash(h: str, dirs: dict) -> str | None:
    cands = [d for d in dirs.get(h, []) if usable(d)]
    if not cands:
        return None
    return max(cands, key=newest_model_time)       # hash sama di out_h2 dan out_h2_v2 -> yang paling baru


def latest_fingerprint(verbose=True) -> str:
    dirs = fp_dirs()
    if not dirs:
        sys.exit(f"Tidak ada folder out_h2*/fp_* di {HERE}. Jalankan script ini dari folder H2.")
    for ts, h in reversed(log_order()):
        d = pick_dir_for_hash(h, dirs)
        if d:
            if verbose:
                print(f"[fp] terbaru menurut {LOG_FILE}: fp_{h} (stage terakhir {ts}) -> {os.path.relpath(d, HERE)}")
            return d
    cands = [d for ds in dirs.values() for d in ds if usable(d)]
    if not cands:
        sys.exit("Tidak ada fingerprint yang punya models/*.joblib dan results/observable_sets.json. "
                 "Jalankan `python run_h2.py --stage train` dulu.")
    d = max(cands, key=newest_model_time)
    if verbose:
        print(f"[fp] {LOG_FILE} tidak cocok; memakai folder dengan model paling baru: {os.path.relpath(d, HERE)}")
    return d


def resolve_fp(arg: str | None) -> str:
    if not arg:
        return latest_fingerprint()
    if os.path.isdir(arg):
        return os.path.abspath(arg)
    h = arg[3:] if arg.startswith("fp_") else arg
    dirs = fp_dirs()
    d = pick_dir_for_hash(h, dirs)
    if d is None:
        sys.exit(f"fp_{h} tidak ditemukan (atau tanpa models/). Tersedia: {', '.join(sorted(dirs))}")
    return d


def list_fps():
    dirs, order = fp_dirs(), log_order()
    last = {}
    for ts, h in order:
        last[h] = ts
    latest = latest_fingerprint(verbose=False)
    print(f"{'fingerprint':<16} {'last log entry':<20} {'usable':<7} folder")
    for h in sorted(dirs, key=lambda k: last.get(k, "")):
        for d in dirs[h]:
            mark = "  <- terbaru" if os.path.samefile(d, latest) else ""
            print(f"fp_{h:<13} {last.get(h, '-'):<20} {str(usable(d)):<7} {os.path.relpath(d, HERE)}{mark}")


# ----------------------------------------------------------------------------
# Data dan model (meniru datagen.training_arrays / train.make_features / train.fit_rf)
# ----------------------------------------------------------------------------
def load_json(p):
    with open(p) as f:
        return json.load(f)


def load_pool(root, kind, label):
    f = os.path.join(root, "pool", kind, f"{label}.npz")
    if not os.path.isfile(f):
        return None
    z = np.load(f)
    return dict(theta=z["theta"], noisy=z["noisy"], ideal=z["ideal"])


def rows_for_term(n_train, k, i):
    return (n_train - i + k - 1) // k


def training_arrays(root, terms, n_train):
    k = len(terms)
    pools = []
    for i, t in enumerate(terms):
        p = load_pool(root, "train", t)
        need = rows_for_term(n_train, k, i)
        if p is None or len(p["noisy"]) < need:
            sys.exit(f"pool/train/{t}.npz punya {0 if p is None else len(p['noisy'])} baris, butuh {need}.")
        pools.append(p)
    P = pools[0]["theta"].shape[1]
    labels = np.empty(n_train, dtype=object)
    theta = np.empty((n_train, P)); noisy = np.empty(n_train); ideal = np.empty(n_train)
    for i, (t, p) in enumerate(zip(terms, pools)):
        m = rows_for_term(n_train, k, i)
        pos = i + k * np.arange(m)
        labels[pos] = t
        theta[pos] = p["theta"][:m]; noisy[pos] = p["noisy"][:m]; ideal[pos] = p["ideal"][:m]
    return labels, theta, noisy, ideal


def test_arrays(root, terms):
    L, T, N, I = [], [], [], []
    for t in terms:
        p = load_pool(root, "test", t)
        if p is None:
            sys.exit(f"pool/test/{t}.npz tidak ada; jalankan `python run_h2.py --stage data`.")
        L += [t] * len(p["noisy"]); T.append(p["theta"]); N.append(p["noisy"]); I.append(p["ideal"])
    return np.array(L, dtype=object), np.concatenate(T), np.concatenate(N), np.concatenate(I)


def make_features(noisy, thetas, labels, feature_names):
    cols = {"noisy_energy": np.asarray(noisy, float)}
    thetas = np.atleast_2d(np.asarray(thetas, float))
    for i in range(thetas.shape[1]):
        cols[f"param_{i}"] = thetas[:, i]
    chars = np.array([list(l) for l in labels])
    for pos in range(chars.shape[1]):
        for op in "IXYZ":
            cols[f"obs{pos}{op}"] = (chars[:, pos] == op).astype(int)
    X = pd.DataFrame(cols)
    missing = [c for c in feature_names if c not in X.columns]
    if missing:
        sys.exit(f"Fitur model tidak dikenali: {missing[:5]}")
    return X[list(feature_names)]


def resolve_set(key, sets):
    """'piqem' / 'rf' / 'global' / nama set -> (style_key, set_name)."""
    if key == "rf":
        return "rf", "all"
    if key in ROLE_PREF:
        for role in ROLE_PREF[key]:
            for name, s in sets.items():
                if s.get("kind") == "single" and role in s.get("roles", []):
                    return key, name
        sys.exit(f"Tidak ada set dengan role {ROLE_PREF[key]} di observable_sets.json")
    if key in sets:
        return "other", key
    sys.exit(f"Model '{key}' tidak dikenal. Pakai piqem, rf, global, atau salah satu: {', '.join(sets)}")


def pick_mode(root, set_name, cfg, want):
    avail = [os.path.basename(f)[len(set_name) + 2:-7]
             for f in glob.glob(os.path.join(root, "models", f"{set_name}__*.joblib"))]
    if not avail:
        sys.exit(f"Tidak ada model models/{set_name}__*.joblib")
    if want:
        if want not in avail:
            sys.exit(f"Mode '{want}' tidak ada untuk {set_name}; tersedia: {avail}")
        return want
    if "none" in avail:
        return "none"
    for m in cfg.get("train", {}).get("feature_modes", []):
        if m in avail:
            return m
    return sorted(avail)[0]


def short_label(sk, set_name, sets):
    st = STYLE[sk]
    terms = sets[set_name]["terms"]
    if sk == "rf":
        return st["lab"]
    lab = st["lab"] or set_name
    return f"{lab} [{terms[0]}]" if len(terms) == 1 else lab


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def draw_series(ax, x, y, sk, label, n_pts):
    st = STYLE[sk]
    ms = 9 if n_pts > 600 else 13 if n_pts > 200 else 18
    if st["m"] == "x":
        ax.scatter(x, y, s=ms, marker="x", c=st["c"], linewidths=0.6, alpha=0.55, zorder=2, label=label,
                   rasterized=n_pts > 2000)
    else:
        ax.scatter(x, y, s=ms, marker=st["m"], facecolors=st["c"], edgecolors="white", linewidths=0.25,
                   alpha=0.85, zorder=3, label=label, rasterized=n_pts > 2000)


def setup_axes(ax, lim, show_ylabel=True):
    ax.plot(lim, lim, ls="--", color=DIAG_COLOR, lw=0.8, zorder=4)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(r"Ideal expectation value $f_{\mathrm{ef}}(P_k)$")
    if show_ylabel:
        ax.set_ylabel(r"Predicted / noisy expectation value")
    loc = mticker.MultipleLocator(0.5 if lim[1] - lim[0] > 1.2 else 0.25)
    ax.xaxis.set_major_locator(loc); ax.yaxis.set_major_locator(loc)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(True)
    ax.tick_params(which="both", top=True, right=True)


def metric_text(y_true, y):
    return rf"$R^2={r2_score(y_true, y):.4f}$, MAE$={mean_absolute_error(y_true, y):.4f}$"


def plain_metric(y_true, y):
    return f"R2 = {r2_score(y_true, y):.4f}   MAE = {mean_absolute_error(y_true, y):.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp", help="hash fingerprint (mis. f467302ad08c) atau path folder fp_*; default: terbaru")
    ap.add_argument("--list", action="store_true", help="daftar fingerprint lalu keluar")
    ap.add_argument("--models", default="piqem", help="piqem,rf,global atau nama set (default: piqem)")
    ap.add_argument("--mode", help="feature_mode model (default: none bila ada)")
    ap.add_argument("--data", choices=["split", "testpool"], default="split")
    ap.add_argument("--terms", choices=["subset", "all"], default="subset", help="hanya untuk --data testpool")
    ap.add_argument("--no-noisy", action="store_true", help="jangan gambar titik noisy")
    ap.add_argument("--layout", choices=["overlay", "panels"], default="overlay",
                    help="overlay = satu panel (lebar 1 kolom); panels = satu panel per model")
    ap.add_argument("--outdir", help="default: <fp>/figures")
    ap.add_argument("--name", default="fig9_scatter_pred_vs_ideal")
    a = ap.parse_args()

    if a.list:
        list_fps(); return

    root = resolve_fp(a.fp)
    sets = load_json(os.path.join(root, "results", "observable_sets.json"))
    cfg_f = os.path.join(root, "results", "config_used.json")
    cfg = load_json(cfg_f) if os.path.isfile(cfg_f) else {}
    tcfg = cfg.get("train", {})
    n_train = cfg.get("data", {}).get("n_circuits", 2000)
    test_size, rstate = tcfg.get("test_size", 0.2), tcfg.get("random_state", 42)

    keys = [k.strip() for k in a.models.split(",") if k.strip()]
    specs = []
    for k in keys:
        sk, name = resolve_set(k, sets)
        mode = pick_mode(root, name, cfg, a.mode)
        rf = joblib.load(os.path.join(root, "models", f"{name}__{mode}.joblib"))
        specs.append(dict(sk=sk, set=name, mode=mode, rf=rf, label=short_label(sk, name, sets)))
        print(f"[model] {k:<7} -> {name}__{mode}  (suku latih: {', '.join(sets[name]['terms'])})")

    # titik evaluasi
    rows = []
    if a.data == "testpool":
        terms = sets[specs[0]["set"]]["terms"] if a.terms == "subset" else sets["all"]["terms"]
        L, T, N, I = test_arrays(root, terms)
        for sp in specs:
            sp.update(L=L, N=N, I=I, pred=sp["rf"].predict(make_features(N, T, L, sp["rf"].feature_names_in_)))
        desc = f"pool test, {len(terms)} suku, {len(I)} titik"
    else:
        for sp in specs:
            L, T, N, I = training_arrays(root, sets[sp["set"]]["terms"], n_train)
            _, te = train_test_split(np.arange(n_train), test_size=test_size, random_state=rstate)
            L, T, N, I = L[te], T[te], N[te], I[te]
            sp.update(L=L, N=N, I=I, pred=sp["rf"].predict(make_features(N, T, L, sp["rf"].feature_names_in_)))
        desc = f"held-out {int(test_size * 100)}% data latih (random_state={rstate})"
    print(f"[data] {desc}")

    first = specs[0]
    if not a.no_noisy:
        rows.append(pd.DataFrame(dict(series="noisy", model="noisy", label=first["L"], ideal=first["I"],
                                      value=first["N"])))
        print(f"[metric] {'noisy':<28} {plain_metric(first['I'], first['N'])}")
    for sp in specs:
        rows.append(pd.DataFrame(dict(series=sp["sk"], model=f"{sp['set']}__{sp['mode']}", label=sp["L"],
                                      ideal=sp["I"], value=sp["pred"])))
        print(f"[metric] {sp['set'] + '__' + sp['mode']:<28} {plain_metric(sp['I'], sp['pred'])}")
    data = pd.concat(rows, ignore_index=True)

    allv = np.concatenate([data["ideal"].values, data["value"].values])
    pad = 0.05 * (allv.max() - allv.min() or 1)
    lim = (max(-1.05, allv.min() - pad), min(1.05, allv.max() + pad))

    outdir = a.outdir or os.path.join(root, "figures")
    os.makedirs(outdir, exist_ok=True)
    with plt.rc_context(PRA_RC):
        if a.layout == "overlay" or len(specs) == 1 and a.no_noisy:
            fig, ax = plt.subplots(figsize=(W1, W1 * 0.98))
            axes_spec = [(ax, specs)]
        else:
            n = len(specs)
            fig, axs = plt.subplots(1, n, figsize=(min(7.2, 2.45 * n), 2.6), squeeze=False, sharey=True)
            axes_spec = [(axs[0][i], [sp]) for i, sp in enumerate(specs)]
        panels = len(axes_spec) > 1
        for j, (ax, sps) in enumerate(axes_spec):
            handles, stats = [], []
            if not a.no_noisy:
                pts = first if len(sps) > 1 or sps[0] is first else sps[0]
                draw_series(ax, pts["I"], pts["N"], "noisy", None, len(pts["I"]))
                txt = metric_text(pts["I"], pts["N"])
                handles.append(Line2D([], [], ls="none", marker="x", color=STYLE["noisy"]["c"], ms=4, mew=0.8,
                                      label=STYLE["noisy"]["lab"] if panels else f"{STYLE['noisy']['lab']}: {txt}"))
                stats.append(f"Noisy: {txt}")
            for sp in sps:
                draw_series(ax, sp["I"], sp["pred"], sp["sk"], None, len(sp["I"]))
                st = STYLE[sp["sk"]]
                txt = metric_text(sp["I"], sp["pred"])
                handles.append(Line2D([], [], ls="none", marker=st["m"], color=st["c"], ms=4,
                                      label=sp["label"] if panels else f"{sp['label']}: {txt}"))
                stats.append(f"Mitigated: {txt}")
            handles.append(Line2D([], [], ls="--", color=DIAG_COLOR, lw=0.8, label="Ideal ($y=x$)"))
            setup_axes(ax, lim, show_ylabel=(j == 0))
            ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.2, handletextpad=0.4,
                      labelspacing=0.35, borderaxespad=0.3, fontsize=6.3 if panels else None)
            if panels:   # metrik di pojok kanan bawah, label panel (a), (b), ...
                ax.text(0.97, 0.03, "\n".join(stats), transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0)
                ax.text(-0.02, 1.02, f"({chr(97 + j)})", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=8.5)
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(outdir, f"{a.name}.{ext}"), dpi=600, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    data.to_csv(os.path.join(outdir, f"{a.name}_data.csv"), index=False)
    print(f"[out] {os.path.relpath(os.path.join(outdir, a.name), HERE)}.pdf / .png / _data.csv")


if __name__ == "__main__":
    main()
