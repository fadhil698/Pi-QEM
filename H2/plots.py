"""
plots.py -- grafik untuk III.B (LiH): variance, MAE, absolute error, learning curve, Level B
================================================================================
Semua grafik dibaca dari CSV di results/ (tabel yang sama tersedia sebagai "table view").
Warna mengikuti ENTITAS (model), bukan peringkat: slot kategorikal tetap dari palet referensi
(lolos validator CVD; 8 slot), baseline noisy = abu-abu netral. Entitas:
  all, ZNE, enam role single (max variance, max variance 2nd, max |coefficient|,
  min variance @ max weight, min variance global, max variance @ max weight),
  dan -- bila config lama dipakai -- kelompok single acak / W-dual / W-triple / random.
Bila min_variance dan min_variance_global jatuh pada suku yang sama (seperti H2: XXYY), keduanya
digabung menjadi satu entitas berlabel "a = b". Identitas tidak hanya lewat warna: marker
berbeda + legend + label. Keluaran: figures/*.png dan *.pdf

PERUBAHAN (gaya PRA/APS untuk makalah) -- hanya dua grafik yang diganti:
  fig4_levelA_absolute_error : mean +/- SEM |E - E_ideal(theta)| per R, sumbu y log, 4 seri
                               (noisy, RF-QEM all, Pi-QEM = max variance, Global = negative baseline), tanpa ZNE
  fig6_levelB_vqe            : boxplot Level B (garis mean/median di dalam box, titik tiap run, whisker 1.5 IQR);
                               metrik default  abs_obj = |obj_final - E_exact(R)| * 1e3  [mHa]  (selalu >= 0),
                               obj_final = energi iterasi SPSA terakhir; E_exact = E_final_ideal - err_vs_exact_mHa/1e3
Opsi Level B di config (semua opsional), bagian levelB:
  metric: abs_obj | err_obj | err_vs_exact
                          abs_obj       = |obj_final - E_exact| * 1e3            (default; tidak pernah negatif)
                          err_obj       = (obj_final - E_exact) * 1e3             (bertanda; bisa negatif bila estimator bias)
                          err_vs_exact  = err_vs_exact_mHa = |E_ideal(theta_final) - E_exact|  (kualitas theta, bebas noise)
  maxiter: <int>          -> pakai run dengan maxiter ini (default: maxiter terbesar di levelB.csv)
  stat: mean | median     -> garis di dalam box (default mean)
  drop_outliers: true     -> buang run di luar 1.5*IQR per metode (satu kali; default false)
  ybreak: [lo_top, hi_bottom, lo_bottom]  -> sumbu y terputus (mHa), mis. [170, 260, 30]
  fig6b_levelB_proj / fig6c_levelB_post (BARU; butuh levelB.csv dari vqe_b.py v2 dengan levelB.modes memuat proj / post):
    seri sama dengan fig6 (Noisy, RF-QEM all, Pi-QEM, Global); nilai = ENERGI YANG DILAPORKAN - E_exact:
      proj : cost akhir SPSA (E_proj, fisik >= E_0); Noisy = E_proj di theta akhirnya ("Noisy (+proj)")
      post : estimasi QEM di theta akhir (theta sama dengan Noisy); levelB.post_estimate: proj (default) | mit
    ybreak per varian: levelB.ybreak_proj / levelB.ybreak_post (ybreak hanya untuk fig6 inloop)
    fig6 (inloop) kini hanya memakai nama metode polos; baris '*@proj' / '*@post' diabaikan di sana.
Grafik lain (fig1, fig5) TIDAK diubah.

PERUBAHAN (feature_mode: onehot | none | onehot_notheta | noisy_only):
  Mode fitur dibaca dari kolom `feature_mode` di term_mae_summary.csv / levelA.csv (bukan dari config).
  * Mode UTAMA = `onehot` bila ada, selain itu mode pertama. Fig2/fig3/fig4 untuk mode utama memakai
    NAMA FILE LAMA (hasil identik dengan versi sebelumnya bila hanya `onehot` yang ada).
  * Tiap mode lain yang ada di CSV menghasilkan salinan fig2/fig3/fig4 bersufiks `_<mode>`
    (mis. fig4_levelA_absolute_error_noisy_only); judul/legend diberi tag mode.
  * fig7_feature_mode_ablation (BARU; hanya bila >= 2 mode): kiri = MAE level-suku (semua suku) per set x mode,
    kanan = Level A (theta acak, median) per R per mode, untuk RF-QEM (all) dan max variance.
  * fig5 (learning curve) dan fig6 (Level B) mengikuti train.feature_modes[0] di sisi pipeline
    (learning_curve.py / vqe_b.py), sehingga tidak berubah di sini.
================================================================================
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import get_logger, load_json

log = get_logger("plots")

SURFACE, INK, INK2, GRID, GRAY = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de", "#8a8984"

# slot kategorikal tetap (urutan palet referensi: biru, oranye, aqua, kuning, magenta, hijau, violet, merah)
COL = {"all": "#257de0", "max_variance": "#f47230", "max_variance_2nd": "#00b894", "max_coeff": "#f2a600",
       "min_variance": "#ee7fac", "min_variance_global": "#008a17", "zne": "#6a4ce2",
       "max_variance_maxweight": "#ec4647", "noisy": GRAY,
       # kelompok config lama (tidak dipakai di default)
       "single": "#a5651e", "wdual": "#3b8f8f", "wtriple": "#7a4a9a", "rand": "#b0a07a"}
MARK = {"all": "*", "max_variance": "o", "max_variance_2nd": "s", "max_coeff": "^", "min_variance": "D",
        "min_variance_global": "v", "max_variance_maxweight": "h", "zne": "P", "noisy": "x",
        "single": "o", "wdual": "s", "wtriple": "^", "rand": "D"}
LABEL = {"all": "RF-QEM (all terms)", "noisy": "noisy (unmitigated)", "zne": "ZNE",
         "max_variance": "max variance", "max_variance_2nd": "max variance (2nd)",
         "max_coeff": "max |coefficient|", "min_variance": "min variance @ max weight",
         "min_variance_global": "min variance (global)", "max_variance_maxweight": "max variance @ max weight",
         "single": "Pi-QEM single (random)", "wdual": "Pi-QEM W-dual", "wtriple": "Pi-QEM W-triple",
         "rand": "random same-cardinality"}
ROLE_ORDER = ["max_variance", "max_variance_2nd", "max_coeff", "min_variance", "min_variance_global",
              "max_variance_maxweight"]


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if xlabel: ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title: ax.set_title(title, color=INK, fontsize=11, loc="left")


def _fig(w=7.2, h=4.2, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), facecolor=SURFACE, squeeze=False)
    return fig, axes[0]


def _save(fig, paths, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(paths.figures, f"{name}.{ext}"), dpi=200, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)
    log.info(f"figure: {name}")


def _legend_below(fig, axes, ncol=3, fontsize=8.5):
    """Legend di bawah panel (tidak menutupi data); gabungkan handle unik dari semua axes."""
    seen, handles, labels = set(), [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=ncol,
               frameon=False, fontsize=fontsize, labelcolor=INK2)


def _plain_log(ax):
    from matplotlib.ticker import FormatStrFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())


# ----------------------------------------------------------------------------
# feature_mode (onehot | none | onehot_notheta | noisy_only)
# ----------------------------------------------------------------------------
MODE_ORDER = ["onehot", "none", "onehot_notheta", "noisy_only"]
MODE_LABEL = {"onehot": r"noisy + $\theta$ + one-hot", "none": r"noisy + $\theta$",
              "onehot_notheta": r"noisy + one-hot (no $\theta$)", "noisy_only": r"noisy only (no $\theta$)"}
MODE_COL = {"onehot": "#257de0", "none": "#f2a600", "onehot_notheta": "#00b894", "noisy_only": "#ec4647"}


def _primary_mode(modes, default="-"):
    """Mode utama: `onehot` bila ada, selain itu yang pertama (perilaku lama)."""
    modes = [m for m in modes if m != "-"]
    if "onehot" in modes:
        return "onehot"
    return modes[0] if modes else default


def _ordered_modes(modes):
    modes = [m for m in dict.fromkeys(modes) if m != "-"]
    return [m for m in MODE_ORDER if m in modes] + [m for m in modes if m not in MODE_ORDER]


def _model_modes(models):
    """Mode yang ada pada nama model `<set>__<mode>` (noisy/zne tidak punya '__')."""
    return list(dict.fromkeys(m.rsplit("__", 1)[1] for m in models if "__" in m))


def _modes_available(paths) -> list:
    """feature_mode yang muncul di CSV hasil (urutan: MODE_ORDER lalu sisanya)."""
    out = []
    for fn in ("term_mae_summary.csv", "levelA.csv"):
        f = os.path.join(paths.results, fn)
        if os.path.exists(f):
            try:
                out += list(pd.read_csv(f, usecols=["feature_mode"])["feature_mode"].unique())
            except ValueError:
                pass
    return _ordered_modes(out)


# ----------------------------------------------------------------------------
# Entitas model (dari observable_sets.json)
# ----------------------------------------------------------------------------
def load_entities(paths) -> list:
    """[dict(key, label, sets, kind)] berurutan: all, role (urutan tetap), kelompok lama."""
    f = os.path.join(paths.results, "observable_sets.json")
    sets = load_json(f) if os.path.exists(f) else {}
    ents, groups = [], {}
    if "all" in sets:
        ents.append(dict(key="all", label=LABEL["all"], sets=["all"], kind="all"))
    role_ents = []
    for name, s in sets.items():
        roles = [r for r in ROLE_ORDER if r in s.get("roles", [])]
        if s["kind"] == "single" and roles:
            role_ents.append((ROLE_ORDER.index(roles[0]),
                              dict(key=roles[0], label=" = ".join(LABEL[r] for r in roles),
                                   sets=[name], kind="single")))
        elif s["kind"] in ("single", "wdual", "wtriple", "rand"):
            groups.setdefault(s["kind"], []).append(name)
    ents += [e for _, e in sorted(role_ents, key=lambda t: t[0])]
    for k in ("single", "wdual", "wtriple", "rand"):
        if k in groups:
            ents.append(dict(key=k, label=LABEL[k], sets=groups[k], kind=k))
    return ents


def _set_entity(ents) -> dict:
    return {s: e for e in ents for s in e["sets"]}


def _plot_kw(key):
    return dict(color=COL.get(key, GRAY), marker=MARK.get(key, "o"))


# ----------------------------------------------------------------------------
def fig_variance(paths):
    f = os.path.join(paths.results, "variance_ref.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    rng = np.random.default_rng(0)
    fig, (ax,) = _fig(7.2, 4.4)
    x = d["weight"] + rng.uniform(-0.18, 0.18, len(d))
    ax.errorbar(x, d["variance"], yerr=[d["variance"] - d["ci_lo"], d["ci_hi"] - d["variance"]],
                fmt="none", ecolor=COL["all"], alpha=0.35, elinewidth=0.8, zorder=1)
    ax.scatter(x, d["variance"], s=16, color=COL["all"], edgecolor=SURFACE, linewidth=0.6, zorder=2,
               label="per Pauli term (95% bootstrap CI)")
    m = d.groupby("weight")["variance"].mean()
    ax.plot(m.index, m.values, color=INK, linewidth=1.6, marker="o", markersize=5, zorder=3,
            label="mean per weight")
    for lab, row in (("max", d.loc[d["variance"].idxmax()]), ("min", d.loc[d["variance"].idxmin()])):
        ax.annotate(f"{row['label']}", (row["weight"], row["variance"]), xytext=(8, 6 if lab == "max" else -12),
                    textcoords="offset points", fontsize=8, color=INK2)
    _style(ax, "Pauli weight", r"exact $\mathrm{Var}_\theta[\langle P_k\rangle]$",
           "Exact variance versus Pauli weight")
    ax.set_xticks(sorted(d["weight"].unique()))
    _legend_below(fig, [ax], ncol=2)
    _save(fig, paths, "fig1_variance_vs_weight")


def fig_mae_sets(paths, mode=None, suffix=""):
    f = os.path.join(paths.results, "term_mae_summary.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    mode = mode if mode is not None else _primary_mode(list(d["feature_mode"].unique()))
    d = d[d["feature_mode"] == mode]
    if d.empty:
        log.warning(f"fig2: tidak ada baris feature_mode={mode!r} di term_mae_summary.csv -> dilewati")
        return
    tag = f" [{mode}]" if suffix else ""
    ents = load_entities(paths)
    s2e = _set_entity(ents)
    rng = np.random.default_rng(1)
    n_all = int(d.loc[d["kind"] == "all", "n_terms"].max()) if (d["kind"] == "all").any() else 0
    fig, axes = _fig(11, 4.6, 2)
    for ax, (col, ttl) in zip(axes, (("mae_rf_all", f"MAE on all {n_all} terms (test pool)"),
                                    ("mae_rf_subset", "MAE on the terms the model was trained on"))):
        for e in ents:
            g = d[d["set"].isin(e["sets"])]
            if g.empty:
                continue
            multi = len(e["sets"]) > 1
            x = g["weight_mean"] + (rng.uniform(-0.12, 0.12, len(g)) if multi else 0)
            ax.scatter(x, g[col], s=110 if e["key"] == "all" else 55 if not multi else 28,
                       edgecolor=SURFACE, linewidth=0.6, label=e["label"], zorder=3,
                       color=COL.get(e["key"], GRAY), marker=MARK.get(e["key"], "o"))
        base = d["mae_noisy_all"].iloc[0] if col == "mae_rf_all" else None
        if base is not None:
            ax.axhline(base, color=GRAY, linestyle="--", linewidth=1.2)
            ax.annotate("noisy baseline", (ax.get_xlim()[0], base), xytext=(4, 4), textcoords="offset points",
                        fontsize=8, color=INK2)
        _style(ax, "mean Pauli weight of the training subset", "MAE of $\\langle P\\rangle$ (dimensionless)", ttl + tag)
    _legend_below(fig, list(axes), ncol=4, fontsize=8)
    _save(fig, paths, "fig2_mae_by_set" + suffix)


def fig_levelA_vs_R(paths, chem_acc, mode=None, suffix=""):
    f = os.path.join(paths.results, "levelA.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    tag = f" [{mode}]" if suffix else ""
    ents = load_entities(paths)
    fig, axes = _fig(11, 4.8, 2)
    for ax, (ptype, ttl) in zip(axes, (("theta_star", r"at $\theta^*_R$ (noiseless optimum)"),
                                      ("random", r"at random $\theta$ (median over points)"))):
        g = d[d["point_type"] == ptype]
        base = g[g["kind"] == "baseline"].groupby("R")["err_noisy"].median() * 1e3
        ax.plot(base.index, base.values, color=COL["noisy"], marker=MARK["noisy"], linewidth=1.8,
                label=LABEL["noisy"])
        modes = [m for m in g["feature_mode"].unique() if m != "-"]
        use_mode = mode if mode is not None else _primary_mode(modes)
        for e in ents:
            k = g[g["set"].isin(e["sets"]) & (g["feature_mode"] == use_mode)]
            if k.empty:
                continue
            m = k.groupby("R")["err_mit"].median() * 1e3
            ax.plot(m.index, m.values, linewidth=1.8, markersize=7 if e["key"] == "all" else 6,
                    label=e["label"], **_plot_kw(e["key"]))
        if (g["kind"] == "zne").any():
            z = g[g["kind"] == "zne"].groupby("R")["err_mit"].median() * 1e3
            ax.plot(z.index, z.values, linewidth=1.8, label=LABEL["zne"], **_plot_kw("zne"))
        ax.axhline(chem_acc, color=INK2, linestyle=":", linewidth=1.2)
        ax.annotate("chemical accuracy (1.6 mHa)", (ax.get_xlim()[1], chem_acc), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_yscale("log")
        _style(ax, "bond length R (Å)", r"$|E - E_{ideal}(\theta)|$ (mHa)", ttl + tag)
        _plain_log(ax)
    _legend_below(fig, list(axes), ncol=4, fontsize=8)
    _save(fig, paths, "fig3_levelA_error_vs_bond_length" + suffix)


# ============================================================================
# Gaya PRA/APS untuk fig4 (Level A) dan fig6 (Level B)
# ============================================================================
W1 = 3.5   # lebar satu kolom APS (in)
PRA_RC = {
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
}
# seri paper: Okabe-Ito + marker/hatch (terbaca pada grayscale)
PRA = {
    "noisy":  dict(c="#6e6e6e", m="x", h=None,   lab="Noisy"),
    "rf":     dict(c="#0072B2", m="o", h="////", lab="RF-QEM (all)"),
    "piqem":  dict(c="#D55E00", m="s", h=None,   lab="Pi-QEM (max variance)"),
    "global": dict(c="#009E73", m="^", h="xxxx", lab="Global observable (neg. baseline)"),
}
PRA_ORDER = ["noisy", "rf", "piqem", "global"]
PIQEM_PREF = ("max_variance",)
GLOBAL_PREF = ("min_variance_global", "min_variance", "max_variance_maxweight")   # negative baseline


def _pra_tidy(ax):
    for s in ("top", "right", "bottom", "left"):          # border kotak penuh
        ax.spines[s].set_visible(True)
    ax.tick_params(which="both", top=True, right=True)


def _pra_save(fig, paths, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(paths.figures, f"{name}.{ext}"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    log.info(f"figure: {name}")


def _pick_entity(ents, prefs):
    """set single pertama yang membawa salah satu role di prefs (urut prioritas)."""
    for p in prefs:
        for e in ents:
            if e["kind"] == "single" and e["key"] == p:
                return e
    return None


def _term_of(paths, set_name):
    f = os.path.join(paths.results, "observable_sets.json")
    if os.path.exists(f):
        s = load_json(f).get(set_name)
        if s and s.get("terms"):
            return s["terms"][0]
    return set_name.replace("single__", "")


def _fmt_R(r):
    return f"{r:.1f}" if float(r).is_integer() else f"{r:g}"


def fig_levelA_abs(paths, mode=None, suffix=""):
    """Level A: mean +/- SEM |E - E_ideal(theta)| (mHa) per R, 20 random theta, sumbu y log."""
    f = os.path.join(paths.results, "levelA.csv")
    if not os.path.exists(f):
        log.warning(f"fig4: {f} tidak ada -> fig4 dilewati (stage levelA belum menghasilkan levelA.csv di folder ini?)")
        return
    d = pd.read_csv(f)
    d = d[d["point_type"] == "random"]
    if d.empty:
        log.warning("fig4: levelA.csv tidak punya baris point_type=='random' (levelA.n_random_theta = 0?) -> fig4 dilewati")
        return
    ents = load_entities(paths)
    models = list(d["model"].unique())
    allm = [m for m in models if m.startswith("all") and m != "noisy"]
    mode = mode if mode is not None else _primary_mode(_model_modes(models), default="none")
    rf = f"all__{mode}" if f"all__{mode}" in models else next((m for m in allm if m.endswith(f"__{mode}")), None)
    pi, gl = _pick_entity(ents, PIQEM_PREF), _pick_entity(ents, GLOBAL_PREF)
    spec = {"noisy": ("noisy", None), "rf": (rf, None),
            "piqem": (f"{pi['sets'][0]}__{mode}" if pi else None, pi),
            "global": (f"{gl['sets'][0]}__{mode}" if gl else None, gl)}
    Rs = sorted(d["R"].unique())
    series, stats = [], {}
    for k in PRA_ORDER:
        model = spec[k][0]
        if model is None or not (d["model"] == model).any():
            log.warning(f"fig4: seri '{k}' dilewati (model {model!r} tidak ada di levelA.csv; tersedia: {sorted(models)[:8]}...)")
            continue
        m, s = [], []
        for r in Rs:
            v = (d[(d["R"] == r) & (d["model"] == model)]["err_mit"] * 1e3).values
            m.append(v.mean()); s.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
        stats[k] = (np.array(m), np.array(s))
        series.append(k)
    if not series:
        log.warning("fig4: tidak ada seri yang bisa digambar (cek levelA.csv: point_type=='random' dan nama model)")
        return
    with plt.rc_context(PRA_RC):
        fig, ax = plt.subplots(figsize=(W1, 2.95))
        n, dx = len(series), 0.17
        for i, k in enumerate(series):
            st, (m, s) = PRA[k], stats[k]
            x = np.arange(len(Rs)) + (i - (n - 1) / 2) * dx
            ax.errorbar(x, m, yerr=s, fmt="none", ecolor=st["c"], elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=3)
            filled = st["m"] != "x"
            ax.plot(x, m, ls="none", marker=st["m"], ms=5.2 if filled else 5.8,
                    mfc=st["c"] if filled else "none", mec=st["c"], mew=0.7 if filled else 1.1, zorder=4)
        lo = min((stats[k][0] - stats[k][1]).min() for k in series)
        hi = max((stats[k][0] + stats[k][1]).max() for k in series)
        ylo = max(lo * 0.7, 1e-3)
        ax.set_xticks(range(len(Rs))); ax.set_xticklabels([_fmt_R(r) for r in Rs])
        ax.set_xlim(-0.55, len(Rs) - 0.45)
        ax.set_yscale("log"); ax.set_ylim(ylo, hi * 1.35)
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Bond length $R$ (Å)")
        ax.set_ylabel(r"Mean absolute error $\langle|E-E_{\mathrm{ideal}}(\boldsymbol{\theta})|\rangle$ (mHa)")
        _pra_tidy(ax)
        handles = []
        for k in series:
            st = PRA[k]; filled = st["m"] != "x"
            lab = st["lab"]
            ent = {"piqem": pi, "global": gl}.get(k)
            if ent is not None:
                lab = f"{lab} [{_term_of(paths, ent['sets'][0])}]"
            handles.append(Line2D([], [], color=st["c"], ls="none", marker=st["m"], ms=5,
                                  mfc=st["c"] if filled else "none", mew=0.7 if filled else 1.1, label=lab))
        if suffix:                                         # mode non-utama: tandai fitur yang dipakai RF
            handles.append(Line2D([], [], ls="none", label=f"features: {mode}"))
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02),
                   columnspacing=1.0, handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
        fig.subplots_adjust(top=0.84, bottom=0.17, left=0.19, right=0.985)
        _pra_save(fig, paths, "fig4_levelA_absolute_error" + suffix)


def _levelB_err_obj(d: pd.DataFrame) -> pd.DataFrame:
    """err_obj_mHa = (obj_final - E_exact(R)) * 1e3 ; E_exact = E_final_ideal - err_vs_exact_mHa/1e3."""
    d = d.copy()
    d["E_exact"] = d["E_final_ideal"] - d["err_vs_exact_mHa"] / 1e3
    d["err_obj_mHa"] = (d["obj_final"] - d["E_exact"]) * 1e3
    return d


YLAB_B = {
    "abs_obj": r"Final objective error $|E_{\mathrm{obj,final}}-E_{\mathrm{exact}}|$ (mHa)",
    "err_obj": r"Final objective error $E_{\mathrm{obj,final}}-E_{\mathrm{exact}}$ (mHa)",
    "err_vs_exact": r"Final energy error $|E_{\mathrm{ideal}}(\boldsymbol{\theta}_{\mathrm{final}})-E_{\mathrm{exact}}|$ (mHa)",
}


# ---- varian Level B: None = inloop (nama metode polos), "proj", "post" ------------------------
LB_VARIANTS = {
    None:   dict(name="fig6_levelB_vqe",   noisy_tick="Noisy"),
    "proj": dict(name="fig6b_levelB_proj", noisy_tick="Noisy\n(+proj)"),
    "post": dict(name="fig6c_levelB_post", noisy_tick="Noisy\n(+proj)"),
}


def _post_estimate(lb: dict) -> str:
    est = lb.get("post_estimate", "proj")
    if est not in ("proj", "mit"):
        raise ValueError(f"levelB.post_estimate tidak dikenal: {est!r} (proj | mit)")
    return est


def _levelB_variant(d: pd.DataFrame, mode: str, lb: dict):
    """Baris `noisy` + `<set>@<mode>`, nama metode dipolosi (strip '@mode') supaya pemetaan seri sama.
    err_obj_mHa = ENERGI YANG DILAPORKAN - E_exact (mHa):
      proj : cost akhir SPSA (= E_proj, >= E_0 sektor) untuk metode QEM; noisy: E_proj di theta akhirnya
             (pembanding adil: Global + proyeksi yang sama)
      post : estimasi QEM di theta akhir (theta = theta `noisy`; levelB.post_estimate: proj | mit);
             noisy: kolom yang sama (proj -> E_proj; mit -> energi noisy mentah)
    None bila kolom/baris yang dibutuhkan belum ada di levelB.csv."""
    est = _post_estimate(lb)
    col = "err_mit_mHa" if (mode == "post" and est == "mit") else "err_proj_mHa"
    if col not in d.columns:
        log.warning(f"fig6 ({mode}): kolom {col} tidak ada di levelB.csv (pakai vqe_b.py v2) -> dilewati")
        return None
    sfx = f"@{mode}"
    q = d[(d["method"] == "noisy") | d["method"].str.endswith(sfx)].copy()
    if not q["method"].str.endswith(sfx).any():
        log.warning(f"fig6 ({mode}): tidak ada metode '*{sfx}' di levelB.csv (levelB.modes memuat '{mode}'?) -> dilewati")
        return None
    q["method"] = q["method"].str.replace(sfx, "", regex=False)
    q["E_exact"] = q["E_final_ideal"] - q["err_vs_exact_mHa"] / 1e3
    if mode == "proj":
        rep = (q["obj_final"] - q["E_exact"]) * 1e3
        q["err_obj_mHa"] = np.where(q["method"] == "noisy", q[col], rep)
    else:
        q["err_obj_mHa"] = q[col]
    return q


def _ylab_B(metric: str, mode, lb: dict) -> str:
    if mode is None or metric == "err_vs_exact":
        return YLAB_B[metric]
    if mode == "proj":
        sym, head = r"E_{\mathrm{obj,final}}", "Final objective error"
    elif _post_estimate(lb) == "proj":
        sym, head = r"E_{\mathrm{proj}}(\boldsymbol{\theta}_{\mathrm{final}})", "Final estimate error"
    else:
        sym, head = r"E_{\mathrm{mit}}(\boldsymbol{\theta}_{\mathrm{final}})", "Final estimate error"
    body = rf"|{sym}-E_{{\mathrm{{exact}}}}|" if metric == "abs_obj" else rf"{sym}-E_{{\mathrm{{exact}}}}"
    return f"{head} ${body}$ (mHa)"


def _levelB_metric(d: pd.DataFrame, metric: str) -> pd.Series:
    if metric == "err_vs_exact":
        return d["err_vs_exact_mHa"]
    if metric == "err_obj":
        return d["err_obj_mHa"]
    if metric == "abs_obj":
        return d["err_obj_mHa"].abs()
    raise ValueError(f"levelB.metric tidak dikenal: {metric!r} (abs_obj | err_obj | err_vs_exact)")


def _drop_iqr(g: pd.DataFrame, col: str) -> pd.DataFrame:
    """buang run di luar [Q1-1.5IQR, Q3+1.5IQR] per metode (satu kali, tidak iteratif)."""
    keep = pd.Series(True, index=g.index)
    for _, h in g.groupby("method"):
        a, b = np.percentile(h[col], [25, 75])
        keep[h.index[(h[col] < a - 1.5 * (b - a)) | (h[col] > b + 1.5 * (b - a))]] = False
    return g[keep]


def _box_stats(v: np.ndarray) -> dict:
    q1, med, q3 = np.percentile(v, [25, 50, 75]); i = q3 - q1
    inn = v[(v >= q1 - 1.5 * i) & (v <= q3 + 1.5 * i)]
    return dict(q1=q1, q3=q3, med=med, mean=v.mean(),
                wlo=min(inn.min(), q1), whi=max(inn.max(), q3), runs=v)   # whisker minimal sampai tepi box


def _draw_boxes(ax, order, rows, stat):
    rng = np.random.default_rng(1)
    for i, k in enumerate(order):
        st, s = PRA[k], rows[k]; c = st["c"]
        ax.add_patch(Rectangle((i - 0.28, s["q1"]), 0.56, s["q3"] - s["q1"], facecolor=c,
                               alpha=0.30 if st["h"] is None else 0.22, edgecolor=c, linewidth=0, hatch=st["h"], zorder=2))
        ax.add_patch(Rectangle((i - 0.28, s["q1"]), 0.56, s["q3"] - s["q1"], fill=False, edgecolor=c, lw=0.8, zorder=3))
        ax.plot([i, i], [s["wlo"], s["q1"]], color=c, lw=0.8, zorder=2)
        ax.plot([i, i], [s["q3"], s["whi"]], color=c, lw=0.8, zorder=2)
        for w in (s["wlo"], s["whi"]):
            ax.plot([i - 0.14, i + 0.14], [w, w], color=c, lw=0.8, zorder=2)
        ax.hlines(s["med" if stat == "median" else "mean"], i - 0.28, i + 0.28, colors=c, lw=1.0, zorder=5)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(s["runs"])), s["runs"], s=4.5 if len(s["runs"]) > 8 else 7,
                   color=c, edgecolor="white", linewidth=0.25, zorder=4, alpha=0.5)
    ax.set_xlim(-0.6, len(order) - 0.4)
    _pra_tidy(ax)


def fig_levelB(paths, cfg=None, mode=None):
    """Level B (VQE/SPSA berpasangan): boxplot err_obj_mHa per metode, satu figure per R.
    mode=None  -> fig6_levelB_vqe   (inloop; nama metode polos)
    mode='proj'-> fig6b_levelB_proj (cost SPSA = energi hasil proyeksi fisik)
    mode='post'-> fig6c_levelB_post (SPSA noisy; QEM hanya estimator di theta akhir)"""
    f = os.path.join(paths.results, "levelB.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    lb = (cfg or {}).get("levelB", {}) if cfg else {}
    mi = lb.get("maxiter") or int(d["maxiter"].max())
    d = d[d["maxiter"] == mi]
    if mode is None:
        d = _levelB_err_obj(d[~d["method"].str.contains("@", regex=False)])   # inloop: hanya nama polos
    else:
        d = _levelB_variant(d, mode, lb)
        if d is None:
            return
    metric = lb.get("metric", "abs_obj")
    d["val_mHa"] = _levelB_metric(d, metric)
    stat = lb.get("stat", "mean")
    brk = lb.get("ybreak") if mode is None else lb.get(f"ybreak_{mode}")   # putus-sumbu: per varian
    ents = load_entities(paths)
    s2e = _set_entity(ents)
    pi, gl = _pick_entity(ents, PIQEM_PREF), _pick_entity(ents, GLOBAL_PREF)
    meth = {"noisy": "noisy", "rf": "all", "piqem": pi["sets"][0] if pi else None, "global": gl["sets"][0] if gl else None}
    order = [k for k in PRA_ORDER if meth[k] in set(d["method"])]
    if not order:
        return
    Rs = sorted(d["R"].unique())
    for r in Rs:
        g = d[d["R"] == r]
        g = g[g["method"].isin([meth[k] for k in order])]
        if lb.get("drop_outliers", False):
            g = _drop_iqr(g, "val_mHa")
        rows = {k: _box_stats(g[g["method"] == meth[k]]["val_mHa"].values) for k in order}
        ticks = []
        for k in order:
            if k == "noisy":
                nt = LB_VARIANTS[mode]["noisy_tick"]
                ticks.append("Noisy" if (mode == "post" and _post_estimate(lb) == "mit") else nt)
            elif k == "rf": ticks.append("RF-QEM\n(all)")
            else: ticks.append(f"{'Pi-QEM' if k == 'piqem' else 'Global'}\n({_term_of(paths, meth[k])})")
        ylab = _ylab_B(metric, mode, lb)
        leg = [Line2D([], [], color="0.25", lw=1.0, label=stat.capitalize()),
               Line2D([], [], color="0.25", ls="none", marker="o", ms=2.5, label="Individual runs")]
        with plt.rc_context(PRA_RC):
            if brk:
                fig, (axt, ax) = plt.subplots(2, 1, figsize=(W1, 2.9), sharex=True,
                                              gridspec_kw=dict(height_ratios=[1.0, 2.0], hspace=0.07))
                for a_ in (axt, ax):
                    _draw_boxes(a_, order, rows, stat)
                ymax = max(s["runs"].max() for s in rows.values())
                ax.set_ylim(brk[2] if len(brk) > 2 else 0, brk[0])
                axt.set_ylim(brk[1], ymax + 0.45 * (ymax - brk[1]))
                axt.spines["bottom"].set_visible(False); ax.spines["top"].set_visible(False)
                axt.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
                ax.tick_params(axis="x", which="both", top=False)
                for a_, ys in ((axt, 0.0), (ax, 1.0)):                    # tanda putus (//)
                    for xs in (0.0, 1.0):
                        a_.plot([xs - 0.018, xs + 0.018], [ys - 0.03, ys + 0.03], transform=a_.transAxes,
                                color="k", clip_on=False, lw=0.8)
                axt.legend(handles=leg, loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
                ax.set_xticks(range(len(order))); ax.set_xticklabels(ticks, linespacing=1.0)
                ax.tick_params(axis="x", length=0)
                fig.supylabel(ylab, x=0.03, fontsize=plt.rcParams["axes.labelsize"])
                fig.subplots_adjust(top=0.97, bottom=0.14, left=0.19, right=0.985)
            else:
                fig, ax = plt.subplots(figsize=(W1, 2.6))
                _draw_boxes(ax, order, rows, stat)
                ax.set_xticks(range(len(order))); ax.set_xticklabels(ticks, linespacing=1.0)
                lo = min(s["runs"].min() for s in rows.values())
                ax.margins(y=0.06)
                top = ax.get_ylim()[1]
                if lo >= 0:
                    ax.set_ylim(0, top * 1.22)                                      # ruang untuk legend
                else:                                                               # err_obj bertanda: tampilkan nilai negatif
                    ax.set_ylim(lo - 0.06 * (top - lo), top + 0.22 * (top - lo)); ax.axhline(0, color="0.5", lw=0.5, ls=":", zorder=1)
                ax.tick_params(axis="x", length=0)
                ax.set_ylabel(ylab)
                ax.legend(handles=leg, loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
                fig.subplots_adjust(top=0.97, bottom=0.17, left=0.19, right=0.985)
            base = LB_VARIANTS[mode]["name"]
            _pra_save(fig, paths, base if len(Rs) == 1 else f"{base}_R{_fmt_R(r)}")


def fig_learning_curve(paths):
    f = os.path.join(paths.results, "learning_curve.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    s2e = _set_entity(load_entities(paths))
    fig, axes = _fig(11, 4.6, 2)
    for ax, (m, ttl) in zip(axes, (("mae_all", "MAE on all terms"), ("mae_subset", "MAE on the training subset"))):
        for s in d["set"].unique():
            e = s2e.get(s, dict(key="single", label=s))
            g = d[d["set"] == s].groupby("n")[m].agg(["mean", "std"]).reset_index()
            c = COL.get(e["key"], GRAY)
            ax.plot(g["n"], g["mean"], color=c, marker=MARK.get(e["key"], "o"), markersize=5, linewidth=1.8,
                    label=e["label"] if len(e.get("sets", [s])) == 1 else s)
            ax.fill_between(g["n"], g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                            color=c, alpha=0.15, linewidth=0)
        base = d["mae_noisy_all" if m == "mae_all" else "mae_noisy_subset"].mean()
        ax.axhline(base, color=GRAY, linestyle="--", linewidth=1.1)
        ax.axvline(2000, color=INK2, linestyle=":", linewidth=1)
        _style(ax, "training rows (n_circuits)", "MAE (dimensionless)", ttl)
    _legend_below(fig, list(axes), ncol=3, fontsize=8)
    _save(fig, paths, "fig5_learning_curve")


def fig_feature_ablation(paths, chem_acc):
    """Ablation fitur: apakah theta (dan identitas suku) diperlukan?  Warna = feature_mode.
    kiri : MAE level-suku pada SEMUA suku (test pool), per set x mode (set yang model-nya ada).
    kanan: Level A, median |E - E_ideal(theta)| pada theta acak vs R; RF-QEM (all) = bintang,
           max variance = lingkaran; baseline noisy = abu-abu putus-putus."""
    f_mae, f_la = (os.path.join(paths.results, n) for n in ("term_mae_summary.csv", "levelA.csv"))
    dm = pd.read_csv(f_mae) if os.path.exists(f_mae) else None
    dl = pd.read_csv(f_la) if os.path.exists(f_la) else None
    have_m = dm is not None and len(_ordered_modes(dm["feature_mode"].unique())) > 1
    have_a = dl is not None and len(_ordered_modes(dl["feature_mode"].unique())) > 1
    if not (have_m or have_a):
        log.info("fig7: kurang dari 2 feature_mode di CSV -> dilewati")
        return
    ents = [e for e in load_entities(paths) if len(e["sets"]) == 1]      # all + role single
    fig, axes = _fig(5.8 * (int(have_m) + int(have_a)), 4.8, int(have_m) + int(have_a))
    axes, used = list(axes), set()
    if have_m:
        ax = axes.pop(0)
        modes = _ordered_modes(dm["feature_mode"].unique())
        rows = []
        for e in ents:
            vals = {}
            for m in modes:
                v = dm[(dm["set"] == e["sets"][0]) & (dm["feature_mode"] == m)]["mae_rf_all"]
                if len(v):
                    vals[m] = float(v.iloc[0])
            if vals:
                rows.append((e["label"].split(" = ")[0], vals))      # label singkat (role pertama)
        w = 0.8 / max(len(modes), 1)
        for j, m in enumerate(modes):
            xs = [i + (j - (len(modes) - 1) / 2) * w for i, (_, v) in enumerate(rows) if m in v]
            ys = [v[m] for _, v in rows if m in v]
            if xs:
                ax.bar(xs, ys, width=w * 0.92, color=MODE_COL.get(m, GRAY), edgecolor=SURFACE, linewidth=0.6, zorder=3)
                used.add(m)
        base = float(dm["mae_noisy_all"].iloc[0])
        ax.axhline(base, color=GRAY, linestyle="--", linewidth=1.2)
        ax.annotate("noisy baseline", (-0.45, base), xytext=(2, 4), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], rotation=25, ha="right", fontsize=8)
        ax.set_xlim(-0.55, max(len(rows), 1) - 0.45)
        _style(ax, None, r"MAE of $\langle P\rangle$ on all terms (dimensionless)", "Term-level MAE (test pool)")
    if have_a:
        ax = axes.pop(0)
        g = dl[dl["point_type"] == "random"]
        base = g[g["kind"] == "baseline"].groupby("R")["err_noisy"].median() * 1e3
        ax.plot(base.index, base.values, color=COL["noisy"], marker=MARK["noisy"], linewidth=1.6, linestyle="--")
        for e in ents:
            if e["key"] not in ("all", "max_variance"):
                continue
            for m in _ordered_modes(g["feature_mode"].unique()):
                k = g[g["set"].isin(e["sets"]) & (g["feature_mode"] == m)]
                if k.empty:
                    continue
                y = k.groupby("R")["err_mit"].median() * 1e3
                ax.plot(y.index, y.values, color=MODE_COL.get(m, GRAY), marker=MARK.get(e["key"], "o"),
                        markersize=7 if e["key"] == "all" else 5.5, linewidth=1.6)
                used.add(m)
        ax.axhline(chem_acc, color=INK2, linestyle=":", linewidth=1.2)
        ax.annotate("chemical accuracy (1.6 mHa)", (ax.get_xlim()[1], chem_acc), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_yscale("log")
        _style(ax, "bond length R (Å)", r"$|E - E_{ideal}(\theta)|$ (mHa)", r"Level A at random $\theta$ (median)")
        _plain_log(ax)
    handles = [Patch(facecolor=MODE_COL.get(m, GRAY), label=MODE_LABEL.get(m, m)) for m in _ordered_modes(used)]
    if have_a:
        handles += [Line2D([], [], color=GRAY, ls="none", marker=MARK["all"], ms=7, label=LABEL["all"]),
                    Line2D([], [], color=GRAY, ls="none", marker=MARK["max_variance"], ms=5.5, label=LABEL["max_variance"]),
                    Line2D([], [], color=GRAY, ls="--", marker=MARK["noisy"], label=LABEL["noisy"])]
    fig.subplots_adjust(bottom=0.30, wspace=0.28)                       # ruang untuk label sumbu-x + legend
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
               fontsize=8, labelcolor=INK2)
    _save(fig, paths, "fig7_feature_mode_ablation")


def make_all(cfg: dict, paths):
    chem = cfg["levelA"]["chem_acc_mha"]
    log.info(f"plots: membaca dari {paths.results} -> menulis ke {paths.figures}")
    jobs = [("fig_variance", lambda: fig_variance(paths)),
            ("fig_mae_sets", lambda: fig_mae_sets(paths)),
            ("fig_learning_curve", lambda: fig_learning_curve(paths)),
            ("fig_levelA_abs", lambda: fig_levelA_abs(paths)),
            ("fig_levelB", lambda: fig_levelB(paths, cfg)),
            ("fig_levelB_proj", lambda: fig_levelB(paths, cfg, mode="proj")),
            ("fig_levelB_post", lambda: fig_levelB(paths, cfg, mode="post")),
            ("fig_levelA_vs_R", lambda: fig_levelA_vs_R(paths, chem))]
    # feature_mode selain mode utama (mis. noisy_only / onehot_notheta): salinan bersufiks + perbandingan
    modes = _modes_available(paths)
    extra = [m for m in modes if m != _primary_mode(modes)]
    if extra:
        log.info(f"plots: feature_mode utama = {_primary_mode(modes)!r}; tambahan = {extra}")
    for m in extra:
        sfx = f"_{m}"
        jobs += [(f"fig_mae_sets[{m}]", lambda m=m, s=sfx: fig_mae_sets(paths, m, s)),
                 (f"fig_levelA_abs[{m}]", lambda m=m, s=sfx: fig_levelA_abs(paths, m, s)),
                 (f"fig_levelA_vs_R[{m}]", lambda m=m, s=sfx: fig_levelA_vs_R(paths, chem, m, s))]
    if extra:
        jobs.append(("fig_feature_ablation", lambda: fig_feature_ablation(paths, chem)))
    for name, call in jobs:
        try:
            call()
        except Exception:                              # satu grafik gagal tidak menghentikan yang lain
            log.exception(f"{name} GAGAL (traceback lengkap di bawah)")
        finally:
            plt.close("all")                           # jangan wariskan figure/state ke grafik berikutnya
    if not os.path.exists(os.path.join(paths.figures, "fig4_levelA_absolute_error.png")):
        log.warning("fig4_levelA_absolute_error.png TIDAK terbentuk; lihat baris 'fig4:' / 'fig_levelA_abs GAGAL' di atas")