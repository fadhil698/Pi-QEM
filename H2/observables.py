"""
observables.py -- exact variance + generator observable-set (Pi-QEM)
================================================================================
Seleksi observable HANYA memakai Pauli weight dan exact variance (koefisien c_k
tidak dipakai sebagai kriteria; keputusan penulis). Karena itu himpunan terpilih
tidak bergantung pada bond length R.

Himpunan yang dihasilkan (nama -> definisi):
  all                              semua suku non-identitas (RF-QEM)
  single__<P>                      1 suku; per kelas weight `single_per_weight` suku acak
                                   (seed) + (opsional) suku variance maks dan min global
  wdual__w<w>__<P1>+<P2>           pasangan dalam kelas weight yang SAMA (seperti H2),
                                   di-subsample `wdual_per_weight` per kelas (seed)
  wtriple__w<w>__<P1>+<P2>+<P3>    tripel dalam kelas weight yang sama, di-subsample
  rand2__d<j> / rand3__d<j>        control: 2 / 3 suku acak lintas weight
Role (untuk selector): max_variance, min_variance (= negative baseline).

Variance: Var_theta[<P_k>] noiseless eksak, theta ~ U[theta_min, theta_max], konvensi
1/M, CI bootstrap (identik dengan lih_pilot.py; reproduksi Fig. 8 paper untuk H2).
================================================================================
"""
from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd

from common import child_rng, get_logger, save_json, weight_of
from exact_engine import ansatz_states, pauli_expectations

log = get_logger("observables")


# ----------------------------------------------------------------------------
# Exact variance
# ----------------------------------------------------------------------------
def compute_variance(labels, n_qubits: int, cfg: dict) -> pd.DataFrame:
    a, v = cfg["ansatz"], cfg["variance"]
    rng = child_rng(cfg["seed"], "variance")
    P = n_qubits * (a["reps"] + 1)
    chunks = []
    for start in range(0, v["M"], v["batch"]):
        b = min(v["batch"], v["M"] - start)
        th = rng.uniform(a["theta_min"], a["theta_max"], size=(b, P))
        Psi = ansatz_states(th, n_qubits, a["reps"], a["entanglement_blocks"])
        chunks.append(pauli_expectations(Psi, list(labels)))
    E = np.vstack(chunks)
    M = E.shape[0]
    var = E.var(axis=0)
    boot = np.empty((v["n_boot"], E.shape[1]))
    for b in range(v["n_boot"]):
        boot[b] = E[rng.integers(0, M, M)].var(axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    h1, h2 = E[: M // 2].var(axis=0), E[M // 2:].var(axis=0)
    df = pd.DataFrame(dict(label=list(labels), weight=[weight_of(l) for l in labels],
                           variance=var, ci_lo=lo, ci_hi=hi, var_half1=h1, var_half2=h2))
    df.attrs["convergence"] = float(np.median(np.abs(h1 - h2) / np.maximum(var, 1e-12)))
    return df


# ----------------------------------------------------------------------------
# Sampling kombinasi
# ----------------------------------------------------------------------------
def _sample_combos(items: list, r: int, k: int, rng: np.random.Generator) -> list:
    n = len(items)
    if n < r:
        return []
    total = comb(n, r)
    if total <= k:
        return [tuple(c) for c in itertools.combinations(items, r)]
    seen = set()
    while len(seen) < k:
        idx = tuple(sorted(rng.choice(n, size=r, replace=False).tolist()))
        seen.add(idx)
    return [tuple(items[i] for i in idx) for idx in sorted(seen)]


def build_sets(var_df: pd.DataFrame, cfg: dict) -> dict:
    o, seed = cfg["observables"], cfg["seed"]
    labels = var_df["label"].tolist()
    weights = dict(zip(var_df["label"], var_df["weight"]))
    var = dict(zip(var_df["label"], var_df["variance"]))
    by_w = {int(w): sorted(var_df.loc[var_df["weight"] == w, "label"]) for w in sorted(var_df["weight"].unique())}

    sets: dict = {}

    def add(name, kind, terms, wclass=None, roles=None):
        if name in sets:
            if roles:
                sets[name]["roles"] = sorted(set(sets[name]["roles"]) | set(roles))
            return
        sets[name] = dict(name=name, kind=kind, terms=list(terms), weight_class=wclass,
                          roles=sorted(roles or []),
                          var_mean=float(np.mean([var[t] for t in terms])),
                          weight_mean=float(np.mean([weights[t] for t in terms])))

    add("all", "all", labels)

    # --- single, terstratifikasi per weight -------------------------------------
    for w, items in by_w.items():
        rng = child_rng(seed, "obs", "single", w)
        pick = rng.choice(len(items), size=min(o["single_per_weight"], len(items)), replace=False)
        for i in sorted(pick.tolist()):
            add(f"single__{items[i]}", "single", [items[i]], w)
    if o["include_extremes"]:
        # Model utama (satu suku per set). Pemilihan memakai exact variance, Pauli weight, dan (hanya untuk
        # role max_coeff) |koefisien Hamiltonian|. Bila dua role jatuh pada suku yang sama, set-nya satu
        # dan membawa kedua role (model tidak dilatih dua kali).
        order = sorted(labels, key=lambda l: (-var[l], l))
        wmax = max(weights.values())
        top_w = [l for l in labels if weights[l] == wmax]
        role_term = {
            "max_variance": order[0],
            "max_variance_2nd": order[1],                         # variance tertinggi ke-2 (satu tingkat di bawah)
            "min_variance": min(top_w, key=lambda l: (var[l], l)),  # variance terendah pada weight MAKSIMUM
            "max_variance_maxweight": max(top_w, key=lambda l: (var[l], -ord(l[0]), l)),  # baseline negatif ke-2:
                                                                      # variance TERTINGGI pada weight maksimum
            "min_variance_global": order[-1],                      # variance terendah di semua suku
        }
        if "coeff" in var_df.columns:
            cf = dict(zip(var_df["label"], var_df["coeff"].abs()))
            role_term["max_coeff"] = max(labels, key=lambda l: (cf[l], l))
        for role, lab in role_term.items():
            extra = ["negative_baseline"] if role in ("min_variance", "max_variance_maxweight") else []
            add(f"single__{lab}", "single", [lab], weights[lab], roles=[role] + extra)

    # --- W-dual / W-triple: dalam kelas weight yang sama --------------------------
    for w, items in by_w.items():
        rng = child_rng(seed, "obs", "wdual", w)
        for combo in _sample_combos(items, 2, o["wdual_per_weight"], rng):
            add(f"wdual__w{w}__" + "+".join(combo), "wdual", combo, w)
        rng = child_rng(seed, "obs", "wtriple", w)
        for combo in _sample_combos(items, 3, o["wtriple_per_weight"], rng):
            add(f"wtriple__w{w}__" + "+".join(combo), "wtriple", combo, w)

    # --- random control lintas weight --------------------------------------------
    for r, key in ((2, "random_pairs"), (3, "random_triples")):
        rng = child_rng(seed, "obs", f"rand{r}")
        seen = set()
        while len(seen) < min(o[key], comb(len(labels), r)):
            seen.add(tuple(sorted(rng.choice(len(labels), size=r, replace=False).tolist())))
        for j, idx in enumerate(sorted(seen)):
            add(f"rand{r}__d{j}", "rand", [labels[i] for i in idx], None)
    return sets


# ----------------------------------------------------------------------------
# Selector: "all", "kind:single", "role:max_variance", atau nama eksplisit
# ----------------------------------------------------------------------------
def select_sets(sets: dict, selectors) -> list:
    if selectors in (None, "*"):
        return list(sets)
    out = []
    for s in selectors:
        if s.startswith("kind:"):
            hit = [n for n, d in sets.items() if d["kind"] == s[5:]]
            if not hit:
                raise KeyError(f"Selector '{s}' tidak cocok dengan set mana pun. Isi observable_sets.json: "
                               f"kind = {sorted({d['kind'] for d in sets.values()})}. "
                               "Mungkin file itu dibuat oleh versi lama: jalankan ulang `--stage obs`.")
            out += hit
        elif s.startswith("role:"):
            hit = [n for n, d in sets.items() if s[5:] in d["roles"]]
            if not hit:
                raise KeyError(f"Selector '{s}' tidak cocok dengan set mana pun. Role yang ada di observable_sets.json: "
                               f"{sorted({r for d in sets.values() for r in d['roles']})}. "
                               "Mungkin file itu dibuat oleh versi lama observables.py: perbarui observables.py "
                               "lalu jalankan ulang `--stage obs`.")
            out += hit
        elif s in sets:
            out.append(s)
        else:
            raise KeyError(f"Set tidak dikenal: {s}")
    return list(dict.fromkeys(out))


def summarize(var_df: pd.DataFrame):
    from scipy.stats import spearmanr
    g = var_df.groupby("weight")["variance"].agg(["count", "mean", "median", "min", "max"]).reset_index()
    rho, p = spearmanr(var_df["weight"], var_df["variance"])
    return g, float(rho), float(p)


def run_stage(cfg: dict, paths, problem_ref) -> tuple:
    """Stage `obs`: variance eksak + generator observable-set pada Hamiltonian referensi."""
    var_df = compute_variance(problem_ref.labels, problem_ref.n_qubits, cfg)
    var_df.insert(2, "coeff", problem_ref.coeffs)      # hanya data Hamiltonian, bukan kriteria seleksi
    var_df.to_csv(paths.file("results", "variance_ref.csv"), index=False)
    g, rho, p = summarize(var_df)
    g.to_csv(paths.file("results", "variance_by_weight.csv"), index=False)
    log.info("Variance per weight:\n" + g.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    log.info(f"Spearman(weight, variance) = {rho:+.3f} (p={p:.2g}); "
             f"konvergensi M: median |half1-half2|/var = {var_df.attrs['convergence']:.3f} "
             f"(naikkan variance.M bila > 0.1)")
    sets = build_sets(var_df, cfg)
    save_json(sets, paths.file("results", "observable_sets.json"))
    save_json(dict(spearman_weight_variance=rho, p_value=p, M=cfg["variance"]["M"],
                   convergence=var_df.attrs["convergence"]),
              paths.file("results", "variance_summary.json"))
    kinds = pd.Series([d["kind"] for d in sets.values()]).value_counts().to_dict()
    log.info(f"Observable sets: {len(sets)} total {kinds}")
    for name, d in sets.items():
        if d["roles"]:
            log.info(f"  model utama: {name:<18s} weight={d['weight_class']}  var={d['var_mean']:.4f}  "
                     f"roles={','.join(d['roles'])}")
    return var_df, sets