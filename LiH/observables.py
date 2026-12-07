"""
observables.py -- exact variance + generator observable-set (Pi-QEM)
================================================================================
Himpunan yang dihasilkan (nama -> definisi). Default (sama dengan H2) = 6 MODEL RF UTAMA
yang dipilih lewat role; set acak per weight / W-dual / W-triple / random dimatikan
(`observables.*_per_weight = 0`) tetapi tetap tersedia bila diaktifkan (config_lih_full.yaml).

  all                              semua suku non-identitas (RF-QEM)
  single__<P>                      1 suku, bertag role (include_extremes: true):
      max_variance                 exact variance tertinggi
      max_variance_2nd             exact variance tertinggi ke-2
      max_coeff                    |koefisien Hamiltonian| terbesar (satu-satunya pemakaian koefisien)
      min_variance                 variance TERENDAH pada Pauli weight MAKSIMUM
      min_variance_global          variance terendah di semua suku
      max_variance_maxweight       variance TERTINGGI pada weight maksimum (baseline negatif ke-2)
      negative_baseline            tag tambahan: min_variance, min_variance_global, max_variance_maxweight
    Bila beberapa role jatuh pada suku yang sama, role-nya digabung pada satu set.
  single__<P> (acak)               `single_per_weight` suku acak (seed) per kelas weight
  wdual__w<w>__<P1>+<P2>           pasangan dalam kelas weight yang SAMA, di-subsample `wdual_per_weight`
  wtriple__w<w>__<P1>+<P2>+<P3>    tripel dalam kelas weight yang sama, di-subsample
  rand2__d<j> / rand3__d<j>        control: 2 / 3 suku acak lintas weight

Variance: Var_theta[<P_k>] noiseless eksak, theta ~ U[theta_min, theta_max], konvensi
1/M, CI bootstrap (identik dengan lih_pilot.py; reproduksi Fig. 8 paper untuk H2).
Role bergantung pada reps dan R referensi (variance), bukan pada noise.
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

# urutan insersi role (menentukan urutan set di observable_sets.json; sama dengan H2)
ROLE_ORDER = ["max_variance", "max_variance_2nd", "min_variance", "min_variance_global",
              "max_variance_maxweight", "max_coeff"]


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
    if n < r or k <= 0:
        return []
    total = comb(n, r)
    if total <= k:
        return [tuple(c) for c in itertools.combinations(items, r)]
    seen = set()
    while len(seen) < k:
        idx = tuple(sorted(rng.choice(n, size=r, replace=False).tolist()))
        seen.add(idx)
    return [tuple(items[i] for i in idx) for idx in sorted(seen)]


def role_terms(var_df: pd.DataFrame) -> dict:
    """{label: [role,...]} untuk 6 role utama. `max_coeff` hanya bila kolom `coeff` ada."""
    labels = var_df["label"].tolist()
    var = dict(zip(labels, var_df["variance"]))
    w = dict(zip(labels, var_df["weight"]))
    wmax = max(w.values())
    at_max = [l for l in labels if w[l] == wmax]
    by_var = sorted(labels, key=lambda l: (-var[l], l))       # tie-break deterministik
    roles: dict = {}

    def tag(l, *r):
        roles.setdefault(l, [])
        roles[l] += [x for x in r if x not in roles[l]]

    tag(by_var[0], "max_variance")
    if len(by_var) > 1:
        tag(by_var[1], "max_variance_2nd")
    tag(min(at_max, key=lambda l: (var[l], l)), "min_variance", "negative_baseline")
    tag(min(labels, key=lambda l: (var[l], l)), "min_variance_global", "negative_baseline")
    tag(max(at_max, key=lambda l: (var[l], l)), "max_variance_maxweight", "negative_baseline")
    if "coeff" in var_df.columns:
        i = int(np.argmax(np.abs(var_df["coeff"].to_numpy())))
        tag(labels[i], "max_coeff")
    return roles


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

    # --- single bertag role (model utama) ------------------------------------------
    if o["include_extremes"]:
        rt = role_terms(var_df)
        order = {r: i for i, r in enumerate(ROLE_ORDER)}
        for l in sorted(rt, key=lambda l: min(order.get(r, 99) for r in rt[l])):
            add(f"single__{l}", "single", [l], weights[l], roles=rt[l])

    # --- single acak terstratifikasi per weight (opsional; default 0) ---------------
    for w, items in by_w.items():
        k = min(o["single_per_weight"], len(items))
        if k <= 0:
            continue
        rng = child_rng(seed, "obs", "single", w)
        for i in sorted(rng.choice(len(items), size=k, replace=False).tolist()):
            add(f"single__{items[i]}", "single", [items[i]], w)

    # --- W-dual / W-triple: dalam kelas weight yang sama ----------------------------
    for w, items in by_w.items():
        rng = child_rng(seed, "obs", "wdual", w)
        for combo in _sample_combos(items, 2, o["wdual_per_weight"], rng):
            add(f"wdual__w{w}__" + "+".join(combo), "wdual", combo, w)
        rng = child_rng(seed, "obs", "wtriple", w)
        for combo in _sample_combos(items, 3, o["wtriple_per_weight"], rng):
            add(f"wtriple__w{w}__" + "+".join(combo), "wtriple", combo, w)

    # --- random control lintas weight -------------------------------------------------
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
            out += [n for n, d in sets.items() if d["kind"] == s[5:]]
        elif s.startswith("role:"):
            out += [n for n, d in sets.items() if s[5:] in d["roles"]]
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
    var_df.insert(2, "coeff", problem_ref.coeffs)      # dipakai HANYA oleh role max_coeff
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
    for n, d in sets.items():
        if d["roles"]:
            log.info(f"  {n:<22s} weight {d['weight_class']}  var {d['var_mean']:.4f}  roles {d['roles']}")
    return var_df, sets