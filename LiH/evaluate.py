"""
evaluate.py -- evaluasi: MAE level-suku (Phase 2) dan Level A (error energi pada theta tetap)
================================================================================
Level A (hasil UTAMA untuk LiH; murah dan bebas sebaran optimizer):
  Untuk tiap bond length R dan tiap titik theta:
     theta*_R   minimum noiseless dari L-BFGS-B (gradien parameter-shift eksak, banyak restart)
     theta acak ~ U[theta_min, theta_max]  (dibagikan ke semua R)
  dihitung per-suku:  <P_k> ideal (eksak), noisy (Aer), mitigated = RF(noisy, theta, [obs])
  dan (levelA.zne: true) ZNE = gate folding (1, 3) + ekstrapolasi linear.
  lalu energi  E = const_R + Σ_k c_k(R) <P_k>  untuk tiap model.
  Error = |E - E_ideal(theta)| (isolasi kualitas mitigasi) dan |E - E_exact(R)| (tingkat VQE).
  Ekspektasi noisy tidak bergantung pada R (circuit tidak memuat Hamiltonian), jadi satu set
  simulasi noisy melayani semua R.

levelA_summary.csv: satu baris per (R, tipe titik, set/model) -> tiap model (all, max_variance,
max_variance_2nd, max_coeff, ..., zne) punya err_noisy_mHa vs err_mit_mHa sendiri.

MAE level-suku (Phase 2 di pipeline H2): |RF(noisy) - ideal| pada test pool, per model,
dipisah: suku dalam subset latih vs di luar subset, dibanding baseline noisy.
================================================================================
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from common import child_rng, child_seed, get_logger, load_json, save_json
from exact_engine import IdealExact, Objective, hamiltonian_sparse, optimize_theta
from hamiltonian import union_labels
from noise import build_noisy_evaluator
from train import jobs_for, load_model, make_features, test_arrays

log = get_logger("evaluate")


# ----------------------------------------------------------------------------
# MAE level-suku pada test pool
# ----------------------------------------------------------------------------
def term_level_mae(cfg: dict, paths, sets: dict, ref_labels: list) -> pd.DataFrame:
    tl, tth, tn, ti = test_arrays(paths, ref_labels)
    tl_arr = np.array(tl)
    base = np.abs(tn - ti)
    rows, long_rows = [], []
    for name, mode in jobs_for(cfg, sets):
        s = sets[name]
        rf = load_model(paths, name, mode)
        pred = rf.predict(make_features(tn, tth, tl, mode)[list(rf.feature_names_in_)])
        err = np.abs(pred - ti)
        inn = np.isin(tl_arr, s["terms"])
        rows.append(dict(
            set=name, kind=s["kind"], feature_mode=mode, n_terms=len(s["terms"]),
            weight_class=s["weight_class"], weight_mean=s["weight_mean"], var_mean=s["var_mean"],
            rows_per_term=cfg["data"]["n_circuits"] / len(s["terms"]),
            mae_noisy_all=base.mean(), mae_rf_all=err.mean(),
            mae_noisy_subset=base[inn].mean(), mae_rf_subset=err[inn].mean(),
            mae_noisy_outside=base[~inn].mean() if (~inn).any() else np.nan,
            mae_rf_outside=err[~inn].mean() if (~inn).any() else np.nan,
            improvement_all_pct=100 * (1 - err.mean() / base.mean())))
        g = pd.DataFrame(dict(label=tl_arr, err_rf=err, err_noisy=base)).groupby("label").mean().reset_index()
        g.insert(0, "set", name); g.insert(1, "feature_mode", mode)
        g["in_subset"] = g["label"].isin(s["terms"])
        long_rows.append(g)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(paths.results, "term_mae_summary.csv"), index=False)
    pd.concat(long_rows).to_csv(os.path.join(paths.results, "term_mae_long.csv"), index=False)
    log.info(f"MAE level-suku: {len(df)} model; baseline noisy MAE = {base.mean():.4f}")
    return df


# ----------------------------------------------------------------------------
# theta* per R
# ----------------------------------------------------------------------------
def compute_theta_stars(cfg: dict, paths, problems: dict) -> dict:
    f = os.path.join(paths.results, "theta_star.json")
    cache = load_json(f) if os.path.exists(f) else {}
    a = cfg["ansatz"]
    changed = False
    for r, p in problems.items():
        key = f"{r:.3f}"
        if key in cache:
            continue
        Hs = hamiltonian_sparse(p.labels + ["I" * p.n_qubits], list(p.coeffs) + [p.identity], p.n_qubits)
        obj = Objective(Hs, p.n_qubits, a["reps"], a["entanglement_blocks"])
        th, e, all_e = optimize_theta(obj, cfg["levelA"]["restarts"], child_rng(cfg["seed"], "thetastar", key))
        err_mha = (e - p.E_el_sector) * 1e3
        cache[key] = dict(theta=th.tolist(), E_el=e, err_vs_exact_mHa=err_mha,
                          restarts=len(all_e), E_el_all=all_e)
        log.info(f"theta* R={r}: E_VQE-ex = {err_mha:.4f} mHa (reps={a['reps']})"
                 + ("  <-- DI ATAS 1.6 mHa: ansatz kurang ekspresif di R ini; pertimbangkan reps lebih besar"
                    if err_mha > cfg["levelA"]["chem_acc_mha"] else ""))
        changed = True
    if changed:
        save_json(cache, f)
    return cache


def energies_from_terms(const: float, coeffs: np.ndarray, expv: np.ndarray) -> np.ndarray:
    """expv: (..., T) -> energi total (...,)."""
    return const + expv @ coeffs


# ----------------------------------------------------------------------------
# Level A
# ----------------------------------------------------------------------------
def level_a(cfg: dict, paths, sets: dict, problems: dict, ref_r: float) -> pd.DataFrame:
    n = problems[ref_r].n_qubits
    a, la = cfg["ansatz"], cfg["levelA"]
    labels_u = union_labels(problems, ref_r)
    T = len(labels_u)
    stars = compute_theta_stars(cfg, paths, problems)

    # --- titik theta ---------------------------------------------------------------
    pts = []
    for r in problems:
        pts.append(dict(id=f"star@{r:.3f}", type="theta_star", R=r, theta=np.array(stars[f"{r:.3f}"]["theta"])))
    P = n * (a["reps"] + 1)
    rr = child_rng(cfg["seed"], "levelA", "rand").uniform(a["theta_min"], a["theta_max"], size=(la["n_random_theta"], P))
    for i, t in enumerate(rr):
        pts.append(dict(id=f"rand{i}", type="random", R=None, theta=t))
    thetas = np.array([p["theta"] for p in pts])
    N = len(pts)

    # --- ekspektasi per-suku: ideal (eksak) dan noisy (Aer) ------------------------------
    ideal = IdealExact(n, a["reps"], a["entanglement_blocks"]).batch_term_expectations(labels_u, thetas)
    f = os.path.join(paths.results, "levelA_terms.npz")
    use_cache = False
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        use_cache = (z["thetas"].shape == thetas.shape and np.allclose(z["thetas"], thetas)
                     and list(z["labels"]) == labels_u and (not la["zne"] or "zne" in z.files))
    if use_cache:
        noisy = z["noisy"]; zne = z["zne"] if (la["zne"] and "zne" in z.files) else None
        log.info("Level A: memakai cache ekspektasi noisy per-suku")
    else:
        ev = build_noisy_evaluator(cfg, n, seed_sim=child_seed(cfg["seed"], "levelA", "aer"))
        log.info(f"Level A: simulasi noisy {N} titik × {T} suku = {N * T} PUB"
                 + (f" (+ ZNE ≈ {4 * N * T} PUB ekuivalen)" if la["zne"] else ""))
        noisy = np.array([ev.term_expectations(labels_u, th) for th in thetas])
        zne = None
        if la["zne"]:
            zne = np.array([ev.zne_term_expectations(labels_u, th) for th in thetas])
        np.savez_compressed(f, thetas=thetas, labels=np.array(labels_u), noisy=noisy, ideal=ideal,
                            **({"zne": zne} if zne is not None else {}))

    # --- prediksi tiap model -----------------------------------------------------------
    tile_labels = [l for _ in range(N) for l in labels_u]
    th_rep = np.repeat(thetas, T, axis=0)
    preds = {}
    for name, mode in jobs_for(cfg, sets):
        rf = load_model(paths, name, mode)
        X = make_features(noisy.reshape(-1), th_rep, tile_labels, mode)[list(rf.feature_names_in_)]
        preds[(name, mode)] = rf.predict(X).reshape(N, T)

    # --- energi & error ----------------------------------------------------------------
    rows = []
    for ip, pt in enumerate(pts):
        Rs = [pt["R"]] if pt["R"] is not None else list(problems)
        for r in Rs:
            p = problems[r]
            c = p.coeff_vector(labels_u)
            e_ex = p.E_exact
            e_id = energies_from_terms(p.const, c, ideal[ip])
            e_no = energies_from_terms(p.const, c, noisy[ip])
            base = dict(R=r, point_type=pt["type"], point_id=pt["id"], E_exact=e_ex, E_ideal=e_id,
                        E_noisy=e_no)
            rows.append({**base, "model": "noisy", "set": "noisy", "feature_mode": "-", "kind": "baseline",
                         "n_terms": 0, "E_mit": e_no, "err_noisy": abs(e_no - e_id), "err_mit": abs(e_no - e_id),
                         "err_noisy_exact": abs(e_no - e_ex), "err_mit_exact": abs(e_no - e_ex)})
            if zne is not None:
                e_z = energies_from_terms(p.const, c, zne[ip])
                rows.append({**base, "model": "zne", "set": "zne", "feature_mode": "-", "kind": "zne",
                             "n_terms": 0, "E_mit": e_z, "err_noisy": abs(e_no - e_id), "err_mit": abs(e_z - e_id),
                             "err_noisy_exact": abs(e_no - e_ex), "err_mit_exact": abs(e_z - e_ex)})
            for (name, mode), pr in preds.items():
                e_m = energies_from_terms(p.const, c, pr[ip])
                rows.append({**base, "model": f"{name}__{mode}", "set": name, "feature_mode": mode,
                             "kind": sets[name]["kind"], "n_terms": len(sets[name]["terms"]),
                             "E_mit": e_m, "err_noisy": abs(e_no - e_id), "err_mit": abs(e_m - e_id),
                             "err_noisy_exact": abs(e_no - e_ex), "err_mit_exact": abs(e_m - e_ex)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(paths.results, "levelA.csv"), index=False)
    summarize_level_a(df, cfg, paths)
    return df


def summarize_level_a(df: pd.DataFrame, cfg: dict, paths) -> pd.DataFrame:
    """Ringkasan per (R, tipe titik, model): median error dalam mHa dan % perbaikan.
    Satu baris per set/model (juga 'zne'), bukan agregat per kind, agar tiap role terbaca sendiri."""
    d = df[~df["kind"].isin(["baseline"])].copy()
    for c in ("err_noisy", "err_mit", "err_noisy_exact", "err_mit_exact"):
        d[c + "_mHa"] = d[c] * 1e3
    g = (d.groupby(["R", "point_type", "kind", "set", "feature_mode"])
           .agg(n=("err_mit", "size"), err_noisy_mHa=("err_noisy_mHa", "median"),
                err_mit_mHa=("err_mit_mHa", "median"), err_mit_mean_mHa=("err_mit_mHa", "mean"),
                err_mit_exact_mHa=("err_mit_exact_mHa", "median"))
           .reset_index())
    g["improvement_pct"] = 100 * (1 - g["err_mit_mHa"] / g["err_noisy_mHa"])
    g.to_csv(os.path.join(paths.results, "levelA_summary.csv"), index=False)
    return g