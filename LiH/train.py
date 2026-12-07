"""
train.py -- RandomForest per observable-set, ablation fitur, learning curve
================================================================================
Meniru TrainML di pipeline H2: fitur = [noisy_energy, param_0..param_{P-1}] + one-hot
posisi-Pauli `obs{pos}{op}`; target = ekspektasi ideal; RandomForestRegressor(
n_estimators=100, random_state=42), train_test_split(test_size=0.2, random_state=42);
model akhir dilatih pada 80% data (seperti H2).

feature_mode:
  onehot          fitur seperti kode H2 (model tahu suku mana yang diprediksi)
  none            hanya [noisy_energy, theta] -- sesuai Eq. (21) di paper; dipakai untuk ablation
  onehot_notheta  [noisy_energy] + one-hot posisi-Pauli; theta TIDAK menjadi fitur
  noisy_only      hanya [noisy_energy]; model murni memetakan noisy -> ideal tanpa theta
                  (pada set multi-suku, satu pemetaan dipakai untuk semua suku)
  Catatan: theta tetap tersimpan di pool data; mode di atas hanya memengaruhi make_features,
  sehingga pool yang ada dapat dipakai ulang tanpa generate ulang.

Model memprediksi SEMUA suku Hamiltonian saat menghitung energi mitigated (seperti
_compute_mitigated_energy di H2), termasuk suku di luar subset latihnya.
================================================================================
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from common import child_seed, get_logger, load_json, save_json
from datagen import load_pool, training_arrays
from observables import select_sets

log = get_logger("train")

OPS = ["I", "X", "Y", "Z"]


# feature_mode -> (pakai_theta, pakai_onehot)
FEATURE_MODES = {
    "onehot":         (True,  True),    # H2-style: [noisy, theta, onehot]
    "none":           (True,  False),   # [noisy, theta]
    "onehot_notheta": (False, True),    # [noisy, onehot]  (theta TIDAK dipakai)
    "noisy_only":     (False, False),   # [noisy]          (pemetaan noisy -> ideal murni)
}


def make_features(noisy, thetas, labels, feature_mode: str) -> pd.DataFrame:
    if feature_mode not in FEATURE_MODES:
        raise ValueError(feature_mode)
    use_theta, use_onehot = FEATURE_MODES[feature_mode]
    cols = {"noisy_energy": np.asarray(noisy, float)}
    if use_theta:
        thetas = np.atleast_2d(np.asarray(thetas, float))
        for i in range(thetas.shape[1]):
            cols[f"param_{i}"] = thetas[:, i]
    if use_onehot:
        chars = np.array([list(l) for l in labels])
        for pos in range(chars.shape[1]):
            for op in OPS:
                cols[f"obs{pos}{op}"] = (chars[:, pos] == op).astype(int)
    return pd.DataFrame(cols)


def model_path(paths, name: str, mode: str) -> str:
    return os.path.join(paths.models, f"{name}__{mode}.joblib")


def fit_rf(X, y, tcfg: dict, split_seed=None, rf_seed=None):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=tcfg["test_size"],
        random_state=tcfg["random_state"] if split_seed is None else split_seed)
    rf = RandomForestRegressor(n_estimators=tcfg["n_estimators"],
                               random_state=tcfg["random_state"] if rf_seed is None else rf_seed)
    rf.fit(Xtr, ytr)
    m = dict(train_mse=mean_squared_error(ytr, rf.predict(Xtr)),
             test_mse=mean_squared_error(yte, rf.predict(Xte)),
             train_r2=r2_score(ytr, rf.predict(Xtr)), test_r2=r2_score(yte, rf.predict(Xte)),
             n_samples=len(X), n_features=X.shape[1])
    return rf, m


def jobs_for(cfg: dict, sets: dict) -> list:
    """[(set_name, feature_mode)] -- semua set dgn feature_modes + set ablation dgn mode ablation."""
    t = cfg["train"]
    names = select_sets(sets, t.get("sets", "*"))
    jobs = [(n, m) for n in names for m in t["feature_modes"]]
    ab = t["ablation"]
    if ab["enabled"]:
        for n in select_sets(sets, ab["sets"]):
            if (n, ab["feature_mode"]) not in jobs:
                jobs.append((n, ab["feature_mode"]))
    return jobs


def train_all(cfg: dict, paths, sets: dict, force: bool = False) -> pd.DataFrame:
    rows = []
    n_train = cfg["data"]["n_circuits"]
    jobs = jobs_for(cfg, sets)
    log.info(f"Training {len(jobs)} model (n_train = {n_train} baris/model, round-robin)")
    for i, (name, mode) in enumerate(jobs, 1):
        s = sets[name]
        f = model_path(paths, name, mode)
        labels, th, noisy, ideal = training_arrays(paths, s["terms"], n_train)
        X = make_features(noisy, th, labels, mode)
        if os.path.exists(f) and not force:
            rf = joblib.load(f)
            m = dict(note="cached")
        else:
            rf, m = fit_rf(X, ideal, cfg["train"])
            joblib.dump(rf, f)
        m.update(set=name, kind=s["kind"], feature_mode=mode, n_terms=len(s["terms"]),
                 rows_per_term=n_train / len(s["terms"]), n_train=n_train)
        rows.append(m)
        if i % 10 == 0 or i == len(jobs):
            log.info(f"  [{i}/{len(jobs)}] {name} ({mode})")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(paths.results, "train_metrics.csv"), index=False)
    return df


def load_model(paths, name: str, mode: str):
    return joblib.load(model_path(paths, name, mode))


# ----------------------------------------------------------------------------
# Test set (pool test)
# ----------------------------------------------------------------------------
def test_arrays(paths, labels: list):
    L, T, N, I = [], [], [], []
    for l in labels:
        p = load_pool(paths, "test", l)
        if p is None:
            raise FileNotFoundError(f"Pool test untuk '{l}' belum ada; jalankan --stage data")
        L += [l] * len(p["noisy"]); T.append(p["theta"]); N.append(p["noisy"]); I.append(p["ideal"])
    return L, np.concatenate(T), np.concatenate(N), np.concatenate(I)


# ----------------------------------------------------------------------------
# Learning curve: apakah error test sudah mendatar pada n_circuits = 2000?
# ----------------------------------------------------------------------------
def learning_curve(cfg: dict, paths, sets: dict, ref_labels: list) -> pd.DataFrame:
    lc = cfg["learning_curve"]
    mode = cfg["train"]["feature_modes"][0]
    names = select_sets(sets, lc["sets"])
    tl, tth, tn, ti = test_arrays(paths, ref_labels)
    Xte = make_features(tn, tth, tl, mode)
    tl_arr = np.array(tl)
    rows = []
    for name in names:
        terms = sets[name]["terms"]
        in_sub = np.isin(tl_arr, terms)
        for n in lc["sizes"]:
            if n > lc["max_size"]:
                continue
            try:
                labels, th, noisy, ideal = training_arrays(paths, terms, n)
            except FileNotFoundError as e:
                log.warning(f"LC {name} n={n} dilewati: {e}")
                continue
            X = make_features(noisy, th, labels, mode)
            for r in range(lc["n_repeats"]):
                seed = child_seed(cfg["seed"], "lc", name, n, r) % (2 ** 31 - 1)
                rf, _ = fit_rf(X, ideal, cfg["train"], split_seed=seed, rf_seed=seed)
                err = np.abs(rf.predict(Xte) - ti)
                rows.append(dict(set=name, n=n, repeat=r, mae_all=err.mean(), mae_subset=err[in_sub].mean(),
                                 mae_noisy_all=np.abs(tn - ti).mean(),
                                 mae_noisy_subset=np.abs(tn - ti)[in_sub].mean()))
        log.info(f"LC selesai: {name}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(paths.results, "learning_curve.csv"), index=False)
    save_json(saturation_verdict(df), os.path.join(paths.results, "learning_curve_verdict.json"))
    return df


def saturation_verdict(df: pd.DataFrame, tol: float = 0.05) -> dict:
    """Plateau jika perbaikan relatif MAE dari ukuran kedua-terakhir ke terakhir < tol
    (atau di dalam 2 SE antar-repeat). Heuristik -- baca grafiknya juga."""
    out = {}
    for (name, metric), g in [((n, m), d) for n, d0 in df.groupby("set") for m, d in
                              (("mae_subset", d0), ("mae_all", d0))]:
        agg = g.groupby("n")[metric].agg(["mean", "std", "count"]).sort_index()
        if len(agg) < 2:
            continue
        prev, last = agg.iloc[-2], agg.iloc[-1]
        imp = (prev["mean"] - last["mean"]) / prev["mean"]
        se = np.sqrt((prev["std"] ** 2 / prev["count"]) + (last["std"] ** 2 / last["count"])) / prev["mean"]
        out[f"{name}|{metric}"] = dict(n_prev=int(agg.index[-2]), n_last=int(agg.index[-1]),
                                       relative_improvement=float(imp), se=float(se),
                                       plateau=bool(imp < tol or imp < 2 * se))
    return out