"""
vqe_b_split.py -- Level B dengan paralelisme per (R, run, method)
================================================================================
Pengganti vqe_b.run_level_b: satu tugas = SATU method pada SATU (R, run), jadi
5 method x 4 run = 20 tugas dibagi ke N worker (vqe_b asli hanya 4 tugas, satu per run).

Metodologi tidak berubah (identik dengan vqe_b._task):
  * x0 dan benih SPSA hanya bergantung pada (seed, R, run) -> sama untuk semua method dalam satu run
  * benih Aer bergantung pada (seed, R, run, method)
  * metrik: energi eksak (noise-free) di theta akhir
Seed yang dipakai = cfg["levelB"]["seed"] bila ada, kalau tidak cfg["seed"]  (vqe_b asli tidak membaca levelB.seed).
Resume: kunci (R, run, method). Hasil ditulis ke levelB.csv segera setelah tiap tugas selesai.

Dipasang tanpa mengubah vqe_b.py:  vqe_b.run_level_b = vqe_b_split.run_level_b
================================================================================
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import child_rng, child_seed, get_logger
from exact_engine import Objective, hamiltonian_sparse
from noise import build_noisy_evaluator
from observables import select_sets
from train import load_model, make_features
from vqe_b import estimate, run_spsa, summarize_level_b

log = get_logger("vqe_b_split")

_B: dict = {}


def _init(cfg, paths_root, sets, probs):
    _B.update(cfg=cfg, root=paths_root, sets=sets, probs=probs)


def _task(args):
    r, run, mname = args
    cfg, p = _B["cfg"], _B["probs"][r]
    from common import Paths
    paths = Paths(_B["root"])
    a, lb = cfg["ansatz"], cfg["levelB"]
    sd = lb.get("seed", cfg["seed"])
    n = p.n_qubits
    P = n * (a["reps"] + 1)
    labels, c, const = p.labels, p.coeffs, p.const
    Hs = hamiltonian_sparse(labels + ["I" * n], list(c) + [p.identity], n)
    obj = Objective(Hs, n, a["reps"], a["entanglement_blocks"])
    x0 = child_rng(sd, "levelB", "x0", r, run).uniform(0, 2 * np.pi, P)
    spsa_seed = child_seed(sd, "levelB", "spsa", r, run)

    mode = cfg["train"]["feature_modes"][0]
    rf = None if mname == "noisy" else load_model(paths, mname, mode)
    ev = build_noisy_evaluator(cfg, n, seed_sim=child_seed(sd, "levelB", "aer", r, run, mname))
    last = {}

    def cost(theta):
        x = ev.term_expectations(labels, theta)
        if rf is not None:
            X = make_features(x, np.tile(theta, (len(labels), 1)), labels, mode)[list(rf.feature_names_in_)]
            x = rf.predict(X)
        e = float(const + np.dot(c, x))
        last["n"] = last.get("n", 0) + 1
        last["obj"] = e
        return e

    th, impl = run_spsa(cost, x0, lb["maxiter"], spsa_seed)
    e_el = obj.energy(th)
    return dict(R=r, run=run, method=mname, E_final_ideal=e_el + p.shift,
                err_vs_exact_mHa=(e_el - p.E_el_sector) * 1e3, obj_final=last.get("obj"),
                nfev=last.get("n"), optimizer=impl, maxiter=lb["maxiter"], seed=sd)


def run_level_b(cfg: dict, paths, sets: dict, problems: dict, workers: int | None = None) -> pd.DataFrame:
    lb = cfg["levelB"]
    out = os.path.join(paths.results, "levelB.csv")
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    done_keys = set(zip(done["R"].round(3), done["run"], done["method"])) if len(done) else set()
    methods = (["noisy"] if lb["include_noisy"] else []) + list(select_sets(sets, lb["sets"]))
    tasks = [(float(r), k, m) for k in range(lb["n_runs"]) for r in lb["bond_lengths"] for m in methods
             if (round(float(r), 3), k, m) not in done_keys]
    est = estimate(cfg, problems, sets)
    workers = max(1, min(workers or cfg["data"]["workers"], max(len(tasks), 1)))
    log.info(f"Level B (split): {len(tasks)} tugas (R,run,method) tersisa dari "
             f"{len(lb['bond_lengths']) * lb['n_runs'] * len(methods)}; {workers} worker; "
             f"estimasi total {est['total_pubs']:.3g} PUB; seed Level B = {lb.get('seed', cfg['seed'])}")
    all_rows = done.to_dict("records") if len(done) else []

    def save(row):
        all_rows.append(row)
        pd.DataFrame(all_rows).to_csv(out, index=False)

    if workers <= 1 or len(tasks) <= 1:
        _init(cfg, paths.root, sets, problems)
        for t in tasks:
            save(_task(t)); log.info(f"  selesai R={t[0]} run={t[1]} method={t[2]}")
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(cfg, paths.root, sets, problems)) as ex:
            futs = {ex.submit(_task, t): t for t in tasks}
            for f in as_completed(futs):
                t = futs[f]
                save(f.result()); log.info(f"  selesai R={t[0]} run={t[1]} method={t[2]}  ({len(all_rows)} baris)")
    df = pd.DataFrame(all_rows)
    summarize_level_b(df, paths)
    return df
