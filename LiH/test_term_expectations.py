#!/usr/bin/env python3
"""
test_term_cepat.py -- tes ringkas term_expectations LAMA vs BARU.
Cara LAMA hanya dijalankan SEKALI. Jalankan dari folder lih_qem/ atau h2_qem/:
    python test_term_cepat.py
    python test_term_cepat.py --config config_h2.yaml
    python test_term_cepat.py --n-terms 20      # lebih cepat lagi (20 suku saja)
"""
import argparse
import time

import numpy as np

from common import load_config
import hamiltonian
from noise import build_noisy_evaluator


def log(msg):
    print(msg, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config_lih.yaml")
ap.add_argument("--n-terms", type=int, default=None, help="default: semua suku")
args = ap.parse_args()

log("menyiapkan Hamiltonian dan simulator ...")
cfg = load_config(args.config)
r = float(cfg["molecule"]["reference_bond_length"])
p = hamiltonian.get_problems(cfg)[r]
labels = list(p.labels)[:args.n_terms]
prec = float(cfg["data"]["precision"])
ev = build_noisy_evaluator(cfg, p.n_qubits, seed_sim=1)
obs = [ev._obs(l) for l in labels]
theta = np.random.default_rng(0).uniform(0, 2 * np.pi, p.n_qubits * (cfg["ansatz"]["reps"] + 1))


def baru(e, precision):
    res = e.est.run([(e.isa, obs, theta)], precision=precision).result()
    return np.array(res[0].data.evs, float).ravel()


log(f"[1/3] BARU, {len(labels)} suku ...")
t0 = time.perf_counter()
new = baru(ev, 0.0)
t_new = time.perf_counter() - t0
log(f"      selesai {t_new:.2f} s")

log("[2/3] LAMA (bagian paling lama, progres tiap 10 suku) ...")
old = []
t0 = time.perf_counter()
for i, o in enumerate(obs, 1):
    res = ev.est.run([(ev.isa, o, theta)], precision=0.0).result()
    old.append(float(np.ravel(res[0].data.evs)[0]))
    if i % 10 == 0 or i == len(obs):
        log(f"      {i}/{len(obs)}  ({time.perf_counter() - t0:.1f} s)")
t_old = time.perf_counter() - t0
old = np.array(old)

log("[3/3] shot noise dan seed (hanya cara BARU) ...")
z = (baru(ev, prec) - new) / prec
a = baru(build_noisy_evaluator(cfg, p.n_qubits, seed_sim=123), prec)
b = baru(build_noisy_evaluator(cfg, p.n_qubits, seed_sim=123), prec)

diff = np.abs(new - old).max()
log("\n=== HASIL ===")
log(f"Kesetaraan : max|BARU-LAMA| = {diff:.2e}  -> {'LULUS' if diff < 1e-8 else 'GAGAL'}")
log(f"Shot noise : mean z = {z.mean():+.2f} (ideal 0), std z = {z.std():.2f} (ideal 1)")
log(f"Seed sama  : {'identik' if np.allclose(a, b, rtol=0, atol=1e-12) else 'BERBEDA'}")
log(f"Waktu      : LAMA {t_old:.2f} s, BARU {t_new:.2f} s, percepatan {t_old / t_new:.1f}x")