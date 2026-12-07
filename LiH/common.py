"""
common.py -- utilitas bersama pipeline Pi-QEM / RF-QEM untuk H2
================================================================================
Config loader (YAML + DEFAULTS), fingerprint, seed turunan (deterministik),
struktur folder output, logging, dan helper JSON yang aman untuk NumPy.

Semua modul lain mengimpor dari sini. Jalankan skrip dari DALAM folder h2_qem/
(import-nya flat: `from common import ...`).

Dasar: salinan lih_qem/common.py dengan tiga perubahan -- (1) DEFAULTS untuk H2,
(2) nama molekul masuk fingerprint, (3) nama logger.
================================================================================
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------
# Default config (dipakai jika key tidak ada di YAML)
# ----------------------------------------------------------------------------
DEFAULTS: dict[str, Any] = dict(
    seed=170,
    output_dir="out_h2",
    molecule=dict(
        name="H2",                    # H2 | LiH
        source="qiskit",              # qiskit | h2_analytic (tanpa PySCF) | h2_builtin | synthetic (dua terakhir: selftest)
        active_space="4q",            # H2: 4q (STO-3G penuh, JW). LiH: 6q | 10q | 12q
        reference_bond_length=0.735,  # R untuk variance, observable set, dan training (ekuilibrium H2)
        bond_lengths=[0.5, 0.735, 1.5, 3.0],
        cache_dir="hamiltonians",
        full_space_check=False,       # H2 4q sudah ruang penuh: tidak ada yang dibandingkan
    ),
    ansatz=dict(
        rotation_blocks=["ry"], entanglement="linear", entanglement_blocks="cx",
        reps=3, theta_min=-5.0, theta_max=5.0,
    ),
    noise=dict(
        kind="fake_backend",          # fake_backend | mock (mock: hanya untuk selftest)
        backend="FakeMumbaiV2",       # nama kelas di qiskit_ibm_runtime.fake_provider
        layout="auto",                # auto | none | [p0, p1, ...] (jalur fisik)
        transpile=True,
        optimization_level=1,
        seed_transpiler=170,
        mock_strength=0.15,
    ),
    variance=dict(M=4000, n_boot=200, batch=500),
    observables=dict(
        # 6 model RF utama (+ ZNE di Level A): all, max_variance, max_variance_2nd, max_coeff, min_variance (weight
        # maksimum), min_variance_global. Set single acak per weight, W-dual, W-triple, rand dimatikan (=0).
        single_per_weight=0, wdual_per_weight=0, wtriple_per_weight=0,
        random_pairs=0, random_triples=0, include_extremes=True,
    ),
    data=dict(
        n_circuits=2000,              # baris training per model (anggaran total, round-robin)
        n_test_per_term=50,           # baris test per suku (test set terpisah dari n_circuits)
        precision=0.01,               # default_precision Aer EstimatorV2 (~1e4 shots), seperti H2
        ideal_mode="exact",           # exact (statevector NumPy) | aer (Estimator noiseless, seperti H2)
        chunk=50, workers=4,
    ),
    train=dict(
        n_estimators=100, random_state=42, test_size=0.2,
        feature_modes=["onehot"],     # onehot = seperti kode H2; none = hanya [noisy, theta] (Eq. 21)
        ablation=dict(enabled=True, feature_mode="none",
                      sets=["all", "role:max_variance", "role:min_variance"]),
    ),
    learning_curve=dict(
        enabled=True,
        sets=["all", "role:max_variance", "role:max_variance_2nd", "role:max_coeff", "role:min_variance",
              "role:min_variance_global", "role:max_variance_maxweight"],
        sizes=[250, 500, 1000, 1500, 2000], max_size=2000, n_repeats=5,
    ),
    levelA=dict(n_random_theta=20, restarts=20, zne=True, chem_acc_mha=1.6),
    levelB=dict(
        enabled=True, bond_lengths=[0.735], sets=["all", "role:max_variance", "role:max_variance_2nd", "role:min_variance"],
        n_runs=20, maxiter=500, include_noisy=True,
    ),
)


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        import yaml
        with open(path) as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        try:
            node[parts[-1]] = json.loads(val)
        except json.JSONDecodeError:
            node[parts[-1]] = val
    return cfg


def fingerprint(cfg: dict) -> str:
    """Hash parameter yang mengubah DATA, plus seluruh blok train (n_estimators, random_state,
    test_size, feature_modes, ablation). Ukuran training (data.n_circuits) tetap tidak di-hash."""
    rel = dict(
        seed=cfg["seed"],
        molecule=cfg["molecule"].get("name", "H2"),
        source=cfg["molecule"]["source"], active_space=cfg["molecule"]["active_space"],
        ansatz=cfg["ansatz"],
        noise={k: v for k, v in cfg["noise"].items()},
        precision=cfg["data"]["precision"], ideal_mode=cfg["data"]["ideal_mode"],
        chunk=cfg["data"]["chunk"],
        train=cfg["train"],
    )
    raw = json.dumps(rel, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


# ----------------------------------------------------------------------------
# Seed deterministik turunan: child_seed(master, "train", label, chunk) -> int
# ----------------------------------------------------------------------------
def child_seed(master: int, *keys) -> int:
    ent = [int(master)] + [zlib.crc32(str(k).encode()) for k in keys]
    return int(np.random.SeedSequence(ent).generate_state(1)[0])


def child_rng(master: int, *keys) -> np.random.Generator:
    return np.random.default_rng(child_seed(master, *keys))


# ----------------------------------------------------------------------------
# Struktur folder output
# ----------------------------------------------------------------------------
@dataclass
class Paths:
    root: str

    def sub(self, *names: str) -> str:
        p = os.path.join(self.root, *names)
        os.makedirs(p, exist_ok=True)
        return p

    @property
    def pool_train(self): return self.sub("pool", "train")
    @property
    def pool_test(self): return self.sub("pool", "test")
    @property
    def models(self): return self.sub("models")
    @property
    def results(self): return self.sub("results")
    @property
    def figures(self): return self.sub("figures")
    @property
    def diag(self): return self.sub("diagnostics")

    def file(self, *names: str) -> str:
        """Path file di bawah root; folder induknya dibuat bila belum ada."""
        full = os.path.join(self.root, *names)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        return full


def make_paths(cfg: dict) -> Paths:
    root = os.path.join(cfg["output_dir"], f"fp_{fingerprint(cfg)}")
    os.makedirs(root, exist_ok=True)
    return Paths(root)


# ----------------------------------------------------------------------------
# Logging + JSON
# ----------------------------------------------------------------------------
def get_logger(name: str = "h2_qem") -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    for noisy in ("qiskit", "qiskit_aer", "qiskit_ibm_runtime", "stevedore"):   # qiskit INFO membanjiri log (tiap pass transpiler)
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(name)


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def weight_of(label: str) -> int:
    return sum(ch != "I" for ch in label)