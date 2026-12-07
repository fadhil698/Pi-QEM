"""
datagen.py -- pool data training/test (deterministik, paralel, dapat dilanjutkan)
================================================================================
Protokol data (sama dengan H2, kecuali dicatat):
  * Satu baris = (theta acak, SATU suku Pauli, noisy_exp, ideal_exp). Setiap baris punya
    theta sendiri, theta ~ U[theta_min, theta_max].
  * Training set sebuah observable-set S (|S| = k suku, n_circuits = 2000) memakai
    round-robin: baris j -> suku S[j % k], indeks j // k pada pool suku itu. Jadi anggaran
    total tetap 2000 baris dan jatah per suku = 2000/k (single 2000, RF-QEM(all) ~ 2000/117).
  * Pool per suku: berkas pool/<kind>/<label>.npz berisi theta, noisy, ideal. Satu suku
    dipakai bersama oleh semua set yang memuatnya (baris ke-i sama), sehingga biaya
    simulasi berkurang dan perbandingan antar-model berpasangan. Pool dapat DIPERPANJANG
    (resume) tanpa mengubah baris yang sudah ada.
  * Test set terpisah dari n_circuits: data.n_test_per_term baris per suku, theta baru.
  * Reproduksibilitas: theta dan benih simulator Aer diturunkan per (kind, label, chunk).
  * Label 'ideal' default = statevector eksak (data.ideal_mode=exact); H2 memakai Aer noiseless
    dengan default_precision 1e-2 (ikut ber-shot-noise). Ubah ke `aer` untuk meniru H2.
================================================================================
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from common import child_rng, child_seed, get_logger
from noise import build_ideal_evaluator, build_noisy_evaluator

log = get_logger("datagen")


# ----------------------------------------------------------------------------
# Pool I/O
# ----------------------------------------------------------------------------
def pool_dir(paths, kind: str) -> str:
    return paths.pool_train if kind == "train" else paths.pool_test


def pool_file(paths, kind: str, label: str) -> str:
    return os.path.join(pool_dir(paths, kind), f"{label}.npz")


def load_pool(paths, kind: str, label: str):
    f = pool_file(paths, kind, label)
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return dict(theta=z["theta"], noisy=z["noisy"], ideal=z["ideal"])


def pool_size(paths, kind: str, label: str) -> int:
    p = load_pool(paths, kind, label)
    return 0 if p is None else len(p["noisy"])


def _save_pool(paths, kind, label, theta, noisy, ideal):
    f = pool_file(paths, kind, label)
    tmp = f + ".tmp.npz"
    np.savez_compressed(tmp, theta=theta, noisy=noisy, ideal=ideal)
    os.replace(tmp, f)


# ----------------------------------------------------------------------------
# Round-robin: set S -> training arrays
# ----------------------------------------------------------------------------
def rows_for_term(n_train: int, k: int, i: int) -> int:
    """Jumlah baris j in [0, n_train) dengan j % k == i."""
    return (n_train - i + k - 1) // k


def training_arrays(paths, terms: list, n_train: int):
    """Return (labels[n], theta[n,P], noisy[n], ideal[n]) dalam urutan round-robin j=0..n-1."""
    k = len(terms)
    pools = []
    for i, t in enumerate(terms):
        p = load_pool(paths, "train", t)
        need = rows_for_term(n_train, k, i)
        if p is None or len(p["noisy"]) < need:
            raise FileNotFoundError(
                f"Pool '{t}' punya {0 if p is None else len(p['noisy'])} baris, butuh {need}. "
                f"Jalankan `--stage data` (mungkin setelah menaikkan data.n_circuits).")
        pools.append(p)
    P = pools[0]["theta"].shape[1]
    labels = np.empty(n_train, dtype=object)
    theta = np.empty((n_train, P)); noisy = np.empty(n_train); ideal = np.empty(n_train)
    for i, (t, p) in enumerate(zip(terms, pools)):
        m = rows_for_term(n_train, k, i)
        pos = i + k * np.arange(m)
        labels[pos] = t
        theta[pos] = p["theta"][:m]; noisy[pos] = p["noisy"][:m]; ideal[pos] = p["ideal"][:m]
    return list(labels), theta, noisy, ideal


# ----------------------------------------------------------------------------
# Rencana pool
# ----------------------------------------------------------------------------
def _ceil_chunk(n: int, chunk: int) -> int:
    return ((n + chunk - 1) // chunk) * chunk


def plan_pool(cfg: dict, sets: dict, ref_labels: list, lc_set_names=()) -> dict:
    """{('train'|'test', label): jumlah baris yang dibutuhkan} (kelipatan chunk)."""
    d, chunk = cfg["data"], cfg["data"]["chunk"]
    need: dict = {}
    for name, s in sets.items():
        n_train = d["n_circuits"]
        if name in lc_set_names:
            n_train = max(n_train, cfg["learning_curve"]["max_size"])
        k = len(s["terms"])
        for i, t in enumerate(s["terms"]):
            key = ("train", t)
            need[key] = max(need.get(key, 0), rows_for_term(n_train, k, i))
    for l in ref_labels:
        need[("test", l)] = d["n_test_per_term"]
    return {k: _ceil_chunk(v, chunk) for k, v in need.items()}


# ----------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------
_W: dict = {}


def _init_worker(cfg, n_qubits):
    _W["cfg"], _W["n"] = cfg, n_qubits
    _W["noisy"] = build_noisy_evaluator(cfg, n_qubits)
    _W["ideal"] = build_ideal_evaluator(cfg, n_qubits)


def _task(args):
    kind, label, c = args
    cfg, n = _W["cfg"], _W["n"]
    a, chunk = cfg["ansatz"], cfg["data"]["chunk"]
    P = n * (a["reps"] + 1)
    th = child_rng(cfg["seed"], "theta", kind, label, c).uniform(a["theta_min"], a["theta_max"], size=(chunk, P))
    s = child_seed(cfg["seed"], "aer", kind, label, c)
    _W["noisy"].reseed(s)
    if hasattr(_W["ideal"], "reseed"):
        _W["ideal"].reseed(s + 1)
    labs = [label] * chunk
    return kind, label, c, th, _W["noisy"].pair_expectations(labs, th), _W["ideal"].pair_expectations(labs, th)


def estimate_cost(plan: dict, paths) -> dict:
    todo = 0
    for (kind, label), need in plan.items():
        todo += max(0, need - pool_size(paths, kind, label))
    return dict(rows_total=sum(plan.values()), rows_to_generate=todo,
                n_pools=len(plan))


def benchmark(cfg: dict, n_qubits: int, n_chunks: int = 2) -> float:
    """Ukur baris/detik pada satu proses; kembalikan rows/s."""
    _init_worker(cfg, n_qubits)
    t0 = time.time()
    for c in range(n_chunks):
        _task(("bench", "Z" + "I" * (n_qubits - 1), 10_000 + c))
    rate = n_chunks * cfg["data"]["chunk"] / (time.time() - t0)
    log.info(f"Benchmark: {rate:.1f} baris/detik/proses")
    return rate


def _run_parallel(cfg: dict, n_qubits: int, tasks: list, workers: int, accept) -> None:
    """Jalankan tasks di worker `spawn` (proses bersih, 1 thread per worker).
    `fork` mewarisi state thread OpenMP/Aer dari stage sebelumnya (mis. diag pada `--stage all`)
    sehingga worker bisa deadlock."""
    # env harus diset SEBELUM worker dibuat (diwarisi worker), lalu dikembalikan
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: "1" for k in keys})
    t0, n_done = time.time(), 0
    try:
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(cfg, n_qubits))
        try:
            pending = {ex.submit(_task, t) for t in tasks}
            while pending:
                finished, pending = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
                if not finished:
                    log.info(f"  ... masih berjalan: {n_done}/{len(tasks)} chunk, {time.time() - t0:.0f}s")
                for f in finished:
                    accept(f.result())
                    n_done += 1
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def generate(cfg: dict, paths, n_qubits: int, plan: dict, workers: int | None = None) -> None:
    chunk = cfg["data"]["chunk"]
    workers = workers or cfg["data"]["workers"]
    tasks, buf = [], {}
    for (kind, label), need in sorted(plan.items()):
        n0 = pool_size(paths, kind, label)
        if n0 >= need:
            continue
        c_from, c_to = n0 // chunk, need // chunk
        buf[(kind, label)] = dict(n0=n0, n_chunks=c_to - c_from, got={})
        tasks += [(kind, label, c) for c in range(c_from, c_to)]
    if not tasks:
        log.info("Pool sudah lengkap (tidak ada yang perlu digenerate).")
        return
    log.info(f"Generate {len(tasks)} chunk × {chunk} baris = {len(tasks) * chunk} baris, "
             f"{len(buf)} pool, {workers} worker")
    t0, done = time.time(), 0

    def flush(key):
        b = buf.pop(key)
        cs = sorted(b["got"])
        th = np.concatenate([b["got"][c][0] for c in cs])
        nz = np.concatenate([b["got"][c][1] for c in cs])
        id_ = np.concatenate([b["got"][c][2] for c in cs])
        old = load_pool(paths, key[0], key[1])
        if old is not None:
            th, nz, id_ = (np.concatenate([old["theta"], th]), np.concatenate([old["noisy"], nz]),
                           np.concatenate([old["ideal"], id_]))
        _save_pool(paths, key[0], key[1], th, nz, id_)

    def accept(res):
        nonlocal done
        kind, label, c, th, nz, id_ = res
        b = buf[(kind, label)]
        b["got"][c] = (th, nz, id_)
        if len(b["got"]) == b["n_chunks"]:
            flush((kind, label))
        done += 1
        if done <= workers or done % 10 == 0 or done == len(tasks):
            el = time.time() - t0
            log.info(f"  {done}/{len(tasks)} chunk ({100 * done / len(tasks):.0f}%), "
                     f"{el:.0f}s, ETA {el / done * (len(tasks) - done):.0f}s")

    if workers <= 1:
        _init_worker(cfg, n_qubits)
        for t in tasks:
            accept(_task(t))
    else:
        _run_parallel(cfg, n_qubits, tasks, workers, accept)
    log.info(f"Selesai dalam {time.time() - t0:.0f} detik")