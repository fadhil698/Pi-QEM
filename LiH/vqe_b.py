"""
vqe_b.py -- Level B (pelengkap): VQE penuh dengan SPSA, x0 berpasangan, banyak run
================================================================================
Mengapa hanya pelengkap: SPSA noiseless saja sudah punya median error ~21 mHa (H2,
maxiter 125) dan ~40 mHa (LiH-6q, maxiter 500) dengan sebaran heavy-tailed, sehingga
error VQE-level tercampur dengan kualitas optimizer. Karena itu:
  * x0 dan benih SPSA DIBAGIKAN antar metode dalam satu run (perbandingan berpasangan);
  * metrik = energi eksak (noise-free) di titik akhir theta, bukan nilai objektif noisy;
  * dilaporkan median / IQR dan selisih berpasangan, bukan mean ± std.

PARALEL per set model: satu tugas = (R, run, SATU metode). Setiap set model (dan `noisy`)
berjalan di proses sendiri. x0, benih SPSA, dan benih Aer diturunkan dari
(R, run[, nama metode]), jadi tidak bergantung pada urutan atau jumlah worker. Shot noise
EstimatorV2 bisa saja tidak mengikuti benih Aer (cek dengan test_term_cepat.py).
levelB.csv ditulis setiap kali satu tugas selesai.

File ini dipakai bersama oleh h2_qem/ dan lih_qem/ (untuk LiH ganti run_h2.py dengan run_lih.py).
Dua cara menjalankan:
  1) satu perintah, semua set paralel:
       python run_h2.py --stage levelB --workers 8
  2) satu set per terminal (boleh bersamaan; levelB.csv dilindungi file lock):
       python vqe_b.py --methods noisy                  --workers 2
       python vqe_b.py --methods all                    --workers 2
       python vqe_b.py --methods role:max_variance      --workers 2
       python vqe_b.py --methods role:max_variance_2nd role:min_variance --workers 2
     Jangan memberi metode yang sama ke dua terminal (dihitung dua kali).
     Tambahkan --dry-run untuk melihat sisa pekerjaan tanpa menjalankan.

Pada mode paralel, tiap worker dibatasi 1 thread (OMP/BLAS/Rayon) agar tidak
oversubscription; nilai env var yang sudah Anda set sendiri tidak ditimpa.

Resume per METODE: hanya (R, run, metode) yang belum ada di levelB.csv yang dijalankan.
Baris dengan `maxiter` berbeda dari config dianggap belum ada.

Evaluasi energi: SEMUA observable dikirim dalam 1 PUB (kolom term_eval = "single_pub").
Hasil dari cara lama (1 PUB per suku, tanpa kolom term_eval) tidak boleh dicampur: pindahkan
levelB.csv lama sebelum menjalankan. SPSA qiskit memakai 2·maxiter + ~51 evaluasi.
Angka "total_pubs"/"pubs_per_eval" dari estimate() tetap menghitung expectation value
per suku (agar pemanggil lama tidak berubah), bukan jumlah PUB sebenarnya.

SPSA: qiskit_algorithms.SPSA bila terpasang (seperti pipeline H2); jika tidak, SPSA pengganti
NumPy (hanya untuk selftest; dilabeli di keluaran).

---- v2: objective modes (levelB.modes) ---------------------------------------------------
Nama metode = "<set>" (mode inloop) atau "<set>@<mode>":
  inloop  seperti versi lama: cost SPSA = E_mit(theta) dari RF (+ perbaikan di bawah).
  proj    cost SPSA = E_proj(theta): <P_k>_mit diproyeksikan ke rho fisik (physical_projection.py),
          sehingga cost >= lambda_min(H) (atau >= E_0 sektor bila project_n_particles diisi).
          Optimizer tidak bisa lagi turun di bawah ground state dengan mengeksploitasi bias RF.
  post    SPSA dijalankan pada cost NOISY (benih Aer = benih metode `noisy`, jadi theta akhir
          = theta milik `noisy`); QEM hanya dipakai untuk MENGESTIMASI energi di theta akhir.
Perbaikan untuk semua mode:
  * wrap_theta (default true): theta dibungkus ke [theta_min, theta_max) sebelum masuk fitur RF.
    x0 Level B ~ U(0, 2pi) sedangkan data training ~ U(-pi, pi); tanpa wrap ~setengah parameter
    berada di luar domain training (RF tidak periodik, prediksinya konstan di luar domain).
  * clip (default true): prediksi RF dipotong ke [-1, 1].
Kolom baru: E_mit_final, E_proj_final (energi estimasi di theta akhir, evaluasi segar),
err_mit_mHa / err_proj_mHa (BERTANDA: negatif = di bawah E_0), proj_rms, theta_final.
TERM_EVAL = "single_pub_v2": jangan campur dengan levelB.csv versi lama.
================================================================================
"""
from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import child_rng, child_seed, get_logger
from exact_engine import Objective, hamiltonian_sparse
from noise import build_noisy_evaluator
from observables import select_sets
from physical_projection import PhysicalProjector
from train import load_model, make_features

log = get_logger("vqe_b")

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")
TERM_EVAL = "single_pub_v2"
MODES = ("inloop", "proj", "post")


def split_method(mname: str) -> tuple[str, str]:
    """'all@proj' -> ('all', 'proj'); 'all' -> ('all', 'inloop')."""
    base, _, mode = mname.partition("@")
    mode = mode or "inloop"
    if mode not in MODES:
        raise ValueError(f"mode '{mode}' tidak dikenal (pilihan: {MODES})")
    return base, mode


def wrap_theta(theta, lo: float, hi: float) -> np.ndarray:
    """Ansatz RY periodik 2pi pada nilai ekspektasi -> petakan ke domain training [lo, hi)."""
    return (np.asarray(theta, float) - lo) % (hi - lo) + lo


def term_expectations(ev, labels, theta) -> np.ndarray:
    """Semua <P_k> pada satu theta dalam SATU PUB (circuit disimulasikan sekali)."""
    if not hasattr(ev, "est"):                       # MockNoisy (selftest)
        return ev.term_expectations(labels, theta)
    obs = [ev._obs(l) for l in labels]
    res = ev.est.run([(ev.isa, obs, np.asarray(theta, float))]).result()
    x = np.array(res[0].data.evs, float).ravel()
    if x.shape != (len(labels),):
        raise RuntimeError(f"Jumlah expectation value {x.shape} != jumlah suku {len(labels)}")
    return x


def spsa_fallback(fun, x0, maxiter, rng, c=0.2, alpha=0.602, gamma=0.101, target=2 * np.pi / 10):
    x = np.array(x0, float)
    P = len(x)
    mag = 0.0
    for _ in range(25):
        d = rng.choice([-1.0, 1.0], size=P)
        mag += abs(fun(x + c * d) - fun(x - c * d)) / (2 * c)
    a = target / max(mag / 25, 1e-12)
    for k in range(maxiter):
        eta, eps = a / (k + 1) ** alpha, c / (k + 1) ** gamma
        d = rng.choice([-1.0, 1.0], size=P)
        x = x - eta * (fun(x + eps * d) - fun(x - eps * d)) / (2 * eps) * d
    return x


def run_spsa(fun, x0, maxiter, seed):
    try:
        from qiskit_algorithms.optimizers import SPSA
        from qiskit_algorithms.utils import algorithm_globals
        algorithm_globals.random_seed = seed % (2 ** 31 - 1)
        return SPSA(maxiter=maxiter).minimize(fun, x0=x0).x, "qiskit_algorithms.SPSA"
    except ImportError:
        return spsa_fallback(fun, x0, maxiter, np.random.default_rng(seed)), "numpy-fallback"


# ----------------------------------------------------------------------------
# Worker: satu tugas = (R, run, satu metode)
# ----------------------------------------------------------------------------
_B: dict = {}


def _init(cfg, paths_root, sets, probs):
    _B.clear()
    _B.update(cfg=cfg, root=paths_root, sets=sets, probs=probs, models={})


def _model(name: str, mode: str):
    """Model RF di-load sekali per worker."""
    if (name, mode) not in _B["models"]:
        from common import Paths
        _B["models"][(name, mode)] = load_model(Paths(_B["root"]), name, mode)
    return _B["models"][(name, mode)]


def _task(args) -> dict:
    r, run, mname = args
    cfg, p = _B["cfg"], _B["probs"][r]
    a, lb = cfg["ansatz"], cfg["levelB"]
    n = p.n_qubits
    P = n * (a["reps"] + 1)
    labels, c, const = p.labels, p.coeffs, p.const
    Hs = hamiltonian_sparse(labels + ["I" * n], list(c) + [p.identity], n)
    obj = Objective(Hs, n, a["reps"], a["entanglement_blocks"])
    x0 = child_rng(cfg["seed"], "levelB", "x0", r, run).uniform(0, 2 * np.pi, P)
    spsa_seed = child_seed(cfg["seed"], "levelB", "spsa", r, run)     # sama antar metode
    fmode = cfg["train"]["feature_modes"][0]
    base, omode = split_method(mname)
    rf = None if base == "noisy" else _model(base, fmode)
    # mode post: trajektori SPSA identik dengan `noisy` (benih Aer sama) -> selisih murni dari QEM
    aer_key = "noisy" if omode == "post" else mname
    ev = build_noisy_evaluator(cfg, n, seed_sim=child_seed(cfg["seed"], "levelB", "aer", r, run, aer_key))
    proj = PhysicalProjector(labels, n, lb.get("project_n_particles"))
    do_wrap, do_clip = lb.get("wrap_theta", True), lb.get("clip", True)
    last = {}

    def mitigate(x, theta):
        if rf is None:
            return x
        th_f = wrap_theta(theta, a["theta_min"], a["theta_max"]) if do_wrap else np.asarray(theta, float)
        X = make_features(x, np.tile(th_f, (len(labels), 1)), labels, fmode)[list(rf.feature_names_in_)]
        y = rf.predict(X)
        return np.clip(y, -1.0, 1.0) if do_clip else y

    def cost(theta):
        x = term_expectations(ev, labels, theta)
        if omode != "post":
            x = mitigate(x, theta)
        e = proj.energy(x, c, const)[0] if omode == "proj" else float(const + np.dot(c, x))
        last["n"] = last.get("n", 0) + 1
        last["obj"] = e
        return e

    th, impl = run_spsa(cost, x0, lb["maxiter"], spsa_seed)
    e_el = obj.energy(th)                                             # noise-free di titik akhir
    E_exact = p.E_el_sector + p.shift
    # estimasi energi di theta akhir (evaluasi segar): mitigated mentah dan hasil proyeksi fisik
    xm = mitigate(term_expectations(ev, labels, th), th)
    E_mit = float(const + np.dot(c, xm))
    E_proj, _, rms = proj.energy(xm, c, const)
    return dict(R=r, run=run, method=mname, E_final_ideal=e_el + p.shift,
                err_vs_exact_mHa=(e_el - p.E_el_sector) * 1e3, obj_final=last.get("obj"),
                E_mit_final=E_mit, E_proj_final=E_proj,
                err_mit_mHa=(E_mit - E_exact) * 1e3, err_proj_mHa=(E_proj - E_exact) * 1e3,
                proj_rms=rms, theta_final=" ".join(f"{t:.6f}" for t in th),
                nfev=last.get("n"), optimizer=impl, maxiter=lb["maxiter"], term_eval=TERM_EVAL)


# ----------------------------------------------------------------------------
# Rencana kerja (resume per metode)
# ----------------------------------------------------------------------------
def methods_wanted(cfg: dict, sets: dict) -> list:
    lb = cfg["levelB"]
    modes = lb.get("modes", ["inloop"])
    for m in modes:
        split_method(f"x@{m}")                                        # validasi nama mode
    names = select_sets(sets, lb["sets"])
    return ([("noisy")] if lb["include_noisy"] else []) + \
        [s if m == "inloop" else f"{s}@{m}" for m in modes for s in names]


def resolve_methods(sets: dict, selectors: list) -> list:
    """'noisy', nama set, 'role:...', atau 'kind:...' (boleh + '@mode') -> daftar nama metode."""
    out = []
    for s in selectors:
        sel, _, mode = s.partition("@")
        found = ["noisy"] if sel == "noisy" else select_sets(sets, [sel])
        if not found:
            raise SystemExit(f"Selector '{s}' tidak cocok dengan set mana pun di observable_sets.json")
        if mode and mode != "inloop":
            split_method(f"x@{mode}")
            found = [f for f in found if f == "noisy"] + [f"{f}@{mode}" for f in found if f != "noisy"]
        out += found
    return list(dict.fromkeys(out))


def pending(cfg: dict, sets: dict, done: pd.DataFrame, only: list | None = None) -> list:
    """[(R, run, [metode yang belum ada])]; `done` = isi levelB.csv (boleh kosong).
    only: batasi ke metode tertentu (None = semua metode dari config)."""
    lb = cfg["levelB"]
    wanted = methods_wanted(cfg, sets) if only is None else only
    have: dict = {}
    if len(done):
        ok = done if "maxiter" not in done.columns else done[done["maxiter"] == lb["maxiter"]]
        if len(ok) and ("term_eval" not in ok.columns or (ok["term_eval"] != TERM_EVAL).any()):
            raise SystemExit("levelB.csv berisi hasil versi lama (term_eval != single_pub_v2: tanpa "
                             "wrap theta/clip/proyeksi). Pindahkan/rename levelB.csv dan "
                             "levelB_summary.csv, lalu jalankan ulang SEMUA metode.")
        for r, k, m in zip(ok["R"].round(3), ok["run"], ok["method"]):
            have.setdefault((float(r), int(k)), set()).add(m)
    out = []
    for r in lb["bond_lengths"]:
        for k in range(lb["n_runs"]):
            miss = [m for m in wanted if m not in have.get((round(float(r), 3), k), set())]
            if miss:
                out.append((float(r), k, miss))
    return out


def estimate(cfg: dict, problems: dict, sets: dict, pend: list | None = None) -> dict:
    """Biaya sisa pekerjaan. pend=None -> seluruh rencana (tanpa hasil lama)."""
    lb = cfg["levelB"]
    if pend is None:
        pend = pending(cfg, sets, pd.DataFrame())
    evals = 2 * lb["maxiter"] + 51
    total = sum(len(miss) * evals * len(problems[r].labels) for r, _, miss in pend)
    T = len(problems[float(lb["bond_lengths"][0])].labels)
    return dict(methods=len(methods_wanted(cfg, sets)), evals_per_method_run=evals, pubs_per_eval=T,
                total_pubs=total, runs=len(pend), method_runs=sum(len(m) for _, _, m in pend))


# ----------------------------------------------------------------------------
# Penyimpanan aman untuk banyak proses
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def _locked(path: str):
    """Exclusive lock antar proses (Linux/WSL/macOS: fcntl; Windows: msvcrt)."""
    with open(path + ".lock", "a+") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def _read(out: str) -> pd.DataFrame:
    return pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()


def _append(out: str, row: dict, paths) -> None:
    """Baca ulang -> tambah -> tulis atomik, di bawah lock (baris dari proses lain tidak tertimpa)."""
    with _locked(out):
        df = pd.concat([_read(out), pd.DataFrame([row])], ignore_index=True)
        keys = [k for k in ("R", "run", "method", "maxiter") if k in df.columns]
        df = df.drop_duplicates(subset=keys, keep="last").sort_values(["R", "run"], kind="stable")
        tmp = f"{out}.{os.getpid()}.tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, out)
        summarize_level_b(df, paths)


@contextlib.contextmanager
def _single_thread_env():
    """Env var diwarisi worker 'spawn'; dipulihkan setelah pool selesai."""
    old = {v: os.environ.get(v) for v in THREAD_VARS}
    for v in THREAD_VARS:
        os.environ.setdefault(v, "1")
    try:
        yield
    finally:
        for v, val in old.items():
            if val is None:
                os.environ.pop(v, None)


def run_level_b(cfg: dict, paths, sets: dict, problems: dict, workers: int | None = None,
                only: list | None = None) -> pd.DataFrame:
    out = os.path.join(paths.results, "levelB.csv")
    with _locked(out):
        done = _read(out)
    pend = pending(cfg, sets, done, only)
    est = estimate(cfg, problems, sets, pend)
    # satu tugas per metode; urutan (R, run) lalu metode agar pasangan cepat lengkap
    tasks = [(r, k, m) for r, k, miss in pend for m in miss]
    workers = workers or cfg["data"]["workers"]
    n_proc = max(1, min(workers, len(tasks)))
    log.info(f"Level B: {len(tasks)} tugas (R,run,metode) tersisa, {n_proc} worker paralel; "
             f"estimasi {est['method_runs'] * est['evals_per_method_run']:.3g} PUB "
             f"({est['total_pubs']:.3g} expectation value)")

    failed = []

    def finish(i, t, row):
        _append(out, row, paths)
        log.info(f"  [{i}/{len(tasks)}] selesai R={t[0]} run={t[1]} metode={t[2]} "
                 f"err={row['err_vs_exact_mHa']:.2f} mHa")

    if not tasks:
        log.info("Level B: semua metode yang diminta sudah ada di levelB.csv.")
    elif n_proc == 1:
        _init(cfg, paths.root, sets, problems)
        for i, t in enumerate(tasks, 1):
            finish(i, t, _task(t))
    else:
        with _single_thread_env(), ProcessPoolExecutor(
                max_workers=n_proc, mp_context=mp.get_context("spawn"),
                initializer=_init, initargs=(cfg, paths.root, sets, problems)) as ex:
            futures = {ex.submit(_task, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):     # simpan begitu selesai
                t = futures[fut]
                try:
                    row = fut.result()
                except Exception as e:                             # tugas lain tetap dilanjutkan
                    failed.append(t)
                    log.error(f"  GAGAL R={t[0]} run={t[1]} metode={t[2]}: {type(e).__name__}: {e}")
                    continue
                finish(i, t, row)

    with _locked(out):
        df = _read(out)
        if len(df):
            summarize_level_b(df, paths)
    if failed:
        raise RuntimeError(f"Level B: {len(failed)} tugas gagal (lihat log); jalankan ulang untuk melanjutkan.")
    return df


def summarize_level_b(df: pd.DataFrame, paths) -> pd.DataFrame:
    # hasil dengan maxiter berbeda diringkas terpisah (tidak dicampur / dipasangkan)
    if "maxiter" in df.columns and df["maxiter"].nunique() > 1:
        s = pd.concat([_summary(g).assign(maxiter=it) for it, g in df.groupby("maxiter")], ignore_index=True)
    else:
        s = _summary(df)
    s.to_csv(os.path.join(paths.results, "levelB_summary.csv"), index=False)
    return s


def _summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, m), g in df.groupby(["R", "method"]):
        q1, med, q3 = np.percentile(g["err_vs_exact_mHa"], [25, 50, 75])
        row = dict(R=r, method=m, n_runs=len(g), median_mHa=med, q1_mHa=q1, q3_mHa=q3,
                   min_mHa=g["err_vs_exact_mHa"].min(), max_mHa=g["err_vs_exact_mHa"].max())
        # kualitas ESTIMASI energi (yang sebenarnya diperbaiki QEM), bukan hanya kualitas theta
        for col in ("err_mit_mHa", "err_proj_mHa"):
            if col in g.columns:
                row[f"med_abs_{col}"] = float(g[col].abs().median())
                row[f"frac_below_E0_{col}"] = float((g[col] < 0).mean())
        rows.append(row)
    s = pd.DataFrame(rows)
    # selisih berpasangan terhadap 'noisy' (x0 & benih SPSA sama)
    if "noisy" in set(df["method"]):
        base = df[df["method"] == "noisy"].set_index(["R", "run"])["err_vs_exact_mHa"]
        pr = []
        for (r, m), g in df[df["method"] != "noisy"].groupby(["R", "method"]):
            d = g.set_index(["R", "run"])["err_vs_exact_mHa"] - base
            d = d.dropna()
            pr.append(dict(R=r, method=m, paired_median_diff_mHa=float(d.median()),
                           frac_better=float((d < 0).mean()), n_pairs=len(d)))
        if pr:                          # kosong bila baru 'noisy' yang selesai
            s = s.merge(pd.DataFrame(pr), on=["R", "method"], how="left")
    return s


# ----------------------------------------------------------------------------
# CLI: jalankan set tertentu saja (satu terminal per set)
# ----------------------------------------------------------------------------
def main(argv=None):
    import argparse

    import hamiltonian
    from common import fingerprint, load_config, load_json, make_paths

    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Level B per set model")
    # file yang sama dipakai lih_qem/ dan h2_qem/: pilih config yang ada di folder ini
    found = [os.path.join(here, c) for c in ("config_lih.yaml", "config_h2.yaml")]
    default = next((c for c in found if os.path.exists(c)), None)
    ap.add_argument("--config", default=default, required=default is None)
    ap.add_argument("--set", action="append", default=[], help="override config, mis. --set levelB.n_runs=5")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="noisy, all, role:<nama>, atau nama set (default: semua dari levelB.sets)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    paths = make_paths(cfg)
    f = os.path.join(paths.results, "observable_sets.json")
    if not os.path.exists(f):
        raise SystemExit("observable_sets.json belum ada: jalankan `run_h2.py --stage obs` (atau run_lih.py) dulu.")
    sets = load_json(f)
    only = resolve_methods(sets, args.methods) if args.methods else None
    log.info(f"fingerprint={fingerprint(cfg)}  output={paths.root}  "
             f"metode={only or methods_wanted(cfg, sets)}")
    problems = hamiltonian.get_problems(cfg)
    if args.dry_run:
        done = _read(os.path.join(paths.results, "levelB.csv"))
        log.info(f"Estimasi Level B (sisa): "
                 f"{estimate(cfg, problems, sets, pending(cfg, sets, done, only))}")
        return
    run_level_b(cfg, paths, sets, problems, workers=args.workers, only=only)


if __name__ == "__main__":
    main()