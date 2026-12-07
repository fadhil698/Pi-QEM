#!/usr/bin/env python3
"""
run_levelB_fresh.py -- Level B SEGAR: semua method dijalankan bersamaan di out_lih_v3, seed baru
================================================================================
Satu run (x0, benih SPSA, benih Aer sama untuk semua method dalam run yang sama) berisi:
  noisy, all (2.000 circuits), all_n23400 (23.400 circuits),
  max variance (single__IIIIIZ), min variance (single__YZYYZY)      -> 5 method (tanpa min variance global)

Seed Level B terpisah dari seed global:  levelB.seed  (default di sini 20261118).
seed global TIDAK diubah, karena ia masuk fingerprint (folder fp_*) dan akan memutus pool/model.

Paralelisme per (R, run, method) lewat vqe_b_split.py (vqe_b.py TIDAK diubah):
5 method x n_runs tugas dibagi ke --workers proses (default 8).

Yang dilakukan (urut):
  1. siapkan out_lih_v3/fp_*: gabungkan observable_sets.json (backup), salin model yang belum ada
  2. pindahkan levelB.csv lama di out_lih_v3 -> levelB_seed170.csv (tidak dihapus), KECUALI
     levelB.csv itu berasal dari seed yang sama (kolom seed) -> dilanjutkan (resume)
  3. jalankan run_lih.py --stage levelB dengan run_level_b diganti vqe_b_split.run_level_b
  4. gambar bar plot (plot_levelB_compare.py) ke out_lih_v3/fp_*/figures

Pemakaian (dari folder lih_qem/):
  python run_levelB_fresh.py --dry-run               # cek estimasi PUB, tanpa menjalankan
  python run_levelB_fresh.py                         # 4 run, 8 worker, maxiter 500, R = 1.6
  python run_levelB_fresh.py --n-runs 8
  python run_levelB_fresh.py --stages setup,levelB,plot   # aman diulang: hasil seed yang sama dilanjutkan
  python run_levelB_fresh.py --methods all,all_n23400,single__IIIIIZ,single__YZYYZY,single__IIIYIY   # tambah min global
================================================================================
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

# satu thread per proses: 8 worker tidak berebut core (harus diset sebelum Aer/numpy dimuat)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

DEFAULT_METHODS = ["all", "all_n23400", "single__IIIIIZ", "single__YZYYZY"]
STAGES = ["setup", "levelB", "plot"]


# ----------------------------------------------------------------------------
# setup folder v3
# ----------------------------------------------------------------------------
def _json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def stage_setup(root, fp, mode, methods, src_dirs):
    res = os.path.join(root, "results")
    os.makedirs(res, exist_ok=True)
    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    sets = _json(os.path.join(res, "observable_sets.json")) or {}
    need = [m for m in methods if m not in sets]
    changed = False
    for m in need:
        for d in src_dirs:
            ss = _json(os.path.join(d, fp, "results", "observable_sets.json"))
            if ss and m in ss:
                sets[m] = ss[m]
                changed = True
                print(f"  set '{m}' diambil dari {d}")
                break
        else:
            sys.exit(f"set '{m}' tidak ditemukan di {src_dirs}")
    if changed:
        f = os.path.join(res, "observable_sets.json")
        if os.path.exists(f):
            shutil.copy(f, f.replace(".json", f".backup_{time.strftime('%Y%m%d_%H%M%S')}.json"))
        json.dump(sets, open(f, "w"), indent=2)
        print("  observable_sets.json diperbarui (all_n23400 tetap urutan pertama)")
    for m in methods:
        dst = os.path.join(root, "models", f"{m}__{mode}.joblib")
        if os.path.exists(dst):
            continue
        for d in src_dirs:
            src = os.path.join(d, fp, "models", f"{m}__{mode}.joblib")
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"  model {m}__{mode}.joblib disalin dari {d}")
                break
        else:
            sys.exit(f"model {m}__{mode}.joblib tidak ada di {root}/models maupun {src_dirs}. "
                     "Jalankan stage train untuk set itu atau tambahkan folder sumber lewat --src.")


def archive_old_levelB(root, tag, seed):
    res = os.path.join(root, "results")
    f = os.path.join(res, "levelB.csv")
    if os.path.exists(f):
        import pandas as pd
        d = pd.read_csv(f)
        if "seed" in d.columns and len(d) and (d["seed"] == seed).all():
            print(f"  levelB.csv berasal dari seed {seed} ({len(d)} baris): DILANJUTKAN (resume)")
            return
    for base in ("levelB", "levelB_summary"):
        f = os.path.join(res, f"{base}.csv")
        if os.path.exists(f):
            dst = os.path.join(res, f"{base}_{tag}.csv")
            if os.path.exists(dst):
                dst = os.path.join(res, f"{base}_{tag}_{time.strftime('%H%M%S')}.csv")
            shutil.move(f, dst)
            print(f"  {os.path.basename(f)} lama dipindah -> {os.path.basename(dst)}")


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_lih.yaml")
    ap.add_argument("--out-dir", default="out_lih_v3")
    ap.add_argument("--src", nargs="+", default=["out_lih_v2", "out_lih", "."],
                    help="folder sumber (berisi fp_*/models dan fp_*/results/observable_sets.json)")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="daftar set dipisah koma; noisy otomatis ikut")
    ap.add_argument("--seed", type=int, default=20261118, help="seed Level B (x0, SPSA, Aer)")
    ap.add_argument("--n-runs", type=int, default=4)
    ap.add_argument("--maxiter", type=int, default=500)
    ap.add_argument("--R", type=float, default=1.6)
    ap.add_argument("--workers", type=int, default=8, help="jumlah proses paralel (default 8)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        sys.exit(f"stage tidak dikenal {bad}; pilihan {STAGES}")
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]

    from common import fingerprint, load_config
    cfg = load_config(a.config, [f"output_dir={a.out_dir}"])
    fp = "fp_" + fingerprint(cfg)
    root = os.path.join(a.out_dir, fp)
    mode = cfg["train"]["feature_modes"][0]
    print(f"fingerprint = {fp}   output = {root}   seed Level B = {a.seed}")
    print(f"methods: noisy + {methods}   n_runs = {a.n_runs}   maxiter = {a.maxiter}   R = {a.R}")

    if "setup" in stages:
        print("setup:")
        stage_setup(root, fp, mode, methods, a.src)
        if not a.dry_run and "levelB" in stages:
            archive_old_levelB(root, "seed170", a.seed)

    if "levelB" in stages:
        import run_lih
        import vqe_b
        import vqe_b_split
        vqe_b.run_level_b = vqe_b_split.run_level_b      # paralel per (R, run, method); vqe_b.py tidak diubah
        argv2 = ["--config", a.config, "--stage", "levelB",
                 "--set", f"output_dir={a.out_dir}",
                 "--set", "levelB.sets=" + json.dumps(methods),
                 "--set", "levelB.include_noisy=true",
                 "--set", f"levelB.bond_lengths=[{a.R}]",
                 "--set", f"levelB.n_runs={a.n_runs}",
                 "--set", f"levelB.maxiter={a.maxiter}",
                 "--set", f"levelB.seed={a.seed}",
                 "--workers", str(a.workers)]
        if a.dry_run:
            argv2.append("--dry-run")
        print("\n>>> run_lih.py " + " ".join(argv2))
        run_lih.main(argv2)
        if a.dry_run:
            print("\n(dry-run) tidak ada simulasi dijalankan.")
            return

    if "plot" in stages and not a.dry_run:
        import plot_levelB_compare
        csv = os.path.join(root, "results", "levelB.csv")
        if not os.path.exists(csv):
            sys.exit(f"{csv} belum ada")
        plot_levelB_compare.main(["--csv", csv, "--out", os.path.join(root, "figures", "levelB_fresh"),
                                  "--R", str(a.R)])


if __name__ == "__main__":
    main()