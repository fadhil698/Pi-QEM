#!/usr/bin/env python3
"""
run_all_budget.py -- RF-QEM (all) dengan n_circuits besar -> Level A, output di folder baru
================================================================================
Satu file, langsung dijalankan dari folder lih_qem/ (di sebelah run_lih.py):

    python run_all_budget.py                  # setup -> plan -> data -> train -> levelA -> tabel perbandingan
    python run_all_budget.py --dry-run        # hanya setup + plan (jumlah baris baru), tanpa simulasi
    python run_all_budget.py --workers 8      # jumlah proses paralel untuk stage data
    python run_all_budget.py --stages train,levelA,compare      # ulangi sebagian saja

Default: n_circuits = 23400 (117 suku x 200 baris/suku), output_dir = out_lih_v3, config = config_lih.yaml.

Yang dilakukan (folder sumber TIDAK diubah):
  setup    out_lih_v3/fp_<fp>/results/observable_sets.json hanya berisi satu set `all_n23400`
           (salinan set `all`); pool/ disalin dari folder sumber (hanya berkas yang belum ada, jadi
           pool yang sudah diperpanjang tidak tertimpa saat dijalankan ulang); theta_star.json dan
           levelA_terms.npz disalin agar Level A memakai theta dan ekspektasi noisy yang sama
           dengan run lama (tanpa simulasi Aer baru untuk noisy).
  plan     jumlah baris pool yang masih harus digenerate
  data     perpanjang pool sampai 200 baris/suku (resume-able; baris lama tidak berubah)
  train    RF `all_n23400` (onehot) + ablation (none)
  mae      MAE level-suku pada test pool (murah)
  levelA   error energi pada theta* dan theta acak
  compare  tabel error di theta* : noisy vs all (2000) vs all_n23400, dalam mHa
  plot     plot_all_budget.py -> figures/fig7a/7b/7c + tabel CSV di out_lih_v3/fp_<fp>/ (opsi --with-piqem)

JANGAN menjalankan `run_lih.py --stage obs` di out_lih_v3 (menimpa observable_sets.json hasil setup).
================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                      # import flat + path relatif (hamiltonians/, out_*/) seperti run_lih.py
sys.path.insert(0, HERE)

ALL_STAGES = ["setup", "plan", "data", "train", "mae", "levelA", "compare", "plot"]


def overrides(a) -> list:
    """Argumen CLI run_lih.py; identik untuk semua stage supaya fingerprint dan jalur konsisten."""
    ov = ["--config", a.config,
          "--set", f"output_dir={a.out_dir}",
          "--set", f"data.n_circuits={a.n_circuits}",
          "--set", "train.ablation.sets=" + json.dumps([a.name]),
          "--set", "learning_curve.enabled=false"]
    if a.workers:
        ov += ["--workers", str(a.workers)]
    return ov


def n_files(path: str) -> int:
    return sum(len(fs) for _, _, fs in os.walk(path)) if os.path.isdir(path) else 0


def pick_source(a, fp: str) -> str:
    """Folder fp_<fp> sumber dengan pool training paling lengkap (out_lih, out_lih_v2, atau --src)."""
    cands = [a.src] if a.src else ["out_lih", "out_lih_v2"]
    best, best_n = None, -1
    for c in cands:
        d = os.path.join(c, f"fp_{fp}")
        n = n_files(os.path.join(d, "pool", "train")) if os.path.exists(os.path.join(d, "results", "observable_sets.json")) else -1
        print(f"  kandidat sumber {d}: {n if n >= 0 else 'tidak ada observable_sets.json'} berkas pool/train")
        if n > best_n:
            best, best_n = d, n
    if best is None or best_n < 0:
        sys.exit(f"Tidak ada folder sumber fp_{fp} yang valid di {cands}. Pakai --src <out_dir>.")
    return best


def copy_missing(src_dir: str, dst_dir: str) -> int:
    """Salin berkas yang belum ada di tujuan (tidak menimpa pool yang sudah diperpanjang)."""
    n = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        os.makedirs(os.path.join(dst_dir, rel), exist_ok=True)
        for f in files:
            d = os.path.join(dst_dir, rel, f)
            if not os.path.exists(d):
                shutil.copy2(os.path.join(root, f), d)
                n += 1
    return n


def stage_setup(a, fp: str) -> str:
    src = pick_source(a, fp)
    dst = os.path.join(a.out_dir, f"fp_{fp}")
    if os.path.abspath(src) == os.path.abspath(dst):
        sys.exit("Folder sumber dan tujuan sama; ganti --out-dir.")
    print(f"setup: {src}  ->  {dst}")
    res = os.path.join(dst, "results")
    os.makedirs(res, exist_ok=True)

    f_dst = os.path.join(res, "observable_sets.json")
    if os.path.exists(f_dst):
        with open(f_dst) as f:
            have = list(json.load(f))
        if have != [a.name]:
            sys.exit(f"{f_dst} berisi {have}, bukan [{a.name!r}]. Hapus/ganti --out-dir agar tidak tercampur.")
        print(f"  observable_sets.json sudah ada ({a.name}); dilewati")
    else:
        with open(os.path.join(src, "results", "observable_sets.json")) as f:
            sets = json.load(f)
        if "all" not in sets:
            sys.exit("Set 'all' tidak ada di observable_sets.json sumber.")
        with open(f_dst, "w") as f:
            json.dump({a.name: dict(sets["all"], name=a.name)}, f, indent=2)
        print(f"  ditulis observable_sets.json: 1 set ({a.name}, {len(sets['all']['terms'])} suku)")

    if os.path.isdir(os.path.join(src, "pool")):
        print(f"  pool/: {copy_missing(os.path.join(src, 'pool'), os.path.join(dst, 'pool'))} berkas disalin")
    for fn in ("theta_star.json", "levelA_terms.npz"):
        s, d = os.path.join(src, "results", fn), os.path.join(res, fn)
        if os.path.exists(s) and not os.path.exists(d):
            shutil.copy2(s, d)
            print(f"  results/{fn} disalin")

    with open(os.path.join(res, "source_dir.txt"), "w") as f:      # dibaca stage compare/plot dan plot_all_budget.py
        f.write(src)
    with open(f_dst) as f:
        terms = json.load(f)[a.name]["terms"]
    have_train = sum(os.path.exists(os.path.join(dst, "pool", "train", t + ".npz")) for t in terms)
    print(f"  pool training tersedia untuk {have_train}/{len(terms)} suku "
          f"(sisanya digenerate dari nol oleh stage data -> lebih lama)")
    if a.n_circuits % len(terms):
        print(f"  [warn] n_circuits={a.n_circuits} bukan kelipatan {len(terms)}: jatah per suku tidak merata")
    return src


def run_lih(stage: str, a, extra=()):
    import run_lih
    argv = overrides(a) + ["--stage", stage] + list(extra)
    print(f"\n>>> run_lih.py {' '.join(argv)}")
    try:
        run_lih.main(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            sys.exit(f"Stage {stage} berhenti: {e.code}")


def stage_compare(a, fp: str, src: str):
    import pandas as pd
    f_new = os.path.join(a.out_dir, f"fp_{fp}", "results", "levelA.csv")
    f_old = os.path.join(src, "results", "levelA.csv")
    if not (os.path.exists(f_new) and os.path.exists(f_old)):
        print(f"[compare] berkas tidak lengkap: {f_new} / {f_old}")
        return
    old, new = pd.read_csv(f_old), pd.read_csv(f_new)
    d = pd.concat([old[old["model"].isin(["noisy", "all__onehot"])],
                   new[new["model"].str.startswith(a.name)]])
    for pt, title in (("theta_star", "di theta* (daerah tempat SPSA berakhir)"), ("random", "di theta acak (median 20 titik)")):
        g = d[d["point_type"] == pt].assign(err_mHa=lambda x: x["err_mit"] * 1e3)
        t = g.pivot_table(index="R", columns="model", values="err_mHa", aggfunc="median")
        print(f"\n|E - E_ideal(theta)| {title}, mHa:\n{t.round(1).to_string()}")
    g = d[d["point_type"] == "theta_star"].assign(err_mHa=lambda x: x["err_mit"] * 1e3)
    t = g.pivot_table(index="R", columns="model", values="err_mHa", aggfunc="median")
    col = f"{a.name}__onehot"
    if col in t.columns and "noisy" in t.columns:
        ok = (t[col] < t["noisy"])
        print(f"\nGate: {col} < noisy di theta* untuk R = {[r for r in t.index[ok]]} ; "
              f"gagal untuk R = {[r for r in t.index[~ok]]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_lih.yaml")
    ap.add_argument("--out-dir", default="out_lih_v3")
    ap.add_argument("--n-circuits", type=int, default=23400)
    ap.add_argument("--name", default="all_n23400", help="nama set/model baru")
    ap.add_argument("--src", default=None, help="output_dir sumber (default: pilih otomatis dari out_lih / out_lih_v2)")
    ap.add_argument("--workers", type=int, default=None, help="proses paralel stage data (default: dari config)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help=f"dipisah koma dari {ALL_STAGES}")
    ap.add_argument("--benchmark", action="store_true", help="plan + ukur baris/detik (butuh Aer)")
    ap.add_argument("--with-piqem", action="store_true", help="plot: tambah Pi-QEM max/min-variance single dari folder sumber")
    ap.add_argument("--dry-run", action="store_true", help="hanya setup + plan")
    a = ap.parse_args(argv)

    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in ALL_STAGES]
    if bad:
        sys.exit(f"Stage tidak dikenal: {bad}; pilih dari {ALL_STAGES}")
    if a.dry_run:
        stages = [s for s in stages if s in ("setup", "plan")]

    from common import fingerprint, load_config
    cfg = load_config(a.config, ["output_dir=" + a.out_dir, f"data.n_circuits={a.n_circuits}"])
    fp = fingerprint(cfg)
    print(f"fingerprint = {fp}   output = {a.out_dir}/fp_{fp}   n_circuits = {a.n_circuits}")

    src = None
    if "setup" not in stages:                                       # pakai sumber yang dicatat saat setup
        rec = os.path.join(a.out_dir, f"fp_{fp}", "results", "source_dir.txt")
        src = open(rec).read().strip() if os.path.exists(rec) else pick_source(a, fp)
    for st in stages:
        if st == "setup":
            src = stage_setup(a, fp)
        elif st == "plan":
            run_lih("plan", a, ["--benchmark"] if a.benchmark else [])
        elif st in ("data", "train", "mae", "levelA"):
            run_lih(st, a)
        elif st == "compare":
            stage_compare(a, fp, src)
        elif st == "plot":
            import plot_all_budget
            plot_all_budget.main(["--root", os.path.join(a.out_dir, f"fp_{fp}"), "--main", src]
                                 + (["--with-piqem"] if a.with_piqem else []))
    print("\nSelesai." if not a.dry_run else "\n(dry-run) setup + plan selesai; tidak ada simulasi dijalankan.")


if __name__ == "__main__":
    main()