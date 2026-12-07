#!/usr/bin/env python3
"""
run_lih.py -- orchestrator pipeline Pi-QEM / RF-QEM untuk LiH
================================================================================
Satu perintah untuk SEMUA stage (urutan tetap, sama dengan run_h2.py):

  python run_lih.py                      # = --stage all
  python run_lih.py --stage all --workers 4

Stage (dapat dijalankan satu per satu; semuanya dapat dilanjutkan / resumable):

  ham      Hamiltonian LiH tiap R (+ galat reduksi vs 12 qubit)
  diag     FASE 0: apakah noise mengenai semua gerbang? layout native?
  obs      exact variance + observable sets (6 model RF utama berbasis role)
  plan     jumlah baris pool & estimasi waktu (opsi --benchmark mengukur baris/detik)
  data     generate pool training/test
  train    RF per set (+ ablation one-hot)
  mae      MAE level-suku pada test pool
  curve    learning curve (cek saturasi di n_circuits = 2000)
  levelA   error energi pada theta* dan theta acak, semua R, termasuk ZNE   (HASIL UTAMA)
           (dilewati bila levelA.enabled = false; aktifkan sementara: --set levelA.enabled=true)
  levelB   VQE SPSA berpasangan (hanya jika levelB.enabled = true; default LiH: false karena mahal)
  plots    6 grafik (PNG + PDF)
  all      ham, diag, obs, data, train, mae, curve, [levelA], [levelB], plots

Opsi: --config config_lih.yaml  --set ansatz.reps=3 --set data.n_circuits=2000
      --workers N  --force  --dry-run  --benchmark
Config default = config_lih.yaml di folder ini (config lama dengan ~100 set: config_lih_full.yaml).
Jalankan dari dalam folder lih_qem/.
================================================================================
"""
from __future__ import annotations

import argparse
import os
import time

from common import load_config, load_json, make_paths, fingerprint, get_logger, save_json
import datagen, evaluate, hamiltonian, observables, plots, train, vqe_b
from noise import diagnose

log = get_logger("run_lih")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config_lih.yaml")

STAGES = ["diag", "ham", "obs", "plan", "data", "train", "mae", "curve", "levelA", "levelB", "plots"]
ALL_ORDER = ["ham", "diag", "obs", "data", "train", "mae", "curve", "levelA", "levelB", "plots"]


def _level_a_enabled(cfg) -> bool:
    """levelA.enabled (default true bila kunci tidak ada, agar config lama tetap berjalan)."""
    return bool(cfg["levelA"].get("enabled", True))


def _time_table(cfg, paths, sets, problems, est, rate):
    """Perkiraan waktu semua stage dari baris/detik terukur (1 proses). Asumsi: 1 PUB ~ 1 baris data."""
    import math
    import pandas as pd
    w, t = cfg["data"]["workers"], 1.0 / rate
    la, lb = cfg["levelA"], cfg["levelB"]
    rows = [("data (paralel)", est["rows_to_generate"] * t / w)]
    rows.append(("train + mae + curve (perkiraan kasar)", 120.0))
    if _level_a_enabled(cfg):
        T = len(next(iter(problems.values())).labels)
        n_pts = len(problems) + la["n_random_theta"]
        units = n_pts * T * (1 + (4 if la["zne"] else 0))          # noisy 1x; ZNE = faktor 1 (1x) + faktor 3 (~3x)
        rows.append(("levelA (1 proses" + (", termasuk ZNE)" if la["zne"] else ")"), units * t + 60.0))
    else:
        log.info("levelA.enabled = false: Level A tidak dihitung dalam estimasi")
    if lb["enabled"]:
        fl = os.path.join(paths.results, "levelB.csv")
        done = pd.read_csv(fl) if os.path.exists(fl) else pd.DataFrame()
        e = vqe_b.estimate(cfg, problems, sets, vqe_b.pending(cfg, sets, done))
        if e["runs"]:
            waves = math.ceil(e["runs"] / w)
            per_task = e["total_pubs"] / e["runs"]
            rows.append((f"levelB ({e['runs']} tugas, {w} worker, {waves} gelombang; {e['total_pubs']:.3g} PUB)",
                         waves * per_task * t))
    tot = sum(r[1] for r in rows)
    log.info("Perkiraan waktu (dari benchmark %.1f baris/detik/proses):" % rate)
    for name, sec in rows:
        log.info(f"  {name:<78s} {sec / 3600:7.2f} jam")
    log.info(f"  {'TOTAL':<78s} {tot / 3600:7.2f} jam")


def load_sets(paths) -> dict:
    f = os.path.join(paths.results, "observable_sets.json")
    if not os.path.exists(f):
        raise SystemExit("observable_sets.json belum ada: jalankan `--stage obs` dulu.")
    return load_json(f)


def log_history(cfg, stage, elapsed):
    m = cfg["molecule"]
    with open("run_history_lih.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | stage={stage} | fp={fingerprint(cfg)} | "
                f"molecule={m.get('name', 'LiH')}/{m['source']}/{m['active_space']} | "
                f"reps={cfg['ansatz']['reps']} | noise={cfg['noise']['kind']}/{cfg['noise']['backend']} "
                f"transpile={cfg['noise']['transpile']} | n_circuits={cfg['data']['n_circuits']} | "
                f"elapsed={elapsed:.1f}s\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--set", action="append", default=[], help="override, mis. --set data.n_circuits=2000")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = args.config or (DEFAULT_CONFIG if os.path.exists(DEFAULT_CONFIG) else None)
    cfg = load_config(cfg_path, args.set)
    if args.workers:
        cfg["data"]["workers"] = args.workers
    paths = make_paths(cfg)
    save_json(cfg, paths.file("results", "config_used.json"))
    log.info(f"config={cfg_path}  molekul={cfg['molecule'].get('name', 'LiH')}  "
             f"fingerprint={fingerprint(cfg)}  output={paths.root}")

    if args.stage == "all":
        stages = [s for s in ALL_ORDER
                  if (s != "levelB" or cfg["levelB"]["enabled"])
                  and (s != "levelA" or _level_a_enabled(cfg))]
    else:
        stages = [args.stage]
    ref_r = float(cfg["molecule"]["reference_bond_length"])
    problems = None

    def get_problems():
        nonlocal problems
        if problems is None:
            problems = hamiltonian.get_problems(cfg)
        return problems

    t_all = time.time()
    for st in stages:
        t0 = time.time()
        log.info(f"===== STAGE {st} =====")
        if st == "ham":
            problems = hamiltonian.run_stage(cfg, paths)

        elif st == "obs":
            P = get_problems()
            observables.run_stage(cfg, paths, P[ref_r])

        elif st == "diag":
            P = get_problems()
            ref = P[ref_r]
            probes = []
            for w in sorted({observables.weight_of(l) for l in ref.labels}):
                probes += [l for l in ref.labels if observables.weight_of(l) == w][:2]
            diagnose(cfg, ref.n_qubits, probes, paths.file("diagnostics", "noise_coverage.json"))

        elif st in ("plan", "data"):
            P = get_problems(); ref = P[ref_r]
            sets = load_sets(paths)
            lc_sets = (observables.select_sets(sets, cfg["learning_curve"]["sets"])
                       if cfg["learning_curve"]["enabled"] else [])
            plan = datagen.plan_pool(cfg, sets, ref.labels, lc_sets)
            est = datagen.estimate_cost(plan, paths)
            log.info(f"Pool: {est['n_pools']} pool, total {est['rows_total']} baris, "
                     f"perlu digenerate {est['rows_to_generate']} baris")
            if args.benchmark or st == "plan":
                rate = datagen.benchmark(cfg, ref.n_qubits) if args.benchmark else None
                if rate:
                    secs = est["rows_to_generate"] / (rate * cfg["data"]["workers"])
                    log.info(f"Estimasi: ~{secs / 3600:.2f} jam dengan {cfg['data']['workers']} worker "
                             f"(asumsi skala linear)")
                    _time_table(cfg, paths, sets, get_problems(), est, rate)
            if st == "data" and not args.dry_run:
                datagen.generate(cfg, paths, ref.n_qubits, plan)

        elif st == "train":
            sets = load_sets(paths)
            df = train.train_all(cfg, paths, sets, force=args.force)
            cols = [c for c in ("set", "feature_mode", "n_terms", "rows_per_term", "test_r2") if c in df.columns]
            log.info("\n" + df[cols].head(12).to_string(index=False))

        elif st == "mae":
            P = get_problems()
            df = evaluate.term_level_mae(cfg, paths, load_sets(paths), P[ref_r].labels)
            cols = ["set", "feature_mode", "n_terms", "mae_noisy_all", "mae_rf_all", "improvement_all_pct"]
            log.info("\n" + df.sort_values("mae_rf_all")[cols].head(10).to_string(index=False))

        elif st == "curve":
            if not cfg["learning_curve"]["enabled"]:
                log.info("learning_curve.enabled = false; dilewati")
            else:
                P = get_problems()
                train.learning_curve(cfg, paths, load_sets(paths), P[ref_r].labels)
                v = load_json(os.path.join(paths.results, "learning_curve_verdict.json"))
                for k, d in v.items():
                    log.info(f"  {k}: n {d['n_prev']}->{d['n_last']}  perbaikan relatif {d['relative_improvement']:+.1%} "
                             f"(SE {d['se']:.1%}) -> {'PLATEAU' if d['plateau'] else 'MASIH TURUN'}")

        elif st == "levelA":
            if not _level_a_enabled(cfg):
                log.info("levelA.enabled = false; dilewati (aktifkan: --set levelA.enabled=true)")
            else:
                P = get_problems()
                evaluate.level_a(cfg, paths, load_sets(paths), P, ref_r)
                import pandas as pd
                s = pd.read_csv(os.path.join(paths.results, "levelA_summary.csv"))
                log.info("\n" + s[s["point_type"] == "theta_star"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        elif st == "levelB":
            P = get_problems()
            sets = load_sets(paths)
            missing = [r for r in cfg["levelB"]["bond_lengths"] if float(r) not in P]
            if missing:
                raise SystemExit(f"levelB.bond_lengths {missing} tidak ada di molecule.bond_lengths")
            if args.dry_run:
                import pandas as pd
                fl = os.path.join(paths.results, "levelB.csv")
                done = pd.read_csv(fl) if os.path.exists(fl) else pd.DataFrame()
                log.info(f"Estimasi Level B (sisa): {vqe_b.estimate(cfg, P, sets, vqe_b.pending(cfg, sets, done))}")
            else:
                vqe_b.run_level_b(cfg, paths, sets, P)

        elif st == "plots":
            plots.make_all(cfg, paths)

        el = time.time() - t0
        log.info(f"===== {st} selesai ({el:.1f}s) =====")
        log_history(cfg, st, el)

    if len(stages) > 1:
        log.info(f"SEMUA STAGE SELESAI dalam {(time.time() - t_all) / 60:.1f} menit. Hasil: {paths.root}")


if __name__ == "__main__":
    main()