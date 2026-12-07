#!/usr/bin/env python3
"""
selftest_h2.py -- uji alur end-to-end H2 TANPA qiskit/Aer/PySCF
================================================================================
Menguji: builder H2 analitik (terhadap nilai referensi STO-3G), mesin Pauli/ansatz, exact
variance (IIIZ tertinggi seperti Fig. 8), generator observable-set, round-robin + resume pool,
dan orchestrator run_h2.py lewat `--stage all` pada grid R = [0.5, 0.735, 1.5, 3.0]
(ham, diag, obs, data, train, mae, curve, levelA, levelB, plots).

Noise = MOCK (sintetis). Selftest membuktikan alur dan pembukuan benar, BUKAN bahwa noise
IBM/Aer bekerja. Bagian Aer diuji lewat `python run_h2.py --stage diag` di mesin Anda.

Jalankan:  python selftest_h2.py
================================================================================
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np

CFG_TXT = """
seed: 7
output_dir: {out}
molecule: {{name: H2, source: {source}, active_space: 4q, reference_bond_length: {ref}, bond_lengths: {rs}, cache_dir: {out}/ham, full_space_check: false}}
ansatz: {{reps: {reps}, theta_min: -5.0, theta_max: 5.0}}
noise: {{kind: mock, mock_strength: 0.15}}
variance: {{M: 3000, n_boot: 40, batch: 500}}
observables: {{single_per_weight: 2, wdual_per_weight: 2, wtriple_per_weight: 2, random_pairs: 2, random_triples: 2}}
data: {{n_circuits: {n}, n_test_per_term: 20, chunk: 20, workers: 1, precision: 0.01, ideal_mode: exact}}
train: {{n_estimators: 30}}
learning_curve: {{enabled: true, sizes: [{n4}, {n2}, {n}], max_size: {n}, n_repeats: 2}}
levelA: {{n_random_theta: 6, restarts: 8}}
levelB: {{enabled: true, bond_lengths: [{ref}], sets: [all], n_runs: 2, maxiter: 12}}
"""


def ok(msg):
    print(f"[ok] {msg}")


def test_engine():
    from exact_engine import IdealExact, ansatz_states, pauli_expectations
    rng = np.random.default_rng(0)
    ev = IdealExact(4, 2)
    th = rng.uniform(-5, 5, (30, 12))
    labs = rng.choice(["IIIZ", "ZZII", "XXXX", "YYXX", "IZIZ"], 30)
    got = ev.pair_expectations(labs, th)
    Psi = ansatz_states(th, 4, 2)
    ref = np.array([pauli_expectations(Psi[i:i + 1], [labs[i]])[0, 0] for i in range(30)])
    assert np.allclose(got, ref)
    ok("IdealExact.pair_expectations == pauli_expectations baris-per-baris")


def test_problem():
    from hamiltonian import (Problem, h2_analytic_problem, h2_builtin_problem, h2_mo_integrals)
    p = h2_builtin_problem()
    assert abs(p.E_exact - (-1.13729)) < 1e-4, p.E_exact
    assert len(p.labels) == 14
    ok(f"H2 builtin: E_exact = {p.E_exact:.6f} Ha (FCI -1.13729), 14 suku non-identitas")

    # builder analitik vs nilai referensi STO-3G (FCI)
    refs = {0.5: -1.05515979, 0.735: -1.13730604, 6.0: 2 * -0.46658185}
    for r, e in refs.items():
        q = h2_analytic_problem(r)
        assert abs(q.E_exact - e) < 2e-6, (r, q.E_exact, e)
        assert len(q.labels) == 14
    ok("H2 analitik: E(0.5 Å) = -1.05515979, E(0.735 Å) = -1.13730604, E(6 Å) = 2·E(H) = -0.9331637 Ha")
    h, eri, _ = h2_mo_integrals(1.4)
    assert abs(h[0, 0] + 1.2528) < 2e-4 and abs(h[1, 1] + 0.4756) < 2e-4
    assert abs(eri[0, 0, 0, 0] - 0.6746) < 2e-4 and abs(eri[0, 1, 0, 1] - 0.1813) < 2e-4
    ok("integral MO analitik pada R = 1.4 bohr = integral builtin (h, J11, J12, K12)")
    w = [sum(c != "I" for c in l) for l in h2_analytic_problem(0.735).labels]
    assert {k: w.count(k) for k in sorted(set(w))} == {1: 4, 2: 6, 4: 4}
    ok("distribusi weight H2 = {1: 4, 2: 6, 4: 4}")
    r = Problem.from_dict(p.to_dict())
    assert r.labels == p.labels and np.allclose(r.coeffs, p.coeffs) and abs(r.E_exact - p.E_exact) < 1e-12
    ok("Problem JSON round-trip")
    return p


def test_variance_and_sets(p):
    from common import load_config
    from observables import build_sets, compute_variance
    cfg = load_config(None, ["variance.M=4000", "variance.n_boot=20", "observables.single_per_weight=2",
                             "observables.wdual_per_weight=3", "observables.wtriple_per_weight=3"])
    cfg["ansatz"]["reps"] = 2
    df = compute_variance(p.labels, p.n_qubits, cfg)
    top = df.loc[df["variance"].idxmax(), "label"]
    assert top == "IIIZ", top
    ok(f"exact variance H2: variance tertinggi = {top} (Fig. 8 paper: IIIZ)")
    s1, s2 = build_sets(df, cfg), build_sets(df, cfg)
    assert list(s1) == list(s2) and all(s1[k]["terms"] == s2[k]["terms"] for k in s1)
    ok("generator observable-set deterministik (seed sama -> set sama)")
    w = dict(zip(df["label"], df["weight"]))
    for n, s in s1.items():
        if s["kind"] in ("wdual", "wtriple"):
            assert len({w[t] for t in s["terms"]}) == 1, n
            assert len(s["terms"]) == (2 if s["kind"] == "wdual" else 3)
        if s["kind"] == "single":
            assert len(s["terms"]) == 1
    assert any("max_variance" in s["roles"] for s in s1.values()) and \
        any("negative_baseline" in s["roles"] for s in s1.values())
    ok(f"W-dual/W-triple hanya dalam kelas weight yang sama; role max/min ada ({len(s1)} set)")


def test_roundrobin_and_resume(tmp):
    from common import Paths, load_config
    from datagen import generate, load_pool, plan_pool, rows_for_term, training_arrays
    assert sum(rows_for_term(2000, 14, i) for i in range(14)) == 2000
    assert sum(rows_for_term(7, 3, i) for i in range(3)) == 7
    cfg = load_config(None, ["noise.kind=\"mock\"", "data.chunk=10", "data.n_circuits=40", "data.n_test_per_term=10",
                             "data.workers=1", "ansatz.reps=2"])
    paths = Paths(os.path.join(tmp, "rr"))
    sets = {"s": dict(name="s", kind="wdual", terms=["IIIZ", "ZZII", "XXXX"], weight_class=None, roles=[],
                      var_mean=0.1, weight_mean=2.0)}
    plan = plan_pool(cfg, sets, ["IIIZ"])
    generate(cfg, paths, 4, plan, workers=1)
    labels, th, noisy, ideal = training_arrays(paths, ["IIIZ", "ZZII", "XXXX"], 40)
    assert labels[:6] == ["IIIZ", "ZZII", "XXXX", "IIIZ", "ZZII", "XXXX"] and len(labels) == 40
    first = load_pool(paths, "train", "ZZII")["noisy"].copy()
    ok("round-robin: baris j -> suku S[j % k]; jumlah baris tepat n_circuits")
    cfg["data"]["n_circuits"] = 80
    generate(cfg, paths, 4, plan_pool(cfg, sets, ["IIIZ"]), workers=1)
    again = load_pool(paths, "train", "ZZII")["noisy"]
    assert len(again) > len(first) and np.array_equal(again[:len(first)], first)
    ok("pool dapat diperpanjang; baris lama tidak berubah (resume deterministik)")


def run_pipeline(tmp, source, reps, n, tag, stages, rs, ref):
    import run_h2
    out = os.path.join(tmp, tag)
    cfg_path = os.path.join(tmp, f"{tag}.yaml")
    with open(cfg_path, "w") as f:
        f.write(CFG_TXT.format(out=out, source=source, reps=reps, n=n, n2=n // 2, n4=n // 4,
                               rs=rs, ref=ref))
    for st in stages:
        run_h2.main(["--config", cfg_path, "--stage", st])
    return out


def find_root(out):
    return os.path.join(out, [d for d in os.listdir(out) if d.startswith("fp_")][0])


def main():
    tmp = tempfile.mkdtemp(prefix="h2_selftest_")
    cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
    try:
        import pandas as pd
        test_engine()
        p = test_problem()
        test_variance_and_sets(p)
        test_roundrobin_and_resume(tmp)

        # --- (1) H2 builtin, satu R, stage satu per satu --------------------------------------------
        out = run_pipeline(tmp, "h2_builtin", 2, 200, "h2b",
                           ["ham", "obs", "diag", "data", "train", "mae", "curve", "levelA", "levelB", "plots"],
                           "[0.741]", 0.741)
        root = find_root(out)
        mae = pd.read_csv(os.path.join(root, "results", "term_mae_summary.csv"))
        a = mae[(mae["set"] == "all") & (mae["feature_mode"] == "onehot")].iloc[0]
        assert a["mae_rf_all"] < a["mae_noisy_all"], (a["mae_rf_all"], a["mae_noisy_all"])
        ok(f"MAE level-suku: RF-QEM(all) {a['mae_rf_all']:.4f} < noisy {a['mae_noisy_all']:.4f} (mock)")

        # --- (2) H2 analitik, 4 bond length, `--stage all` ---------------------------------------------
        out = run_pipeline(tmp, "h2_analytic", 3, 300, "h2a", ["all"], "[0.5, 0.735, 1.5, 3.0]", 0.735)
        root = find_root(out)
        la = pd.read_csv(os.path.join(root, "results", "levelA.csv"))
        assert sorted(la["R"].unique()) == [0.5, 0.735, 1.5, 3.0]
        ok("Level A: 4 bond length (0.5, 0.735, 1.5, 3.0) terevaluasi")
        g = la[(la["point_type"] == "random")]
        e_no = g[g["model"] == "noisy"]["err_mit"].median()
        e_al = g[g["model"] == "all__onehot"]["err_mit"].median()
        assert e_al < e_no, (e_al, e_no)
        ok(f"Level A: median error mitigated {e_al * 1e3:.2f} mHa < noisy {e_no * 1e3:.2f} mHa (mock)")
        st = la[la["point_type"] == "theta_star"]
        gap = (st["E_ideal"] - st["E_exact"]).abs().max() * 1e3
        assert gap < 1.6, gap
        ok(f"theta* (reps=3, 16 parameter): selisih terhadap energi eksak <= {gap:.4f} mHa di semua R")
        lb = pd.read_csv(os.path.join(root, "results", "levelB.csv"))
        assert set(lb["method"]) == {"noisy", "all"} and len(lb) == 4
        ok("Level B (R = 0.735): 2 run × 2 metode, x0 dan benih SPSA berpasangan")
        for fn in ("fig1_variance_vs_weight", "fig2_mae_by_set", "fig3_levelA_error_vs_bond_length",
                   "fig4_levelA_absolute_error", "fig5_learning_curve", "fig6_levelB_vqe"):
            assert os.path.exists(os.path.join(root, "figures", fn + ".png")), fn
        ok("6 grafik PNG terbentuk dalam SATU run `--stage all` (levelB sebelum plots)")
        assert os.path.exists(os.path.join(root, "results", "learning_curve_verdict.json"))
        assert os.path.exists(os.path.join(root, "diagnostics", "noise_coverage.json"))
        ok("learning curve verdict + diagnostik Fase 0 terbentuk")
        print("\nSELFTEST PASSED (noise = mock; bagian Aer BELUM teruji -> jalankan --stage diag)")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
