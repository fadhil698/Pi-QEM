#!/usr/bin/env python3
"""
selftest_lih.py -- uji alur end-to-end TANPA qiskit/Aer/PySCF
================================================================================
Menguji: mesin Pauli/ansatz, Hamiltonian H2 builtin (FCI -1.13729 Ha) dan sintetis 6 qubit,
exact variance (IIIZ tertinggi seperti Fig. 8), generator observable-set (6 role utama: definisi tiap
role, deterministik; mode lama per-weight tetap jalan), round-robin training, pool deterministik +
resume, training RF, MAE level-suku, learning curve 7 set, Level A (+ZNE, ringkasan per model),
Level B (SPSA pengganti; resume per METODE), plot berbasis role, dan orchestrator run_lih.py.

Noise = MOCK (sintetis). Jadi selftest membuktikan alur dan pembukuan benar, BUKAN bahwa
noise IBM/Aer bekerja. Bagian Aer diuji lewat `python run_lih.py --stage diag` di mesin Anda.

Jalankan:  python selftest_lih.py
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
molecule: {{source: {source}, reference_bond_length: 0.741, bond_lengths: [0.741], cache_dir: {out}/ham, full_space_check: false}}
ansatz: {{reps: {reps}, theta_min: -5.0, theta_max: 5.0}}
noise: {{kind: mock, mock_strength: 0.15}}
variance: {{M: 3000, n_boot: 40, batch: 500}}
observables: {{single_per_weight: {k}, wdual_per_weight: {k}, wtriple_per_weight: {k}, random_pairs: {k}, random_triples: {k}}}
data: {{n_circuits: {n}, n_test_per_term: 20, chunk: 20, workers: 1, precision: 0.01, ideal_mode: exact}}
train: {{n_estimators: 30}}
learning_curve: {{enabled: true, sizes: [{n4}, {n2}, {n}], max_size: {n}, n_repeats: 2}}
levelA: {{n_random_theta: 6, restarts: 4, zne: true}}
levelB: {{enabled: true, bond_lengths: [0.741], sets: {lbsets}, n_runs: 2, maxiter: 12}}
"""

ROLES = ["max_variance", "max_variance_2nd", "max_coeff", "min_variance", "min_variance_global",
         "max_variance_maxweight"]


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
    from hamiltonian import h2_builtin_problem, synthetic_problem
    p = h2_builtin_problem()
    assert abs(p.E_exact - (-1.13729)) < 1e-4, p.E_exact
    assert len(p.labels) == 14
    ok(f"H2 builtin: E_exact = {p.E_exact:.6f} Ha (FCI -1.13729), 14 suku non-identitas")
    q = synthetic_problem(6, 60, 0)
    assert q.n_qubits == 6 and len(q.labels) == 60 and np.isfinite(q.E_exact)
    ok("Problem sintetis 6 qubit terbentuk")
    from hamiltonian import Problem
    r = Problem.from_dict(p.to_dict())
    assert r.labels == p.labels and np.allclose(r.coeffs, p.coeffs) and abs(r.E_exact - p.E_exact) < 1e-12
    ok("Problem JSON round-trip")
    return p


def test_variance_and_sets(p):
    from common import load_config
    from observables import build_sets, compute_variance, role_terms, select_sets
    cfg = load_config(None, ["variance.M=4000", "variance.n_boot=20"])
    cfg["ansatz"]["reps"] = 2
    df = compute_variance(p.labels, p.n_qubits, cfg)
    top = df.loc[df["variance"].idxmax(), "label"]
    assert top == "IIIZ", top
    ok(f"exact variance H2: variance tertinggi = {top} (Fig. 8 paper: IIIZ)")
    df.insert(2, "coeff", p.coeffs)

    # --- mode default (= H2): hanya `all` + 6 role -----------------------------------------
    s1, s2 = build_sets(df, cfg), build_sets(df, cfg)
    assert list(s1) == list(s2) and all(s1[k]["terms"] == s2[k]["terms"] for k in s1)
    ok("generator observable-set deterministik (seed sama -> set sama)")
    assert {d["kind"] for d in s1.values()} == {"all", "single"}, {d["kind"] for d in s1.values()}
    for r in ROLES:
        assert len(select_sets(s1, [f"role:{r}"])) == 1, r
    ok(f"default (observables.*_per_weight = 0): all + {len(s1) - 1} set single; 6 role masing-masing satu set")

    v, w = dict(zip(df["label"], df["variance"])), dict(zip(df["label"], df["weight"]))
    term = lambda r: s1[select_sets(s1, [f"role:{r}"])[0]]["terms"][0]
    ranked = sorted(v, key=lambda l: -v[l])
    wmax = max(w.values())
    at_max = [l for l in v if w[l] == wmax]
    assert term("max_variance") == ranked[0] and term("max_variance_2nd") == ranked[1]
    assert term("min_variance_global") == ranked[-1]
    assert term("min_variance") == min(at_max, key=lambda l: v[l])
    assert term("max_variance_maxweight") == max(at_max, key=lambda l: v[l])
    assert term("max_coeff") == p.labels[int(np.argmax(np.abs(p.coeffs)))]
    ok("definisi role: max/2nd/global-min dari variance, min & max pada weight maksimum, max |koefisien|")
    assert all("negative_baseline" in s1[select_sets(s1, [f"role:{r}"])[0]]["roles"]
               for r in ("min_variance", "min_variance_global", "max_variance_maxweight"))
    rt = role_terms(df.drop(columns=["coeff"]))
    assert not any("max_coeff" in r for r in rt.values())
    ok("tag negative_baseline; tanpa kolom `coeff` role max_coeff dilewati (tidak error)")

    # --- mode lama (per weight) tetap berfungsi ---------------------------------------------------
    cfg2 = load_config(None, ["observables.single_per_weight=2", "observables.wdual_per_weight=3",
                              "observables.wtriple_per_weight=3", "observables.random_pairs=2"])
    s3 = build_sets(df, cfg2)
    for n, s in s3.items():
        if s["kind"] in ("wdual", "wtriple"):
            assert len({w[t] for t in s["terms"]}) == 1, n
            assert len(s["terms"]) == (2 if s["kind"] == "wdual" else 3)
        if s["kind"] == "single":
            assert len(s["terms"]) == 1
    assert len(s3) > len(s1)
    ok(f"mode lama (per weight > 0): W-dual/W-triple hanya dalam kelas weight yang sama ({len(s3)} set)")


def test_roundrobin_and_resume(tmp):
    from common import Paths, load_config
    from datagen import generate, load_pool, plan_pool, rows_for_term, training_arrays
    assert sum(rows_for_term(2000, 117, i) for i in range(117)) == 2000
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


def write_cfg(tmp, source, reps, n, tag, k=0, lbsets="[all]"):
    out = os.path.join(tmp, tag)
    cfg_path = os.path.join(tmp, f"{tag}.yaml")
    with open(cfg_path, "w") as f:
        f.write(CFG_TXT.format(out=out, source=source, reps=reps, n=n, n2=n // 2, n4=n // 4, k=k, lbsets=lbsets))
    return out, cfg_path


def run_stages(cfg_path, stages, extra=()):
    import run_lih
    for st in stages:
        run_lih.main(["--config", cfg_path, "--stage", st, *extra])


def find_root(out):
    return os.path.join(out, [d for d in os.listdir(out) if d.startswith("fp_")][0])


def main():
    tmp = tempfile.mkdtemp(prefix="lih_selftest_")
    cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
    try:
        import pandas as pd
        test_engine()
        p = test_problem()
        test_variance_and_sets(p)
        test_roundrobin_and_resume(tmp)

        # --- pipeline lengkap via orchestrator, H2 builtin 4 qubit, 6 model RF utama --------------------
        out, cfgp = write_cfg(tmp, "h2_builtin", 2, 200, "h2", k=0, lbsets="[all]")
        run_stages(cfgp, ["ham", "obs", "diag", "data", "train", "mae", "curve", "levelA", "levelB", "plots"])
        root = find_root(out)
        res = lambda f: os.path.join(root, "results", f)
        sets = pd.read_json(res("observable_sets.json")).T
        assert set(sets["kind"]) == {"all", "single"}
        ok(f"observable_sets.json: {len(sets)} set (all + role single)")
        lc = pd.read_csv(res("learning_curve.csv"))
        assert lc["set"].nunique() == len(sets), (lc["set"].nunique(), len(sets))
        ok(f"learning curve: {lc['set'].nunique()} set RF (semua role ikut)")
        mae = pd.read_csv(res("term_mae_summary.csv"))
        a = mae[(mae["set"] == "all") & (mae["feature_mode"] == "onehot")].iloc[0]
        assert a["mae_rf_all"] < a["mae_noisy_all"], (a["mae_rf_all"], a["mae_noisy_all"])
        ok(f"MAE level-suku: RF-QEM(all) {a['mae_rf_all']:.4f} < noisy {a['mae_noisy_all']:.4f} (mock)")
        la = pd.read_csv(res("levelA.csv"))
        g = la[(la["point_type"] == "random")]
        e_no = g[g["model"] == "noisy"]["err_mit"].median()
        e_al = g[g["model"] == "all__onehot"]["err_mit"].median()
        assert e_al < e_no, (e_al, e_no)
        ok(f"Level A: median error mitigated {e_al * 1e3:.2f} mHa < noisy {e_no * 1e3:.2f} mHa (mock)")
        assert (la["model"] == "zne").any()
        ok("Level A: baris ZNE ada (levelA.zne = true)")
        summ = pd.read_csv(res("levelA_summary.csv"))
        assert {"set", "err_noisy_mHa", "err_mit_mHa"} <= set(summ.columns)
        assert set(summ["set"]) == set(sets.index) | {"zne"}, set(summ["set"]) ^ (set(sets.index) | {"zne"})
        ok("levelA_summary.csv: satu baris per model (tiap role + zne) dengan err_noisy_mHa vs err_mit_mHa")
        st = la[la["point_type"] == "theta_star"]
        assert len(st) > 0 and (st["E_ideal"] - st["E_exact"]).abs().max() < 5e-3
        ok("theta* dari L-BFGS mencapai energi eksak (selisih < 5 mHa pada H2 reps=2)")
        lb = pd.read_csv(res("levelB.csv"))
        assert set(lb["method"]) == {"noisy", "all"} and len(lb) == 4
        ok("Level B: 2 run × 2 metode, x0 dan benih SPSA berpasangan")
        for fn in ("fig1_variance_vs_weight", "fig2_mae_by_set", "fig3_levelA_error_vs_bond_length",
                   "fig4_levelA_absolute_error", "fig5_learning_curve", "fig6_levelB_vqe"):
            assert os.path.exists(os.path.join(root, "figures", fn + ".png")), fn
        ok("6 grafik PNG terbentuk (entitas berbasis role + ZNE)")
        assert os.path.exists(res("learning_curve_verdict.json"))
        ok("learning curve + verdict saturasi terbentuk")

        # --- Level B resume per METODE: tambah metode baru, baris lama tidak dihitung ulang ----------------
        before = lb.sort_values(["run", "method"]).reset_index(drop=True)
        write_cfg(tmp, "h2_builtin", 2, 200, "h2", k=0, lbsets="[all, \"role:max_variance_2nd\"]")   # menimpa h2.yaml
        run_stages(cfgp, ["levelB"], ["--dry-run"])
        run_stages(cfgp, ["levelB"])
        after = pd.read_csv(res("levelB.csv")).sort_values(["run", "method"]).reset_index(drop=True)
        new_m = [n for n, r in zip(sets["name"], sets["roles"]) if "max_variance_2nd" in r][0]
        assert len(after) == 6 and set(after["method"]) == {"noisy", "all", new_m}, set(after["method"])
        old = after[after["method"].isin(["noisy", "all"])].reset_index(drop=True)
        assert np.allclose(old["E_final_ideal"], before["E_final_ideal"])
        ok("Level B resume per metode: 1 metode baru ditambah (6 baris), 4 baris lama identik")
        import vqe_b
        from common import load_config
        cfg = load_config(cfgp)
        assert vqe_b.pending(cfg, {k: v for k, v in sets.to_dict("index").items()}, after) == []
        ok("vqe_b.pending kosong setelah semua metode ada")

        # --- jalur 6 qubit sintetis, mode lama (set acak per weight), plus plot --------------------------
        out6, cfg6 = write_cfg(tmp, "synthetic", 2, 100, "syn6", k=2, lbsets="[all]")
        run_stages(cfg6, ["ham", "obs", "data", "train", "mae", "levelA", "plots"])
        root6 = find_root(out6)
        sets6 = pd.read_json(os.path.join(root6, "results", "observable_sets.json")).T
        assert sets6["weight_class"].dropna().max() >= 5
        assert os.path.exists(os.path.join(root6, "figures", "fig3_levelA_error_vs_bond_length.png"))
        ok(f"jalur 6 qubit + mode lama: {len(sets6)} set, weight sampai {int(sets6['weight_class'].dropna().max())}, grafik terbentuk")
        print("\nSELFTEST PASSED (noise = mock; bagian Aer BELUM teruji -> jalankan --stage diag)")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()