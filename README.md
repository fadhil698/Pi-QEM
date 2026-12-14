# Pi-QEM: Pauli Weight-Informed Quantum Error Mitigation

Code and data for the paper

> **Pauli Weight Hamiltonian Term Selection for Optimized Machine Learning-Based Quantum Error Mitigation**
> F. F. Shiddiq, D. T. Tarigan, H. L. Prihadi, J. S. Kosasih, Y. P. Sarwono, L.-C. Kwek, F. P. Zen
> (submitted to *Quantum Science and Technology*)

Pi-QEM is a learning-based quantum error mitigation (QEM) scheme for variational quantum algorithms. A random forest
(RF-QEM) learns the map from noisy to ideal Pauli-string expectation values. Instead of training on every Hamiltonian
term, Pi-QEM uses **Pauli weight as a proxy for the variance** of an expectation value over the circuit-parameter space
and trains on a few low-weight, high-variance terms (often a single one). The trained model is then used to mitigate
all Hamiltonian terms, including the ones it never saw during training.

The repository contains two self-contained pipelines:

| Folder | System | Qubits / Pauli terms | Bond lengths (Å) |
|---|---|---|---|
| [`H2/`](H2) | H₂, STO-3G, Jordan–Wigner, full space | 4 / 14 | 0.5, 0.735, 1.5, 3.0 |
| [`LiH/`](LiH) | LiH, STO-3G, Jordan–Wigner, frozen Li 1s and two π orbitals removed | 6 / 117 | 1.0, 1.6, 2.4, 3.2 |

---

## Method overview

Each pipeline runs the same sequence of stages:

1. **`ham`**: build the qubit Hamiltonian at every bond length (Qiskit Nature + PySCF) and cache it as JSON in
   `hamiltonians/`.
2. **`diag`**: check that the noise model actually acts on every gate and that the chosen physical layout needs no
   SWAPs (`diagnostics/noise_coverage.json`).
3. **`obs`**: compute the exact variance of every Pauli term over random parameters θ ~ U[−π, π] and select the
   observable sets (one per *role*, see below).
4. **`data`**: generate training and test pools of (θ, noisy ⟨P⟩, ideal ⟨P⟩). Noisy values come from Qiskit Aer with a
   fake-backend noise model; ideal labels come from an exact NumPy statevector engine.
5. **`train`**: fit one random forest per observable set.
6. **`mae`**: term-level mean absolute error on the independent test pool.
7. **`curve`**: learning curve (training-set size vs. error) and a saturation verdict.
8. **`levelA`**: energy error at the optimal θ* and at random θ for every bond length (optional ZNE baseline).
9. **`levelB`**: full VQE with SPSA, using the mitigated energy inside the loop. Runs are paired: every method in a run
   shares the same x₀, SPSA seed and Aer seed. An optional projection onto a physical density matrix
   (`physical_projection.py`) keeps the mitigated energy variational.
10. **`plots`**: figures (PNG + PDF).

### Observable sets (roles)

| Role | Selection rule |
|---|---|
| `all` | every Hamiltonian term (standard RF-QEM baseline, same total budget) |
| `max_variance` | term with the highest exact variance (**Pi-QEM**) |
| `max_variance_2nd` | second-highest variance |
| `max_coeff` | largest \|Hamiltonian coefficient\| |
| `min_variance` | lowest variance among terms with the **maximum** Pauli weight (negative baseline) |
| `min_variance_global` | lowest variance over all terms |
| `max_variance_maxweight` | highest variance at maximum weight (second negative baseline) |

The chosen terms are written to `results/observable_sets.json`. For H₂ at R = 0.735 Å with two layers, for example,
`max_variance` is `IIIZ`.

---

## Repository layout

```
Pi-QEM/
├── H2/
│   ├── run_h2.py               # orchestrator: python run_h2.py --stage <stage>
│   ├── config_h2*.yaml         # configurations (see "Configurations" below)
│   ├── common.py               # config loading, fingerprint, deterministic seeds, output folders
│   ├── hamiltonian.py          # H2/LiH Hamiltonians (Qiskit Nature + PySCF; analytic H2 builder for cross-checks)
│   ├── exact_engine.py         # NumPy statevector engine: Pauli expectations, ansatz, θ* via L-BFGS-B
│   ├── observables.py          # exact variance by Pauli weight + observable-set (role) selection
│   ├── noise.py                # fake-backend noise model, native layout, transpilation, ZNE, diagnostics
│   ├── coherent_cx.py          # optional coherent CX over-rotation on top of the backend noise
│   ├── datagen.py              # parallel, deterministic, resumable training/test pools
│   ├── train.py                # random forests, feature modes, learning curve
│   ├── evaluate.py             # term-level MAE and Level A
│   ├── vqe_b.py                # Level B (paired SPSA VQE)
│   ├── physical_projection.py  # projection of mitigated expectations onto a physical state
│   ├── plots.py                # pipeline figures
│   ├── fig_scatter.py          # predicted vs. ideal scatter plot
│   ├── selftest_h2.py          # end-to-end test with a mock noise model (no Qiskit needed)
│   ├── check_noisy_qubits.py   # per-qubit noise ranking of FakeMumbaiV2
│   ├── check_readout.py        # per-qubit readout errors of fake backends
│   ├── sync.py                 # helper to push code to / pull results from a remote server
│   ├── hamiltonians/           # cached Hamiltonians (JSON)
│   ├── out_h2/, out_h2_v2/     # results, one folder per configuration fingerprint (fp_<hash>/)
│   └── plots/                  # final paper figures and the CSV data behind them
│       ├── Fig_{H2,LiH}_Level{A,B}_data.csv
│       ├── plot_from_csv.py
│       └── figures/            # PDF / PNG / TIFF, 600 dpi
└── LiH/
    ├── run_lih.py              # orchestrator: python run_lih.py --stage <stage>
    ├── config_lih*.yaml
    ├── (same core modules as H2/)
    ├── hamiltonian_coeffs_vs_R.py   # Hamiltonian coefficients vs. bond length (coeff_vs_R/)
    ├── run_all_budget.py       # RF-QEM(all) with a larger training budget
    ├── plot_all_budget.py
    ├── run_levelB_fresh.py     # Level B with a fresh seed, parallel per (R, run, method)
    ├── vqe_b_split.py
    ├── plot_levelB_compare.py
    ├── selftest_lih.py, test_term_expectations.py
    ├── hamiltonians/, coeff_cache/, coeff_vs_R/
    └── out_lih/                # results per fingerprint
```

`H2/README_H2.md` and `LiH/README_LIH.md` hold detailed notes for each pipeline (in Indonesian). They refer to the
folders by their earlier names `h2_qem/` and `lih_qem/`, which are now `H2/` and `LiH/`.

---

## Installation

Python 3.10 or newer is required (the code was developed with Python 3.13 and 3.14). Each folder has a `requirements.txt`.

```bash
git clone https://github.com/fadhil698/Pi-QEM.git
cd Pi-QEM
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r H2/requirements.txt
pip install scipy matplotlib pyyaml pyscf   # used by the code but not pinned in LiH/requirements.txt
```

Main dependencies: `qiskit` 2.2, `qiskit-aer`, `qiskit-ibm-runtime` (fake backends), `qiskit-nature` 0.7 with `pyscf`,
`qiskit-algorithms` (SPSA), `scikit-learn`, `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `joblib`, `tqdm`.
PySCF is needed only to build new Hamiltonians; the cached files in `hamiltonians/` are enough otherwise.
PySCF does not support native Windows, so use Linux, macOS or WSL to rebuild Hamiltonians.

---

## Quick start

All commands are run **from inside the molecule folder**, because the modules use flat imports.

```bash
cd H2
python selftest_h2.py                    # ~10 s pipeline test with a mock noise model (no Qiskit needed)
python run_h2.py --stage ham             # Hamiltonians
python run_h2.py --stage diag            # noise-coverage check, read diagnostics/noise_coverage.json
python run_h2.py --stage plan --benchmark  # number of circuits and estimated run time per stage
python run_h2.py                         # all stages: ham, diag, obs, data, train, mae, curve, levelA, levelB, plots
```

The same applies to LiH with `selftest_lih.py` and `run_lih.py`.

Useful options:

| Option | Effect |
|---|---|
| `--stage <name>` | run one stage only (`ham`, `diag`, `obs`, `plan`, `data`, `train`, `mae`, `curve`, `levelA`, `levelB`, `plots`, or `all`) |
| `--config <file>` | choose a configuration file |
| `--set key=value` | override one value, e.g. `--set ansatz.reps=2 --set levelB.n_runs=10` |
| `--workers N` | number of parallel processes |
| `--force` | recompute instead of resuming |
| `--dry-run` | for `levelB`, report the remaining work without running it |
| `--benchmark` | with `plan`, measure simulation speed and print a time estimate |

Every stage is **resumable**: data pools, trained models, the Level A cache and finished Level B runs are reused.
Results go to `<output_dir>/fp_<fingerprint>/`, where the fingerprint is a hash of the data-relevant parameters
(molecule, ansatz, noise, data settings). Changing any of these creates a new folder instead of overwriting old results.
Each run is logged with its fingerprint in `run_history_h2.log` / `run_history_lih.log`.

Level B dominates the run time (more than 95 %). `--set levelB.maxiter=125` or a smaller `levelB.n_runs` shortens it,
and `--set levelB.enabled=false` skips it.

---

## Reproducing the paper

The settings used in the paper are in the `*_readout.yaml` configurations
(FakeMumbaiV2 noise including readout error, transpiled to native gates, exact statevector labels):

| | H₂ | LiH |
|---|---|---|
| Config | `H2/config_h2_readout.yaml` | `LiH/config_lih_readout.yaml` |
| Ansatz layers / parameters | 2 / 12 | 4 / 30 |
| Training circuits per model | 2000 | 8000 |
| Noisy-estimate precision | 10⁻³ | 10⁻² |
| Random-forest trees | 200 | 500 |
| Results folder | `H2/out_h2_v2/fp_f467302ad08c/` | `LiH/out_lih/fp_169caeff7f70/` |

```bash
cd H2  && python run_h2.py  --config config_h2_readout.yaml
cd LiH && python run_lih.py --config config_lih_readout.yaml
```

The final figures for Level A (random-θ energy error) and Level B (VQE) of both molecules can be redrawn from the
bundled CSV files without Qiskit:

```bash
cd H2/plots
python plot_from_csv.py            # reads Fig_*_data.csv, writes figures/Fig_{H2,LiH}_Level{A,B}.{pdf,png,tiff}
```

The predicted-vs-ideal scatter plot:

```bash
cd H2
python fig_scatter.py --list                      # list available fingerprints
python fig_scatter.py --fp f467302ad08c --data testpool
```

Other configurations:

| File | Purpose |
|---|---|
| `config_h2.yaml`, `config_lih.yaml` | default pipeline settings (FakeMumbaiV2, 3 layers, ZNE in Level A) |
| `config_h2_paper.yaml` | mimics the original H₂ protocol (FakeAthensV2, no transpilation, Aer ideal labels) |
| `config_h2_noise.yaml`, `config_lih_noise.yaml` | custom noise model with explicit T₁, T₂, gate and readout errors |

---

## Outputs

Each `fp_<fingerprint>/` folder contains:

- `results/`: `hamiltonian_summary.*`, `variance_ref.csv`, `variance_by_weight.csv`, `observable_sets.json`,
  `train_metrics.csv`, `term_mae_summary.csv`, `term_mae_long.csv`, `learning_curve.csv`,
  `learning_curve_verdict.json`, `theta_star.json`, `levelA.csv`, `levelA_summary.csv`, `levelB.csv`,
  `levelB_summary.csv`, `config_used.json`
- `figures/`: variance vs. Pauli weight, MAE per set, Level A error vs. bond length, learning curve, Level B VQE
  (PNG + PDF)
- `diagnostics/noise_coverage.json`

Raw data pools (`pool/`) and trained models (`models/`) are generally not included because of their size (one LiH
pool, `LiH/out_lih/fp_0da233708ee2/pool/`, is kept as an example). They are regenerated by the `data` and `train`
stages.

---

## Running on a remote server

`sync.py` copies a pipeline folder to a remote machine over SSH (optionally through a jump host) and pulls the light
results back:

```bash
python sync.py --help
python sync.py push
python sync.py pull-results --fingerprint <hash>
```

Pass your own host, user and key with `--proxy-jump`, `--remote-user`, `--remote-host` and `--ssh-key`.

---

## Citation

If you use this code, please cite:

```bibtex
@article{shiddiq_piqem,
  title   = {Pauli Weight Hamiltonian Term Selection for Optimized Machine Learning-Based Quantum Error Mitigation},
  author  = {Shiddiq, Fadhil Fatih and Tarigan, Darell Timothy and Prihadi, Hadyan Luthfan and Kosasih, Jusak S. and
             Sarwono, Yanoar P. and Kwek, Leong-Chuan and Zen, Freddy Permana},
  year          = {2026}
  eprint        = {2606.31195},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2606.31195}
}
```

## Acknowledgements

Department of Physics and Theoretical High Energy Physics Group, Institut Teknologi Bandung; Research Center for
Quantum Physics, BRIN; Centre for Quantum Technologies, National University of Singapore.

## License

No license has been chosen yet. Until one is added, all rights are reserved by the authors.
