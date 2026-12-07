# Pipeline Pi-QEM / RF-QEM untuk LiH (`lih_qem/`)

Pipeline ini **menambah** kemampuan LiH tanpa mengubah pipeline H2 paper (`run_experiment.py`, `qem_pipeline.py`,
`config_*.yaml`) maupun `h2_qem/`. Sejak pembaruan ini, **fitur dan perilaku default-nya disamakan dengan `h2_qem/`**
(lihat bagian "Disamakan dengan H2"). Jalankan semua perintah dari **dalam folder `lih_qem/`** (import-nya flat).

## Kebutuhan

`qiskit`, `qiskit-aer`, `qiskit-ibm-runtime` (fake backend), `qiskit-nature==0.7.x` + `pyscf`, `qiskit-algorithms`
(SPSA asli untuk Level B), `scikit-learn`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `joblib`. Versi qiskit yang sama
dengan pipeline H2 Anda.

## Disamakan dengan H2 (pembaruan)

| Fitur | Sebelumnya (LiH) | Sekarang (sama dengan H2) |
|---|---|---|
| Model RF | ≈ 99 set acak per weight (single / W-dual / W-triple / random) | **6 model RF utama berbasis role** (`all` + 5–6 set `single`), set acak dimatikan (`observables.*_per_weight = 0`) |
| Role single | `max_variance`, `min_variance` (global) | `max_variance`, `max_variance_2nd`, `max_coeff`, `min_variance` (**@ max weight**), `min_variance_global`, `max_variance_maxweight` |
| ZNE | `levelA.zne: false` | `levelA.zne: true` (gate folding 1,3 + ekstrapolasi linear) |
| Learning curve | 3 set | 7 set (semua role; `min_variance` dan `min_variance_global` bisa satu suku → satu kurva) |
| Level B | `sets: [all, max_variance]`, resume per (R, run) | `sets: [all, max_variance, max_variance_2nd, min_variance]`, **resume per metode** (`vqe_b.pending`), `--dry-run` menghitung sisa pekerjaan |
| Urutan `--stage all` | ham, obs, data, … | ham, **diag**, obs, data, train, mae, curve, levelA, [levelB], plots |
| Config default | tanpa `--config` memakai `DEFAULTS` | tanpa `--config` memakai `config_lih.yaml` di folder ini |
| `plan --benchmark` | baris/detik + estimasi data | + **tabel waktu per stage** (data, train, levelA termasuk ZNE, levelB) |
| `levelA_summary.csv` | agregat per `kind` | **satu baris per model** (tiap role + `zne`): `err_noisy_mHa` vs `err_mit_mHa` |
| Grafik | warna per `kind` | entitas per model (palet kategorikal tetap, marker berbeda), ZNE di fig3/fig4, fig6 hanya metode di config |
| Log | `run_history_lih.log` | + nama molekul |

Tetap berbeda dari H2 (bergantung molekul): `molecule` (LiH 6q, R = 1.6, grid [1.0, 1.6, 2.4, 3.2],
`full_space_check: true`), `levelB.enabled: false` (117 suku → mahal; aktifkan bila perlu) dan `levelB.bond_lengths: [1.6]`,
`output_dir: out_lih`.

**Kompatibilitas hasil lama.** Fingerprint tidak berubah (`fp_0da233708ee2` untuk konfigurasi LiH yang sama): `observables`,
`learning_curve`, `levelA` dan `levelB` tidak ikut hash. Pool data dan model yang sudah ada dipakai ulang; `--stage data`
hanya menambah suku baru yang dibutuhkan role baru. `--stage obs` **menimpa** `observable_sets.json` dan `--stage levelA`
menghitung ulang cache noisy (karena ZNE) — salin dulu folder `results/` lama bila ingin menyimpannya.
Config lama dipertahankan di `config_lih_full.yaml` (`python run_lih.py --config config_lih_full.yaml`); di sana
`min_variance` tetap berarti min global — di config baru maknanya min pada weight maksimum (definisi H2).

## Peta file

| File | Peran |
|---|---|
| `config_lih.yaml` | semua parameter (didokumentasikan per key); `config_lih_full.yaml` = config lama |
| `common.py` | config, fingerprint, seed turunan deterministik, folder output |
| `exact_engine.py` | mesin statevector NumPy: ekspektasi Pauli, ansatz, Hamiltonian sparse, theta* (L-BFGS-B) |
| `hamiltonian.py` | LiH 6/10/12 qubit (qiskit-nature+PySCF), cache JSON, energi eksak sektor benar, galat reduksi vs 12 qubit |
| `observables.py` | exact variance + generator observable-set (role utama; set per weight opsional) |
| `noise.py` | fake backend, layout native, transpile, ZNE, **diagnostik Fase 0** |
| `datagen.py` | pool data training/test (paralel, deterministik, dapat dilanjutkan) |
| `train.py` | RandomForest per set, ablation one-hot, learning curve + verdict saturasi |
| `evaluate.py` | MAE level-suku (test pool) dan **Level A** (+ZNE) |
| `vqe_b.py` | **Level B** (pelengkap): SPSA berpasangan, resume per metode |
| `plots.py` | 6 grafik (PNG + PDF) |
| `run_lih.py` | orchestrator per stage |
| `selftest_lih.py` | uji alur tanpa qiskit (noise mock) |

Yang berubah pada pembaruan ini: `common.py`, `observables.py`, `evaluate.py`, `vqe_b.py`, `plots.py`, `run_lih.py`,
`selftest_lih.py`, `config_lih.yaml` (+ `config_lih_full.yaml` baru). `exact_engine.py`, `hamiltonian.py`, `noise.py`,
`datagen.py`, `train.py` tidak berubah.

## Urutan menjalankan

```bash
python selftest_lih.py                         # 0. alur benar? (tanpa qiskit; noise = mock)
python run_lih.py --stage ham                  # 1. Hamiltonian tiap R + galat reduksi vs 12 qubit
python run_lih.py --stage diag                 # 2. FASE 0: noise mengenai semua gerbang? layout native?
python run_lih.py --stage obs                  # 3. variance + 6 model RF utama (cek role di log / observable_sets.json)
python run_lih.py --stage plan --benchmark     # 4. jumlah baris, estimasi waktu, tabel waktu per stage
python run_lih.py --stage data                 # 5. pool training/test (dapat dilanjutkan; hanya suku baru)
python run_lih.py --stage train                # 6. RF per set
python run_lih.py --stage mae                  # 7. MAE level-suku
python run_lih.py --stage curve                # 8. cek saturasi pada n_circuits = 2000
python run_lih.py --stage levelA               # 9. error energi pada theta* dan theta acak, termasuk ZNE (HASIL UTAMA)
python run_lih.py --stage levelB --dry-run     # 10. (opsional) sisa biaya Level B, lalu tanpa --dry-run
python run_lih.py --stage plots                # 11. grafik
```

`python run_lih.py` = `--stage all`: ham, diag, obs, data, train, mae, curve, levelA, [levelB bila enabled], plots.
Setiap stage dapat dijalankan sendiri dan dapat dilanjutkan. Opsi: `--workers N`, `--force`, `--dry-run`, `--benchmark`,
`--set kunci=nilai`, `--config file.yaml`.

## Yang WAJIB dibaca dari `diag` (`diagnostics/noise_coverage.json`)

* `aer_noiseless.mean` = lantai shot noise (~0.01 untuk precision 1e-2).
* `noisy_cfg.mean` harus **jauh di atas** lantai (`noise_visible_cfg: true`). Jika tidak, noise tidak mengenai circuit.
* `noisy_h2style` = perilaku pipeline H2 (tanpa transpile). Jika `noise_visible_h2style` lebih kecil dari `noisy_cfg`,
  artinya di H2 sebagian gerbang tidak ber-noise (gerbang `ry`, pasangan CX tak terhubung); ini perlu dicatat di paper.
* `layout_native_path: true` dan `isa_two_qubit_ops.cx` sama dengan `logical_cx` (= reps·(n−1) = 15): tidak ada SWAP tambahan.

## Model yang dikerjakan (default)

| # | Model | Dipilih dari |
|---|---|---|
| 1 | RF-QEM (all) | semua suku |
| 2 | ZNE | gate folding (1, 3) + ekstrapolasi linear (hanya Level A, bukan RF) |
| 3 | max variance | exact variance tertinggi |
| 4 | max variance 2nd | exact variance tertinggi ke-2 |
| 5 | max coefficient | \|koefisien Hamiltonian\| terbesar |
| 6 | min variance @ max weight | variance terendah pada Pauli weight maksimum |
| 7 | min variance (global) | variance terendah di semua suku (bisa sama dengan #6 → satu set, dua role) |
| 8 | max variance @ max weight | baseline negatif ke-2 (tidak ikut Level B) |

Role dihitung dari variance di R referensi dan koefisien Hamiltonian; nama suku untuk LiH 6q baru diketahui setelah
`--stage obs` (lihat log dan `results/observable_sets.json`). Ablation `none`: all, max variance, min variance.
Level B: noisy + all + max variance + max variance 2nd + min variance @ max weight.

## Protokol dan perbedaannya dengan H2 paper (catat di Appendix A)

| Aspek | H2 (paper) | LiH (pipeline ini) |
|---|---|---|
| Ansatz | RY + linear CX, reps 2 | RY + linear CX, **reps 3** |
| Noise | Athens, circuit tanpa transpile | fake backend ≥ 6 qubit, **transpile + layout native** |
| Label ideal | Aer noiseless (ber-shot-noise 1e-2) | statevector **eksak** (`ideal_mode: aer` untuk meniru H2) |
| Training | 2000 baris/model, round-robin per set | sama; pool per suku dibagi antar model |
| Test set | `n_circuits` baris round-robin | `n_test_per_term` baris **per suku**, terpisah |
| Seed | tidak ada seed per worker | seed deterministik per (jenis, suku, chunk) |
| Referensi exact | diagonalisasi penuh | energi dasar **sektor partikel benar** |
| Evaluasi | VQE SPSA maxiter 125, 1 run | **Level A** (utama) + Level B (opsional) |

Model dilatih pada 80% baris (perilaku `TrainML` H2), dan memprediksi **semua** suku saat menghitung energi mitigated.

## Keluaran (`out_lih/fp_<fingerprint>/`)

`results/`: `hamiltonian_summary.*`, `variance_ref.csv`, `variance_by_weight.csv`, `observable_sets.json`,
`train_metrics.csv`, `term_mae_summary.csv`, `term_mae_long.csv`, `learning_curve.csv`, `learning_curve_verdict.json`,
`theta_star.json`, `levelA.csv`, `levelA_summary.csv`, `levelB.csv`, `levelB_summary.csv`, `config_used.json`.
`figures/`: `fig1`–`fig6` (PNG + PDF). `diagnostics/noise_coverage.json`. Log waktu: `run_history_lih.log`.

## Ukuran (LiH-6q, konfigurasi default baru)

* Observable set: `all` + 5–6 `single` (role) ≈ 6–7 set (sebelumnya ≈ 99). Model RF ≈ 6–7 + 3 ablation.
* Pool: 6 suku single × 2000 baris + `all` (≈ 17 baris/suku untuk 117 suku) + 117 × 50 test. Suku yang sudah ada di pool
  lama dipakai ulang.
* Level A: 24 titik × 117 suku = 2808 simulasi noisy; ZNE menambah ≈ 4× biaya itu (faktor 1 dan 3).
* Level B (bila diaktifkan): 20 run × 5 metode × 1051 evaluasi × 117 PUB ≈ 1.2 × 10⁷ PUB; `--stage levelB --dry-run`
  menghitung sisa. Pemotongan: `--set levelB.maxiter=125`, `--set levelB.n_runs=10`.

## Status pengujian

* **Teruji (selftest, noise mock)**: mesin Pauli/ansatz, H2 builtin (FCI −1.13729 Ha), variance H2 (IIIZ tertinggi),
  definisi 6 role + determinisme + mode lama per weight, round-robin, pool deterministik + resume, training, MAE,
  learning curve 7 set, Level A (+ZNE, ringkasan per model), Level B (SPSA pengganti NumPy) **termasuk resume per
  metode**, 6 grafik, orchestrator (`plan --benchmark`, `levelB --dry-run`), jalur 6 qubit sintetis.
* **BELUM teruji (butuh qiskit di mesin Anda)**: `build_from_qiskit`, `NoisyAer`, `zne_term_expectations`, `diagnose`,
  SPSA qiskit di Level B. Jalankan `--stage diag` sebelum eksperimen besar. Perubahan kali ini tidak menyentuh
  modul-modul tersebut. Selftest memakai noise mock: angka-angkanya bukan hasil fisik.
* Perubahan disusun dari `h2_qem/run_h2.py`, `config_h2.yaml` dan `README_H2.md`. Modul H2 lain (`observables.py`,
  `evaluate.py`, `vqe_b.py`, `plots.py`, `common.py`) tidak ada di project, jadi logika role/resume/grafik ditulis ulang
  mengikuti spesifikasi di README/config H2 dan `fp_9db91c15d0a0/results/observable_sets.json`; bandingkan dengan
  salinan H2 Anda bila ada perbedaan detail.

## Batasan yang diketahui

* Selisih backend (H2: Athens; LiH: backend 27 qubit) membuat perbandingan antar-molekul bercampur dengan perbedaan noise.
* Level A mengukur kualitas mitigasi pada theta tetap; error VQE-level penuh (Level B) tercampur sebaran optimizer.
* Jatah RF-QEM(all) hanya ≈ 17 baris/suku pada n_circuits = 2000; laporkan ini di paper.
* Learning curve hanya bisa menunjukkan saturasi sampai `max_size`; untuk melihat di luar 2000 naikkan `learning_curve.max_size`.