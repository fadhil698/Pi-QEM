# Pipeline Pi-QEM / RF-QEM untuk H2 (`h2_qem/`)

Salinan pipeline LiH (`lih_qem/`) untuk molekul H2 dengan **parameter yang sama** dengan `config_lih.yaml`;
hanya blok yang bergantung molekul yang berbeda. Pipeline LiH dan pipeline H2 paper (`run_experiment.py`) tidak diubah.
Jalankan semua perintah dari **dalam folder `h2_qem/`** (import-nya flat).

## Menjalankan semua stage

```bash
python selftest_h2.py          # 0. uji alur tanpa qiskit (noise = mock), ~10 detik
python run_h2.py --stage ham   # 1. cek: selisih qiskit vs builder analitik harus < 0.05 mHa
python run_h2.py --stage diag  # 2. FASE 0: noise mengenai semua gerbang? layout native?  (baca hasilnya)
python run_h2.py               # 3. SEMUA stage: ham, diag, obs, data, train, mae, curve, levelA, levelB, plots
```

`python run_h2.py` = `--stage all`. Setiap stage dapat dijalankan sendiri dan dapat dilanjutkan (pool data, model,
cache Level A, dan baris Level B tidak dihitung ulang). Opsi: `--workers N`, `--force`, `--dry-run`, `--benchmark`,
`--set kunci=nilai`. Perkiraan waktu data: `python run_h2.py --stage plan --benchmark`.

## Parameter: sama dengan LiH, kecuali

| Parameter | LiH (`config_lih.yaml`) | H2 (`config_h2.yaml`) | Alasan |
|---|---|---|---|
| molekul / active space | LiH, 6q | H2, 4q (ruang penuh STO-3G, JW) | molekul |
| `reference_bond_length` | 1.6 Å | 0.735 Å | ekuilibrium H2 |
| `bond_lengths` | [1.0, 1.6, 2.4, 3.2] | [0.5, 0.735, 1.5, 3.0] | grid H2 paper (analog LiH, lihat draft) |
| `levelB.enabled` | false (mahal) | **true** | H2 hanya 14 suku, murah; agar `all` mencakup semua stage |
| `levelB.bond_lengths` | [1.6] | [0.735] | R referensi |
| `full_space_check` | true | false | 4q sudah ruang penuh |
| `output_dir` | out_lih | out_h2 | — |

Identik: `seed 170`, `ansatz` (RY + linear CX, **reps 3**, θ ∈ [−5, 5]), `noise` (FakeMumbaiV2, layout auto, transpile,
optimization_level 1), `variance`, `data` (n_circuits 2000, n_test_per_term 50, precision 0.01,
ideal_mode exact), `train` (RF 100 pohon, one-hot + ablation), `learning_curve`, `levelA` (20 θ acak, 20 restart),
`levelB` (20 run, maxiter 500, include_noisy).

Berbeda dari LiH: `observables` hanya menghasilkan model utama (lihat bagian Ukuran), `levelA.zne: true`, `learning_curve.sets` = 5 model RF, `levelB.sets` = all + max variance + max variance 2nd + min variance @ max weight.

**Dua pilihan yang perlu Anda putuskan** (satu baris override):
* `reps`: 3 mengikuti program LiH (16 parameter). Paper H2 memakai reps 2 (12 parameter): `--set ansatz.reps=2`.
* Protokol paper H2 secara utuh (reps 2, FakeAthensV2, tanpa transpile, label ideal Aer, SPSA maxiter 125):
  `python run_h2.py --config config_h2_paper.yaml`. Varian ini **belum teruji** (butuh qiskit/Aer).

Karena fingerprint memuat reps/noise/dll., mengubahnya otomatis membuat folder hasil baru (`out_h2/fp_<hash>/`).

## Peta file

Sama dengan `lih_qem/`. Berbeda: `common.py` (DEFAULTS H2 + nama molekul di fingerprint), `hamiltonian.py`
(H2 + LiH, builder analitik tanpa PySCF), `run_h2.py` (urutan `all` memuat `diag`, dan `levelB` dijalankan
**sebelum** `plots` sehingga `fig6` terbentuk dalam satu run), `selftest_h2.py`, `config_h2*.yaml`.
`exact_engine.py`, `noise.py`, `observables.py`, `datagen.py`, `train.py`, `evaluate.py`, `vqe_b.py`, `plots.py`
identik dengan LiH (hanya teks docstring).

## Ukuran untuk konfigurasi default (dari run penuh dengan noise mock)

* Hamiltonian: 14 suku Pauli non-identitas, weight {1: 4, 2: 6, 4: 4}. Energi eksak total (sektor 1α+1β), builder analitik:
  R = 0.5: −1.05515979 · 0.735: −1.13730603 · 1.5: −0.99814935 · 3.0: −0.93363184 Ha.
* **Model yang dikerjakan** (hanya ini; set single acak per weight, W-dual, W-triple, dan random dimatikan lewat
  `observables.*_per_weight = 0`):

  | # | Model | Dipilih dari | Suku (H2, reps 3, R = 0.735) |
  |---|---|---|---|
  | 1 | RF-QEM (all) | semua 14 suku | — |
  | 2 | ZNE | gate folding (1, 3) + ekstrapolasi linear (`levelA.zne: true`, bukan RF, hanya Level A) | — |
  | 3 | max variance | exact variance tertinggi | IIIZ |
  | 4 | max variance 2nd | exact variance tertinggi ke-2 | ZZII |
  | 5 | max coefficient | \|koefisien Hamiltonian\| terbesar | IIZI |
  | 6 | min variance @ max weight | variance terendah pada Pauli weight maksimum (4) | XXYY |
  | 7 | min variance (global) | variance terendah di semua suku | XXYY (sama dengan #6) |
  | 8 | max variance @ max weight (baseline negatif ke-2) | variance TERTINGGI pada weight maksimum | XXXX |

  Pada H2 suku #6 dan #7 **sama** (XXYY: weight 4 sekaligus variance terendah), jadi hanya **6 model RF berbeda**
  (5 + baseline negatif XXXX; + ZNE) yang dilatih; keduanya satu set yang membawa dua role dan ditampilkan sebagai satu kurva
  ("min variance @ max weight = min variance (global)"). Suku di atas dari run mock (variance eksak tidak bergantung noise,
  tetapi bergantung reps/R) — cek `results/observable_sets.json` pada run nyata. Ablation `none`: all, max variance, min variance.
  Learning curve: keenam model RF (XXXX hanya ikut Level A, MAE, dan learning curve; bukan Level B). Level B: RF-QEM (all), max variance, max variance 2nd, min variance @ max weight
  (+ baseline noisy untuk perbandingan berpasangan; tanpa ZNE).
* Pool data: 28 pool (14 training + 14 test), 10 200 baris yang harus disimulasikan Aer
  (4 suku single × 2000 + 10 suku lain × 150 + 14 × 50 test). RF-QEM(all) mendapat ≈ 143 baris per suku (LiH: ≈ 17).
* Level A: 24 titik (4 θ* + 20 θ acak) × 14 suku = 336 simulasi noisy (+ ZNE: 2 simulasi tambahan per titik-suku, yang kedua dengan gerbang 2-qubit ×3). θ*: galat terhadap energi eksak ≈ 0.0000 mHa di
  keempat R untuk reps 3 (mesin NumPy; tidak bergantung Aer).
* Level B: 20 run × 5 metode (noisy, all, max variance, max variance 2nd, min variance @ max weight) × 1051 evaluasi × 14 PUB = 1.47 × 10⁶ PUB. Cek: `--stage levelB --dry-run`.
* Variance bergantung reps: nilai di draft (w1 = 0.223, w2 = 0.134, w4 = 0.097, Spearman −0.867) adalah reps 2;
  dengan reps 3 hasil `--stage obs` akan sedikit berbeda (mock-run: 0.162 / 0.124 / 0.102, Spearman −0.75).

## Status pengujian

* **Teruji** (`selftest_h2.py` dan satu run `--stage all` dengan parameter `config_h2.yaml` penuh, noise = mock):
  builder H2 analitik (cocok dengan E_FCI STO-3G 0.5 / 0.735 Å dan batas disosiasi 2·E(H)), mesin Pauli/ansatz, variance
  (IIIZ tertinggi pada reps 2), generator set, round-robin + resume, training, MAE, learning curve, Level A (4 R),
  Level B (SPSA pengganti NumPy), 6 grafik, urutan stage.
* **BELUM teruji** (butuh qiskit/Aer/PySCF di mesin Anda): `build_from_qiskit` untuk H2, `NoisyAer`, `diagnose`, ZNE,
  SPSA qiskit, `FakeAthensV2`/`FakeMumbaiV2` pada 4 qubit.
  Hasil run mock **bukan** hasil fisik: angkanya hanya membuktikan alur.

## Yang diperiksa setelah run pertama

1. `ham`: `qiskit − analitik` per R harus ≈ 0 (< 0.05 mHa; jika tidak ada peringatan di log). Ini sekaligus
   memvalidasi `build_from_qiskit` untuk H2.
2. `diag` (`diagnostics/noise_coverage.json`): `noise_visible_cfg: true`, `layout_native_path: true`, dan
   `isa_two_qubit_ops.cx` = `logical_cx` (= reps × 3 = 9) tanpa SWAP.
3. `curve`: apakah 2000 baris sudah PLATEAU (tabel verdict di log).
4. `levelA`: kolom `err_mit_mHa` vs `err_noisy_mHa` di `levelA_summary.csv`.

## Keluaran (`out_h2/fp_<fingerprint>/`)

`results/`: `hamiltonian_summary.*`, `variance_ref.csv`, `variance_by_weight.csv`, `observable_sets.json`,
`train_metrics.csv`, `term_mae_summary.csv`, `term_mae_long.csv`, `learning_curve.csv`, `learning_curve_verdict.json`,
`theta_star.json`, `levelA.csv`, `levelA_summary.csv`, `levelB.csv`, `levelB_summary.csv`, `config_used.json`.
`figures/`: `fig1`–`fig6` (PNG + PDF). `diagnostics/noise_coverage.json`. Log waktu: `run_history_h2.log`.

## Perkiraan waktu (semua stage, config_h2.yaml, 4 worker)

Waktu per simulasi Aer **belum terukur** (sandbox saya tanpa Aer). Ukur di mesin Anda: `python run_h2.py --stage plan --benchmark`
mencetak baris/detik per proses **dan tabel waktu per stage** untuk konfigurasi aktif. Hitungan manual (t = detik per PUB per proses):

* data: 10 200 × t / workers · levelA: ≈ 1 680 × t (336 noisy + ZNE ≈ 5× biaya noisy per suku), satu proses
* levelB: 1.47 × 10⁶ PUB = 20 tugas (R, run) × 73 570 PUB; wall = ⌈20 / workers⌉ × 73 570 × t
* train + mae + curve: ≈ 1–3 menit

| t per PUB | data | levelA | levelB (4 worker) | levelB (8 worker) | TOTAL (4 worker) |
|---|---|---|---|---|---|
| 20 ms | ≈ 1 menit | ≈ 1 menit | ≈ 2.0 jam | ≈ 1.2 jam | ≈ 2.1 jam |
| 50 ms | ≈ 2 menit | ≈ 1.5 menit | ≈ 5.1 jam | ≈ 3.1 jam | ≈ 5.2 jam |
| 100 ms | ≈ 4 menit | ≈ 3 menit | ≈ 10.2 jam | ≈ 6.1 jam | ≈ 10.3 jam |

Level B mendominasi (> 95%). Pemotongan: `--set levelB.maxiter=125` (SPSA paper H2) → ≈ 3.5× lebih cepat;
`--set levelB.n_runs=10` → 2× lebih cepat; `levelB.enabled=false` melewatinya sama sekali. Level B juga bisa dijalankan
terpisah (`--stage levelB`) dan dapat dilanjutkan.