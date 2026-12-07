"""
hamiltonian.py -- Hamiltonian molekul (H2 utama; LiH tetap didukung) untuk pipeline Pi-QEM / RF-QEM
================================================================================
Problem = daftar suku Pauli + koefisien + konstanta (identitas + energy shift) +
metadata sektor partikel + energi dasar eksak di sektor yang benar. Disimpan ke
cache JSON agar PySCF/qiskit-nature hanya dipanggil sekali per (molekul, active_space, R).

Sumber Hamiltonian (`molecule.source`):
  qiskit        qiskit-nature 0.7.x + PySCF, STO-3G, Jordan-Wigner (jalur PRODUKSI, sama dgn H2 paper)
  h2_analytic   H2 STO-3G dihitung langsung (integral Gaussian s, NumPy murni), TANPA PySCF.
                Dipakai sebagai (a) cross-check jalur qiskit pada stage `ham` dan (b) pengganti bila
                PySCF tidak terpasang. Tanda koefisien beberapa suku bisa beda dari qiskit-nature
                (konvensi tanda orbital) tetapi spektrum/energi identik.
  h2_builtin    H2 pada R = 1.4 bohr dari integral tetap (selftest saja)
  synthetic     Hamiltonian acak (selftest saja)

H2 (STO-3G, JW): 4 qubit, 2 orbital spasial, 1 alpha + 1 beta. 14 suku non-identitas
(weight {1: 4, 2: 6, 4: 4}) + identitas. Tidak ada reduksi active space (4q = ruang penuh).
LiH: 6q = freeze core + remove orbital [3, 4]; 10q = freeze core; 12q = penuh.
================================================================================
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field

import numpy as np

from common import get_logger, load_json, save_json
from exact_engine import exact_energies, hamiltonian_sparse

log = get_logger("hamiltonian")

MOLECULES = {
    "H2": dict(atom="H 0 0 0; H 0 0 {r}", full_space="4q",
               spaces={"4q": dict(freeze_core=False, remove=None)}),
    "LiH": dict(atom="Li 0 0 0; H 0 0 {r}", full_space="12q",
                spaces={"6q": dict(freeze_core=True, remove=[3, 4]),
                        "10q": dict(freeze_core=True, remove=None),
                        "12q": dict(freeze_core=False, remove=None)}),
}
BOHR_ANG = 0.52917721092       # konstanta konversi PySCF (Å per bohr)


@dataclass
class Problem:
    name: str
    bond_length: float
    n_qubits: int
    labels: list            # suku non-identitas
    coeffs: np.ndarray      # koefisien (real) untuk labels
    identity: float         # koefisien identitas
    shift: float            # nuclear repulsion + frozen core (konstanta)
    particles: tuple | None  # (n_alpha, n_beta) atau None (sintetis)
    n_spatial: int | None
    E_el_sector: float = np.nan   # energi dasar elektronik di sektor yang benar (tanpa konstanta)
    E_el_global: float = np.nan
    meta: dict = field(default_factory=dict)

    @property
    def const(self) -> float:
        """Konstanta yang ditambahkan ke Σ c_k <P_k> untuk mendapat energi total."""
        return self.identity + self.shift

    @property
    def E_exact(self) -> float:
        """Energi total eksak (sektor benar) = referensi error."""
        return self.E_el_sector + self.shift

    def coeff_vector(self, labels) -> np.ndarray:
        d = dict(zip(self.labels, self.coeffs))
        return np.array([d.get(l, 0.0) for l in labels])

    def to_dict(self) -> dict:
        d = dict(name=self.name, bond_length=self.bond_length, n_qubits=self.n_qubits,
                 labels=list(self.labels), coeffs=[float(c) for c in self.coeffs],
                 identity=float(self.identity), shift=float(self.shift),
                 particles=list(self.particles) if self.particles else None,
                 n_spatial=self.n_spatial, E_el_sector=float(self.E_el_sector),
                 E_el_global=float(self.E_el_global), meta=self.meta)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Problem":
        return Problem(
            name=d["name"], bond_length=d["bond_length"], n_qubits=d["n_qubits"],
            labels=d["labels"], coeffs=np.array(d["coeffs"]), identity=d["identity"],
            shift=d["shift"], particles=tuple(d["particles"]) if d["particles"] else None,
            n_spatial=d["n_spatial"], E_el_sector=d["E_el_sector"],
            E_el_global=d["E_el_global"], meta=d.get("meta", {}))


def _split_identity(labels, coeffs, n):
    ident = "I" * n
    keep = np.abs(coeffs) > 1e-10
    labels = [l for l, k in zip(labels, keep) if k]
    coeffs = np.asarray(coeffs)[keep]
    id_c = float(sum(c for l, c in zip(labels, coeffs) if l == ident))
    pairs = [(l, float(c)) for l, c in zip(labels, coeffs) if l != ident]
    return [p[0] for p in pairs], np.array([p[1] for p in pairs]), id_c


def _finish(prob: Problem) -> Problem:
    Hs = hamiltonian_sparse(prob.labels + ["I" * prob.n_qubits],
                            list(prob.coeffs) + [prob.identity], prob.n_qubits)
    na, nb = prob.particles if prob.particles else (None, None)
    prob.E_el_sector, prob.E_el_global = exact_energies(Hs, prob.n_spatial, na, nb)
    return prob


# ----------------------------------------------------------------------------
# qiskit-nature (produksi)
# ----------------------------------------------------------------------------
def build_from_qiskit(molecule: str, active_space: str, r: float) -> Problem:
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.transformers import FreezeCoreTransformer
    from qiskit_nature.units import DistanceUnit

    mol = MOLECULES[molecule]
    if active_space not in mol["spaces"]:
        raise ValueError(f"active_space '{active_space}' tidak dikenal untuk {molecule}: "
                         f"pilihan {list(mol['spaces'])}")
    spec = mol["spaces"][active_space]
    problem = PySCFDriver(atom=mol["atom"].format(r=r), basis="sto3g", charge=0, spin=0,
                          unit=DistanceUnit.ANGSTROM).run()
    if spec["freeze_core"] or spec["remove"]:
        problem = FreezeCoreTransformer(freeze_core=spec["freeze_core"],
                                        remove_orbitals=spec["remove"]).transform(problem)
    qop = JordanWignerMapper().map(problem.hamiltonian.second_q_op()).simplify()
    shift = float(sum(problem.hamiltonian.constants.values()))
    na, nb = problem.num_particles
    n_sp = int(problem.num_spatial_orbitals)
    n = 2 * n_sp
    labels, coeffs, id_c = _split_identity(qop.paulis.to_labels(), np.real(qop.coeffs), n)
    prob = Problem(name=f"{molecule}-{active_space}", bond_length=float(r), n_qubits=n, labels=labels,
                   coeffs=coeffs, identity=id_c, shift=shift, particles=(int(na), int(nb)),
                   n_spatial=n_sp, meta=dict(source="qiskit-nature/pyscf", basis="sto3g",
                                             mapper="jordan_wigner"))
    return _finish(prob)


# ----------------------------------------------------------------------------
# H2: dari integral molekul -> Hamiltonian qubit JW (dipakai builtin dan analytic)
# ----------------------------------------------------------------------------
def _h2_qubit_problem(h: np.ndarray, eri: np.ndarray, shift: float, name: str,
                      bond_length: float, meta: dict) -> Problem:
    """h[p,q] integral satu-elektron MO (2x2); eri[p,q,r,s] = (pq|rs) notasi chemist (2x2x2x2).
    Urutan spin-orbital = qiskit-nature: blok alpha (0,1) lalu beta (2,3); qubit 0 = karakter paling kanan."""
    n, n_sp = 4, 2
    I2 = np.eye(2)
    mats = dict(I=I2, X=np.array([[0, 1], [1, 0]], complex),
                Y=np.array([[0, -1j], [1j, 0]]), Z=np.diag([1.0, -1.0]).astype(complex))
    sm = np.array([[0, 1], [0, 0]], complex)

    def op_on(d):
        out = np.eye(1)
        for q in reversed(range(n)):
            out = np.kron(out, d.get(q, I2))
        return out

    a = [op_on({**{q: mats["Z"] for q in range(p)}, p: sm}) for p in range(n)]
    ad = [m.conj().T for m in a]
    so = lambda P: (P % n_sp, P // n_sp)
    H = np.zeros((16, 16), complex)
    for P, Q in itertools.product(range(n), repeat=2):
        (p, sP), (q, sQ) = so(P), so(Q)
        if sP == sQ:
            H += h[p, q] * ad[P] @ a[Q]
    for P, Q, R, S in itertools.product(range(n), repeat=4):
        (p, sP), (q, sQ), (r, sR), (s, sS) = so(P), so(Q), so(R), so(S)
        if sP == sR and sQ == sS:
            H += 0.5 * eri[p, r, q, s] * ad[P] @ ad[Q] @ a[S] @ a[R]
    labels, coeffs = [], []
    for lab in itertools.product("IXYZ", repeat=n):
        P = np.eye(1)
        for c in lab:
            P = np.kron(P, mats[c])
        c = np.trace(P @ H).real / 16
        if abs(c) > 1e-10:
            labels.append("".join(lab)); coeffs.append(c)
    labels, coeffs, id_c = _split_identity(labels, np.array(coeffs), n)
    prob = Problem(name=name, bond_length=bond_length, n_qubits=n, labels=labels,
                   coeffs=coeffs, identity=id_c, shift=shift, particles=(1, 1), n_spatial=2,
                   meta=meta)
    return _finish(prob)


def h2_builtin_problem() -> Problem:
    """H2 STO-3G JW 4 qubit, R = 1.4 bohr, integral tetap (selftest)."""
    h = np.diag([-1.2528, -0.4756])
    J11, J22, J12, K12 = 0.6746, 0.6975, 0.6636, 0.1813
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0], eri[1, 1, 1, 1] = J11, J22
    eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = J12
    eri[0, 1, 0, 1] = eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = eri[1, 0, 1, 0] = K12
    return _h2_qubit_problem(h, eri, 1 / 1.4, "H2-builtin(SELFTEST)", 0.741, dict(source="builtin"))


# ----------------------------------------------------------------------------
# H2 analitik (tanpa PySCF): STO-3G, 2 fungsi basis 1s, integral Gaussian primitif
# ----------------------------------------------------------------------------
_STO3G_ALPHA = np.array([3.42525091, 0.62391373, 0.16885540])   # eksponen 1s H (zeta = 1.24 sudah termasuk)
_STO3G_COEF = np.array([0.15432897, 0.53532814, 0.44463454])    # koefisien kontraksi (primitif ternormalisasi)


def _F0(t: float) -> float:
    from scipy.special import erf
    return 1.0 if t < 1e-12 else 0.5 * np.sqrt(np.pi / t) * erf(np.sqrt(t))


def h2_mo_integrals(r_bohr: float):
    """(h_mo, eri_mo, e_nuc) untuk H2 STO-3G pada jarak r_bohr.
    MO dari simetri: sigma_g = (φ1+φ2)/√(2(1+S)), sigma_u = (φ1-φ2)/√(2(1-S))."""
    a = _STO3G_ALPHA
    c = _STO3G_COEF * (2 * a / np.pi) ** 0.75
    cent = [np.zeros(3), np.array([0.0, 0.0, r_bohr])]

    def pair(ai, A, aj, B):
        p = ai + aj
        P = (ai * A + aj * B) / p
        K = np.exp(-ai * aj / p * np.dot(A - B, A - B))
        return p, P, K

    n = 2
    S = np.zeros((n, n)); T = np.zeros((n, n)); V = np.zeros((n, n))
    for m in range(n):
        for k in range(n):
            r2 = float(np.dot(cent[m] - cent[k], cent[m] - cent[k]))
            for i, j in itertools.product(range(3), repeat=2):
                w = c[i] * c[j]
                p, P, K = pair(a[i], cent[m], a[j], cent[k])
                s = (np.pi / p) ** 1.5 * K
                mu = a[i] * a[j] / p
                S[m, k] += w * s
                T[m, k] += w * mu * (3 - 2 * mu * r2) * s
                for C in cent:                      # tarikan inti Z = 1 di kedua pusat
                    V[m, k] += -w * 2 * np.pi / p * K * _F0(p * float(np.dot(P - C, P - C)))
    ao = np.zeros((n, n, n, n))
    for m, k, l, s_ in itertools.product(range(n), repeat=4):
        val = 0.0
        for i, j, x, y in itertools.product(range(3), repeat=4):
            p, P, Kab = pair(a[i], cent[m], a[j], cent[k])
            q, Q, Kcd = pair(a[x], cent[l], a[y], cent[s_])
            val += (c[i] * c[j] * c[x] * c[y] * 2 * np.pi ** 2.5 / (p * q * np.sqrt(p + q)) * Kab * Kcd
                    * _F0(p * q / (p + q) * float(np.dot(P - Q, P - Q))))
        ao[m, k, l, s_] = val
    s12 = S[0, 1]
    cg, cu = 1 / np.sqrt(2 * (1 + s12)), 1 / np.sqrt(2 * (1 - s12))
    C = np.array([[cg, cu], [cg, -cu]])
    h_mo = C.T @ (T + V) @ C
    eri_mo = np.einsum("mkls,mp,kq,lr,st->pqrt", ao, C, C, C, C, optimize=True)
    return h_mo, eri_mo, 1.0 / r_bohr


def h2_analytic_problem(r_ang: float) -> Problem:
    h, eri, e_nuc = h2_mo_integrals(r_ang / BOHR_ANG)
    return _h2_qubit_problem(h, eri, e_nuc, "H2-4q(analytic)", float(r_ang),
                             dict(source="analytic STO-3G", basis="sto3g", mapper="jordan_wigner"))


# ----------------------------------------------------------------------------
# Hamiltonian sintetis (selftest)
# ----------------------------------------------------------------------------
def synthetic_problem(n_qubits: int = 6, n_terms: int = 60, seed: int = 0) -> Problem:
    """Hamiltonian acak (Hermitian, tanpa makna fisik) untuk menguji alur."""
    rng = np.random.default_rng(seed)
    labels = set()
    while len(labels) < n_terms:
        w = int(rng.integers(1, n_qubits + 1))
        pos = rng.choice(n_qubits, size=w, replace=False)
        lab = ["I"] * n_qubits
        for p in pos:
            lab[p] = rng.choice(list("XYZ"))
        labels.add("".join(lab))
    labels = sorted(labels)
    coeffs = rng.normal(0, 0.2, len(labels))
    prob = Problem(name="synthetic(SELFTEST)", bond_length=0.0, n_qubits=n_qubits, labels=labels,
                   coeffs=coeffs, identity=-1.0, shift=0.0, particles=None, n_spatial=None,
                   meta=dict(source="synthetic"))
    return _finish(prob)


# ----------------------------------------------------------------------------
# Akses terpadu + cache
# ----------------------------------------------------------------------------
def get_problem(cfg: dict, r: float, active_space: str | None = None) -> Problem:
    mol = cfg["molecule"]
    src = mol["source"]
    name = mol.get("name", "H2")
    if src == "h2_builtin":
        return h2_builtin_problem()
    if src == "h2_analytic":
        return h2_analytic_problem(r)
    if src == "synthetic":
        return synthetic_problem(n_qubits=6, n_terms=60, seed=cfg["seed"])
    aspace = active_space or mol["active_space"]
    os.makedirs(mol["cache_dir"], exist_ok=True)
    path = os.path.join(mol["cache_dir"], f"problem_{name}_{aspace}_R{r:.3f}.json")
    if os.path.exists(path):
        return Problem.from_dict(load_json(path))
    log.info(f"Membangun Hamiltonian {name} {aspace} R={r} Å (qiskit-nature + PySCF) ...")
    prob = build_from_qiskit(name, aspace, r)
    save_json(prob.to_dict(), path)
    return prob


def get_problems(cfg: dict) -> dict:
    """{R: Problem} untuk semua bond length (termasuk R referensi)."""
    mol = cfg["molecule"]
    rs = sorted(set(float(x) for x in mol["bond_lengths"]) | {float(mol["reference_bond_length"])})
    return {r: get_problem(cfg, r) for r in rs}


def union_labels(problems: dict, ref_r: float) -> list:
    """Label referensi lebih dulu (urutan stabil), lalu label tambahan dari R lain."""
    ref = list(problems[ref_r].labels)
    seen = set(ref)
    for r, p in problems.items():
        for l in p.labels:
            if l not in seen:
                ref.append(l); seen.add(l)
    return ref


def run_stage(cfg: dict, paths) -> dict:
    """Stage `ham`: bangun/cached semua R dan ringkas. Tambahan:
       * H2 + source qiskit: cross-check energi terhadap builder analitik (tanpa PySCF);
       * LiH tereduksi: galat reduksi terhadap FCI ruang penuh (bila full_space_check)."""
    import pandas as pd

    mol = cfg["molecule"]
    name = mol.get("name", "H2")
    problems = get_problems(cfg)
    rows = []
    for r, p in problems.items():
        w = np.array([sum(c != "I" for c in l) for l in p.labels])
        row = dict(R=r, n_qubits=p.n_qubits, n_terms=len(p.labels),
                   weight_counts={int(k): int((w == k).sum()) for k in sorted(set(w))},
                   energy_shift=p.shift, identity=p.identity,
                   E_el_sector=p.E_el_sector, E_el_global=p.E_el_global,
                   sector_gap=p.E_el_global - p.E_el_sector, E_exact_total=p.E_exact)
        extra = ""
        full_key = MOLECULES[name]["full_space"] if name in MOLECULES else None
        if mol["source"] == "qiskit" and mol["full_space_check"] and mol["active_space"] != full_key:
            full = get_problem(cfg, r, active_space=full_key)
            row["E_full_total"] = full.E_exact
            row["reduction_error_mHa"] = (p.E_exact - full.E_exact) * 1e3
            extra += f" | galat reduksi vs {full_key} = {row['reduction_error_mHa']:.3f} mHa"
        if mol["source"] == "qiskit" and name == "H2":
            ref = h2_analytic_problem(r)
            row["E_analytic_total"] = ref.E_exact
            row["qiskit_vs_analytic_mHa"] = (p.E_exact - ref.E_exact) * 1e3
            extra += f" | qiskit - analitik = {row['qiskit_vs_analytic_mHa']:+.5f} mHa"
            if abs(row["qiskit_vs_analytic_mHa"]) > 0.05:
                log.warning(f"R={r}: energi qiskit-nature dan builder analitik berbeda > 0.05 mHa; "
                            f"periksa versi PySCF / basis / unit.")
        rows.append(row)
        log.info(f"R={r}: n_qubits={p.n_qubits} terms={len(p.labels)} weights={row['weight_counts']} "
                 f"E_exact={p.E_exact:.8f} Ha" + extra)
        if abs(row["sector_gap"]) > 1e-8:
            log.warning(f"R={r}: global min beda dari sektor benar (gap {row['sector_gap']:.3e}); "
                        f"referensi memakai SEKTOR benar.")
    save_json(rows, paths.file("results", "hamiltonian_summary.json"))
    pd.DataFrame(rows).to_csv(paths.file("results", "hamiltonian_summary.csv"), index=False)
    return problems
