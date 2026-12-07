"""
hamiltonian.py -- Hamiltonian LiH (dan H2/sintetis untuk selftest)
================================================================================
Problem = daftar suku Pauli + koefisien + konstanta (identitas + energy shift) +
metadata sektor partikel + energi dasar eksak di sektor yang benar. Disimpan ke
cache JSON agar PySCF/qiskit-nature hanya dipanggil sekali per (active_space, R).

Active space (STO-3G, JW):
  6q   freeze core (Li 1s) + remove orbital [3, 4] (dua orbital pi)  -> 6 qubit
  10q  freeze core saja                                               -> 10 qubit
  12q  full space                                                     -> 12 qubit

Catatan: build_from_qiskit() memakai qiskit-nature 0.7.x (sama dengan lih_pilot.py,
yang sudah dijalankan penulis untuk 6q). Jalur h2_builtin dan synthetic hanya untuk
menguji alur tanpa qiskit/pyscf (selftest), BUKAN untuk hasil paper.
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

ACTIVE_SPACES = {
    "6q":  dict(freeze_core=True,  remove=[3, 4]),
    "10q": dict(freeze_core=True,  remove=None),
    "12q": dict(freeze_core=False, remove=None),
}
ATOM = "Li 0 0 0; H 0 0 {r}"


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
def build_from_qiskit(active_space: str, r: float) -> Problem:
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.transformers import FreezeCoreTransformer
    from qiskit_nature.units import DistanceUnit

    spec = ACTIVE_SPACES[active_space]
    problem = PySCFDriver(atom=ATOM.format(r=r), basis="sto3g", charge=0, spin=0,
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
    prob = Problem(name=f"LiH-{active_space}", bond_length=float(r), n_qubits=n, labels=labels,
                   coeffs=coeffs, identity=id_c, shift=shift, particles=(int(na), int(nb)),
                   n_spatial=n_sp, meta=dict(source="qiskit-nature/pyscf", basis="sto3g",
                                             mapper="jordan_wigner"))
    return _finish(prob)


# ----------------------------------------------------------------------------
# Jalur tanpa qiskit (selftest)
# ----------------------------------------------------------------------------
def h2_builtin_problem() -> Problem:
    """H2 STO-3G JW 4 qubit, R = 1.4 bohr, dari integral molekul (lihat lih_pilot_vqe.h2_builtin)."""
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
    h = np.diag([-1.2528, -0.4756])
    J11, J22, J12, K12 = 0.6746, 0.6975, 0.6636, 0.1813
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0], eri[1, 1, 1, 1] = J11, J22
    eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = J12
    eri[0, 1, 0, 1] = eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = eri[1, 0, 1, 0] = K12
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
    prob = Problem(name="H2-builtin(SELFTEST)", bond_length=0.741, n_qubits=n, labels=labels,
                   coeffs=coeffs, identity=id_c, shift=1 / 1.4, particles=(1, 1), n_spatial=2,
                   meta=dict(source="builtin"))
    return _finish(prob)


def synthetic_problem(n_qubits: int = 6, n_terms: int = 60, seed: int = 0) -> Problem:
    """Hamiltonian acak (Hermitian, tanpa makna fisik) untuk menguji alur 6 qubit."""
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
    if src == "h2_builtin":
        return h2_builtin_problem()
    if src == "synthetic":
        return synthetic_problem(n_qubits=6, n_terms=60, seed=cfg["seed"])
    aspace = active_space or mol["active_space"]
    os.makedirs(mol["cache_dir"], exist_ok=True)
    path = os.path.join(mol["cache_dir"], f"problem_LiH_{aspace}_R{r:.3f}.json")
    if os.path.exists(path):
        return Problem.from_dict(load_json(path))
    log.info(f"Membangun Hamiltonian LiH {aspace} R={r} Å (qiskit-nature + PySCF) ...")
    prob = build_from_qiskit(aspace, r)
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
    """Stage `ham`: bangun/cached semua R, ringkas, dan (opsional) kuantifikasi galat reduksi
    terhadap FCI 12 qubit penuh (mengisi [TBD] di draft paper)."""
    import pandas as pd

    problems = get_problems(cfg)
    rows = []
    for r, p in problems.items():
        w = np.array([sum(c != "I" for c in l) for l in p.labels])
        row = dict(R=r, n_qubits=p.n_qubits, n_terms=len(p.labels),
                   weight_counts={int(k): int((w == k).sum()) for k in sorted(set(w))},
                   energy_shift=p.shift, identity=p.identity,
                   E_el_sector=p.E_el_sector, E_el_global=p.E_el_global,
                   sector_gap=p.E_el_global - p.E_el_sector, E_exact_total=p.E_exact)
        if (cfg["molecule"]["source"] == "qiskit" and cfg["molecule"]["full_space_check"]
                and cfg["molecule"]["active_space"] != "12q"):
            full = get_problem(cfg, r, active_space="12q")
            row["E_full_12q_total"] = full.E_exact
            row["reduction_error_mHa"] = (p.E_exact - full.E_exact) * 1e3
        rows.append(row)
        log.info(f"R={r}: n_qubits={p.n_qubits} terms={len(p.labels)} E_exact={p.E_exact:.8f} Ha"
                 + (f" | galat reduksi vs 12q = {row['reduction_error_mHa']:.3f} mHa"
                    if "reduction_error_mHa" in row else ""))
        if abs(row["sector_gap"]) > 1e-8:
            log.warning(f"R={r}: global min beda dari sektor benar (gap {row['sector_gap']:.3e}); "
                        f"referensi memakai SEKTOR benar.")
    save_json(rows, paths.file("results", "hamiltonian_summary.json"))
    pd.DataFrame(rows).to_csv(paths.file("results", "hamiltonian_summary.csv"), index=False)
    return problems
