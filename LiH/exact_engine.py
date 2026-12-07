"""
exact_engine.py -- mesin statevector NumPy (tanpa qiskit)
================================================================================
Dipakai untuk: exact variance, energi dasar eksak per sektor partikel, theta*
(L-BFGS-B dengan gradien parameter-shift eksak), label "ideal" noise-free, dan
evaluator ideal. Logika Pauli/ansatz identik dengan lih_pilot.py (sudah divalidasi
terhadap Fig. 8 paper untuk H2 dan terhadap qiskit n_local lewat --check-qiskit).

Konvensi label = Qiskit: karakter paling kiri = qubit tertinggi.
Ansatz = n_local(rotation_blocks=['ry'], entanglement='linear', reps): R+1 lapisan
RY, R lapisan CX/CZ linear; theta[layer*n + qubit].
================================================================================
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize


def popcount(x) -> np.ndarray:
    x = np.array(x, dtype=np.int64, copy=True)
    c = np.zeros_like(x)
    while x.any():
        c += x & 1
        x >>= 1
    return c


def pauli_masks(label: str):
    n = len(label)
    xm = zm = ny = 0
    for p, ch in enumerate(label):
        q = n - 1 - p
        if ch in "XY":
            xm |= 1 << q
        if ch in "ZY":
            zm |= 1 << q
        if ch == "Y":
            ny += 1
    return xm, zm, ny


def pauli_expectations(Psi: np.ndarray, labels: list[str]) -> np.ndarray:
    """<psi|P|psi> untuk tiap psi (baris Psi) dan tiap label. Return (M, T)."""
    M, dim = Psi.shape
    idx = np.arange(dim)
    pc = popcount(idx)
    conj = Psi.conj()
    out = np.empty((M, len(labels)))
    for t, lab in enumerate(labels):
        xm, zm, ny = pauli_masks(lab)
        sign = 1 - 2 * (pc[idx & zm] & 1)
        coef = (1j) ** ny * sign
        out[:, t] = (conj[:, idx ^ xm] * coef * Psi).sum(axis=1).real
    return out


def _apply_ry(Psi: np.ndarray, q: int, theta: np.ndarray, n: int) -> np.ndarray:
    M = Psi.shape[0]
    T = Psi.reshape(M, 1 << (n - q - 1), 2, 1 << q)
    c = np.cos(theta / 2)[:, None, None]
    s = np.sin(theta / 2)[:, None, None]
    a0, a1 = T[:, :, 0, :], T[:, :, 1, :]
    out = np.empty_like(T)
    out[:, :, 0, :] = c * a0 - s * a1
    out[:, :, 1, :] = s * a0 + c * a1
    return out.reshape(M, -1)


def ansatz_states(thetas: np.ndarray, n: int, reps: int, ent: str = "cx",
                  init_index: int = 0) -> np.ndarray:
    thetas = np.atleast_2d(np.asarray(thetas, float))
    M = thetas.shape[0]
    dim = 1 << n
    Psi = np.zeros((M, dim), dtype=complex)
    Psi[:, init_index] = 1.0
    idx = np.arange(dim)
    for layer in range(reps + 1):
        for q in range(n):
            Psi = _apply_ry(Psi, q, thetas[:, layer * n + q], n)
        if layer < reps:
            for c in range(n - 1):
                t = c + 1
                if ent == "cx":
                    Psi = Psi[:, idx ^ (((idx >> c) & 1) << t)]
                elif ent == "cz":
                    Psi = Psi * (1 - 2 * (((idx >> c) & 1) & ((idx >> t) & 1)))
                else:
                    raise ValueError(ent)
    return Psi


# ----------------------------------------------------------------------------
# Hamiltonian sparse + sektor partikel
# ----------------------------------------------------------------------------
def hamiltonian_sparse(labels, coeffs, n: int) -> sp.csr_matrix:
    dim = 1 << n
    idx = np.arange(dim)
    pc = popcount(idx)
    rows, cols, data = [], [], []
    for lab, c in zip(labels, coeffs):
        xm, zm, ny = pauli_masks(lab)
        sign = 1 - 2 * (pc[idx & zm] & 1)
        rows.append(idx ^ xm)
        cols.append(idx)
        data.append(c * (1j) ** ny * sign)
    return sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim)).tocsr()


def sector_indices(n_spatial: int, na: int, nb: int) -> np.ndarray:
    """Basis state sektor (na alpha, nb beta); urutan qiskit-nature: blok alpha lalu beta."""
    dim = 1 << (2 * n_spatial)
    idx = np.arange(dim)
    pa = popcount(idx & ((1 << n_spatial) - 1))
    pb = popcount(idx >> n_spatial)
    return idx[(pa == na) & (pb == nb)]


def exact_energies(Hs: sp.csr_matrix, n_sp: int | None, na: int | None, nb: int | None):
    """(E_sector, E_global); jika n_sp None (Hamiltonian sintetis) sektor = global."""
    from scipy.sparse.linalg import eigsh
    dim = Hs.shape[0]
    if dim <= 1024:
        e_glob = float(np.linalg.eigvalsh(Hs.toarray())[0])
    else:
        e_glob = float(eigsh(Hs, k=1, which="SA", return_eigenvectors=False)[0])
    if n_sp is None:
        return e_glob, e_glob
    sec = sector_indices(n_sp, na, nb)
    e_sec = float(np.linalg.eigvalsh(Hs[sec][:, sec].toarray())[0])
    return e_sec, e_glob


# ----------------------------------------------------------------------------
# Objective VQE noiseless (energi + gradien parameter-shift eksak)
# ----------------------------------------------------------------------------
class Objective:
    def __init__(self, Hs, n: int, reps: int, ent: str = "cx", init_index: int = 0):
        self.Hs, self.n, self.reps, self.ent, self.init = Hs, n, reps, ent, init_index
        self.n_params = n * (reps + 1)

    def energies(self, theta_batch: np.ndarray) -> np.ndarray:
        Psi = ansatz_states(theta_batch, self.n, self.reps, self.ent, self.init)
        HPsi = (self.Hs @ Psi.T).T
        return np.real(np.einsum("bi,bi->b", Psi.conj(), HPsi))

    def energy(self, theta) -> float:
        return float(self.energies(np.asarray(theta, float)[None, :])[0])

    def value_and_grad(self, theta):
        P = self.n_params
        batch = np.tile(theta, (2 * P + 1, 1))
        ar = np.arange(P)
        batch[1 + 2 * ar, ar] += np.pi / 2
        batch[2 + 2 * ar, ar] -= np.pi / 2
        E = self.energies(batch)
        return E[0], 0.5 * (E[1::2] - E[2::2])


def optimize_theta(obj: Objective, restarts: int, rng: np.random.Generator,
                   x0_range=(-np.pi, np.pi)):
    """theta* = minimum noiseless terbaik dari beberapa restart L-BFGS-B.
    Return (theta_star, E_min, semua_E). theta* di-wrap ke [-pi, pi] (RY periodik 2pi
    hingga fase global, sehingga ekspektasi tidak berubah)."""
    best_x, best_e, all_e = None, np.inf, []
    for _ in range(restarts):
        x0 = rng.uniform(x0_range[0], x0_range[1], obj.n_params)
        res = minimize(lambda t: obj.value_and_grad(t), x0, jac=True, method="L-BFGS-B")
        all_e.append(float(res.fun))
        if res.fun < best_e:
            best_e, best_x = float(res.fun), res.x
    best_x = (best_x + np.pi) % (2 * np.pi) - np.pi
    return best_x, best_e, all_e


# ----------------------------------------------------------------------------
# Evaluator ideal (noise-free, eksak)
# ----------------------------------------------------------------------------
class IdealExact:
    """Antarmuka evaluator: pair_expectations / term_expectations / batch_term_expectations."""
    name = "ideal_exact"

    def __init__(self, n: int, reps: int, ent: str = "cx"):
        self.n, self.reps, self.ent = n, reps, ent

    def pair_expectations(self, labels, thetas) -> np.ndarray:
        """Tiap baris punya (label_i, theta_i) sendiri. Return (B,)."""
        thetas = np.atleast_2d(np.asarray(thetas, float))
        labels = np.asarray(labels)
        Psi = ansatz_states(thetas, self.n, self.reps, self.ent)
        out = np.empty(len(labels))
        for lab in np.unique(labels):
            rows = np.where(labels == lab)[0]
            out[rows] = pauli_expectations(Psi[rows], [str(lab)])[:, 0]
        return out

    def batch_term_expectations(self, labels, thetas) -> np.ndarray:
        """(B, T): semua label untuk tiap theta."""
        Psi = ansatz_states(np.atleast_2d(thetas), self.n, self.reps, self.ent)
        return pauli_expectations(Psi, list(labels))

    def term_expectations(self, labels, theta) -> np.ndarray:
        return self.batch_term_expectations(labels, np.asarray(theta, float)[None, :])[0]
