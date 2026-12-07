"""
physical_projection.py -- proyeksi nilai ekspektasi hasil QEM ke state fisik (rho >= 0, tr rho = 1)
================================================================================
Masalah: energi mitigated E_mit = const + sum_k c_k <P_k>_mit tidak berasal dari density matrix
fisik, sehingga bisa < E_0 (melanggar variational principle). Bila E_mit dipakai sebagai cost
SPSA, optimizer akan "mengeksploitasi" bias model (reward hacking) dan theta akhir menjadi buruk.

Solusi: cari rho fisik yang paling konsisten dengan <P_k>_mit:
    rho* = argmin_{rho >= 0, tr rho = 1}  sum_k w_k (tr(rho P_k) - x_k)^2
lalu E_proj = const + sum_k c_k tr(rho* P_k)  >=  lambda_min(H)   (dijamin, karena rho* fisik).

Opsional: batasi rho ke sektor jumlah partikel N (mapping Jordan-Wigner: N = popcount bitstring),
sehingga E_proj >= E_0(sektor). Untuk mapping lain (parity / tapering) jangan pakai n_particles.

Parametrisasi rho = A A^dagger / tr(A A^dagger) (A kompleks d x d), diminimalkan dengan L-BFGS
(gradien analitik). Warm start dari solusi sebelumnya: panggilan berurutan dalam SPSA murah.
d = 2^n (atau dimensi sektor): H2-4q d=16 (sektor N=2: d=6), LiH-6q d=64 (sektor N=2: d=15).
================================================================================
"""
from __future__ import annotations

from functools import reduce

import numpy as np
from scipy.optimize import minimize

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def pauli_matrix(label: str) -> np.ndarray:
    """Matriks dense untuk label Qiskit (karakter paling kiri = qubit tertinggi)."""
    return reduce(np.kron, [_PAULI[ch] for ch in label])


def sector_indices(n: int, n_particles: int | None) -> np.ndarray:
    idx = np.arange(2 ** n)
    if n_particles is None:
        return idx
    pop = np.array([bin(i).count("1") for i in idx])
    return idx[pop == n_particles]


class PhysicalProjector:
    def __init__(self, labels, n_qubits: int, n_particles: int | None = None, tol: float = 1e-10):
        self.labels = list(labels)
        self.idx = sector_indices(n_qubits, n_particles)
        self.d = len(self.idx)
        sub = np.ix_(self.idx, self.idx)
        self.P = np.stack([pauli_matrix(l)[sub] for l in self.labels])     # (K, d, d), Hermitian
        self.tol = tol
        self._z = np.concatenate([np.eye(self.d).ravel(), np.zeros(self.d ** 2)])  # warm start

    def _unpack(self, z):
        d2 = self.d ** 2
        return (z[:d2] + 1j * z[d2:]).reshape(self.d, self.d)

    def _loss(self, z, x, w):
        A = self._unpack(z)
        t = np.real(np.vdot(A, A))                                # tr(A A^dag)
        PA = self.P @ A                                           # (K, d, d)
        f = np.real(np.einsum("ij,kij->k", A.conj(), PA)) / t     # tr(A^dag P_k A) / t
        r = f - x
        G = np.einsum("k,kij->ij", 2 * w * r, PA) - (2 * w * r * f).sum() * A
        G /= t                                                    # dL/dA*
        return float(np.sum(w * r * r)), np.concatenate([2 * G.real.ravel(), 2 * G.imag.ravel()])

    def fit(self, x, w=None):
        """x: <P_k> hasil QEM (urutan = labels). Return (expectation fisik, rho, residual RMS)."""
        x = np.clip(np.asarray(x, float), -1.0, 1.0)
        w = np.ones_like(x) if w is None else np.asarray(w, float)
        res = minimize(self._loss, self._z, args=(x, w), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=2000, ftol=self.tol, gtol=1e-9))
        self._z = res.x
        A = self._unpack(res.x)
        rho = A @ A.conj().T
        rho /= np.real(np.trace(rho))
        f = np.real(np.einsum("ij,kji->k", rho, self.P))
        return f, rho, float(np.sqrt(np.mean((f - x) ** 2)))

    def energy(self, x, coeffs, const, w=None):
        f, _, rms = self.fit(x, w)
        return float(const + np.dot(coeffs, f)), f, rms


# ----------------------------------------------------------------------------
def _selftest():
    rng = np.random.default_rng(0)
    n = 4
    labels = ["IIIZ", "IIZI", "IZII", "ZIII", "IIZZ", "IZIZ", "ZIIZ", "YYYY", "XXYY", "YYXX", "XXXX",
              "IZZI", "ZIZI", "ZZII"]
    c = rng.normal(0, 0.2, len(labels))
    H = sum(ci * pauli_matrix(l) for ci, l in zip(c, labels))
    for npart in (None, 2):
        pp = PhysicalProjector(labels, n, npart)
        Hs = H[np.ix_(pp.idx, pp.idx)]
        e0 = np.linalg.eigvalsh(Hs)[0]
        # 1) gradien analitik vs finite difference
        z = rng.normal(size=2 * pp.d ** 2)
        x = rng.uniform(-1, 1, len(labels))
        w = np.ones(len(labels))
        _, g = pp._loss(z, x, w)
        h = 1e-6
        gfd = np.array([(pp._loss(z + h * e, x, w)[0] - pp._loss(z - h * e, x, w)[0]) / (2 * h)
                        for e in np.eye(len(z))[:20]])
        assert np.allclose(g[:20], gfd, atol=1e-5), (g[:20], gfd)
        # 2) data fisik -> residual ~0 dan energi sama
        psi = rng.normal(size=pp.d) + 1j * rng.normal(size=pp.d)
        psi /= np.linalg.norm(psi)
        xt = np.real(np.einsum("i,kij,j->k", psi.conj(), pp.P, psi))
        f, rho, rms = pp.fit(xt)
        assert rms < 1e-4, rms
        # 3) data "over-corrected" (energi naif < E0) -> energi proyeksi >= E0
        viol = 0
        gs = np.linalg.eigh(Hs)[1][:, 0]
        x_gs = np.real(np.einsum("i,kij,j->k", gs.conj(), pp.P, gs))
        for _ in range(200):          # ground state + over-correction acak ke arah -sign(c)
            xb = x_gs - rng.uniform(0, 0.3) * np.sign(c) + rng.normal(0, 0.05, len(labels))
            e_naive = float(c @ xb)
            e_proj, f, _ = pp.energy(xb, c, 0.0)
            assert e_proj >= e0 - 1e-8, (e_proj, e0)
            viol += e_naive < e0
        print(f"sector N={npart}: d={pp.d}, gradien OK, fit fisik OK, {viol}/200 input naif < E0 "
              f"-> semua E_proj >= E0 ({e0:.4f})")


if __name__ == "__main__":
    _selftest()
