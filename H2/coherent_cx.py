"""
coherent_cx.py -- noise coherent CX (over-rotation ZX) sebagai LAPISAN TAMBAHAN di atas noise backend
================================================================================
Model: setelah setiap CX, terapkan unitary RZX(delta) = exp(-i delta/2 Z(control) (x) X(target)).
Ini commute dengan CX, jadi murni over-rotation. Infidelity gerbang rata-rata:
        r = (4/5) sin^2(delta/2)        <=>   delta = 2 asin(sqrt(5 r / 4))      (d = 4)
(sama dengan `coherent_angle` di noise.py; diverifikasi numerik di `_selftest`).

Konfigurasi (di bawah `noise:`, hanya untuk kind: fake_backend):
    coherent_cx:
      infidelity: 0.007      # ATAU  angle: 0.187  (radian)
      sign: 1                # +1 / -1: arah rotasi (default +1)

Kegunaan di NoisyAer.__init__ (kind fake_backend), tepat setelah NoiseModel.from_backend:
        self.noise_model = NoiseModel.from_backend(self.backend)
        from coherent_cx import add_coherent_cx
        add_coherent_cx(self.noise_model, nz.get("coherent_cx"), self.backend)
================================================================================
"""
from __future__ import annotations

import math


def angle_from_infidelity(r: float) -> float:
    """delta untuk RZX(delta) dengan infidelity rata-rata r (dua qubit, d = 4): r = (4/5) sin^2(delta/2)."""
    if not 0 < r < 0.8:
        raise ValueError(f"coherent_cx.infidelity harus di (0, 0.8): {r}")
    return 2 * math.asin(math.sqrt(r / 0.8))


def resolve_angle(spec) -> float:
    """spec: None/0 -> 0 ; angka -> infidelity ; dict(infidelity|angle, sign)."""
    if not spec:
        return 0.0
    if not isinstance(spec, dict):
        spec = dict(infidelity=float(spec))
    if ("angle" in spec) == ("infidelity" in spec):
        raise ValueError("coherent_cx: isi tepat satu dari `angle` atau `infidelity`")
    d = float(spec["angle"]) if "angle" in spec else angle_from_infidelity(float(spec["infidelity"]))
    return math.copysign(abs(d), spec.get("sign", 1))


def add_coherent_cx(noise_model, spec, backend) -> float:
    """Tambahkan RZX(delta) setelah tiap CX pada SEMUA edge coupling backend (dua arah).
    Aer menggabung (compose) dengan error cx yang sudah ada dari from_backend -> noise tetap aditif.
    Return delta (rad); 0.0 bila spec kosong."""
    delta = resolve_angle(spec)
    if delta == 0.0:
        return 0.0
    from qiskit.circuit.library import RZXGate
    from qiskit.quantum_info import Operator
    from qiskit_aer.noise import coherent_unitary_error

    if "cx" not in noise_model.basis_gates:
        raise ValueError(f"backend tidak punya basis gate 'cx' (basis: {noise_model.basis_gates}); "
                         f"coherent_cx hanya untuk backend berbasis CX")
    err = coherent_unitary_error(Operator(RZXGate(delta)))
    for a, b in sorted({tuple(e) for e in backend.coupling_map.get_edges()}):
        noise_model.add_quantum_error(err, ["cx"], [a, b], warnings=False)     # a = control, b = target
    return delta


# ----------------------------------------------------------------------------
def _selftest():
    import numpy as np
    from scipy.linalg import expm

    Z = np.diag([1, -1]).astype(complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    for r in (0.002, 0.007, 0.012):
        d = angle_from_infidelity(r)
        U = expm(-0.5j * d * np.kron(Z, X))
        f_pro = abs(np.trace(U)) ** 2 / 16
        f_avg = (4 * f_pro + 1) / 5
        assert abs((1 - f_avg) - r) < 1e-12, (r, 1 - f_avg)
        print(f"infidelity {r:.3f} -> delta = {d:.5f} rad ({d / math.pi:.4f} pi)  [infidelity terukur {1 - f_avg:.6f}]")
    # koheren: amplitudo menjumlah linear, bukan kuadrat -> N CX berurutan ~ N^2 * r (bukan N * r)
    d = angle_from_infidelity(0.007)
    for n in (1, 3, 9):
        U = expm(-0.5j * n * d * np.kron(Z, X))
        f_avg = (4 * abs(np.trace(U)) ** 2 / 16 + 1) / 5
        print(f"{n} CX berurutan: infidelity {1 - f_avg:.5f}  (= {(1 - f_avg) / 0.007:.2f} x r)")
    assert resolve_angle(None) == 0.0 and resolve_angle(dict(angle=0.1, sign=-1)) == -0.1
    try:
        resolve_angle(dict(angle=0.1, infidelity=0.01)); raise SystemExit("harusnya error")
    except ValueError:
        pass
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
