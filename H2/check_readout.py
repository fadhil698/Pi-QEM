#!/usr/bin/env python3
"""Cek readout error per qubit FakeLima dan FakeBelem langsung dari qiskit-ibm-runtime.
    pip install qiskit-ibm-runtime
    python check_readout.py
"""
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeLimaV2

H2_LAYOUT = [2, 1, 3, 4]      # physical qubit untuk q0..q3

for cls in (FakeLimaV2, FakeBelemV2):
    backend = cls()
    # properties() (asymmetric readout) tidak ada di semua versi; readout_error tetap dari target
    props = backend.properties() if hasattr(backend, "properties") else None
    print(f"\n{cls.__name__}  (kalibrasi: {getattr(props, 'last_update_date', '-')})")
    print(f"{'qubit':>5} {'readout_error':>14} {'P(0|1)':>8} {'P(1|0)':>8}")
    errors = []
    for q in range(backend.num_qubits):
        errors.append(backend.target["measure"][(q,)].error)
        row = f"{q:>5} {errors[q]:>14.4f}"
        if props is not None:
            p01 = props.qubit_property(q, "prob_meas0_prep1")[0]
            p10 = props.qubit_property(q, "prob_meas1_prep0")[0]
            row += f" {p01:>8.4f} {p10:>8.4f}"
        print(row)
    print(f"mean semua qubit : {sum(errors) / len(errors):.4f}")
    h2 = [round(errors[q], 4) for q in H2_LAYOUT]
    print(f"H2 layout {H2_LAYOUT} -> readout_error: {h2}  (mean {sum(h2) / len(h2):.4f})")
