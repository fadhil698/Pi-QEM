"""Ranking noise per qubit FakeMumbaiV2 (qubit fisik 1-6 + layout LiH 6q).
Jalankan di mesin yang sudah punya qiskit:  python check_noisy_qubits.py
"""
import numpy as np

try:
    from qiskit_ibm_runtime.fake_provider import FakeMumbaiV2
except ImportError:
    from qiskit.providers.fake_provider import FakeMumbaiV2

be = FakeMumbaiV2()
tgt = be.target
twoq = next(g for g in ("cx", "ecr", "cz") if g in tgt.operation_names)


def err(op, qargs):
    try:
        p = tgt[op].get(qargs)
        return float(p.error) if p is not None and p.error is not None else np.nan
    except Exception:
        return np.nan


def row(q):
    qp = be.qubit_properties(q)
    nbrs = sorted({b for a, b in tgt[twoq] if a == q} | {a for a, b in tgt[twoq] if b == q})
    cx = [np.nanmin([err(twoq, (q, n)), err(twoq, (n, q))]) for n in nbrs]
    return dict(
        q=q,
        T1_us=qp.t1 * 1e6,
        T2_us=qp.t2 * 1e6,
        readout=err("measure", (q,)),
        sx_err=err("sx", (q,)),
        cx_mean=float(np.nanmean(cx)) if cx else np.nan,
        cx_max=float(np.nanmax(cx)) if cx else np.nan,
        nbrs=nbrs,
    )


def report(qubits, title):
    rows = [row(q) for q in qubits]
    # skor noisy: rata-rata rank (rank tinggi = lebih noisy) dari 5 metrik
    def rank(key, high_is_bad=True):
        v = np.array([r[key] for r in rows], float)
        o = np.argsort(np.argsort(v if high_is_bad else -v))
        return o
    score = (rank("readout") + rank("sx_err") + rank("cx_mean")
             + rank("T1_us", False) + rank("T2_us", False)) / 5
    for r, s in zip(rows, score):
        r["score"] = s
    print(f"\n=== {title} ===")
    print(f"{'q':>3} {'T1(us)':>8} {'T2(us)':>8} {'readout':>9} {'sx_err':>9} {'cx_mean':>9} {'cx_max':>9} {'score':>6}  nbrs")
    for r in sorted(rows, key=lambda r: -r["score"]):
        print(f"{r['q']:>3} {r['T1_us']:8.1f} {r['T2_us']:8.1f} {r['readout']:9.4f} "
              f"{r['sx_err']:9.5f} {r['cx_mean']:9.4f} {r['cx_max']:9.4f} {r['score']:6.2f}  {r['nbrs']}")
    worst = max(rows, key=lambda r: r["score"])
    print("-> paling noisy (skor gabungan):", worst["q"])
    for k, hib in (("readout", True), ("cx_mean", True), ("T1_us", False), ("T2_us", False)):
        f = max if hib else min
        print(f"   terburuk per {k}: q{f(rows, key=lambda r: r[k])['q']}")


# (A) qubit fisik 1-6 pada device
report(range(1, 7), "Qubit fisik 1-6 FakeMumbaiV2")

# (B) layout auto yang dipakai pipeline LiH: logical q0..q5 -> fisik [19,22,25,24,23,21]
layout = [19, 22, 25, 24, 23, 21]
report(layout, "Layout pipeline LiH (logical q0..q5 = fisik 19,22,25,24,23,21)")
