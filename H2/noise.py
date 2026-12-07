"""
noise.py -- backend noisy (Aer), layout 6-qubit native, transpile, ZNE, diagnostik Fase 0
================================================================================
Antarmuka evaluator (semua punya metode yang sama):
  pair_expectations(labels, thetas) -> (B,)   tiap baris punya (label_i, theta_i) sendiri
  term_expectations(labels, theta)  -> (T,)   semua label pada satu theta
  reseed(seed)                                 benih simulator Aer / mock (reprodusibilitas per chunk)

Kelas:
  NoisyAer   Aer EstimatorV2 + NoiseModel.from_backend(fake backend), seperti pipeline H2
             (default_precision 1e-2). Beda penting dari H2: ansatz di-TRANSPILE ke basis
             backend dengan initial_layout berupa jalur native 6 qubit, sehingga SEMUA gerbang
             (rz/sx/cx) kena noise. Pipeline H2 mengirim circuit tanpa transpile: gerbang `ry`
             tidak ada di noise model dan pasangan CX yang tidak terhubung bisa lolos tanpa
             noise (Fase 0 `diagnose` mengukur efeknya).
  MockNoisy  noise sintetis NumPy -- HANYA untuk selftest alur (tanpa qiskit).

noise.kind:
  fake_backend   NoiseModel.from_backend(noise.backend). EstimatorV2 mengabaikan ReadoutError-nya;
                 aktifkan dengan noise.readout_error: backend | angka | list [q0, q1, ...]
                 (diterapkan analitik, symmetric; tanpa key ini = tanpa readout error)
                 noise.coherent_cx (opsional) menambah coherent ZX over-rotation pada SEMUA gerbang
                 2-qubit native backend (di atas error incoherent bawaan backend):
                   coherent_cx: {infidelity: 0.007, sign: 1}   # delta = 2 asin(sqrt(r/0.8))
                   coherent_cx: {angle: 0.187, sign: -1}       # atau sudut (rad) langsung
                 Tanpa key ini = tanpa coherent error. Ikut fingerprint (noise di-hash) -> retrain.
  custom_noise   custom FakeLima-like (Table I, Liao et al., arXiv:2309.17368), parameter dari
                 noise.custom, pada linear chain n qubit (H2: 4, LiH: 6). Gate error seragam;
                 readout_error boleh angka (seragam) atau list per qubit [q0, q1, ...]:
                   SX, X    thermal relaxation + depolarizing (total avg gate infidelity = tabel)
                   CX       thermal relaxation + depolarizing + coherent ZX over-rotation
                   RZ       virtual gate, noiseless
                   readout  symmetric bit-flip, diterapkan analitik <P> -> (1-2p)^weight <P>
                            karena Aer EstimatorV2 mengabaikan ReadoutError
  mock           noise sintetis

Cek angka custom noise:  python noise.py

PENTING: seluruh kelas NoisyAer dan fungsi diagnose() BELUM dapat diuji di sandbox penulis
(qiskit/aer tidak terpasang). Jalankan `python run_lih.py --stage diag` lebih dulu di mesin
Anda sebelum eksperimen besar.
================================================================================
"""
from __future__ import annotations

import math

import numpy as np

from common import child_rng, get_logger, save_json, weight_of
from exact_engine import IdealExact

log = get_logger("noise")


# ----------------------------------------------------------------------------
# Custom noise FakeLima-like
# ----------------------------------------------------------------------------
BASIS_GATES = ["rz", "sx", "x", "cx"]

# Table I (FakeLima). gate_time_* TIDAK ada di tabel: asumsi tipikal ibmq_lima.
# Hanya acuan daftar key dan untuk `python noise.py`; run pipeline membaca noise.custom dari YAML
# (agar semua parameter ikut masuk fingerprint).
FAKE_LIMA = dict(
    t1_us=61.0, t2_us=73.0, readout_error=3.4e-2,
    infidelity_sx=4.4e-4, infidelity_x=4.4e-4,
    infidelity_cx_incoherent=1.2e-2, infidelity_cx_coherent=0.7e-2,
    gate_time_1q_ns=35.5, gate_time_2q_ns=400.0,
)


def thermal_avg_fidelity(t1_us, t2_us, time_ns, n_qubits) -> float:
    t = time_ns * 1e-3
    f_pro = ((1 + math.exp(-t / t1_us) + 2 * math.exp(-t / t2_us)) / 4) ** n_qubits
    d = 2 ** n_qubits
    return (d * f_pro + 1) / (d + 1)


def depol_param(p: dict, infidelity: float, time_ns: float, n_qubits: int) -> float:
    """lambda untuk depolarizing_error sehingga infidelity(thermal + depol) = target."""
    f_th = thermal_avg_fidelity(p["t1_us"], p["t2_us"], time_ns, n_qubits)
    lam = (f_th - (1 - infidelity)) / (f_th - 1 / 2 ** n_qubits)
    if lam < 0:
        raise ValueError(f"Thermal relaxation saja ({1 - f_th:.2e}) sudah melebihi target {infidelity:.2e}; "
                         f"kurangi gate time.")
    return lam


def coherent_angle(infidelity: float) -> float:
    """Sudut delta untuk RZX(delta): infidelity = (4/5) sin^2(delta/2)."""
    return 2 * math.asin(math.sqrt(infidelity / 0.8))


def readout_list(value, n_qubits: int) -> list:
    """noise.custom.readout_error: angka (seragam) atau list per qubit [q0, q1, ...]."""
    if np.isscalar(value):
        r = [float(value)] * n_qubits
    else:
        r = [float(v) for v in value]
        if len(r) != n_qubits:
            raise ValueError(f"readout_error punya {len(r)} nilai, circuit butuh {n_qubits} qubit")
    if not all(0 <= v < 0.5 for v in r):
        raise ValueError(f"readout_error harus di [0, 0.5): {r}")
    return r


def readout_factor(label: str, p_ro) -> float:
    """prod (1 - 2 p_q) pada qubit non-identity. p_ro: angka atau list [q0, q1, ...].
    Konvensi Qiskit: karakter PALING KANAN pada label = q0."""
    r = readout_list(p_ro, len(label))
    return math.prod(1 - 2 * r[q] for q, ch in enumerate(reversed(label)) if ch != "I")


def fake_backend_readout(value, backend, circuit, n_qubits: int) -> list:
    """noise.readout_error untuk kind fake_backend -> list per qubit logical [q0, q1, ...].
    None/"none": tanpa readout (perilaku lama). "backend": kalibrasi qubit fisik tempat tiap
    qubit logical diukur. Angka / list: dipakai langsung."""
    if value is None or value == "none":
        return [0.0] * n_qubits
    if value == "backend":
        # circuit.layout None = tidak di-transpile (logical = physical)
        phys = list(range(n_qubits)) if circuit.layout is None else circuit.layout.final_index_layout()
        value = [backend.target["measure"][(q,)].error for q in phys]
    return readout_list(value, n_qubits)


def build_custom_errors(p: dict) -> dict:
    from qiskit.circuit.library import RZXGate
    from qiskit.quantum_info import Operator
    from qiskit_aer.noise import coherent_unitary_error, depolarizing_error, thermal_relaxation_error

    t1, t2 = p["t1_us"] * 1e3, p["t2_us"] * 1e3
    th1 = thermal_relaxation_error(t1, t2, p["gate_time_1q_ns"])
    out = {g: th1.compose(depolarizing_error(
        depol_param(p, p[f"infidelity_{g}"], p["gate_time_1q_ns"], 1), 1)) for g in ("sx", "x")}

    th = thermal_relaxation_error(t1, t2, p["gate_time_2q_ns"])
    cx = th.expand(th).compose(depolarizing_error(
        depol_param(p, p["infidelity_cx_incoherent"], p["gate_time_2q_ns"], 2), 2))
    if p["infidelity_cx_coherent"] > 0:
        # RZX: Z pada control, X pada target (commute dengan CX = over-rotation murni)
        u = Operator(RZXGate(coherent_angle(p["infidelity_cx_coherent"])))
        cx = coherent_unitary_error(u).compose(cx)
    out["cx"] = cx
    return out


def build_custom_noise_model(p: dict, n_qubits: int):
    from qiskit_aer.noise import NoiseModel, ReadoutError

    missing = sorted(set(FAKE_LIMA) - set(p))
    if missing:
        raise ValueError(f"noise.custom kurang parameter: {missing}")
    err = build_custom_errors(p)
    nm = NoiseModel(basis_gates=BASIS_GATES)
    ro = readout_list(p["readout_error"], n_qubits)
    for q, r in enumerate(ro):
        nm.add_quantum_error(err["sx"], ["sx"], [q])
        nm.add_quantum_error(err["x"], ["x"], [q])
        # hanya berlaku bila ada instruksi measure (Sampler); EstimatorV2: lihat readout_factor
        nm.add_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]), [q])
    for q in range(n_qubits - 1):
        for pair in ([q, q + 1], [q + 1, q]):
            nm.add_quantum_error(err["cx"], ["cx"], pair)
    return nm


def coherent_cx_angle(spec) -> float:
    """noise.coherent_cx -> sudut delta (rad, bertanda). spec: None/{} -> 0.
    {infidelity: r} memakai r = (4/5) sin^2(delta/2); {angle: d} langsung; `sign` = +/-1."""
    if not spec:
        return 0.0
    if "angle" in spec:
        d = float(spec["angle"])
    elif "infidelity" in spec:
        r = float(spec["infidelity"])
        if not 0 <= r < 0.8:
            raise ValueError(f"coherent_cx.infidelity harus di [0, 0.8): {r}")
        d = coherent_angle(r)
    else:
        raise ValueError("noise.coherent_cx butuh key `infidelity` atau `angle`")
    sign = float(spec.get("sign", 1))
    if sign not in (-1.0, 1.0):
        raise ValueError(f"coherent_cx.sign harus +1 atau -1: {sign}")
    return sign * abs(d)


def add_coherent_cx(noise_model, backend, spec) -> float:
    """Tambahkan RZX(delta) (coherent over-rotation) setelah tiap gerbang 2-qubit native pada
    setiap edge coupling_map, dua arah. Error Aer pada (gate, qubit) yang sama DI-COMPOSE dengan
    error incoherent bawaan from_backend, bukan menimpanya. Return delta (0 = tidak ada)."""
    delta = coherent_cx_angle(spec)
    if delta == 0.0:
        return 0.0
    from qiskit.circuit.library import RZXGate
    from qiskit.quantum_info import Operator
    from qiskit_aer.noise import coherent_unitary_error

    gate = next((g for g in ("cx", "ecr", "cz") if g in backend.operation_names), None)
    if gate is None:
        raise ValueError("backend tidak punya gerbang 2-qubit cx/ecr/cz untuk coherent_cx")
    err = coherent_unitary_error(Operator(RZXGate(delta)))
    n = 0
    for a, b in sorted(coupling_edges(backend)):
        noise_model.add_quantum_error(err, [gate], [a, b])
        n += 1
    log.info(f"coherent_cx: RZX({delta:+.5f} rad), infidelity={0.8 * math.sin(delta / 2) ** 2:.3e} "
             f"pada {n} edge arah '{gate}'")
    return delta


def check_custom_noise(p: dict = FAKE_LIMA) -> None:
    for g, t, n, f in (("sx/x", p["gate_time_1q_ns"], 1, p["infidelity_sx"]),
                       ("cx", p["gate_time_2q_ns"], 2, p["infidelity_cx_incoherent"])):
        print(f"{g:5s} target={f:.3e} thermal={1 - thermal_avg_fidelity(p['t1_us'], p['t2_us'], t, n):.3e} "
              f"depol_lambda={depol_param(p, f, t, n):.4e}")
    d = coherent_angle(p["infidelity_cx_coherent"])
    print(f"coherent CX: delta = {d:.5f} rad = {d / math.pi:.4f} pi")
    ro = p["readout_error"]
    if np.isscalar(ro):
        for w in (1, 2, 4, 6):
            print(f"readout factor weight {w}: {readout_factor('Z' * w, ro):.4f}")
    else:
        for q, r in enumerate(ro):
            print(f"readout q{q}: error={r:.4f} factor={1 - 2 * r:.4f}")
    try:
        from qiskit.quantum_info import SuperOp, average_gate_fidelity
        err = build_custom_errors(p)
    except ImportError:
        print("qiskit/qiskit-aer tidak terpasang: cek QuantumError dilewati")
        return
    # QuantumError = channel noise saja (tanpa gate ideal), dibandingkan terhadap identity
    for g in ("sx", "x", "cx"):
        print(f"Aer QuantumError {g}: total avg infidelity = {1 - average_gate_fidelity(SuperOp(err[g])):.4e}")


# ----------------------------------------------------------------------------
# Backend, topologi, jalur native
# ----------------------------------------------------------------------------
def get_backend(name: str):
    from qiskit_ibm_runtime import fake_provider
    if not hasattr(fake_provider, name):
        raise ValueError(f"Fake backend '{name}' tidak ada di qiskit_ibm_runtime.fake_provider")
    return getattr(fake_provider, name)()


def coupling_edges(backend) -> set:
    return {tuple(e) for e in backend.coupling_map.get_edges()}


def find_paths(edges: set, n_nodes: int, length: int) -> list:
    """Semua jalur sederhana dengan `length` node (tiap jalur dikembalikan satu arah)."""
    adj = {i: set() for i in range(n_nodes)}
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)
    out = []

    def dfs(p):
        if len(p) == length:
            if p[0] < p[-1]:
                out.append(p[:])
            return
        for v in sorted(adj[p[-1]]):
            if v not in p:
                p.append(v); dfs(p); p.pop()

    for s in range(n_nodes):
        dfs([s])
    return out


def _gate_error(target, op: str, qargs) -> float:
    try:
        props = target[op].get(qargs)
        return float(props.error) if props is not None and props.error is not None else 0.0
    except Exception:
        return 0.0


def path_score(backend, path: list) -> float:
    """Skor jalur (lebih kecil lebih baik): Σ error 2-qubit sepanjang jalur + 0.5·Σ error readout."""
    tgt = backend.target
    twoq = [g for g in ("cx", "ecr", "cz") if g in tgt.operation_names]
    s = 0.0
    for a, b in zip(path[:-1], path[1:]):
        e = [_gate_error(tgt, g, q) for g in twoq for q in ((a, b), (b, a))]
        e = [x for x in e if x > 0] or [0.0]
        s += min(e)
    s += 0.5 * sum(_gate_error(tgt, "measure", (q,)) for q in path)
    return s


def rank_paths(backend, n_qubits: int) -> list:
    paths = find_paths(coupling_edges(backend), backend.num_qubits, n_qubits)
    return sorted(((path_score(backend, p), p) for p in paths), key=lambda t: t[0])


def resolve_layout(backend, n_qubits: int, layout):
    if layout in (None, "none"):
        return None
    if layout == "auto":
        ranked = rank_paths(backend, n_qubits)
        if not ranked:
            raise RuntimeError(
                f"{type(backend).__name__} tidak punya jalur linear {n_qubits} qubit. "
                f"Pakai backend lain (mis. FakeMumbaiV2 / FakeKolkataV2) atau layout manual.")
        log.info(f"Layout auto: {ranked[0][1]} (skor {ranked[0][0]:.4f}); "
                 f"{len(ranked)} jalur kandidat")
        return ranked[0][1]
    lay = [int(x) for x in layout]
    edges = coupling_edges(backend)
    bad = [(a, b) for a, b in zip(lay[:-1], lay[1:]) if (a, b) not in edges and (b, a) not in edges]
    if bad:
        raise ValueError(f"Layout {lay} bukan jalur native; pasangan tak terhubung: {bad}")
    return lay


# ----------------------------------------------------------------------------
# Folding gerbang 2-qubit (ZNE seperti pipeline H2)
# ----------------------------------------------------------------------------
def fold_two_qubit_gates(circ, factor: int):
    from qiskit import QuantumCircuit
    if factor == 1:
        return circ.copy()
    if factor % 2 == 0 or factor < 1:
        raise ValueError(f"noise_factor harus ganjil positif, dapat {factor}")
    n_pairs = (factor - 1) // 2
    out = QuantumCircuit(*circ.qregs, *circ.cregs, global_phase=circ.global_phase)
    for inst in circ.data:
        op, qb, cb = inst.operation, inst.qubits, inst.clbits
        out.append(op, qb, cb)
        if len(qb) == 2 and op.name not in ("barrier", "measure"):
            inv = op.inverse()
            for _ in range(n_pairs):
                out.append(inv, qb, cb)
                out.append(op, qb, cb)
    return out


# ----------------------------------------------------------------------------
# Evaluator noisy berbasis Aer
# ----------------------------------------------------------------------------
class NoisyAer:
    name = "noisy_aer"

    def __init__(self, cfg: dict, n_qubits: int, seed_sim: int | None = None, noiseless: bool = False,
                 transpile: bool | None = None, layout="__cfg__"):
        from qiskit.circuit.library import n_local
        from qiskit_aer.noise import NoiseModel

        nz, an = cfg["noise"], cfg["ansatz"]
        self.cfg, self.n = cfg, n_qubits
        self.precision = cfg["data"]["precision"]
        self.noiseless = noiseless
        self.custom = nz["kind"] == "custom_noise"
        self.backend, self.noise_model, self.readout_p = None, None, [0.0] * n_qubits
        self.coherent_delta = 0.0
        if self.custom and nz.get("coherent_cx"):
            raise ValueError("custom_noise memakai noise.custom.infidelity_cx_coherent, bukan noise.coherent_cx")
        if not noiseless:
            if self.custom:
                self.noise_model = build_custom_noise_model(nz["custom"], n_qubits)
                self.readout_p = readout_list(nz["custom"]["readout_error"], n_qubits)
            else:
                self.backend = get_backend(nz["backend"])
                self.noise_model = NoiseModel.from_backend(self.backend)
                self.coherent_delta = add_coherent_cx(self.noise_model, self.backend, nz.get("coherent_cx"))
        do_tp = (nz["transpile"] if transpile is None else transpile) and not noiseless
        self.transpile = do_tp

        self.ansatz = n_local(n_qubits, rotation_blocks=an["rotation_blocks"],
                              entanglement_blocks=an["entanglement_blocks"],
                              entanglement=an["entanglement"], reps=an["reps"], insert_barriers=True)
        self.n_params = self.ansatz.num_parameters
        lay_cfg = nz["layout"] if layout == "__cfg__" else layout
        self.layout = None
        self.isa = self.ansatz
        if do_tp:
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            kw = dict(optimization_level=nz["optimization_level"], seed_transpiler=nz["seed_transpiler"])
            if self.custom:
                from qiskit.transpiler import CouplingMap
                self.layout = list(range(n_qubits))
                kw.update(basis_gates=BASIS_GATES, coupling_map=CouplingMap.from_line(n_qubits))
            else:
                self.layout = resolve_layout(self.backend, n_qubits, lay_cfg)
                kw.update(backend=self.backend)
            pm = generate_preset_pass_manager(initial_layout=self.layout, **kw)
            self.isa = pm.run(self.ansatz)
        if self.custom:
            if nz.get("readout_error") not in (None, "none"):
                raise ValueError("custom_noise memakai noise.custom.readout_error, bukan noise.readout_error")
        elif not noiseless:
            self.readout_p = fake_backend_readout(nz.get("readout_error"), self.backend, self.isa, n_qubits)
            if any(self.readout_p):
                log.info(f"Readout error per qubit [q0..]: {[round(v, 4) for v in self.readout_p]}")
        self._obs_cache: dict = {}
        self._folded: dict = {}
        self.reseed(seed_sim)

    # -- estimator ------------------------------------------------------------------
    def reseed(self, seed: int | None):
        from qiskit_aer.primitives import EstimatorV2 as Estimator
        bo = {}
        if self.noise_model is not None:
            bo["noise_model"] = self.noise_model
        if seed is not None:
            bo["seed_simulator"] = int(seed) % (2 ** 31 - 1)
        self.est = Estimator(options={"default_precision": self.precision, "backend_options": bo})

    def _obs(self, label: str):
        if label not in self._obs_cache:
            from qiskit.quantum_info import SparsePauliOp
            op = SparsePauliOp(label)
            if self.transpile:
                op = op.apply_layout(self.isa.layout)
            self._obs_cache[label] = op
        return self._obs_cache[label]

    def _run(self, circuit, pairs, chunk: int = 100) -> np.ndarray:
        out = []
        for s in range(0, len(pairs), chunk):
            pubs = [(circuit, self._obs(l), np.asarray(t, float)) for l, t in pairs[s:s + chunk]]
            res = self.est.run(pubs).result()
            out += [float(np.asarray(r.data.evs).ravel()[0]) for r in res]
        # readout analitik (nol bila noiseless / tidak diaktifkan); juga berlaku untuk ZNE
        ro = np.array([readout_factor(l, self.readout_p) for l, _ in pairs])
        return np.array(out) * ro

    # -- antarmuka ------------------------------------------------------------------
    def pair_expectations(self, labels, thetas) -> np.ndarray:
        thetas = np.atleast_2d(np.asarray(thetas, float))
        return self._run(self.isa, list(zip(labels, thetas)))

    def term_expectations(self, labels, theta) -> np.ndarray:
        theta = np.asarray(theta, float)
        return self._run(self.isa, [(l, theta) for l in labels])

    def zne_term_expectations(self, labels, theta, factors=(1, 3)) -> np.ndarray:
        """ZNE gate-folding pada gerbang 2-qubit + ekstrapolasi linear ke noise 0 (seperti H2)."""
        theta = np.asarray(theta, float)
        ys = []
        for f in factors:
            if f not in self._folded:
                self._folded[f] = fold_two_qubit_gates(self.isa, f)
            ys.append(self._run(self._folded[f], [(l, theta) for l in labels]))
        ys = np.array(ys)                                   # (F, T)
        x = np.array(factors, float)
        slope = np.array([np.polyfit(x, ys[:, t], 1)[0] for t in range(ys.shape[1])])
        return ys[0] - slope * x[0]                          # intercept pada x=0

    def info(self) -> dict:
        ops = dict(self.isa.count_ops())
        backend = None if self.backend is None else type(self.backend).__name__
        if self.custom and not self.noiseless:
            backend = "custom_noise"
        return dict(kind="NoisyAer", noiseless=self.noiseless, transpile=self.transpile,
                    layout=self.layout, ops=ops, depth=int(self.isa.depth()), backend=backend,
                    readout_error=self.readout_p, coherent_cx_rad=self.coherent_delta)


# ----------------------------------------------------------------------------
# Mock (selftest saja)
# ----------------------------------------------------------------------------
class MockNoisy:
    """Noise sintetis: redaman bergantung weight + bias bergantung theta + shot noise.
    HANYA untuk menguji alur. Bukan model fisik."""
    name = "mock_noisy"

    def __init__(self, cfg: dict, n_qubits: int, seed_sim: int | None = None):
        a = cfg["ansatz"]
        self.ideal = IdealExact(n_qubits, a["reps"], a["entanglement_blocks"])
        self.s = cfg["noise"]["mock_strength"]
        self.sigma = cfg["data"]["precision"]
        self.n_params = n_qubits * (a["reps"] + 1)
        self.reseed(seed_sim)

    def reseed(self, seed):
        self.rng = np.random.default_rng(0 if seed is None else int(seed))

    def _noisy(self, ideal, labels, thetas):
        w = np.array([weight_of(l) for l in labels], float)
        decay = (1 - self.s) ** (1 + 0.5 * w)
        bias = 0.5 * self.s * np.sin(0.7 * thetas.sum(axis=1) + w) * (w > 0)
        return decay * ideal + bias + self.rng.normal(0, self.sigma, len(ideal))

    def pair_expectations(self, labels, thetas):
        thetas = np.atleast_2d(np.asarray(thetas, float))
        return self._noisy(self.ideal.pair_expectations(labels, thetas), labels, thetas)

    def term_expectations(self, labels, theta):
        theta = np.asarray(theta, float)[None, :]
        ideal = self.ideal.term_expectations(labels, theta[0])
        return self._noisy(ideal, labels, np.repeat(theta, len(labels), axis=0))

    def zne_term_expectations(self, labels, theta, factors=(1, 3)):
        return self.ideal.term_expectations(labels, theta) + self.rng.normal(0, 0.02, len(labels))

    def info(self):
        return dict(kind="MockNoisy", strength=self.s)


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------
def build_noisy_evaluator(cfg: dict, n_qubits: int, seed_sim: int | None = None, **kw):
    if cfg["noise"]["kind"] == "mock":
        return MockNoisy(cfg, n_qubits, seed_sim)
    return NoisyAer(cfg, n_qubits, seed_sim, **kw)


def build_ideal_evaluator(cfg: dict, n_qubits: int, seed_sim: int | None = None):
    """Label 'ideal'. exact = statevector NumPy (tanpa shot noise); aer = Estimator noiseless
    dengan default_precision yang sama (meniru pipeline H2, label ikut ber-shot-noise)."""
    a = cfg["ansatz"]
    if cfg["data"]["ideal_mode"] == "exact" or cfg["noise"]["kind"] == "mock":
        return IdealExact(n_qubits, a["reps"], a["entanglement_blocks"])
    return NoisyAer(cfg, n_qubits, seed_sim, noiseless=True)


# ----------------------------------------------------------------------------
# Fase 0: diagnostik cakupan noise
# ----------------------------------------------------------------------------
def diagnose(cfg: dict, n_qubits: int, probe_labels: list, out_path: str, n_theta: int = 8) -> dict:
    """Ukur apakah noise benar-benar mengenai circuit.
       Membandingkan, pada theta acak dan suku probe:
         exact          statevector NumPy
         aer_noiseless  Aer tanpa noise (lantai shot noise)
         noisy_cfg      konfigurasi LiH (transpile + layout native)
         noisy_h2style  gaya pipeline H2 (tanpa transpile)
       Jika |noisy - exact| tidak jauh di atas lantai shot noise, noise tidak terlihat."""
    rep: dict = dict(noise_kind=cfg["noise"]["kind"])
    a = cfg["ansatz"]
    rng = child_rng(cfg["seed"], "diag")
    P = n_qubits * (a["reps"] + 1)
    thetas = rng.uniform(a["theta_min"], a["theta_max"], size=(n_theta, P))
    pairs_l = [l for l in probe_labels for _ in range(n_theta)]
    pairs_t = np.tile(thetas, (len(probe_labels), 1))
    exact = IdealExact(n_qubits, a["reps"], a["entanglement_blocks"]).pair_expectations(pairs_l, pairs_t)

    def stat(x):
        d = np.abs(np.asarray(x) - exact)
        return dict(mean=float(d.mean()), max=float(d.max()))

    if cfg["noise"]["kind"] == "mock":
        ev = build_noisy_evaluator(cfg, n_qubits, 1)
        rep["noisy_cfg"] = stat(ev.pair_expectations(pairs_l, pairs_t))
        rep["note"] = "mock: tidak ada diagnostik gerbang"
    else:
        evs = {
            "aer_noiseless": NoisyAer(cfg, n_qubits, 11, noiseless=True),
            "noisy_cfg": NoisyAer(cfg, n_qubits, 12),
            "noisy_h2style": NoisyAer(cfg, n_qubits, 13, transpile=False, layout=None),
        }
        for k, ev in evs.items():
            rep[k] = stat(ev.pair_expectations(pairs_l, pairs_t))
            rep[k + "_info"] = ev.info()
        floor = rep["aer_noiseless"]["mean"]
        rep["shot_noise_floor"] = floor
        rep["noise_visible_cfg"] = bool(rep["noisy_cfg"]["mean"] > 3 * floor)
        rep["noise_visible_h2style"] = bool(rep["noisy_h2style"]["mean"] > 3 * floor)
        cfgev = evs["noisy_cfg"]
        rep["noise_model_instructions"] = sorted(cfgev.noise_model.noise_instructions)
        rep["logical_cx"] = int(cfgev.ansatz.count_ops().get("cx", 0))
        rep["isa_two_qubit_ops"] = {k: v for k, v in cfgev.info()["ops"].items() if k in ("cx", "ecr", "cz", "swap")}
        if cfgev.layout is not None and not cfgev.custom:
            edges = coupling_edges(cfgev.backend)
            rep["layout_native_path"] = all(((a_, b_) in edges) for a_, b_ in zip(cfgev.layout[:-1], cfgev.layout[1:]))
            rep["top_layout_candidates"] = [(round(s, 5), p) for s, p in rank_paths(cfgev.backend, n_qubits)[:5]]
    save_json(rep, out_path)
    log.info("Diagnostik Fase 0 disimpan: " + out_path)
    for k in ("aer_noiseless", "noisy_cfg", "noisy_h2style"):
        if k in rep:
            log.info(f"  {k:14s} mean|Δ|={rep[k]['mean']:.4f} max|Δ|={rep[k]['max']:.4f}")
    return rep


if __name__ == "__main__":
    check_custom_noise()