"""Quantum-circuit simulation of periodic 1D advection with Qiskit.

Idea: N = 2**n grid values are stored as the amplitudes of n qubits.
    1. Encode   u(x, 0) as a quantum state
    2. Inverse QFT   -> move to Fourier (wavenumber) space
    3. Phase gates   -> each wavenumber m gets the phase exp(-2*pi*i*m*c*t/L)
    4. QFT           -> come back to physical space
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from .classical import LENGTH

BASIS_GATES = ["rz", "sx", "x", "cx"]  # typical superconducting hardware gates


def encode(u):
    """Amplitude encoding. Returns (unit vector, original norm)."""
    u = np.asarray(u, dtype=float)
    n = int(np.log2(len(u)))
    if 2**n != len(u):
        raise ValueError("Number of grid points must be a power of 2")
    if np.any(u < 0):
        raise ValueError("Field must be non-negative (signs are lost on measurement)")
    norm = np.linalg.norm(u)
    if norm == 0:
        raise ValueError("Field must not be all zeros")
    return u / norm, norm


def evolution_circuit(n_qubits, t, c):
    """Circuit for the time-evolution operator (no state preparation).

    The signed wavenumber m is read in two's complement: qubit j has weight 2**j,
    except the top qubit, which has weight -2**(n-1). Because the phase is linear
    in m, it splits into ONE phase gate per qubit.
    """
    qc = QuantumCircuit(n_qubits, name="advect")
    qubits = range(n_qubits)
    qc.append(QFTGate(n_qubits).inverse(), qubits)
    theta = -2 * np.pi * c * t / LENGTH
    for j in qubits:
        weight = 2**j if j < n_qubits - 1 else -(2**j)
        qc.p(theta * weight, j)
    qc.append(QFTGate(n_qubits), qubits)
    return qc


def full_circuit(u0, t, c):
    """State preparation followed by time evolution."""
    state, _ = encode(u0)
    n = int(np.log2(len(u0)))
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(state), range(n))
    qc.compose(evolution_circuit(n, t, c), inplace=True)
    return qc


def solve_statevector(u0, t, c):
    """Ideal result: read the exact amplitudes (impossible on real hardware)."""
    _, norm = encode(u0)
    amplitudes = Statevector(full_circuit(u0, t, c)).data
    return np.abs(amplitudes) * norm


def make_noise_model(p1, p2):
    """Depolarizing noise on 1-qubit (p1) and 2-qubit (p2) gates."""
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return noise


def solve_shots(u0, t, c, shots=100_000, noise_model=None, seed=42):
    """Realistic result: estimate the field from repeated measurements.

    Probability of basis state j is (u_j / norm)**2, so u_j = sqrt(p_j) * norm.
    """
    _, norm = encode(u0)
    qc = full_circuit(u0, t, c)
    qc.measure_all()
    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    compiled = transpile(qc, basis_gates=BASIS_GATES, optimization_level=1, seed_transpiler=seed)
    counts = sim.run(compiled, shots=shots).result().get_counts()

    probabilities = np.zeros(len(u0))
    for bits, count in counts.items():
        probabilities[int(bits, 2)] = count / shots
    return np.sqrt(probabilities) * norm


def gate_costs(u0, t, c):
    """Two-qubit gate counts and depth for state preparation vs evolution."""
    state, _ = encode(u0)
    n = int(np.log2(len(u0)))
    prep = QuantumCircuit(n)
    prep.append(StatePreparation(state), range(n))

    costs = {}
    for name, qc in {"preparation": prep, "evolution": evolution_circuit(n, t, c)}.items():
        compiled = transpile(qc, basis_gates=BASIS_GATES, optimization_level=1, seed_transpiler=42)
        costs[name] = {"cx": compiled.count_ops().get("cx", 0), "depth": compiled.depth()}
    return costs
