"""Run all experiments and save figures and tables to results/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import classical, quantum

RESULTS = Path(__file__).parent / "results"
N_QUBITS, C, T, SHOTS = 6, 1.0, 0.4, 100_000


def save_plot(name, title, xlabel, ylabel):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / name, dpi=150)
    plt.close()


def save_table(name, header, rows):
    with open(RESULTS / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"\n{name}")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row))


def experiment_comparison():
    x = classical.grid(2**N_QUBITS)
    u0 = classical.gaussian(x)
    exact = classical.exact_solution(x, T, C)
    solutions = {
        "Upwind": classical.solve(u0, T, C, "upwind"),
        "Lax-Wendroff": classical.solve(u0, T, C, "lax_wendroff"),
        "Quantum (statevector)": quantum.solve_statevector(u0, T, C),
        "Quantum (shots)": quantum.solve_shots(u0, T, C, SHOTS),
    }
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, u0, ":", color="grey", label="Initial")
    plt.plot(x, exact, "k", lw=3, alpha=0.4, label="Exact")
    for (label, u), style in zip(solutions.items(), ["--", "-.", "o", "x"]):
        plt.plot(x, u, style, ms=4, label=label)
    save_plot("1_comparison.png", f"1D advection, N={2**N_QUBITS}, t={T}", "x", "u")
    save_table("errors.csv", ["method", "relative_L2_error"],
               [[k, classical.l2_error(u, exact)] for k, u in solutions.items()])


def experiment_shots():
    x = classical.grid(2**N_QUBITS)
    u0, exact = classical.gaussian(x), classical.exact_solution(x, T, C)
    shot_list = [100, 1_000, 10_000, 100_000, 1_000_000]
    errors = [classical.l2_error(quantum.solve_shots(u0, T, C, s), exact) for s in shot_list]
    plt.figure(figsize=(6, 4))
    plt.loglog(shot_list, errors, "o-", label="Measured error")
    plt.loglog(shot_list, [errors[0] * (shot_list[0] / s) ** 0.5 for s in shot_list],
               "--", label="1/sqrt(shots)")
    save_plot("2_error_vs_shots.png", "Sampling error", "shots", "relative L2 error")
    save_table("shots.csv", ["shots", "relative_L2_error"], [list(r) for r in zip(shot_list, errors)])


def experiment_scaling():
    qubits, rows = list(range(3, 11)), []
    for n in qubits:
        costs = quantum.gate_costs(classical.gaussian(classical.grid(2**n)), T, C)
        rows.append([n, 2**n, costs["preparation"]["cx"], costs["evolution"]["cx"]])
    plt.figure(figsize=(6, 4))
    plt.semilogy(qubits, [r[2] for r in rows], "o-", label="State preparation")
    plt.semilogy(qubits, [r[3] for r in rows], "s-", label="Time evolution")
    save_plot("3_gate_scaling.png", "Two-qubit gate cost", "qubits", "CX gates")
    save_table("gate_scaling.csv", ["qubits", "grid_points", "cx_preparation", "cx_evolution"], rows)


def experiment_noise():
    x = classical.grid(2**N_QUBITS)
    u0, exact = classical.gaussian(x), classical.exact_solution(x, T, C)
    levels = [0.0, 0.001, 0.005, 0.01, 0.02]  # two-qubit error probability
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, exact, "k", lw=3, alpha=0.4, label="Exact")
    rows = []
    for p in levels:
        u = quantum.solve_shots(u0, T, C, SHOTS, quantum.make_noise_model(p / 10, p))
        rows.append([p, classical.l2_error(u, exact)])
        plt.plot(x, u, label=f"CX error {p:.1%}")
    save_plot("4_noise.png", "Effect of gate noise", "x", "u")
    save_table("noise.csv", ["cx_error_rate", "relative_L2_error"], rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    experiment_comparison()
    experiment_shots()
    experiment_scaling()
    experiment_noise()
    print(f"\nFigures saved in {RESULTS}")
