# Quantum Fluid Flow

This project compares classical and quantum-circuit simulations of a simple fluid-like problem: a smooth pulse moving around a periodic 1D domain.

It solves the linear advection equation, `du/dt + c du/dx = 0`. This is a learning and comparison project, not a full fluid dynamics solver.

## Run on Windows

Open Command Prompt in the project folder, then run these commands one at a time:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python main.py
```


## What It Compares

- **Exact solution:** the expected pulse after it moves at constant speed and wraps around the domain.
- **Upwind and Lax-Wendroff:** two standard classical finite-difference methods. Lax-Wendroff is generally more accurate here.
- **Quantum statevector:** an ideal, exact simulation of the circuit state. This is a useful reference, but it does not represent measurements on real hardware.
- **Quantum shots:** estimates the result by repeatedly measuring a simulated circuit. More shots usually reduce sampling error.
- **Quantum with noise:** repeats the shot simulation with simulated gate errors to show how noise affects accuracy.

The quantum circuit stores the non-negative grid values as amplitudes, applies a Fourier-based time evolution, then measures the grid. The implementation uses Qiskit simulators; it does not run on a quantum computer.

## Read the Results

The main accuracy measure is **relative L2 error**: the difference from the exact solution, divided by the size of the exact solution. **Lower is better; zero means an exact match.** For example, `0.01` means about 1% relative error.

The saved comparison uses 64 grid points, 6 qubits, speed `c = 1`, final time `t = 0.4`, and 100,000 shots. The checked-in results show:

| Method | Relative L2 error |
|---|---:|
| Upwind | 0.0756 |
| Lax-Wendroff | 0.0154 |
| Quantum statevector (ideal) | 0.0001 |
| Quantum shots (100,000) | 0.0111 |
| Quantum shots with 0.1% CX error | 0.1761 |

Use the plots to inspect the pulse shape and trends. The CSV files contain the numeric values behind each experiment:

| File | What it shows |
|---|---|
| `1_comparison.png`, `errors.csv` | Solution curves and error for each method |
| `2_error_vs_shots.png`, `shots.csv` | How shot count affects error |
| `3_gate_scaling.png`, `gate_scaling.csv` | CX gate counts as the grid and qubit count grow |
| `4_noise.png`, `noise.csv` | Error as the simulated CX error rate increases |

In `shots.csv`, more shots generally mean lower error. In `gate_scaling.csv`, `cx_preparation` is the cost of loading the input state, while `cx_evolution` is the cost of the time-evolution circuit. In `noise.csv`, larger `cx_error_rate` means noisier two-qubit gates.

## What to Conclude

The ideal statevector result is highly accurate because the method uses Fourier-based evolution, not because it demonstrates a quantum speedup. Preparing the input state and reading the full output are costly, and the simulated gate noise quickly degrades accuracy. **This project makes no claim of quantum advantage.**

The model is limited to linear, constant-speed, periodic advection and non-negative input fields. It does not simulate nonlinear Navier-Stokes flow.

## Project Files

- `main.py`: runs the four experiments and saves output in `results/`.
- `src/classical.py`: exact solution and classical methods.
- `src/quantum.py`: quantum circuits, shot simulations, noise, and gate counts.
- `tests/`: correctness checks, run with `python -m pytest`.
- `results/`: generated plots and CSV tables.
