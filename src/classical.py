"""Classical solvers for the 1D advection equation du/dt + c du/dx = 0 (periodic)."""
import numpy as np
from scipy import sparse

LENGTH = 1.0  # domain is [0, LENGTH)


def grid(n_points):
    return np.linspace(0.0, LENGTH, n_points, endpoint=False)


def gaussian(x, centre=0.3, width=0.08):
    """Smooth, non-negative initial pulse."""
    return np.exp(-((x - centre) ** 2) / (2 * width**2))


def exact_solution(x, t, c):
    """The pulse simply moves right at speed c and wraps around."""
    return gaussian((x - c * t) % LENGTH)


def _shift(n):
    """Sparse periodic matrix S with (S u)[j] = u[j-1]."""
    rows = np.arange(n)
    return sparse.csr_matrix((np.ones(n), (rows, (rows - 1) % n)), shape=(n, n))


def solve(u0, t, c, scheme="lax_wendroff", cfl=0.8):
    """Finite-difference time stepping. `scheme` is 'upwind' or 'lax_wendroff'."""
    if c <= 0:
        raise ValueError("These schemes assume c > 0")
    n = len(u0)
    u = np.array(u0, dtype=float)
    if t == 0:
        return u
    dx = LENGTH / n
    steps = int(np.ceil(c * t / (cfl * dx)))
    r = c * (t / steps) / dx  # actual Courant number, always <= cfl

    identity = sparse.identity(n, format="csr")
    left = _shift(n)
    right = left.T
    if scheme == "upwind":
        step = identity - r * (identity - left)
    elif scheme == "lax_wendroff":
        step = identity - (r / 2) * (right - left) + (r**2 / 2) * (right - 2 * identity + left)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    for _ in range(steps):
        u = step @ u
    return u


def l2_error(u, reference):
    """Relative L2 error."""
    return float(np.linalg.norm(u - reference) / np.linalg.norm(reference))
