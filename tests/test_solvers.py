import numpy as np
import pytest

from src import classical, quantum

x = classical.grid(32)
u0 = classical.gaussian(x)


@pytest.mark.parametrize("cells", [1, 5, 31])
def test_quantum_matches_exact_grid_shift(cells):
    """Moving by a whole number of cells must be a perfect circular shift."""
    u = quantum.solve_statevector(u0, t=cells / 32, c=1.0)
    np.testing.assert_allclose(u, np.roll(u0, cells), atol=1e-8)


def test_classical_schemes_are_reasonable():
    exact = classical.exact_solution(x, 0.25, 1.0)
    upwind = classical.l2_error(classical.solve(u0, 0.25, 1.0, "upwind"), exact)
    lax = classical.l2_error(classical.solve(u0, 0.25, 1.0, "lax_wendroff"), exact)
    assert lax < upwind < 0.3


def test_classical_schemes_conserve_mass():
    for scheme in ("upwind", "lax_wendroff"):
        assert classical.solve(u0, 0.5, 1.0, scheme).sum() == pytest.approx(u0.sum())


def test_shots_are_close_to_statevector():
    ideal = quantum.solve_statevector(u0, 0.25, 1.0)
    sampled = quantum.solve_shots(u0, 0.25, 1.0, shots=100_000)
    assert classical.l2_error(sampled, ideal) < 0.05


def test_bad_inputs_are_rejected():
    for bad in (np.ones(10), -np.ones(8), np.zeros(8)):
        with pytest.raises(ValueError):
            quantum.encode(bad)
