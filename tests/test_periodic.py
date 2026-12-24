"""Moving affine-periodic shelves and the limits of the serial solver."""

from unittest.mock import DEFAULT, patch

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from kraken.base import Simulation


@pytest.fixture
def shelf():
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Single-rank shelf")
    grid = mesh.create_rectangle(MPI.COMM_WORLD, [[-0.5, 0.0], [1.5, 1.0]], [8, 4])
    sim = Simulation(grid)
    p = sim.params
    p.ρc = 90.0
    p.H.value = 200.0
    p.l.value = 5.0
    p.σt.value = 1e6
    p.Kic.value = 5e5
    p.dt.value = 1e4
    return sim


def ends(x):
    def face(side):
        ids = np.flatnonzero(np.isclose(x[:, 0], side))
        return ids[np.argsort(x[ids, 1])]

    return face(-0.5), face(1.5)


@pytest.mark.parametrize("order", [1, 2])
def test_periodic_shelf(shelf, order):
    sim = shelf
    sim.order = order
    sim.setup_periodic_shelf(strain_rate=1e-10)
    m, d = sim.momentum, sim.damage
    x = sim.msh.geometry.x
    left, right = ends(x)
    dl, dr = ends(d.D.tabulate_dof_coordinates())
    space, aux = d.W.sub(1).collapse()
    al, ar = ends(space.tabulate_dof_coordinates())
    ul, ur = ends(m.W.tabulate_dof_coordinates())

    # The only exposed faces are the upper and lower surfaces.
    area = fem.assemble_scalar(fem.form(fem.Constant(sim.msh, 1.0) * m.ocean_ds))
    assert area == pytest.approx(4.0)
    # The larger damage bound comes from the eliminated right-hand node.
    d.w.x.array[d.d_to_W[dr[0]]] = 0.31
    d.timestep()
    flag, _ = sim.solve_timestep(max_retries=0)
    assert flag in (1, 4)
    damage = d.w.x.array[d.d_to_W]
    lap = d.w.x.array[aux]
    np.testing.assert_allclose(damage[dl], damage[dr], atol=1e-12)
    assert damage[dl[0]] >= 0.31 - 1e-12
    np.testing.assert_allclose(lap[al], lap[ar], atol=1e-12)
    assert np.linalg.norm(lap[al[1:-1]]) > 0.1
    np.testing.assert_allclose(lap[al[[0, -1]]], 0.0, atol=1e-12)
    u = m.w.x.array.reshape(-1, 2) * sim.params.ucstar_float
    np.testing.assert_allclose(u[ur, 0] - u[ul, 0], 2e-6, atol=1e-13)
    np.testing.assert_allclose(u[ur, 1], u[ul, 1], atol=1e-13)
    assert np.ptp(u[ul, 1]) > 1e-10  # The end can thin.
    # Check force balance independently of the solver's reduction matrix.
    m.refresh()
    force = fem.assemble_vector(m.problem.L).array.copy().reshape(-1, 2)
    assert np.linalg.norm(force[ur]) > 1e-6
    force[ul] += force[ur]
    force[ur] = 0.0
    force[ul[len(ul) // 2], 0] = 0.0  # Horizontal translation gauge.
    assert np.linalg.norm(force) < 1e-9
    sim.timestep()

    # Force a retry on the deformed mesh. Use the new rate, current period
    # and the accepted half-step, keeping the original material pairs.
    m.strain_rate.value = 3e-10
    with patch.object(
        sim, "fixed_point", wraps=sim.fixed_point, side_effect=[(2, 1), DEFAULT]
    ):
        flag, _ = sim.solve_timestep(max_retries=1, trial_step=0.5)
    assert flag in (1, 4)
    assert float(sim.params.dt.value) == 5000.0
    sim.timestep()
    expected = 2.0 * (1.0 + 1e-6) * (1.0 + 1.5e-6)
    np.testing.assert_allclose(m.period, expected, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(x[right, 0] - x[left, 0], expected, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(x[right, 1], x[left, 1], atol=1e-13)
    assert d.w.x.array[d.d_to_W[dl[0]]] >= 0.31 - 1e-12


def test_initial_membrane_stress(shelf):
    p = shelf.params
    p.dt.value = 0.0
    shelf.setup_periodic_shelf(strain_rate=0.0, initial_stress_fraction=0.75)
    m = shelf.momentum
    # In these units the difference of the principal elastic strains is T.
    e = m.ε_e_prev_time.x.array.reshape(-1, 3, 3)
    tf = (1 - p.ρi.value / p.ρw.value) * p.ρi.value / (4 * p.ρc.value)
    np.testing.assert_allclose(e[:, 0, 0] - e[:, 2, 2], 0.75 * tf)
    m.solve()
    np.testing.assert_allclose(m.w.x.array, 0.0, atol=1e-10)


def test_mismatched_ends(shelf):
    x = shelf.msh.geometry.x
    _, right = ends(x)
    x[right[2], 1] += 0.03
    with pytest.raises(ValueError, match="one-to-one"):
        shelf.setup_periodic_shelf(strain_rate=0.0)


def test_ordinary_steps_only(shelf):
    shelf.setup_periodic_shelf(strain_rate=0.0)
    with pytest.raises(ValueError, match="ordinary"):
        shelf.enable_multirate()


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="Run with mpiexec -n 2")
def test_reject_multiple_ranks():
    grid = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    with pytest.raises(ValueError, match="single MPI rank"):
        Simulation(grid).setup_periodic_shelf(strain_rate=0.0)
