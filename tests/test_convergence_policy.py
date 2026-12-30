"""Exercise the 2D calving stopping rules in the compiled solver in both dimensions."""

from functools import partial
from unittest.mock import Mock, patch

import numpy as np
import pytest
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI
from petsc4py import PETSc

from kraken.base import Simulation
from kraken.damage.higherorder import AT1Bounded
from kraken.damage.lowerorder import AT1
from kraken.momentum import TensorQuadrature, TensorUFL

MAX_IT = PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
LINE_SEARCH = PETSc.SNES.ConvergedReason.DIVERGED_LINE_SEARCH


def make_sim(dim, damage=AT1):
    comm = MPI.COMM_WORLD
    if dim == 2:
        grid = mesh.create_unit_square(comm, 3, 3)
    else:
        grid = mesh.create_unit_cube(comm, 3, 2, 2, cell_type=mesh.CellType.hexahedron)
    sim = Simulation(grid)
    sim.order, sim.quad_degree = 1, 2
    sim.setup(
        partial(TensorQuadrature, nonlinear="snes", linear="lu", wet=False, inertia=False), damage
    )
    sim.params.dt.value = 0.2 * sim.params.τ_float
    sim.max_its = 8
    return sim


def clamp_side(V):
    """Hold x = 0 in the normal direction and one corner vertically."""
    msh = V.mesh
    conditions = []
    for k, dim, marker in (
        (0, 1, lambda x: np.isclose(x[0], 0.0)),
        (1, 0, lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)),
    ):
        entities = mesh.locate_entities_boundary(msh, dim, marker)
        dofs = fem.locate_dofs_topological(V.sub(k), dim, entities)
        conditions.append(fem.dirichletbc(default_scalar_type(0.0), dofs, V.sub(k)))
    return conditions


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("damage", [AT1, AT1Bounded])
def test_bounded_damage_exit(dim, damage):
    """Inject a PETSc exit after writing the candidate to the actual VI vector."""
    d = make_sim(dim, damage).damage
    idx = getattr(d, "d_to_W", slice(None))
    d.w_prev_time.x.array[idx] = 0.1
    d.w.x.array[idx] = 0.1
    with patch.object(d, "solver") as solver:
        solver.getIterationNumber.return_value = 100
        for reason, value, residual, message in (
            (MAX_IT, 0.2, 0.1, None),
            (MAX_IT, 1.01, 0.1, "bound violation"),
            (MAX_IT, 0.09, 0.1, "bound violation"),
            (MAX_IT, np.nan, 0.1, "non-finite"),
            (MAX_IT, 0.25, np.inf, "non-finite"),
            (LINE_SEARCH, 0.3, 0.1, "reason -6"),
        ):
            solver.getConvergedReason.return_value = reason
            solver.getFunctionNorm.return_value = residual

            def candidate(_, x, value=value):
                x.set(value)

            solver.solve.side_effect = candidate
            before = d.w.x.array.copy()
            if message:
                with pytest.raises(RuntimeError, match=message):
                    d.solve()
                np.testing.assert_array_equal(d.w.x.array, before)
            else:
                d.solve()
                np.testing.assert_array_equal(d.w.x.array[idx], value)
            # Even a retained iterate has not advanced irreversibility.
            np.testing.assert_array_equal(d.w_prev_time.x.array[idx], 0.1)


@pytest.mark.parametrize("dim", [2, 3])
def test_momentum_exits(dim):
    sim = make_sim(dim)
    m = sim.momentum

    # Each solve is allowed to return a partial SNES iterate. Both the
    # momentum wrapper and the outer loop inspect that solve's exit code.
    def run(codes):
        results = iter(codes)
        with patch.object(m, "solver") as solver, patch.object(sim.damage, "solve"):

            def return_code(*args):
                reason, its = next(results)
                solver.getConvergedReason.return_value = reason
                solver.getIterationNumber.return_value = its

            solver.solve.side_effect = return_code
            return sim.fixed_point(implicit_creep=True)

    ok = (2, 1)
    limit, stall = (MAX_IT, 15), (LINE_SEARCH, 0)
    # A negative momentum exit never declares outer convergence.
    assert run([limit, limit, limit, ok]) == (1, 4)
    assert run([stall, stall, (LINE_SEARCH, 1), stall, stall, ok]) == (1, 6)
    with pytest.raises(RuntimeError, match="three consecutive"):
        run([stall, stall, stall])


@pytest.mark.parametrize("dim", [2, 3])
def test_damage_linesearch_step_retry(dim):
    """A damage -6 rolls back, rebuilds the VI and retries at one fifth."""
    sim = make_sim(dim)
    sim.enable_multirate(max_dtstar=0.2, max_retries=1)
    d = sim.damage
    solver = Mock(wraps=d.solver)
    solver.getConvergedReason.return_value = LINE_SEARCH
    d.solver = solver
    step = sim.advance_multirate()
    assert solver.solve.call_count == 1
    assert step.attempts == 2 and step.dtstar == pytest.approx(0.04)
    np.testing.assert_array_equal(d.w_prev_time.x.array, 0.0)


def test_outer_policy():
    sim = make_sim(2)
    assert sim.min_its == 2 and sim.tol == 5.0e-6
    assert not sim.damage_converged(1, 0.0, 0.0)
    assert not sim.damage_converged(2, 0.0, sim.tol)
    assert not sim.damage_converged(2, 2.0e-6, 1.0e-6)
    assert sim.damage_converged(2, 2.0e-6, 2.0e-6)


@pytest.mark.parametrize("solver", [TensorQuadrature, TensorUFL])
def test_force_check_at_final_damage(solver):
    """A cracking block balances its forces at the damage it accepts."""

    def run(check):
        sim = Simulation(mesh.create_unit_square(MPI.COMM_WORLD, 4, 4))
        p = sim.params
        p.H.value, p.l.value, p.Kic.value = 400.0, 100.0, 1.4e6
        sim.quad_degree = 6
        sim.setup(solver, AT1Bounded, [clamp_side, lambda V: []])
        m = sim.momentum
        m.initial_infinite_shelf()
        p.dt.value = 0.01 * p.τ_float
        sim.tol = 1.0e-3
        sim.check_force = check
        flag, its = sim.fixed_point(implicit_creep=True)
        assert flag in (1, 4)
        assert sim.msh.comm.allreduce(sim.damage.w.x.array[sim.damage.d_to_W].max(), op=MPI.MAX) > 0.1
        # Repeat the test independently of the flag.
        sim.check_force = True
        balanced = m.finish_stagger()
        return balanced, m.force, its

    balanced, force, its = run(False)
    assert not balanced and force > 1.0e-10
    balanced, force, more = run(True)
    assert balanced and force <= 1.0e-10 and more > its


def test_creep_uses_corrected_2d_iterate():
    """A pure shear for which stopping on the old 3D residual gives a different last iterate."""
    from kraken.momentum._quadrature import plane_strain, volume

    nu, dt, shear = 0.325, 0.1, 0.3864
    # In simple shear with g=1, I = (2 e_xz / (1 + 2a))^2.
    a = 0.0
    for _ in range(80):
        r = 1.0 + 2.0 * a
        invariant = (2.0 * shear / r) ** 2
        delta = (dt * invariant - a) / (1.0 + 4.0 * dt * invariant / r)
        done = abs(delta) < 1.0e-7 * (1.0 + a)
        a = max(0.0, a + delta)
        if done:
            break
    else:
        pytest.fail("Reference correction failed")
    r = 1.0 + 2.0 * a
    sigma = 2.0 * shear / r
    tangent = 1.0 / r / (1.0 + 4.0 * dt * sigma**2 / r)
    expect = [shear - shear / r, sigma, tangent]
    out = np.empty((1, 15))
    x = np.array([[0.0, 0.0, 0.0, shear, 1.0, 0.0, 0.0]])
    assert plane_strain(x, out, dt, nu, 1.0)
    np.testing.assert_allclose(out[0, [2, 5, 14]], expect, atol=3.0e-15, rtol=0.0)
    y = np.array([[0.0, 0.0, 0.0, 0.0, 2.0 * shear, 0.0, 1.0, 0.0]])
    s, D = np.empty((1, 6)), np.empty((1, 6, 6))
    q = np.empty_like(s)
    volume(y, s, D, np.empty(1), q, nu, dt)
    np.testing.assert_allclose([q[0, 4] / 2, s[0, 4], D[0, 4, 4]], expect, atol=3.0e-15, rtol=0.0)
