"""Check the viscous stress added inside fully broken ice."""

from functools import partial

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

from kraken.base import Simulation
from kraken.damage.higherorder import AT1Bounded
from kraken.damage.lowerorder import AT1
from kraken.momentum import TensorQuadrature, TensorUFL

# Near the viscosity scale, so differences of forces keep their precision.
# The added stress is linear in ηcrack.
η = 1.0e13  # Pa s

SOLVERS = {
    "snes": TensorQuadrature,
    "staggered": partial(TensorQuadrature, nonlinear="staggered", linear="lu"),
    "ufl": TensorUFL,
}


def make_sim(solver, ηcrack, damage=AT1Bounded):
    """Break the cells left of x = 1/2 and leave their neighbours partly damaged."""
    sim = Simulation(mesh.create_unit_square(MPI.COMM_WORLD, 4, 4))
    sim.quad_degree = 6
    p = sim.params
    p.H.value = 400.0
    p.ρc = 0.1 * float(p.ρi.value)
    p.ηcrack.value = ηcrack
    sim.setup(SOLVERS[solver], damage)
    p.dt.value = 1.0e-3 * p.τ_float
    d = sim.damage
    x = d.D.tabulate_dof_coordinates()[:, 0]
    d.w_prev_time.x.array[getattr(d, "d_to_W", slice(None))] = np.where(x < 0.51, 1.0, 1.0 - 1.0e-6)
    return sim


def set_increment(sim, f):
    sim.momentum.w.interpolate(f)
    sim.momentum.w.x.scatter_forward()


def force(sim):
    b = petsc.assemble_vector(fem.form(sim.momentum.F))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    return b


def added_force(solver, f, damage=AT1Bounded):
    """Return the simulation and the force due to the crack viscosity alone."""
    sim, plain = make_sim(solver, η, damage), make_sim(solver, 0.0, damage)
    set_increment(sim, f)
    set_increment(plain, f)
    return sim, plain, force(sim) - force(plain)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("damage", [AT1, AT1Bounded])
def test_dissipation_in_physical_units(solver, damage):
    """Simple shear at rate γ dissipates η γ² per unit area of broken ice."""
    shear = 0.7
    sim, _, b = added_force(solver, lambda x: np.vstack((shear * x[1], 0.0 * x[0])), damage=damage)
    p = sim.params
    dt = float(p.dt.value)
    work = b.dot(sim.momentum.w.x.petsc_vec)  # stress times strain increment, over the unit square
    pc = float(p.ρc.value * p.g.value * p.H.value)
    strain = p.ucstar_float
    rate = shear * strain / dt
    np.testing.assert_allclose(work * pc * strain / dt, η * rate**2 * 0.5, rtol=1.0e-10)


@pytest.mark.parametrize("solver", SOLVERS)
def test_rigid_motion_is_free(solver):
    size = added_force(solver, lambda x: np.vstack((x[1], x[0])))[2].norm()
    assert size > 0.0
    b = added_force(solver, lambda x: np.vstack((0.3 - x[1], x[0] - 0.8)))[2]
    assert b.norm() < 1.0e-12 * size


@pytest.mark.parametrize("solver", SOLVERS)
def test_tangent(solver):
    """The added force is linear in the increment, so its tangent is exact."""
    sim, plain, b = added_force(solver, lambda x: np.vstack((x[0] * x[1], x[1] ** 2 - x[0])))
    action = sim.momentum.w.x.petsc_vec.duplicate()
    for s, sign in ((sim, 1.0), (plain, -1.0)):
        A = petsc.assemble_matrix(fem.form(s.momentum.J))
        A.assemble()
        action.axpy(sign, A * s.momentum.w.x.petsc_vec)
    assert (action - b).norm() < 1.0e-10 * b.norm()


def test_off_by_default():
    sim = Simulation(mesh.create_unit_square(MPI.COMM_WORLD, 2, 2))
    assert float(sim.params.ηcrack.value) == 0.0
    sim.setup(TensorQuadrature, AT1Bounded)
    assert not sim.momentum.crack_viscosity
    assert sim.damage.w_prev_time not in ufl.algorithms.extract_coefficients(sim.momentum.F)


def test_invalid_values():
    for value in (-1.0, np.nan):
        with pytest.raises(ValueError, match="ηcrack"):
            make_sim("snes", value)
    sim = make_sim("snes", η)
    sim.momentum.inertia = False
    sim.params.dt.value = 0.0
    with pytest.raises(ValueError, match="crack viscosity"):
        sim.momentum.refresh()
