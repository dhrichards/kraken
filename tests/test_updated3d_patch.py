"""Distributed affine tests of the updated Lagrangian Maxwell solver."""

from functools import partial

import kraken as kr
import numpy as np
from dolfinx import fem, mesh
from kraken.momentum import TensorQuadrature
from mpi4py import MPI

comm = MPI.COMM_WORLD


def engineering(a):
    return np.array([a[0, 0], a[1, 1], a[2, 2], 2 * a[1, 2], 2 * a[0, 2], 2 * a[0, 1]])


def local_exact(trial, dt):
    # Undamaged isotropic ice. Solve r + 4 dt (dev(e):dev(e)) r^3 = 1.
    mean = np.eye(3) * np.trace(trial) / 3
    d = trial - mean
    lo, hi = 0.0, 1.0
    for _ in range(70):
        r = (lo + hi) / 2
        if r + 4 * dt * np.sum(d * d) * r**3 > 1:
            hi = r
        else:
            lo = r
    return mean + r * d


def test_updated():
    grid = mesh.create_unit_cube(comm, 6, 5, 4, cell_type=mesh.CellType.hexahedron)
    check_updated(grid)


def test_updated_refined_tetrahedra():
    grid = mesh.create_unit_cube(comm, 4, 3, 2, cell_type=mesh.CellType.tetrahedron)
    initial_count = grid.topology.index_map(3).size_global
    grid = kr.meshes.refine_by_area(grid, lambda x: x[0] < 0.25)
    count = grid.topology.index_map(3).size_global
    assert initial_count < count < 8 * initial_count
    check_updated(grid)


def check_updated(grid):
    sim = kr.base.Simulation(grid)
    sim.order, sim.quad_degree = 1, 2
    sim.params.H.value = 40.0
    support = []

    def bc(V):
        support.append(fem.Function(V))
        ix = fem.locate_dofs_geometrical(
            V, lambda x: np.any(np.isclose(x, 0) | np.isclose(x, 1), axis=0)
        )
        return [fem.dirichletbc(support[0], ix)]

    solver = partial(TensorQuadrature, wet=False, total=True, inertia=False)
    sim.setup(solver, kr.damage.higherorder.AT1Bounded, [bc, lambda V: []])
    m, p = sim.momentum, sim.params
    points = 4 if grid.topology.cell_type == mesh.CellType.tetrahedron else 8
    assert m.weights.shape == (len(m.cells), points)
    # Independent DG0 integration includes the reference tetrahedron's volume of 1/6.
    reference_volumes = m.area_0[m._dg]
    np.testing.assert_allclose(m.weights.sum(1), reference_volumes, rtol=1.0e-13)
    np.testing.assert_allclose(comm.allreduce(m.weights.sum(), op=MPI.SUM), 1.0)
    scale = float(p.ucstar_float)
    orig = grid.geometry.x.copy()
    e = np.array([[0.12, 0.023, -0.04], [0.023, -0.1, 0.07], [-0.04, 0.07, -0.04]])
    q = np.zeros((3, 3))
    m.set_elastic_gp(np.tile(engineering(e), (len(m.history), 1)))
    F = np.eye(3)
    worst = np.zeros(8)
    spin = np.array([[0.0, -0.0007, 0.001], [0.0007, 0.0, -0.0005], [-0.001, 0.0005, 0.0]])
    D = scale * np.array([[0.05, 0.04, 0.03], [0.04, -0.06, -0.02], [0.03, -0.02, 0.01]])
    for i, (A, dt) in enumerate(
        [(spin, 0.0), (D, 0.5), (D - spin * 0.2, 1.0), (np.zeros_like(D), 2.0)]
    ):
        W = 0.5 * (A - A.T)
        e_trial = e + W @ e - e @ W + 0.5 * (A + A.T) / scale
        e = local_exact(e_trial, dt)
        q = q + W @ q - q @ W + (e_trial - e)
        p.dt.value = float(dt * p.τ_float)
        xprev = grid.geometry.x.copy()
        F = (np.eye(3) + A) @ F
        target = orig @ F.T
        prescribed = np.empty_like(orig)
        prescribed[m.geometry_to_u] = (target - orig) / scale
        support[0].x.array[:] = prescribed.ravel()
        prior = m.elastic_gp()
        # Trial evaluation must not change any accepted state, even after revert.
        m.u.x.array[:] = prescribed.ravel()
        m.residual()
        m.revert()
        np.testing.assert_array_equal(prior, m.elastic_gp())
        np.testing.assert_array_equal(grid.geometry.x, xprev)
        if i == 0:
            m.u.x.array[:] = prescribed.ravel()
        for _ in range(15):
            if i:
                m.solve()
            res = m.residual()
            if res < 1.0e-12:
                break
        np.testing.assert_array_equal(prior, m.elastic_gp())
        sim.timestep()
        err = np.array(
            [
                res,
                abs(m.elastic_gp() - engineering(e)).max(),
                abs(m.history - engineering(q)).max(),
                abs(grid.geometry.x - target).max(),
                abs(m.weights.sum(1) / m.area_ratio.x.array[m._dg] - reference_volumes).max(),
                abs(m.jmin - np.linalg.det(F)),
                abs(m.jmax - np.linalg.det(F)),
                abs(m.history[:, :3].sum(1)).max(),
            ]
        )
        worst = np.maximum(err, worst)
    maxima = np.zeros_like(worst)
    comm.Allreduce(worst, maxima, op=MPI.MAX)
    if comm.rank == 0:
        print("Updated affine test, MPI ranks", comm.size)
        print(
            "max errors [free force, elastic, creep, position, mass, det min, det max, trace]",
            maxima,
        )
    assert maxima.max() < 1.0e-8
    # The geometry guard must reject a reflected mesh on every rank.
    old = grid.geometry.x.copy()
    bad = orig.copy()
    bad[:, 0] *= -1
    m.u.x.array.reshape(-1, 3)[m.geometry_to_u] = (bad - orig) / scale
    try:
        m.timestep()
    except FloatingPointError:
        np.testing.assert_array_equal(grid.geometry.x, old)
        m.revert()
    else:
        raise AssertionError("Inverted mesh was accepted")


if __name__ == "__main__":
    test_updated()
    test_updated_refined_tetrahedra()
