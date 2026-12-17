"""Check Maxwell history on a distributed solid with a time-varying pure shear."""

from functools import partial

import kraken as kr
import numpy as np
from dolfinx import fem, mesh
from kraken.momentum import TensorQuadrature
from mpi4py import MPI


def test_maxwell3d_patch():
    comm = MPI.COMM_WORLD
    box = mesh.create_unit_cube(comm, 6, 5, 4, cell_type=mesh.CellType.hexahedron)
    sim = kr.base.Simulation(box)
    sim.order, sim.quad_degree = 1, 2
    boundary = []

    def bc(V):
        boundary.append(fem.Function(V))
        ids = fem.locate_dofs_geometrical(
            V, lambda x: np.any(np.isclose(x, 0.0) | np.isclose(x, 1.0), axis=0)
        )
        return [fem.dirichletbc(boundary[0], ids)]

    solver = partial(TensorQuadrature, wet=False, total=True, inertia=False, jaumann=False)
    sim.setup(solver, kr.damage.lowerorder.AT1, [bc, lambda V: []])
    m, p = sim.momentum, sim.params
    prev = np.zeros(6)
    previous_gradient = np.zeros((3, 3))
    err = np.zeros(4)
    for i, (xy, xz, yz, dt) in enumerate(
        [
            (0.2, 0.0, 0.0, 0.0),
            (0.2, 0.0, 0.0, 1.0),
            (0.2, 0.0, 0.0, 1.0),
            (-0.02, 0.2, 0.08, 3.0),
            (0.0, 0.0, 0.0, 4.0),
        ]
    ):
        grad = np.array([[0.0, xy, xz], [0.0, 0.0, yz], [0.0, 0.0, 0.0]])
        # Apply each increment on the last accepted mesh. Disable spin here to
        # isolate creep. The independent rotation test includes the Jaumann term.
        X = m.W.tabulate_dof_coordinates().copy()
        target = m.w_prev_time.x.array.reshape(-1, 3) + X @ (grad - previous_gradient).T
        boundary[0].x.array[:] = target.ravel()
        boundary[0].x.scatter_forward()
        previous_gradient = grad
        p.dt.value = float(dt * p.τ_float)
        # Undamaged shear. Solve the scalar equation for the stress ratio
        # r + 2 dt |s_trial|^2 r^3 = 1 by bisection, independent of the FE law.
        imposed = np.array([0.0, 0.0, 0.0, yz, xz, xy])
        trial = imposed - prev
        lo, hi = 0.0, 1.0
        for _ in range(65):
            r = 0.5 * (lo + hi)
            if r + 2 * dt * (trial @ trial) * r**3 > 1:
                hi = r
            else:
                lo = r
        exact = trial * r
        new = imposed - exact
        old = m.history.copy()
        if i == 3:
            m.solve()
            m.revert()
            np.testing.assert_array_equal(m.history, old)
            np.testing.assert_array_equal(m.u.x.array, m.w_prev_time.x.array)
        for _ in range(20):
            m.solve(safeguard=True)
            residual = m.residual()
            if residual < 1.0e-11:
                break
        np.testing.assert_array_equal(m.history, old)
        sim.timestep()
        err = np.maximum(
            err,
            [
                residual,
                abs(m.u.x.array.reshape(-1, 3) - target).max(),
                abs(m.history - new).max(),
                abs(m._buffers[0][0] - exact).max(),
            ],
        )
        prev = new
    total = np.empty_like(err)
    comm.Allreduce(err, total, op=MPI.MAX)
    if comm.rank == 0:
        print(
            "ranks",
            comm.size,
            "peak errors (residual, displacement, accumulated creep, stress)",
            total,
        )
    assert total.max() < 1.0e-9


if __name__ == "__main__":
    test_maxwell3d_patch()
