"""Check that a full 3D affine field is recovered on a volume mesh.

Run as a script under MPI or in serial. This exercises all six strains,
the distributed quadrature order, degradation and the iterative solve.
"""

from functools import partial

import kraken as kr
import numpy as np
from dolfinx import fem, mesh
from kraken.momentum import TensorQuadrature
from mpi4py import MPI


def test_elastic3d_patch():
    comm = MPI.COMM_WORLD
    m = mesh.create_unit_cube(comm, 6, 5, 4, cell_type=mesh.CellType.hexahedron)
    sim = kr.base.Simulation(m)
    sim.order, sim.quad_degree = 1, 2
    strain = np.array([[-0.13, 0.023, -0.015], [0.023, 0.11, 0.017], [-0.015, 0.017, 0.073]])
    shift = np.array([0.15, -0.06, 0.021])
    exact = lambda x: strain @ x + shift[:, None]

    def bc(V):
        g = fem.Function(V)
        g.interpolate(exact)
        ids = fem.locate_dofs_geometrical(
            V, lambda x: np.any(np.isclose(x, 0.0) | np.isclose(x, 1.0), axis=0)
        )
        return [fem.dirichletbc(g, ids)]

    sim.params.dt.value = 0.0
    solver = partial(TensorQuadrature, wet=False, total=True, inertia=False)
    sim.setup(solver, kr.damage.lowerorder.AT1, [bc, lambda V: []])
    mom = sim.momentum
    sim.damage.d.x.array[:] = 0.35
    for _ in range(15):
        mom.solve(safeguard=True)
        res = mom.residual()
        if res < 1.0e-10:
            break
    X = mom.W.tabulate_dof_coordinates()
    local = np.abs(mom.u.x.array.reshape(-1, 3) - exact(X.T).T).max()
    err = comm.allreduce(local, op=MPI.MAX)
    # Compare the integrated positive energy to the analytical homogeneous value.
    val = comm.allreduce(fem.assemble_scalar(fem.form(mom.ψplus * sim.dx)), op=MPI.SUM)
    nu = float(sim.params.ν.value)
    e = np.linalg.eigvalsh(strain)
    assert e[0] < 0 < e[1] + nu * e[0]
    ref = nu / (1 - 2 * nu) * np.trace(strain) ** 2 + (e @ e) - (1 + nu) * e[0] ** 2
    if comm.rank == 0:
        print(
            "ranks",
            comm.size,
            "force residual",
            res,
            "max displacement error",
            err,
            "energy error",
            abs(val - ref),
        )
    assert res < 1.0e-10 and err < 1.0e-9 and abs(val - ref) < 1.0e-10


if __name__ == "__main__":
    test_elastic3d_patch()
