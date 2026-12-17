"""Compare the moving plane-strain solution with a laterally confined 3D shelf.

Run on one MPI rank. Timings include the coupled step and its accepted mesh
update. Compilation, setup, indexing, output and comparisons are outside the timer.
"""

import argparse
import time
from functools import partial

import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

from kraken.base import Simulation
from kraken.damage.lowerorder import AT1
from kraken.momentum import TensorQuadrature

H, L, W, h = 200.0, 240.0, 10.0, 5.0
nx, ny, nz = (round(a / h) for a in (L, W, H))


def make_case(dim, linear, nonlinear):
    if dim == 2:
        grid = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [[0.0, 0.0], [L / H, 1.0]],
            [nx, nz],
            cell_type=mesh.CellType.quadrilateral,
        )
    else:
        grid = mesh.create_box(
            MPI.COMM_WORLD,
            [[0.0, 0.0, 0.0], [L / H, W / H, 1.0]],
            [nx, ny, nz],
            cell_type=mesh.CellType.hexahedron,
        )
    sim = Simulation(grid)
    sim.order, sim.quad_degree = 1, 2
    sim.max_its = 25
    p = sim.params
    p.H.value, p.l.value = H, 2.0 * h
    p.σt.value, p.A0.value = 1.0e5, 3.56e-25
    p.Kic.value = float(p.σt.value) * np.sqrt(
        8 * float(p.l.value) / (3 * (1 - float(p.ν.value) ** 2))
    )
    p.dt.value = 0.01 * p.τ_float

    def ends(V):
        bcs = []
        for j, end in enumerate([L / H, W / H][: dim - 1]):

            def side(x, j=j, end=end):
                return np.isclose(x[j], 0.0) | np.isclose(x[j], end)

            ids = mesh.locate_entities_boundary(grid, dim - 1, side)
            dofs = fem.locate_dofs_topological(V.sub(j), dim - 1, ids)
            bcs.append(fem.dirichletbc(0.0, dofs, V.sub(j)))
        return bcs

    solver = partial(TensorQuadrature, wet=True, inertia=False, linear=linear, nonlinear=nonlinear)
    sim.setup(solver, AT1, [ends, lambda V: []])
    sim.momentum.force_tolerance = 1.0e-10
    sim.momentum.initial_infinite_shelf()
    sim.enable_multirate(max_dtstar=100.0, max_retries=3)
    return sim


def material_order(space):
    # Compute the permutation on the initial grid and retain the material labels.
    dim = space.mesh.geometry.dim
    X = np.rint(space.tabulate_dof_coordinates() * H / h).astype(int)
    y = X[:, 1] if dim == 3 else np.zeros(len(X), dtype=int)
    shape = (nx + 1, ny + 1 if dim == 3 else 1, nz + 1)
    ids = np.ravel_multi_index((X[:, 0], y, X[:, dim - 1]), shape)
    np.testing.assert_array_equal(np.sort(ids), np.arange(np.prod(shape)))
    return np.argsort(ids).reshape(shape)


def run(dim, args):
    sim = make_case(dim, args.linear, args.nonlinear)
    m = sim.momentum
    iu, idamage = material_order(m.W), material_order(sim.damage.D)
    print(
        f"{dim}D, {len(m.cells)} cells, {len(m._qidx)} quadrature points, "
        f"{m._C.x.array.nbytes / 2**20:.3f} MiB for the FE tangent"
    )
    states = []
    for _ in range(15):
        t = time.perf_counter()
        step = sim.advance_multirate()
        elapsed = time.perf_counter() - t
        u = m.w_prev_time.x.array.reshape(-1, dim)[iu] * float(sim.params.ucstar_float) * H * 1000.0
        d = sim.damage.d.x.array[idamage]
        states.append((step.dtstar, u, d))
        print(
            f"{dim}D dt*={step.dtstar:g}  time={elapsed:.6f} s  attempts={step.attempts}  "
            f"iterations={step.iterations}  max d={d.max():.4g}"
        )
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear", choices=["lu", "amg"], default="amg")
    parser.add_argument("--nonlinear", choices=["snes", "staggered"], default="staggered")
    args = parser.parse_args()
    if MPI.COMM_WORLD.size != 1:
        parser.error("Use one rank for the node-by-node comparison")
    plane, volume = run(2, args), run(3, args)
    error = np.zeros(3)
    for (h2, u2, d2), (h3, u3, d3) in zip(plane, volume):
        np.testing.assert_allclose(h2, h3)
        error = np.maximum(
            error, [abs(u3[..., [0, 2]] - u2).max(), abs(u3[..., 1]).max(), abs(d3 - d2).max()]
        )
    print(
        "Maxima over all steps [in-plane difference mm, lateral motion mm, damage difference]",
        error,
    )
    np.testing.assert_allclose([plane[-1][0], volume[-1][0]], [100.0, 100.0])
    np.testing.assert_allclose(error, 0.0, atol=1.0e-5)
    assert max(s[2].max() for s in plane + volume) < 1.0e-9


if __name__ == "__main__":
    main()
