"""End-to-end tests of the compiled plane and volume quadrature paths."""

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from kraken.base import Simulation
from kraken.damage.lowerorder import AT1
from kraken.momentum import TensorQuadrature
from kraken.momentum.tensorquadrature_multirate import TensorMultirate

comm = MPI.COMM_WORLD
VOLUME_CELLS = (mesh.CellType.hexahedron, mesh.CellType.tetrahedron)
CELLS = (mesh.CellType.quadrilateral, *VOLUME_CELLS)


def shear(cell_type, linear, nonlinear, *, total=False):
    grid = (
        mesh.create_unit_square(comm, 4, 4, cell_type=cell_type)
        if cell_type == mesh.CellType.quadrilateral
        else mesh.create_unit_cube(comm, 4, 3, 4, cell_type=cell_type)
    )
    dim = grid.geometry.dim
    sim = Simulation(grid)
    sim.order, sim.quad_degree = 1, 2
    p = sim.params
    p.H.value, p.l.value, p.Kic.value = 20.0, 10.0, 546040.0
    p.dt.value = 0.5 * p.τ_float
    sim.max_its = 15
    support = []

    def bc(V):
        support.append(fem.Function(V))
        ids = fem.locate_dofs_geometrical(
            V, lambda x: np.any(np.isclose(x[:dim], 0) | np.isclose(x[:dim], 1), axis=0)
        )
        return [fem.dirichletbc(support[0], ids)]

    solver = partial(
        TensorQuadrature, wet=False, inertia=False, total=total, linear=linear, nonlinear=nonlinear
    )
    sim.setup(solver, AT1, [bc, lambda V: []])
    sim.enable_multirate(max_dtstar=0.75, max_retries=0)
    return sim, support[0]


def prescribe(support, amount):
    dim = support.function_space.mesh.geometry.dim
    support.x.array.reshape(-1, dim)[:, 0] = (
        amount * support.function_space.tabulate_dof_coordinates()[:, dim - 1]
    )
    support.x.scatter_forward()


def exact(trial, dt):
    # Undamaged shear. The implicit stress invariant gives a scalar cubic.
    invariant = np.sum(trial**2)
    r = 1.0
    for _ in range(12):
        r -= (r + 4 * dt * invariant * r**3 - 1.0) / (1.0 + 12 * dt * invariant * r**2)
    return r * trial


@pytest.mark.parametrize("cell_type", CELLS)
@pytest.mark.parametrize("linear", ["lu", "amg"])
@pytest.mark.parametrize("nonlinear", ["snes", "staggered"])
def test_bdf2_shear(cell_type, linear, nonlinear):
    assert TensorMultirate is TensorQuadrature
    sim, support = shear(cell_type, linear, nonlinear)
    m, p = sim.momentum, sim.params
    dim = sim.msh.geometry.dim
    n = 3 if dim == 2 else 6
    assert m._C.ufl_shape == (n, n)
    assert m._s.ufl_shape == (n,)
    assert m.solver_kind == ("ksp" if nonlinear == "staggered" else "snes")
    ksp = m.solver if m.solver_kind == "ksp" else m.solver.getKSP()
    assert ksp.getPC().getType() == ("lu" if linear == "lu" else "gamg")
    m.force_tolerance = 1.0e-11
    x0 = sim.msh.geometry.x.copy()
    scale = float(p.ucstar_float)
    E, Q = np.zeros((3, 3)), np.zeros((3, 3))
    elapsed = 0.0
    # A constant shear rate. Use the effective solve interval for the
    # displacement BC. The two different physical step sizes exercise BDF2.
    for h, beta, dt in ((0.5, 0.0, 0.5), (0.75, 0.5625, 0.46875)):
        prescribe(support, 0.1 * dt)
        step = sim.advance_multirate()
        assert step.attempts == 1 and step.dtstar == pytest.approx(h)
        elapsed += h
        dE, dQ = (E, Q) if beta else (0.0, 0.0)
        L = np.zeros((3, 3))
        L[0, 2] = 0.1 * dt
        W = scale * (L - L.T) / 2

        def advance(a, delta, h=h, beta=beta, W=W):
            predicted = a + (h / 0.5) * delta
            return a + beta * delta + W @ predicted - predicted @ W

        trial = advance(E, dE) + (L + L.T) / 2
        E = exact(trial, dt)
        Q = advance(Q, dQ) + (trial - E)
        np.testing.assert_allclose(m.ε_e_prev_time.x.array.reshape(-1, 3, 3) - E, 0.0, atol=2.0e-9)
        if dim == 3:
            q = Q[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]] * [1, 1, 1, 2, 2, 2]
            np.testing.assert_allclose(m.history - q, 0.0, atol=2.0e-9)
        target = x0.copy()
        target[:, 0] += scale * 0.1 * elapsed * x0[:, dim - 1]
        np.testing.assert_allclose(sim.msh.geometry.x, target, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(m.area_ratio.x.array, 1.0, atol=1e-13, rtol=0.0)
        assert not sim.damage.d.x.array.any()


@pytest.mark.parametrize("cell_type", VOLUME_CELLS)
def test_volume_retry(cell_type):
    sim, support = shear(cell_type, "lu", "staggered", total=True)
    m = sim.momentum
    prescribe(support, 0.05)
    sim.advance_multirate()
    saved = [a.copy() for a in (sim.msh.geometry.x, m.history, m.ε_e_prev_time.x.array, m.weights)]
    commit = sim._commit_timestep

    def bad_commit(*, mesh_origin):
        commit(mesh_origin=mesh_origin)
        sim.msh.geometry.x[:, 0] *= -1.0

    prescribe(support, 0.125)
    with patch.object(sim, "_commit_timestep", side_effect=bad_commit), pytest.raises(
        RuntimeError, match="updated mesh"
    ):
        sim.advance_multirate()
    for arr, old in zip((sim.msh.geometry.x, m.history, m.ε_e_prev_time.x.array, m.weights), saved):
        np.testing.assert_array_equal(arr, old)
    assert m.nmatrix == 0 and not m._pending
    assert not m.q_offset.x.array.any()
    sim.advance_multirate()
    x = sim.msh.geometry.x
    np.testing.assert_allclose(
        x[:, 0] - m.x0[:, 0], 0.125 * float(sim.params.ucstar_float) * x[:, 2], atol=1.0e-12
    )


def test_tetrahedron_damage_quadrature():
    """Uniform dilation with d=x gives an exactly integrable quadratic stress."""
    grid = mesh.create_unit_cube(comm, 3, 2, 2, cell_type=mesh.CellType.tetrahedron)
    sim = Simulation(grid)
    sim.order, sim.quad_degree = 1, 2
    sim.params.dt.value = 0.0
    sim.setup(partial(TensorQuadrature, wet=False), AT1)
    m, p = sim.momentum, sim.params
    m.w.interpolate(lambda x: 0.1 * x)
    sim.damage.d.interpolate(lambda x: x[0])
    m.refresh()
    stress = fem.assemble_scalar(fem.form(m.σ[0, 0] * sim.dx))
    nu, k = float(p.ν.value), float(p.ge_tol.value)
    intact = 0.1 * (2 + 6 * nu / (1 - 2 * nu))
    expected = intact * (k + (1 - k) / 3)
    assert comm.allreduce(stress, op=MPI.SUM) == pytest.approx(expected, abs=1.0e-12)


def test_large_plane_buffer():
    sim = Simulation(mesh.create_unit_square(comm, 32 * comm.size, 32))
    sim.params.dt.value = 0.2 * sim.params.τ_float
    sim.setup(partial(TensorQuadrature, wet=False, inertia=False), AT1)
    m = sim.momentum
    m.creep_newton_weight.value = 1.0
    m.w.interpolate(lambda x: np.stack((0.03 * x[1], np.zeros_like(x[0]))))
    m.w.x.scatter_forward()
    assert len(m._output) == 8192 < len(m._qidx)
    m.refresh(tangent=True)
    # All cells see exactly the same shear, including the final short batch.
    for f, ids, size in [(m.dq, m._qidx, 3), (m._s, m._qidx, 3), (m._C, m._eqidx, 9)]:
        rows = f.x.array.reshape(-1, size)[ids]
        assert np.max(abs(rows[0])) > 1.0e-7
        np.testing.assert_allclose(rows - rows[0], 0.0, atol=1.0e-11)


@pytest.mark.parametrize("cell_type", CELLS)
def test_checkpoint(cell_type, tmp_path):
    import adios4dolfinx

    # All MPI ranks must open the same file. Pytest allocates a directory per rank.
    filename = comm.bcast(tmp_path / "shelf.bp" if comm.rank == 0 else None, root=0)
    sim, support = shear(cell_type, "lu", "staggered", total=True)
    dim = sim.msh.geometry.dim
    m = sim.momentum
    prescribe(support, 0.05)
    # Add dilation so loss of the saved area/volume ratio would be visible.
    support.x.array.reshape(-1, dim)[:, 0] += (
        0.015 * support.function_space.tabulate_dof_coordinates()[:, 0]
    )
    sim.advance_multirate()
    sim.write_checkpoint(filename, 0.0, append=False)
    grid = adios4dolfinx.read_mesh(filename, comm)
    restored = Simulation(grid)
    restored.order, restored.quad_degree = 1, 2
    restored.params.H.value = 20.0
    restored.params.l.value = 10.0
    restored.params.Kic.value = 546040.0
    restored.params.dt.value = 0.5 * restored.params.τ_float
    restored.setup(
        partial(
            TensorQuadrature,
            wet=False,
            inertia=False,
            total=True,
            linear="lu",
            nonlinear="staggered",
        ),
        AT1,
    )
    restored.read_checkpoint(filename)
    r = restored.momentum

    def ordered(a):
        return np.sort(np.concatenate(comm.allgather(a.ravel().copy())))

    # Node and cell numbering can change when ADIOS repartitions the mesh.
    def owned(f):
        dofs = f.function_space.dofmap
        return f.x.array[: dofs.index_map.size_local * dofs.index_map_bs]

    for f, g in [
        (r.ε_e_prev_time, m.ε_e_prev_time),
        (r.w_prev_time, m.w_prev_time),
        (r.area_ratio, m.area_ratio),
    ]:
        np.testing.assert_allclose(ordered(owned(f)), ordered(owned(g)), atol=1.0e-13, rtol=1.0e-13)
    assert r.jmin > 1.0 + 1.0e-8
    r._update_cell_areas()
    np.testing.assert_allclose(r.area_ratio.x.array, r.jmin, atol=1.0e-13, rtol=1.0e-13)
    if dim == 3:
        np.testing.assert_allclose(
            ordered(r.history), ordered(m.history), atol=1.0e-13, rtol=1.0e-13
        )
    restored.enable_multirate()
    assert restored._multirate.previous is None


def test_reference_plane_strain():
    """Compare a wet, fully implicit step with the independent UFL return map."""
    from kraken.momentum import TensorUFL

    def run(solver):
        sim = Simulation(mesh.create_unit_square(comm, 4, 4))
        sim.order, sim.quad_degree = 1, 2
        p = sim.params
        p.H.value, p.l.value, p.Kic.value = 20.0, 10.0, 546040.0
        p.dt.value = 0.15 * p.τ_float

        def bc(V):
            facets = mesh.locate_entities_boundary(sim.msh, 1, lambda x: np.isclose(x[0], 0.0))
            dofs = fem.locate_dofs_topological(V.sub(0), 1, facets)
            return [fem.dirichletbc(0.0, dofs, V.sub(0))]

        sim.setup(solver, AT1, [bc, lambda V: []])
        m = sim.momentum
        m.initial_infinite_shelf()
        sim.max_its = 12
        flag, _ = sim.fixed_point(implicit_creep=True)
        assert flag == 1
        sim.timestep()
        return (
            m.ε_e_prev_time.x.array.copy(),
            m.w_prev_time.x.array.copy(),
            sim.msh.geometry.x.copy(),
        )

    for compiled, reference in zip(run(TensorQuadrature), run(TensorUFL)):
        np.testing.assert_allclose(compiled, reference, atol=5.0e-9, rtol=1.0e-8)
