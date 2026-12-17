"""Full 3-D no-tension elasticity with one Newton correction per stagger.

Supports a fixed reference geometry. Uses the hydrostatic crack pressure
inherited from Kraken, with an option for a dry mechanical loading test.
The external pressure in wet tests is evaluated on the initial geometry.
"""

import basix.ufl as bufl
import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from ..numerics import energy_splits as es
from ..numerics import maths_functions as mf
from ._correction import Correction
from .elastic import Elasticity


def engineering(e):
    return ufl.as_vector([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])


def volume_buffers(stress, tangent, energy, ncells, points_per_cell):
    """Write C results straight to owned fields when the block order permits."""
    n = ncells * points_per_cell
    buffers = []
    for field, width in ((stress, 6), (tangent, 36), (energy, 1)):
        dm = field.function_space.dofmap
        if dm.bs != width:
            raise RuntimeError("Unexpected quadrature block size")
        ids = dm.list[:ncells].ravel()
        values = field.x.array.reshape(-1, width)
        if np.array_equal(ids, np.arange(n)):
            buffers.append((values[:n], None, values))
        else:
            buffers.append((np.empty((n, width)), ids, values))
    return buffers


def scatter_volume(buffers, tangent):
    """Copy back the non-contiguous fields after owned-cell evaluation."""
    for j, (buf, ids, values) in enumerate(buffers):
        if ids is not None and (tangent or j != 1):
            values[ids] = buf


class Elasticity3D(Correction, Elasticity):
    """Static small-strain solver for Kraken Simulation.setup.

    Set sim.rift_wet, sim.rift_direct and sim.rift_rebuild before setup.
    Call residual() after a stagger to check mechanical equilibrium at the
    new d. Use a separate VI convergence check for damage.
    """

    solver_kind = "ksp"

    def __init__(self, sim):
        from ._elastic3d import update

        self.update = update
        if sim.msh.geometry.dim != 3 or sim.msh.topology.dim != 3:
            raise ValueError("3D volume mesh required")
        if sim.basal_friction:
            raise ValueError("Static elasticity does not include basal friction")
        self.wet = getattr(sim, "rift_wet", False)
        self.direct = getattr(sim, "rift_direct", False)
        self.rebuild = max(1, int(getattr(sim, "rift_rebuild", 15)))
        super().__init__(sim)
        if self.u.x.array.dtype != np.float64:
            raise ValueError("real float64 PETSc required")

    @property
    def ψplus(self):
        return self._psi

    @property
    def σ(self):
        s = self._s
        return ufl.as_tensor([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])

    @property
    def p_crack(self):
        return super().p_crack if self.wet else ufl.as_ufl(0.0)

    @property
    def pw(self):
        p = self.sim.params
        return (
            (mf.water_pressure_static(self.sim.msh, p.ρwstar, p.sea_level_star) + p.patmstar)
            if self.wet
            else ufl.as_ufl(0.0)
        )

    @property
    def body_force(self):
        return super().body_force if self.wet else ufl.zero((3,))

    def setup_momentum(self):
        m, p = self.sim.msh, self.sim.params
        self.cells = np.arange(m.topology.index_map(3).size_local, dtype=np.int32)

        def quad(shape, name):
            el = bufl.quadrature_element(
                m.basix_cell(),
                value_shape=shape,
                scheme=self.sim.quad_scheme,
                degree=self.sim.quad_degree,
            )
            return fem.Function(fem.functionspace(m, el), name=name)

        self._s = quad((6,), "stress")
        self._C = quad((6, 6), "tangent")
        self._psi = quad((), "positive energy")
        self._buffers = volume_buffers(
            self._s, self._C, self._psi, len(self.cells), len(self.quad_points)
        )
        e = self.ε_e + self.p_crack / (3 * es.Koverμ(p.ν)) * ufl.Identity(3)
        strain = engineering(e)
        self._input = fem.Expression(
            ufl.as_vector([strain[k] for k in range(6)] + [self.sim.damage.g, self.p_crack]),
            self.quad_points,
        )
        v, du = ufl.TestFunction(self.W), ufl.TrialFunction(self.W)
        Bv, Bu = [engineering(ufl.sym(ufl.grad(a))) for a in (v, du)]
        self.F = ufl.dot(self._s, Bv) * self.dx
        if self.wet:
            self.F += (
                -ufl.dot(self.body_force, v) * self.dx
                + self.pw * ufl.dot(ufl.FacetNormal(m), v) * ufl.ds
            )
        self.J = ufl.dot(Bv, ufl.dot(self._C, Bu)) * self.dx
        self._setup_correction()

    setup_solver = Correction._setup_ksp
    solve = Correction._correct

    def refresh(self, tangent=False):
        data = self._input.eval(self.sim.msh, self.cells).reshape(-1, 8)
        s, D, h = [item[0] for item in self._buffers]
        failed = False
        try:
            self.update(data, s, D if tangent else None, h, float(self.sim.params.ν.value))
        except FloatingPointError:
            failed = True
        if self.sim.msh.comm.allreduce(failed, op=MPI.LOR):
            raise FloatingPointError("3D constitutive calculation failed")
        scatter_volume(self._buffers, tangent)
        # Assembly uses owned cells. No full tangent ghost exchange is needed.
