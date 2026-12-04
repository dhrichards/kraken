"""Plane-strain, no-tension momentum solver for adaptive moving-mesh steps."""

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from .tensorquadrature import Tensor
from ..numerics import maths_functions as mf, solvers
from ..numerics.energy_splits import Koverμ


def _engineering_strain(e):
    return ufl.as_vector((e[0, 0], e[2, 2], e[0, 2] + e[2, 0]))


class TensorMultirate(Tensor):
    """Tensor with a condensed no-tension tangent and moving-mesh BDF history."""

    def __init__(self, sim):
        mesh, p = sim.msh, sim.params
        if mesh.topology.dim != 2 or mesh.geometry.dim != 2 or float(p.n.value) not in (1., 3.):
            raise ValueError("TensorMultirate requires 2-D plane strain with Glen n=1 or n=3")
        if not 0. < float(p.ν.value) < .5:
            raise ValueError("TensorMultirate requires 0 < nu < 0.5")
        # Other momentum solvers can be used directly from a pure-Python checkout.
        try:
            from ._multirate_material import update_checked
        except ImportError as exc:
            raise ImportError(
                "Build TensorMultirate with a C compiler by running "
                "'python -m pip install -e .' in the Kraken checkout"
            ) from exc
        super().__init__(sim)
        if self.w.x.array.dtype != np.float64:
            raise ValueError("TensorMultirate requires a real double-precision PETSc build")
        self._material_update = update_checked
        self.geometry_offset = fem.Function(self.V)
        self.rotation_offset = fem.Function(self.E)
        spin = p.ucstar * ufl.skew(mf.L(self.du))
        self.ε_trial += ufl.dot(spin, self.rotation_offset) - ufl.dot(self.rotation_offset, spin)
        self.ε_e = self.ε_trial - mf.viscous_strain(self.dq)

    def setup_momentum(self):
        p = self.sim.params
        self._setup_history_expressions()
        self.setup_local_constitutive_solver()
        e = self.ε_trial
        fluidity = 1. if float(p.n.value) == 1. else self.fluidity_prev_it
        self._material_input = fem.Expression(ufl.as_vector((
            e[0, 0], e[1, 1], e[2, 2], (e[2, 0] + e[0, 2]) / 2,
            self.sim.damage.g, self.p_crack / (3 * Koverμ(p.ν)), fluidity,
        )), self.quad_points)
        self._material_output = np.empty((len(self._q_blocks), 15))
        self._stress = fem.Function(self.Q)
        self._tangent = fem.Function(self.E)
        self._tangent_blocks = self.E.dofmap.list[:len(self._local_cells)].ravel()

        test, trial = ufl.TestFunction(self.W), ufl.TrialFunction(self.W)
        test_strain = _engineering_strain(ufl.sym(mf.L(test)))
        trial_strain = _engineering_strain(ufl.derivative(self.ε_trial, self.w, trial))
        self.F = self._momentum_residual(ufl.inner(test_strain, self._stress), test)
        # The native tangent differentiates the stress coefficient. UFL handles
        # the displacement-dependent loads, including the pressure at the waterline.
        self.J = (ufl.inner(test_strain, ufl.dot(self._tangent, trial_strain)) * self.dx
                  + ufl.derivative(self.F, self.w, trial))
        self.problem = solvers.SNESProblemMOD(
            self.F, self.w, self.bc_e, self.J, self.update_constitutive_state
        )

    @property
    def pw(self):
        p, mesh = self.sim.params, self.sim.msh
        z = ufl.SpatialCoordinate(mesh)[1] + p.ucstar * self.du[1] - self.geometry_offset[1]
        return ufl.max_value(0., p.ρwstar * (p.sea_level_star - z)) + p.patmstar

    def update_constitutive_state(self):
        mesh, p = self.sim.msh, self.sim.params
        inputs = self._material_input.eval(mesh, self._local_cells).reshape(-1, 7)
        theta = 0. if float(p.n.value) == 1. else float(self.creep_newton_weight.value)
        out = self._material_output
        comm = mesh.comm
        failure = None
        try:
            if not self._material_update(inputs, out, float(p.dt.value) / p.τ_float,
                                         float(p.ν.value), theta):
                failure = "material routine returned False"
        except RuntimeError as exc:
            failure = str(exc)
        failed_rank = comm.allreduce(comm.size if failure is None else comm.rank, op=MPI.MIN)
        if failed_rank < comm.size:
            detail = comm.bcast(failure, root=failed_rank)
            raise RuntimeError(f"Local no-tension material update failed on rank {failed_rank}: {detail}")
        self.dq.x.array.reshape(-1, 3)[self._q_blocks] = out[:, :3]
        self._stress.x.array.reshape(-1, 3)[self._q_blocks] = out[:, 3:6]
        self._tangent.x.array.reshape(-1, 9)[self._tangent_blocks] = out[:, 6:15]
        for field in (self.dq, self._stress, self._tangent):
            field.x.scatter_forward()

    def read_checkpoint(self, filename, t=0):
        super().read_checkpoint(filename, t)
        # A fresh setup on the checkpoint mesh takes the moved cells as its
        # reference areas. Recover their undeformed areas from the saved ratios.
        areas = fem.assemble_vector(self.cell_area_form)
        areas.scatter_forward()
        self.area = areas.array.copy()
        self.area_0[:] = self.area / self.area_ratio.x.array
