"""Compiled updated-Lagrangian Maxwell–Glen mechanics in plane strain and 3D.

The mesh dimension selects a 3 × 3 or 6 × 6 material tangent. Both paths
update full elastic strain and share the same Simulation time integrators.
"""

import adios4dolfinx
import basix
import basix.ufl as bufl
import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from ..numerics import maths_functions as mf
from ..numerics import solvers
from ..numerics.energy_splits import Koverμ
from ._correction import Correction
from ._geometry import MovingGrid
from .tensorquadrature import QuadratureState, rotate


def _load_material(plane):
    # Import lazily so the UFL path still works from a source-only checkout.
    try:
        from . import _quadrature

        return _quadrature.plane_strain if plane else _quadrature.volume
    except ImportError as exc:
        raise ImportError(
            "Build the Kraken material extension with "
            "'python3 setup.py build_ext --inplace --force'"
        ) from exc


def engineering(e):
    """Pack a symmetric 3D strain as xx, yy, zz, 2yz, 2xz, 2xy."""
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


def _plane_strain(e):
    return ufl.as_vector((e[0, 0], e[2, 2], e[0, 2] + e[2, 0]))


class TensorQuadrature(Correction, MovingGrid, QuadratureState):
    """Solve for displacement and update the constitutive state at quadrature points.

    The 2D defaults are SNES, MUMPS, inertia and lagged cubic fluidity.
    In 3D use P1 tetrahedra or Q1 hexahedra with degree-two quadrature.
    Defaults are a staggered displacement correction, CG with GAMG, no inertia
    and implicit cubic creep. Adaptive stepping requests implicit creep in
    both dimensions.

    `nonlinear="snes"` uses the full Jacobian. `nonlinear="staggered"`
    uses one symmetric correction per outer iteration. `linear="lu"` selects
    MUMPS. `linear="amg"` selects GAMG with GMRES for SNES or CG for the
    symmetric correction. The damage solver chooses its own linear solver.
    """

    def __init__(
        self, sim, *, linear=None, nonlinear=None, wet=None, inertia=None, jaumann=True, total=False
    ):
        """Configure mechanics on a simulation with real double-precision PETSc.

        Use `wet=False` for dry tests. The default wet model includes gravity,
        ocean pressure and crack pressure. Zero-duration equilibrium requires
        `inertia=False` and no basal friction. Jaumann rotation defaults to on.
        Prescribe displacement increments unless `total=True`, which uses the
        cumulative displacement on material points.
        """
        mesh, p = sim.msh, sim.params
        self.dim = mesh.geometry.dim
        self.plane = self.dim == 2
        if mesh.topology.dim != self.dim or self.dim not in (2, 3):
            raise ValueError("Use a planar mesh or a 3D volume mesh")
        if not self.plane and (
            mesh.basix_cell() not in (basix.CellType.tetrahedron, basix.CellType.hexahedron)
            or sim.order != 1
            or sim.quad_degree != 2
        ):
            raise ValueError("3D requires P1 tetrahedra or Q1 hexahedra with quadrature degree two")
        if float(p.n.value) not in (1.0, 3.0) or not 0.0 < float(p.ν.value) < 0.5:
            raise ValueError("TensorQuadrature requires n=1 or 3 and 0 < nu < 0.5")
        if nonlinear is None:
            nonlinear = "snes" if self.plane else "staggered"
        if linear is None:
            linear = "lu" if getattr(sim, "rift_direct", self.plane) else "amg"
        if nonlinear not in ("snes", "staggered") or linear not in ("lu", "amg"):
            raise ValueError("Expected nonlinear='snes' or 'staggered' and linear='lu' or 'amg'")
        self.solver_kind = "snes" if nonlinear == "snes" else "ksp"
        self.direct = linear == "lu"
        self.rebuild = max(1, int(getattr(sim, "rift_rebuild", 15)))
        self.wet = getattr(sim, "rift_wet", True) if wet is None else wet
        self.inertia = self.plane if inertia is None else inertia
        self.ncomp = 3 if self.plane else 6
        super().__init__(sim, components=self.ncomp, total=total, jaumann=jaumann, adaptive=True)
        if self.w.x.array.dtype != np.float64:
            raise ValueError("TensorQuadrature requires real double-precision PETSc")
        # Preserve the default Picard iteration in the original 2D driver.
        # Adaptive stepping explicitly requests implicit creep in either dimension.
        self.default_implicit_creep = not self.plane
        self.creep_newton_weight.value = float(self.default_implicit_creep)
        self.geometry_offset = fem.Function(self.V)
        self._pending = False
        self._setup_geometry()

    @property
    def pw(self):
        if not self.wet:
            return ufl.as_ufl(0.0)
        p, mesh = self.sim.params, self.sim.msh
        z = (
            ufl.SpatialCoordinate(mesh)[self.dim - 1]
            + p.ucstar * self.du[self.dim - 1]
            - self.geometry_offset[self.dim - 1]
        )
        return ufl.max_value(0.0, p.ρwstar * (p.sea_level_star - z)) + p.patmstar

    @property
    def p_crack(self):
        return super().p_crack if self.wet else ufl.as_ufl(0.0)

    @property
    def σ(self):
        if self.plane:
            # Plane assembly only stores xx, zz, xz. Diagnostics include yy.
            return super().σ
        s = self._s
        return ufl.as_tensor([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])

    @property
    def ψplus(self):
        return super().ψplus if self.plane else self._psi

    def setup_momentum(self):
        mesh, p = self.sim.msh, self.sim.params
        self.cells = np.arange(mesh.topology.index_map(self.dim).size_local, dtype=np.int32)
        self._eqidx = self.E.dofmap.list[: len(self.cells)].ravel()
        self._qidx = self.Q.dofmap.list[: len(self.cells)].ravel()
        self._s = fem.Function(self.Q, name="stress")
        e = self.ε_trial
        pressure_shift = self.p_crack / (3 * Koverμ(p.ν))
        self.kernel = _load_material(self.plane)
        if self.plane:
            self._C = fem.Function(self.E, name="in-plane material tangent")
            f = ufl.conditional(ufl.eq(p.n, 1.0), 1.0, self.fluidity_prev_it)
            data = ufl.as_vector(
                (
                    e[0, 0],
                    e[1, 1],
                    e[2, 2],
                    (e[2, 0] + e[0, 2]) / 2,
                    self.sim.damage.g,
                    pressure_shift,
                    f,
                )
            )
            # Limit interleaved scratch storage. The FE tangent itself has
            # only nine entries per point, even on large 2D meshes.
            self._output = np.empty((min(8192, len(self._qidx)), 15))
            self._map_material = self._plane_update
            pack = _plane_strain
        else:
            self._setup_volume()
            strain = engineering(e + pressure_shift * ufl.Identity(3))
            data = ufl.as_vector([strain[i] for i in range(6)] + [self.sim.damage.g, self.p_crack])
            self._map_material = self._volume_update
            pack = engineering
        self._input = fem.Expression(data, self.quad_points)
        self._setup_history_expressions()

        v, dw = ufl.TestFunction(self.W), ufl.TrialFunction(self.W)
        Bv = pack(ufl.sym(mf.L(v)))
        self.F = self._momentum_residual(
            ufl.dot(self._s, Bv), v, wet=self.wet, inertia=self.inertia
        )
        if self.solver_kind == "snes":
            Bdu = pack(ufl.derivative(e, self.w, dw))
            extra = ufl.derivative(self.F, self.w, dw)
        else:
            # Lag spin and lateral follower terms only in the correction.
            Bdu = pack(ufl.sym(mf.L(dw)))
            z = self.dim - 1
            extra = None
            if self.wet:
                sea = self.sim.marked_ds(2) if self.sim.basal_friction else ufl.ds
                vertical = self.pw * ufl.FacetNormal(mesh)[z] * v[z] * sea
                extra = ufl.derivative(vertical, self.w, dw)
            if self.inertia or self.sim.basal_friction:
                mass = (
                    p.C_inertia * self.ρ * ufl.inner(self.acceleration, v) * self.dx
                    if self.inertia
                    else None
                )
                if self.sim.basal_friction:
                    friction = p.βstar * ufl.inner(self.du / p.dtstar, v) * self.sim.marked_ds(1)
                    mass = friction if mass is None else mass + friction
                term = ufl.derivative(mass, self.w, dw)
                extra = term if extra is None else extra + term
            if self.crack_viscosity:
                drag = ufl.inner(self.σcrack, ufl.sym(mf.L(v))) * self.dx
                term = ufl.derivative(drag, self.w, dw)
                extra = term if extra is None else extra + term
        self.J = ufl.dot(Bv, ufl.dot(self._C, Bdu)) * self.dx
        if extra is not None:
            self.J += extra
        if self.solver_kind == "snes":
            self.problem = solvers.SNESProblemMOD(
                self.F, self.w, self.bc_e, self.J, self.update_constitutive_state
            )
        else:
            self._setup_correction()

    def _setup_volume(self):
        mesh = self.sim.msh
        el = bufl.quadrature_element(
            mesh.basix_cell(),
            value_shape=(6, 6),
            scheme=self.sim.quad_scheme,
            degree=self.sim.quad_degree,
        )
        self._C = fem.Function(fem.functionspace(mesh, el), name="material tangent")
        self._psi = fem.Function(self.FluiditySpace, name="positive energy")
        self._fidx = self.FluiditySpace.dofmap.list[: len(self.cells)].ravel()
        self._buffers = volume_buffers(
            self._s, self._C, self._psi, len(self.cells), len(self.quad_points)
        )
        n = len(self._qidx)
        self.increment = np.zeros((n, 6))
        self.history = np.zeros_like(self.increment)
        self.q = fem.Function(self.Q, name="accumulated viscous engineering strain")
        self.q_offset = fem.Function(self.Q)
        q = mf.viscous_strain(self.q)
        q_trial = mf.viscous_strain(self.q + self.q_offset)
        rotated = rotate(q, self.spin, q_trial)
        self._rotate_q = fem.Expression(engineering(rotated), self.quad_points)

    def _plane_update(self, data, dt, nu, theta, tangent):
        rows = data.reshape(-1, 7)
        q = self.dq.x.array.reshape(-1, 3)
        stress = self._s.x.array.reshape(-1, 3)
        C = self._C.x.array.reshape(-1, 9)
        size = max(1, len(self._output))
        for start in range(0, len(rows), size):
            batch = slice(start, start + size)
            out = self._output[: len(rows[batch])]
            if not self.kernel(rows[batch], out, dt, nu, theta, tangent):
                raise RuntimeError("Plane-strain update failed")
            ids = self._qidx[batch]
            q[ids] = out[:, :3]
            stress[ids] = out[:, 3:6]
            if tangent:
                C[self._eqidx[batch]] = out[:, 6:15]

    def _volume_update(self, data, dt, nu, theta, tangent):
        s, D, h = [item[0] for item in self._buffers]
        lagged = None
        if theta != 1.0 and float(self.sim.params.n.value) != 1.0:
            lagged = self.fluidity_prev_it.x.array[self._fidx]
        self.kernel(
            data.reshape(-1, 8), s, D if tangent else None, h, self.increment, nu, dt, theta, lagged
        )
        self.dq.x.array.reshape(-1, 6)[self._qidx] = self.increment
        scatter_volume(self._buffers, tangent)

    def refresh(self, tangent=False):
        """Evaluate trial stress and creep, optionally also updating the material tangent."""
        mesh, p = self.sim.msh, self.sim.params
        dt = float(p.dt.value) / float(p.τ_float)
        if (
            not np.isfinite(dt)
            or dt < 0
            or float(p.n.value) not in (1.0, 3.0)
            or not float(p.A0.value) > 0.0
        ):
            raise ValueError("Require positive A0, n=1 or 3 and nonnegative dt")
        if not 0.0 < float(p.ν.value) < 0.5:
            raise ValueError("Require 0 < nu < 0.5")
        if dt == 0 and (self.inertia or self.sim.basal_friction or self.crack_viscosity):
            raise ValueError("Zero duration requires quasistatic, frictionless mechanics "
                             "without crack viscosity")
        theta = 0.0 if float(p.n.value) == 1.0 else float(self.creep_newton_weight.value)
        if not 0.0 <= theta <= 1.0:
            raise ValueError("Require 0 <= creep_newton_weight <= 1")
        data = self._input.eval(mesh, self.cells)
        failure = None
        self._pending = False
        try:
            self._map_material(data, dt, float(p.ν.value), theta, tangent)
        except (FloatingPointError, RuntimeError) as exc:
            failure = str(exc)
        comm = mesh.comm
        rank = comm.allreduce(comm.size if failure is None else comm.rank, op=MPI.MIN)
        if rank < comm.size:
            raise RuntimeError(
                f"Material update on rank {rank} failed: {comm.bcast(failure, root=rank)}"
            )
        # Volume assembly reads owned cells only. Keep the compact plane
        # fields synchronised for legacy postprocessing on ghost cells.
        if self.plane:
            self.dq.x.scatter_forward()
            self._s.x.scatter_forward()
            if tangent:
                self._C.x.scatter_forward()
        self._pending = True

    def update_constitutive_state(self):
        self.refresh(tangent=True)

    def setup_solver(self):
        if self.solver_kind == "ksp":
            self.nmatrix = self.age = 0
            self._setup_ksp()
        else:
            super().setup_solver()
            if not self.direct:
                k = self.solver.getKSP()
                self._configure_linear(k, self.solver.getJacobian()[0], symmetric=False)

    def solve(self, assemble=True, safeguard=False):
        """Perform a momentum solve or one staggered correction at the current damage."""
        if self.solver_kind == "snes":
            super().solve()
            return
        self._correct(assemble, safeguard)
        if self.plane or float(self.creep_newton_weight.value) != 1.0:
            self.fluidity_prev_it.interpolate(self._fluidity_expr)
            self.fluidity_prev_it.x.scatter_forward()

    def force_limit(self):
        """Return the nonlinear force threshold based on the pre-correction residual."""
        return max(self.force_tolerance, self.force_rtol * self.pre_norm)

    def finish_stagger(self):
        """Check the force residual at the final displacement and damage.

        A single linear correction always needs this check. The SNES solver
        makes it when `sim.check_force` is set.
        """
        if self.solver_kind != "ksp":
            return super().finish_stagger()
        return self.residual() <= self.force_limit()

    def sync_q(self):
        self.q.x.array.reshape(-1, 6)[self._qidx] = self.history
        self.q.x.scatter_forward()

    def elastic_gp(self):
        a = self.ε_e_prev_time.x.array.reshape(-1, 9)[self._eqidx]
        return a[:, [0, 4, 8, 5, 2, 1]] * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

    def set_elastic_gp(self, e):
        a = self.ε_e_prev_time.x.array.reshape(-1, 9)
        a[self._eqidx] = e[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]] * np.array(
            [1.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 1.0]
        )
        self.ε_e_prev_time.x.scatter_forward()

    def timestep(self, move_mesh=True, *, mesh_origin=None):
        """Commit the accepted displacement and material fields and normally move nodes.

        Use `Simulation.timestep` for manual coupled steps. The adaptive
        controller supplies its own geometry origin and commits internally.
        """
        mesh, p = self.sim.msh, self.sim.params
        if move_mesh:
            x, det = self._candidate(mesh_origin)
        if self._pending or self.plane:
            if not self.plane:
                self.dq.x.scatter_forward()
            self.ε_e_updated.interpolate(self._elastic_strain_expr)
            self.ε_e_updated.x.scatter_forward()
            local = np.isfinite(self.ε_e_updated.x.array).all()
            if not self.plane:
                q = self._rotate_q.eval(mesh, self.cells).reshape(-1, 6) + self.increment
                local = local and np.isfinite(q).all()
            if not mesh.comm.allreduce(bool(local), op=MPI.LAND):
                raise FloatingPointError("Non-finite material history")
            self.ε_e_prev_time.x.array[:] = self.ε_e_updated.x.array
            if not self.plane:
                self.history[:] = q
                self.sync_q()
        dt = float(p.dt.value) / float(p.τ_float)
        u, previous = self.w.x.array, self.w_prev_time.x.array
        du = u - previous if self.total else u
        self.velocity_prev_time.x.array[:] = du / dt if dt else 0.0
        if self.total:
            previous[:] = u
        else:
            previous[:] += du
        if move_mesh:
            self._accept_geometry(x, det)
        self.revert()

    def revert(self):
        """Reset displacement and viscous increments for the next trial."""
        self.w.x.array[:] = self.w_prev_time.x.array if self.total else 0.0
        self.w_prev_it.x.array[:] = self.w.x.array
        self.dq.x.array.fill(0.0)
        self.dq_prev_it.x.array.fill(0.0)
        self._pending = False
        if hasattr(self, "problem"):
            self.problem._constitutive_x = None

    def restore_geometry(self):
        """Synchronise derived buffers after a retry or checkpoint restore."""
        mesh = self.sim.msh
        det = self._jac(mesh.geometry.x)
        self._jacobian_bounds(det)
        if not self.plane:
            self.history[:] = self.q.x.array.reshape(-1, 6)[self._qidx]
            self.weights = self.last_weights = self._weights(det)
            self.increment.fill(0.0)
        self._pending = False
        if self.solver_kind == "ksp":
            self.nmatrix = self.age = 0
        else:
            self.problem._constitutive_x = None

    def write_checkpoint(self, filename, t=0):
        super().write_checkpoint(filename, t)
        if not self.plane:
            adios4dolfinx.write_function(filename, self.q, name="viscous_history", time=t)

    def read_checkpoint(self, filename, t=0):
        """Reload material fields and recover reference geometry from displacement.

        The simulation must already use the deformed mesh at the requested time.
        """
        super().read_checkpoint(filename, t)
        if not self.plane:
            adios4dolfinx.read_function(filename, self.q, name="viscous_history", time=t)
            self.q.x.scatter_forward()
        # The caller has loaded the deformed mesh. Reconstruct its reference
        # geometry from accumulated displacement and its mass from the saved ratio.
        saved_ratio = self.area_ratio.x.array.copy()
        self._update_cell_areas()
        self.area_0[:] = self.area / saved_ratio
        self.area_ratio.x.array[:] = saved_ratio
        du = self._mesh_displacement
        du.interpolate(self.w_prev_time)
        du.x.scatter_forward()
        self.x0[:] = self.sim.msh.geometry.x
        self.x0[:, : self.dim] -= (
            float(self.sim.params.ucstar_float)
            * du.x.array.reshape(-1, self.dim)[self.geometry_to_v]
        )
        self.det0 = self._jac(self.x0)
        self.restore_geometry()
