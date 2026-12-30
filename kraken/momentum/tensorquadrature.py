"""Shared quadrature state and the plane-strain UFL reference solver.

The compiled TensorQuadrature subclass lives in quadrature.py. Both
solvers use the same displacement space and first-order Jaumann update.
"""

import adios4dolfinx
from .base import Momentum
from dolfinx import fem
from mpi4py import MPI
import ufl
import basix.ufl as bufl
import numpy as np
from kraken.numerics import maths_functions as mf
from kraken.numerics import solvers
from petsc4py import PETSc
import basix
from ufl.algorithms import expand_derivatives


def rotate(e, spin, predicted=None):
    """Add the first-order Jaumann rotation using the predicted strain when supplied."""
    a = e if predicted is None else predicted
    return e + ufl.dot(spin, a) - ufl.dot(a, spin)


class QuadratureState(Momentum):
    """Manage displacement, loads, quadrature fields and accepted material history."""

    def __init__(self, sim, *, components=3, total=False, jaumann=True, adaptive=False):
        super().__init__(sim)

        self.creep_newton_weight = fem.Constant(
            self.sim.msh, PETSc.ScalarType(0.0)
        )

        msh = self.sim.msh
        cell = msh.basix_cell()
        gdim = msh.geometry.dim

        # ---------------------------------------------------------------
        # The standard unknown is a displacement increment.
        # ---------------------------------------------------------------
        self.u_el = bufl.element(
            "CG", cell, self.sim.order, shape=(gdim,)
        )

        self.W = fem.functionspace(msh, self.u_el)

        self.w = fem.Function(
            self.W, name="displacement increment"
        )
        self.w_prev_it = fem.Function(
            self.W, name="displacement increment previous iteration"
        )
        self.w_prev_time = fem.Function(
            self.W, name="accumulated displacement"
        )

        # These are aliases, not copies or mixed-space splits.
        self.du_prev_it = self.w_prev_it
        self.u_prev_time = self.w_prev_time

        self.total = total
        self.du = self.w - self.w_prev_time if total else self.w
        self.u = self.w if total else self.u_prev_time + self.du
        if total:
            self.w.name = "total material displacement"
        self.u_prev_it = self.w_prev_it

        # The callback receives the vector displacement space.
        self.bc_e = self.sim.bc_funcs[0](self.W)

        # ---------------------------------------------------------------
        # Quadrature rule and local internal-variable storage
        # ---------------------------------------------------------------
        self.quad_degree = self.sim.quad_degree

        self.q_el = bufl.quadrature_element(
            cell,
            value_shape=(components,),
            scheme=self.sim.quad_scheme,
            degree=self.quad_degree,
        )

        self.Q = fem.functionspace(msh, self.q_el)

        # Local viscous increment for the current mechanical iterate.
        # Updated by the local constitutive solver.
        self.dq = fem.Function(
            self.Q, name="local viscous strain increment"
        )

        # Snapshot from the previous staggered iteration.
        self.dq_prev_it = fem.Function(
            self.Q, name="local viscous strain increment previous iteration"
        )

        self.ε_el = bufl.quadrature_element(
            cell,
            value_shape=(3, 3),
            scheme=self.sim.quad_scheme,
            degree=self.quad_degree,
        )

        self.E = fem.functionspace(msh, self.ε_el)

        # Accepted physical-timestep history.
        self.ε_e_prev_time = fem.Function(
            self.E, name="previous elastic strain"
        )

        # Temporary storage before committing history.
        self.ε_e_updated = fem.Function(
            self.E, name="updated elastic strain"
        )

        self.dx = self.sim.dx

        # Points used by fem.Expression for local constitutive evaluations.
        self.quad_points, self.quad_weights = basix.make_quadrature(
                cell,
                self.quad_degree,
                rule=basix.quadrature.string_to_type(self.sim.quad_scheme),
            )

        # ---------------------------------------------------------------
        # Both dimensions use 3D material tensors.
        # ---------------------------------------------------------------
        self.ε_v_dot = (
            mf.viscous_strain(self.dq) / self.sim.params.dtstar
        )

        self.ε_v_dot_prev_it = (
            mf.viscous_strain(self.dq_prev_it) / self.sim.params.dtstar
        )

        self.spin = self.sim.params.ucstar * ufl.skew(mf.L(self.du)) if jaumann else ufl.zero((3, 3))
        predicted = self.ε_e_prev_time
        if adaptive:
            self.rotation_offset = fem.Function(self.E)
            predicted = predicted + self.rotation_offset
        self.ε_trial = (
            rotate(self.ε_e_prev_time, self.spin, predicted)
            + ufl.sym(mf.L(self.du))
        )

        self.ε_e = (
            self.ε_trial
            - mf.viscous_strain(self.dq)
        )

        fluidity_el = bufl.quadrature_element(
            cell,
            value_shape=(),
            scheme=self.sim.quad_scheme,
            degree=self.quad_degree,
        )

        self.FluiditySpace = fem.functionspace(msh, fluidity_el)

        # Frozen coefficient during each mechanical solve.
        self.fluidity_prev_it = fem.Function(
            self.FluiditySpace, name="lagged fluidity"
        )

        self.fluidity_used = fem.Function(
            self.FluiditySpace, name="fluidity used in momentum solve"
        )

        # Nondimensional velocity, scaled by uc / τ.
        self.velocity_prev_time = fem.Function(
            self.W, name="previous velocity"
        )

        self.velocity = self.du / self.sim.params.dtstar

        # Nondimensional acceleration, scaled by uc / τ².
        self.acceleration = (
            (self.velocity - self.velocity_prev_time)
            / self.sim.params.dtstar
        )

        # Leave the crack viscosity out of the forms unless it is set.
        ηcrack = float(self.sim.params.ηcrack.value)
        if not (np.isfinite(ηcrack) and ηcrack >= 0.0):
            raise ValueError("ηcrack must be finite and nonnegative")
        self.crack_viscosity = ηcrack > 0.0

    def _setup_history_expressions(self):

        # Reuse interpolation kernels and geometry-space storage. Expressions
        # read current coefficients and mesh coordinates at each evaluation.
        s = ufl.dev(self.σ)
        self._fluidity_expr = fem.Expression(
            ufl.inner(s, s) / 2,
            self.FluiditySpace.element.interpolation_points(),
        )
        self._elastic_strain_expr = fem.Expression(
            self.ε_e, self.E.element.interpolation_points()
        )
        self._mesh_displacement_expr = fem.Expression(
            self.du, self.V.element.interpolation_points()
        )
        self._mesh_displacement = fem.Function(self.V)

    @property
    def σcrack(self):
        """Viscous stress inside fully broken ice, in model units.

        Acts where the last accepted damage is one, so the broken region stays
        fixed during nonlinear iterations and retries. Rigid motion gives no
        stress. The Maxwell history, fluidity and fracture energy exclude it.
        """
        p = self.sim.params
        broken = ufl.conditional(ufl.ge(self.sim.damage.d_prev_time, 1 - 1e-10), 1.0, 0.0)
        return 2 * p.ηcrackstar * broken * ufl.sym(mf.L(self.du)) / p.dtstar

    def _momentum_residual(self, internal_work, v, *, wet=True, inertia=True):
        """Add the body, boundary and inertia terms to the supplied stress work."""
        p = self.sim.params
        n = ufl.FacetNormal(self.sim.msh)
        self.ρ = p.ρistar / self.area_ratio
        f = self.ρ * mf.body_force(self.sim.msh)
        residual = (internal_work - ufl.inner(f, v)) * self.dx if wet else internal_work * self.dx
        if self.sim.basal_friction:
            residual += self.pw * ufl.inner(n, v) * self.sim.marked_ds(2)
            residual += p.βstar * ufl.inner(self.du / p.dtstar, v) * self.sim.marked_ds(1)
        elif wet:
            residual += self.pw * ufl.inner(n, v) * ufl.ds
        if inertia:
            residual += p.C_inertia * self.ρ * ufl.inner(self.acceleration, v) * self.dx
        if self.crack_viscosity:
            residual += ufl.inner(self.σcrack, ufl.sym(mf.L(v))) * self.dx
        return residual

    def setup_solver(self):
        # Retry setup must also discard workspace left by a callback exception.
        if hasattr(self, "_snes_x"):
            self._snes_x.destroy()
        super().setup_solver()
        # Callbacks write trial values into w; keep SNES's iterate separate.
        self._snes_x = self.w.x.petsc_vec.duplicate()

    def solve(self):
        # Full-array copies preserve the synchronised source ghost values.
        self.fluidity_used.x.array[:] = self.fluidity_prev_it.x.array
        # Damage, fluidity or other coefficients may have changed since
        # the previous momentum solve.
        self.problem._constitutive_x = None

        self.w.x.petsc_vec.copy(self._snes_x)
        self.solver.solve(None, self._snes_x)
        reason = self.solver.getConvergedReason()
        if reason == -3:
            raise RuntimeError(
                f"Momentum solve failed: SNES reason {reason}"
            )

        # Copy the final SNES iterate back, including after a rejected trial,
        # and ensure dq matches it; reuse dq if already current.
        self.problem._update_state(self._snes_x)


        self.w_prev_it.x.array[:] = self.w.x.array[:]
        self.dq_prev_it.x.array[:] = self.dq.x.array[:]


        self.fluidity_prev_it.interpolate(self._fluidity_expr)
        self.fluidity_prev_it.x.scatter_forward()

    def finish_stagger(self):
        """With `sim.check_force`, test the force balance at the final damage.

        The momentum solve precedes the damage solve in each outer iteration.
        This repeats the material update at the new damage and leaves it in
        place, so an accepted elastic strain also belongs to that damage.
        """
        if not self.sim.check_force:
            return True
        self.problem._constitutive_x = None
        F = self.solver.getFunction()[0]
        self.problem.F(self.solver, self._snes_x, F)
        self.force = F.norm()
        return self.force <= self.force_tolerance


    def _update_cell_areas(self):
        area_vec = fem.assemble_vector(self.cell_area_form)
        area_vec.scatter_forward()
        self.area = area_vec.array.copy()
        self.area_ratio.x.array[:] = self.area / self.area_0

    def write_checkpoint(self, filename, t=0):
        super().write_checkpoint(filename, t)
        adios4dolfinx.write_function(filename, self.ε_e_prev_time, name="epsiloneprevtime", time=t)
        adios4dolfinx.write_function(filename, self.fluidity_prev_it, name="fluidityprevit", time=t)
        adios4dolfinx.write_function(filename, self.dq, name="dq", time=t)
        adios4dolfinx.write_function(filename, self.dq_prev_it, name="dqprevit", time=t)
        adios4dolfinx.write_function(filename, self.w_prev_time, name="wprevtime", time=t)
        adios4dolfinx.write_function(filename, self.velocity_prev_time, name="velocityprevtime", time=t)
        adios4dolfinx.write_function(filename, self.fluidity_used, name="fluidityused", time=t)


    def read_checkpoint(self, filename, t=0):
        super().read_checkpoint(filename, t)
        adios4dolfinx.read_function(filename, self.ε_e_prev_time, name="epsiloneprevtime", time=t)
        adios4dolfinx.read_function(filename, self.fluidity_prev_it, name="fluidityprevit", time=t)
        adios4dolfinx.read_function(filename, self.dq, name="dq", time=t)
        adios4dolfinx.read_function(filename, self.dq_prev_it, name="dqprevit", time=t)
        adios4dolfinx.read_function(filename, self.w_prev_time, name="wprevtime", time=t)
        adios4dolfinx.read_function(filename, self.velocity_prev_time, name="velocityprevtime", time=t)
        adios4dolfinx.read_function(filename, self.fluidity_used, name="fluidityused", time=t)


class Tensor(QuadratureState):
    """Plane-strain UFL reference solver, exported as `kraken.momentum.TensorUFL`.

    The default `Simulation.setup()` selects this class. It uses the moving
    mesh, an incremental displacement unknown and a local constitutive solve.
    Use TensorQuadrature for the adaptive time controller or a 3D mesh.
    """

    def __init__(self, sim):
        if sim.msh.geometry.dim != 2:
            raise ValueError("Use kraken.momentum.TensorQuadrature for a 3D mesh")
        super().__init__(sim)

    def setup_momentum(self):
        self._setup_history_expressions()
        v = ufl.TestFunction(self.W)
        dw = ufl.TrialFunction(self.W)

        # Must be a UFL expression depending on self.du and self.dq.
        σ = self.σ

        s = ufl.dev(σ)

        s_e2 = ufl.inner(s,s)/2

        if self.sim.params.n.value == 1.0:
            creep_rate = s
        else:
            theta = self.creep_newton_weight

            fluidity = (
                (1.0 - theta) * self.fluidity_prev_it
                + theta * s_e2
            )
            creep_rate = fluidity * s

    
        self.F = self._momentum_residual(ufl.inner(σ, ufl.sym(mf.L(v))), v)

        # ---------------------------------------------------------------
        # Local constitutive residual: three equations per quadrature point
        # ---------------------------------------------------------------
        component_directions = [
            ufl.as_vector((1.0, 0.0, 0.0)),
            ufl.as_vector((0.0, 1.0, 0.0)),
            ufl.as_vector((0.0, 0.0, 1.0)),
        ]

        strain_basis = [
            mf.viscous_strain(ei)
            for ei in component_directions
        ]

        mismatch = self.sim.params.dtstar*(self.ε_v_dot - creep_rate)

        self.r_local = ufl.as_vector([
            ufl.inner(mismatch, Bi)
            for Bi in strain_basis
        ])

        # Local Jacobian A_ij = ∂r_i / ∂dq_j.
        # Use directional derivatives along the three component directions.
        A_columns = [
            expand_derivatives(
                ufl.derivative(
                    self.r_local, self.dq, ei
                )
            )
            for ei in component_directions
        ]

        self.A_local = ufl.as_matrix([
            [A_columns[j][i] for j in range(3)]
            for i in range(3)
        ])

        # Compile expressions for the local Newton solver.
        self.r_local_expr = fem.Expression(
            self.r_local, self.quad_points
        )

        self.A_local_expr = fem.Expression(
            self.A_local, self.quad_points
        )

        # ---------------------------------------------------------------
        # Consistent global Jacobian, including local viscous response
        # ---------------------------------------------------------------

        # Change in local residual caused by a displacement perturbation,
        # keeping dq fixed.
        dr_du = expand_derivatives(
            ufl.derivative(self.r_local, self.w, dw)
        )

        # Implicit differentiation of r_local(dq, u) = 0:
        # δdq = -A^{-1} (∂r/∂u)[δu].
        dq_response = -ufl.dot(
            ufl.inv(self.A_local), dr_du
        )

        # Direct displacement dependence of the global residual.
        J_direct = expand_derivatives(
            ufl.derivative(self.F, self.w, dw)
        )

        # Additional dependence through the locally solved dq.
        J_viscous = expand_derivatives(
            ufl.derivative(
                self.F, self.dq, dq_response
            )
        )

        self.J = J_direct + J_viscous

        self.setup_local_constitutive_solver()

        self.problem = solvers.SNESProblemMOD(
            self.F,
            self.w,
            bcs=self.bc_e,
            J=self.J,
            constitutive_update=self.update_constitutive_state,
        )


    def setup_local_constitutive_solver(self):
        msh = self.sim.msh

        # Solve on owned cells; communicate ghost values afterwards.
        num_owned_cells = msh.topology.index_map(
            msh.topology.dim
        ).size_local

        self._local_cells = np.arange(
            num_owned_cells, dtype=np.int32
        )

        q_dofmap = self.Q.dofmap

        # This implementation uses the blocked shape=(3,) quadrature element.
        if q_dofmap.bs != 3:
            raise ValueError(
                "Expected a quadrature space with block size 3."
            )

        if num_owned_cells:
            self._q_blocks = np.concatenate([
                q_dofmap.cell_dofs(int(cell))
                for cell in self._local_cells
            ])
        else:
            self._q_blocks = np.empty(0, dtype=np.int32)

        expected_points = num_owned_cells * len(self.quad_points)

        if len(self._q_blocks) != expected_points:
            raise ValueError(
                "Quadrature points and local DOF layout do not match."
            )

        # Starting tolerances in your nondimensional residual units.
        self.local_rtol = 1e-9
        self.local_atol = 1e-11
        self.local_max_it = 50

    def update_constitutive_state(self):
        self._update_constitutive_cells(self._local_cells, self._q_blocks)

    def _update_constitutive_cells(self, cells, blocks):
        """Local Newton solve with independent quadrature-point backtracking."""
        msh = self.sim.msh
        nqp = len(self.quad_points)

        q_values = self.dq.x.array.reshape(-1, 3)

        # Restore these values if this constitutive evaluation fails.
        q_before = q_values[blocks].copy()
        failure = None

        q_values[blocks] = 0.0

        if len(cells):
            r_reference = self.r_local_expr.eval(
                msh, cells
            ).reshape(-1, 3)

            reference_norm = np.linalg.norm(r_reference, axis=1)

            if not np.all(np.isfinite(reference_norm)):
                failure = "nonfinite zero-increment reference residual"
            else:
                tolerance = (
                    self.local_atol
                    + self.local_rtol * reference_norm
                )

        # Start Newton from the previous staggered solution.
        q_guess = self.dq_prev_it.x.array.reshape(-1, 3)
        q_values[blocks] = q_guess[blocks]

        max_backtracks = 20
        armijo = 1.0e-4


        if len(cells) and failure is None:

            r = self.r_local_expr.eval(msh, cells).reshape(-1, 3)

            for iteration in range(self.local_max_it + 1):
                residual_norm = np.linalg.norm(r, axis=1)

                if not np.all(np.isfinite(residual_norm)):
                    failure = (
                        f"nonfinite local residual at iteration {iteration}"
                    )
                    break

                active = np.flatnonzero(residual_norm > tolerance)

                if active.size == 0:
                    break

                if iteration == self.local_max_it:
                    failure = (
                        f"local iteration limit reached; "
                        f"{active.size} unconverged points; "
                        f"max residual={residual_norm[active].max():.3e}; "
                        f"max residual/tolerance="
                        f"{np.max(residual_norm[active] / tolerance[active]):.3e}"
                    )
                    break

                active_cells, cell_inverse = np.unique(
                    active // nqp, return_inverse=True
                )

                A_cells = self.A_local_expr.eval(
                    msh, cells[active_cells]
                ).reshape(-1, nqp, 3, 3)

                A = A_cells[cell_inverse, active % nqp]

                if not np.all(np.isfinite(A)):
                    failure = (
                        f"nonfinite local Jacobian at iteration {iteration}"
                    )
                    break

                try:
                    correction = np.linalg.solve(
                        A,
                        -r[active, :, None],
                    )[..., 0]

                except np.linalg.LinAlgError:
                    failure = (
                        f"singular local Jacobian at iteration {iteration}"
                    )
                    break

                if not np.all(np.isfinite(correction)):
                    failure = (
                        f"nonfinite Newton correction at iteration {iteration}"
                    )
                    break

                # Save this Newton iteration's starting values.
                q_base = q_values[blocks[active]].copy()
                norm_base = residual_norm[active].copy()
                tol_active = tolerance[active]

                # Each active point gets its own step length.
                alpha = np.ones(active.size)
                pending = np.ones(active.size, dtype=bool)

                for backtrack in range(max_backtracks + 1):
                    pending_ids = np.flatnonzero(pending)
                    point_ids = active[pending_ids]

                    q_values[blocks[point_ids]] = (
                        q_base[pending_ids]
                        + alpha[pending_ids, None]
                        * correction[pending_ids]
                    )

                    # Evaluate on owned cells. Accepted points retain their values.
                    pending_cells, cell_inverse = np.unique(
                        point_ids // nqp, return_inverse=True
                    )

                    r_cells = self.r_local_expr.eval(
                        msh, cells[pending_cells]
                    ).reshape(-1, nqp, 3)

                    r_trial = r_cells[cell_inverse, point_ids % nqp]

                    # Store the residual corresponding to each point's current trial dq.
                    # Once accepted, that point is no longer modified during backtracking.
                    r[point_ids] = r_trial

                    norm_trial = np.linalg.norm(r_trial, axis=1)

                    sufficient_decrease = (
                        norm_trial
                        <= (
                            1.0 - armijo * alpha[pending_ids]
                        ) * norm_base[pending_ids]
                    )

                    converged = norm_trial <= tol_active[pending_ids]

                    accepted = (
                        np.isfinite(norm_trial)
                        & (sufficient_decrease | converged)
                    )

                    pending[pending_ids[accepted]] = False

                    if not np.any(pending):
                        break

                    if backtrack == max_backtracks:
                        failure = (
                            f"local backtracking failed at Newton iteration {iteration}; "
                            f"{np.count_nonzero(pending)} points rejected; "
                            f"max starting residual={norm_base[pending].max():.3e}; "
                            f"max residual/tolerance="
                            f"{np.max(norm_base[pending] / tol_active[pending]):.3e}"
                        )
                        break

                    alpha[pending] *= 0.5

                if failure is not None:
                    break

        # All ranks participate, including ranks with no owned cells.
        failed_anywhere = msh.comm.allreduce(
            failure is not None, op=MPI.LOR
        )

        if failed_anywhere:
            # Restore state on every rank before reporting failure.
            q_values[blocks] = q_before
            self.dq.x.scatter_forward()

            reports = msh.comm.allgather(
                None if failure is None
                else f"rank {msh.comm.rank}: {failure}"
            )
            reports = [report for report in reports if report is not None]

            # Keep the exception readable when many ranks fail.
            details = "; ".join(reports[:4])
            if len(reports) > 4:
                details += f"; plus {len(reports) - 4} other ranks"

            if msh.comm.rank == 0:
                print("Local viscous constitutive solve failed: " + details, flush=True)

            raise RuntimeError(
                "Local viscous constitutive solve failed: " + details
            )

        self.dq.x.scatter_forward()


    def timestep(self, move_mesh=True, *, mesh_origin=None):

        self.ε_e_updated.interpolate(self._elastic_strain_expr)


        du = self._mesh_displacement
        du.interpolate(self._mesh_displacement_expr)
        du.x.scatter_forward()

        if move_mesh:
            if mesh_origin is not None:
                self.sim.msh.geometry.x[:] = mesh_origin
            self.sim.msh.geometry.x[:,:self.sim.msh.geometry.dim] += self.sim.params.ucstar_float*du.x.array.reshape((-1, self.sim.msh.geometry.dim))

        self.ε_e_prev_time.x.array[:] = self.ε_e_updated.x.array[:]
        self.w_prev_time.x.array[:] += self.w.x.array[:]

        dtstar = (
            float(self.sim.params.dt.value)
            / float(self.sim.params.τ_float)
        )

        self.velocity_prev_time.x.array[:] = (
            self.w.x.array / dtstar
        )

        self._update_cell_areas()
        for function in (
            self.w,
            self.w_prev_it,
            self.dq,
            self.dq_prev_it,
        ):
            # Zero owned and ghost entries together; no exchange is needed.
            function.x.array[:] = 0.0
