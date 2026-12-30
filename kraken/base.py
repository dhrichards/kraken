"""Couple momentum and damage on a shared mesh and manage accepted timesteps."""

from kraken import parameters, momentum, damage
from dolfinx import fem, mesh
import ufl
from mpi4py import MPI
import numpy as np
import adios4dolfinx
import kraken as kr
from petsc4py import PETSc

class Simulation:
    """Own the DOLFINx mesh, parameters, solvers and time integration state.

    Use coordinates scaled by the characteristic thickness. The initial
    bottom measure selects exterior facets at zero vertical coordinate.
    Set `order`, `quad_degree` and material parameters before `setup`.
    The defaults are displacement degree two and quadrature degree four.
    For 3D TensorQuadrature use P1 tetrahedra or Q1 hexahedra with degree-two quadrature.
    Set `check_force` to accept a coupled solve only when the forces also balance
    at the final damage.
    """
    def __init__(self, msh):
        self.msh = msh
        self.params = parameters.Params(self.msh)
        self._multirate = None
        self.order = 2
        self.quad_degree = max(4, 2 * self.order)
        self.quad_scheme =  "default"


        self.damage_on = True


        self.tol = 5e-6
        self.min_its = 2
        self.max_its = 300
        self.check_force = False

        self.basal_friction = False


        b_facets = mesh.locate_entities_boundary(self.msh, self.msh.topology.dim-1, lambda x: np.isclose(x[self.msh.geometry.dim-1], 0.0))
        mesh_tags = mesh.meshtags(self.msh, self.msh.topology.dim - 1, b_facets, 1)
        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=mesh_tags)
        self.ds_bottom = ds(1)

    @property
    def dx(self):
        """Cell measure with the simulation's quadrature degree and rule."""
        return ufl.Measure(
            "dx",
            domain=self.msh,
            metadata={
                "quadrature_degree": self.quad_degree,
                "quadrature_rule": self.quad_scheme,
            },
        )


    def use_basal_friction(self,bottom_boundary,ocean_boundaries):
        """Mark the bed for linear drag and the ocean boundary for pressure.

        Call before setup with disjoint facet markers. Prescribe a positive
        time interval and use ordinary stepping with friction enabled.
        """
        self.marked_ds = kr.boundaryconditions.marked_ds(self.msh,[bottom_boundary,ocean_boundaries])
        self.basal_friction = True


    def setup(self,MomentumSolver=momentum.tensorquadrature.Tensor,
                    DamageSolver=damage.higherorder.AT2,
                    bc_funcs=[lambda V: [], lambda V: []]):
        """Build new momentum and damage solvers and clear saved step history.

        Pass solver classes or factories accepting this simulation. The default
        pair is plane-strain TensorUFL and higherorder.AT2. For compiled moving
        meshes, pass kraken.momentum.TensorQuadrature explicitly.

        The two callbacks return lists of Dirichlet conditions for the momentum
        space and the damage field, in that order. The mixed damage solver passes
        its damage subspace. Initialise the stress or read a checkpoint afterwards.
        """


        self._multirate = None
        self._restart_state = None
        self.bc_funcs = bc_funcs
        self.damage = DamageSolver(self)
        self.momentum = MomentumSolver(self)
        
        
        self.momentum.setup()
        self.damage.setup()
        

    def interpolate_from_parent(self, parent, parent_cells, bcs):
        """Legacy transfer between a parent mesh and a submesh.

        This path assumes a Ttop parameter and compatible solver-specific
        interpolation methods. Current Params uses T. For a moving-mesh restart,
        read the saved mesh and use `read_checkpoint`.
        """

        self.tol = parent.tol
        self.min_its = parent.min_its
        self.max_its = parent.max_its


        self.params.Ttop.value = parent.params.T.value
        self.params.ρi.value = parent.params.ρi.value
        self.params.ρw.value = parent.params.ρw.value
        self.params.g.value = parent.params.g.value
        self.params.E.value = parent.params.E.value
        self.params.ν.value = parent.params.ν.value
        self.params.A0.value = parent.params.A0.value
        self.params.n.value = parent.params.n.value
        self.params.H.value = parent.params.H.value
        self.params.l.value = parent.params.l.value
        self.params.dt.value = parent.params.dt.value
        self.params.patm.value = parent.params.patm.value
        self.params.ge_tol.value = parent.params.ge_tol.value
        self.params.crack_level_above_sea.value = parent.params.crack_level_above_sea.value
        self.params.viscosity_tol.value = parent.params.viscosity_tol.value

        self.params.σt.value = parent.params.σt.value
        self.params.Kic.value = parent.params.Kic.value


        self.setup(type(parent.momentum), type(parent.damage), bcs)
        # msh_cell_imap = self.msh.topology.index_map(self.msh.topology.dim)
        # self.cells = np.arange(msh_cell_imap.size_local + msh_cell_imap.num_ghosts)
        # self.parent_cells = entity_map.sub_topology_to_topology(self.cells, inverse=False)

        self.parent_cells = parent_cells
        self.cells = np.arange(len(self.parent_cells))
        
        self.momentum.interpolate_from_parent(parent)
        self.damage.interpolate_from_parent(parent)


    def enable_multirate(self, *, max_dtstar=512., growth_iterations=None, max_retries=30,
                         velocity_predictor="extrapolate", retry_stalled_momentum=False,
                         **legacy):
        """Enable adaptive stepping from the accepted floating-shelf state.

        Requires TensorQuadrature, active lowerorder.AT1 or higherorder.AT1Bounded
        and no basal friction. Set a positive `params.dt.value` in seconds first.
        The first step uses backward Euler, including after a restart. Later steps
        use variable-step BDF2 with implicit creep.

        The cap `max_dtstar` is in units of `params.τ_float`. First-attempt
        success within `growth_iterations` (default 3) doubles the next step up
        to that cap. Otherwise it keeps the accepted size. Failure rolls back
        and retries at one fifth of the proposed size up to `max_retries` times.

        `velocity_predictor` sets the initial guess for the momentum solve in a
        BDF2 step. "extrapolate" uses the last two accepted velocities and "last"
        uses the latest one. The BDF2 history is the same for both.

        With `retry_stalled_momentum=True` a BDF2 step whose force residual stops
        falling while damage is steady restarts at the same size, first from the
        last velocity and then from rest. The usual reduction follows if every
        guess stalls. Requires the SNES momentum solver.
        """
        from .multirate import MultirateStepper
        from warnings import warn

        unknown = legacy.keys() - {"macro_sweeps", "growth_sweeps", "damage_limit",
                                   "strain_limit", "geometry_limit"}
        if unknown:
            raise TypeError(f"Unexpected enable_multirate option(s): {', '.join(sorted(unknown))}")
        if legacy.get("macro_sweeps") is not None:
            warn("macro_sweeps is ignored. Set model.max_its to limit outer iterations.",
                 FutureWarning, stacklevel=2)
        if legacy.get("growth_sweeps") is not None:
            if growth_iterations is not None:
                raise TypeError("Specify only growth_iterations when configuring timestep growth")
            warn("growth_sweeps is deprecated. Use growth_iterations.",
                 DeprecationWarning, stacklevel=2)
            growth_iterations = legacy["growth_sweeps"]
        self._multirate = MultirateStepper(
            self, max_dtstar,
            growth_iterations=3 if growth_iterations is None else growth_iterations,
            max_retries=max_retries,
            velocity_predictor=velocity_predictor,
            retry_stalled_momentum=retry_stalled_momentum,
        )

    def advance_multirate(self):
        """Solve and commit one adaptive step, including mesh motion.

        Return a MultirateStep with the accepted interval, flag and iteration
        counts. Add `step.dtstar * params.τ_float` seconds to the clock. Calling
        `timestep` afterwards would commit again and clear the controller.
        Exhausted retries restore the accepted state and raise RuntimeError.
        """
        if self._multirate is None:
            raise RuntimeError("Call enable_multirate() on the initialised or restored simulation")
        return self._multirate.step()

    def timestep(self):
        """Commit a successful manual solve once and discard adaptive history.

        Moving-mesh solvers advance material history and geometry. Static
        elasticity records the adjustment on the original mesh.
        """
        self._multirate = None
        self._commit_timestep()

    def _commit_timestep(self, *, mesh_origin=None):
        if self.damage_on:
            self.damage.timestep()
        if mesh_origin is None:
            self.momentum.timestep()
        else:
            self.momentum.timestep(mesh_origin=mesh_origin)
      

    def revert(self):
        """Legacy solver reset that calls setup again with the default solvers.

        Use `save_restart_state` and `restore_restart_state` for rollback on
        the current mesh with the current solver configuration.
        """
        self.damage.revert()
        self.momentum.revert()

        self.setup()
     
    
    def write_checkpoint(self, filename, t, append=True):
        """Collectively write the current mesh and solver fields at time `t`.

        Use `append=False` for the first state in a new ADIOS file. For restart,
        write after committing the step. Keep the physical inputs, boundary
        conditions and time schedule separately.
        """
        if append:
            adios4dolfinx.write_mesh(filename, self.msh, time = t,
                                     mode = adios4dolfinx.adios2_helpers.adios2.Mode.Append)
        else:
            adios4dolfinx.write_mesh(filename, self.msh,time = t)
            
        self.momentum.write_checkpoint(filename, t) 
        self.damage.write_checkpoint(filename, t)

    def read_checkpoint(self, filename, t=0):
        """Read fields on a simulation built on the checkpoint mesh at time `t`.

        Load that mesh first with `adios4dolfinx.read_mesh`. Recreate the model
        and its parameters before reading. Re-enable adaptive stepping afterwards
        to restart with backward Euler.
        """
        self._multirate = None
        self.momentum.read_checkpoint(filename, t)
        self.damage.read_checkpoint(filename, t)

        
    def damage_normalization(self):
        """L2 norm of one on the current shelf geometry."""
        one = fem.Function(self.damage.D)
        one.x.array[:] = 1.0
        local = fem.assemble_scalar(fem.form(ufl.inner(one, one) * ufl.dx))
        return np.sqrt(self.msh.comm.allreduce(local, op=MPI.SUM))

    def damage_increment(self, normalization):
        """Return the L2 change from the preceding iterate divided by the supplied norm."""
        delta = self.damage.d - self.damage.d_prev_it
        local = fem.assemble_scalar(fem.form(ufl.inner(delta, delta) * self.dx))
        return np.sqrt(self.msh.comm.allreduce(local, op=MPI.SUM)) / normalization

    def damage_converged(self, iteration, error, previous):
        """Check the minimum count and two successive damage errors below tolerance.

        The latest normalised L2 error must also be no larger than the previous one.
        """
        return (iteration >= self.min_its and error < self.tol
                and error <= previous and previous < self.tol)

    def fixed_point(self, save=False, stop_bottom=False, *, implicit_creep=None):
            """Attempt one coupled solve without committing the time step.

            Return a flag and iteration count. Flags 1 and 4 mean convergence, with 4
            indicating a bottom damage norm above 0.05. Flag 2 means the outer limit
            was reached. With `stop_bottom=True`, flag 3 can precede convergence.
            A solver failure may raise an exception or return flag −1.

            For cubic creep, `implicit_creep=None` uses the solver default. The
            compiled solver lags fluidity in 2D and updates it implicitly in 3D.
            Set `save=True` to write per-iteration XDMF diagnostics under `outputs/`.
            The iteration filenames repeat at the next step.
            """

            area = self.damage_normalization()
            error_prev = 100
            stalled_passes = 0
            solver_kind = getattr(self.momentum, "solver_kind", "snes")

            if implicit_creep is None:
                implicit_creep = getattr(self.momentum, "default_implicit_creep", False)
            self.momentum.creep_newton_weight.value = float(implicit_creep)
             
            i = 0
            while i < self.max_its:
                
                stage = "momentum"
                try:
                    self.momentum.solve()
                    if self.damage_on:
                        stage = "damage"
                        self.damage.solve()
                except (RuntimeError, PETSc.Error) as exc:
                    if self._multirate is None:
                        raise
                    # petsc4py chains the Python residual callback error to the PETSc error.
                    detail = exc
                    while isinstance(detail, PETSc.Error) and detail.__cause__ is not None:
                        detail = detail.__cause__
                    raise RuntimeError(f"{stage} solve failed at outer iteration {i}: {detail}") from exc


                if save:
                    # s = ufl.dev(self.momentum.σ)
                    # s_e2 = ufl.inner(s, s) / 2
                    # σ0 = es.cauchy_stress(self.momentum.ε_e, self.params.ν)
                    kr.plotting.write_xdmf("./outputs/iteration" + str(i) + ".xdmf",
                                self.msh, 
                                [
                                self.momentum.du,
                                self.damage.d,
                                self.damage.d_prev_it2,
                                self.damage.d_prev_it,
                                self.damage.d_prev_it3,
                                self.momentum.ψplus / self.params.ψcritstar,
                                # self.momentum.ε_e,
                                # s,
                                # s_e2,
                                # σ0,
                                # self.momentum.σ,
                                # self.momentum.fluidity_prev_it,
                                # self.momentum.fluidity_used,
                                # self.momentum.dq,

                            ],
                            [
                                "du", "d", "dprev2", "dprev", "dprev3",
                                "psi_plus",
                                #   "eps_e", "s", "s_e2", "sig0", "sig",
                                # "fluidity","fluidityused","dq"
                            ],
                                    t=i,quadrature_degree=self.quad_degree)


                L2_ = ufl.inner(self.damage.d,self.damage.d)*ufl.dx
                L2_rank = fem.assemble_scalar(fem.form(L2_))
                L2 = np.sqrt(MPI.COMM_WORLD.allreduce(L2_rank, op=MPI.SUM))


                L2_bottom_ = ufl.inner(self.damage.d,self.damage.d)*self.ds_bottom
                L2_bottom_rank = fem.assemble_scalar(fem.form(L2_bottom_))
                L2_bottom = np.sqrt(MPI.COMM_WORLD.allreduce(L2_bottom_rank, op=MPI.SUM))

                error_L2 = self.damage_increment(area)
                momentum_reason = self.momentum.solver.getConvergedReason()
                momentum_its = self.momentum.solver.getIterationNumber()
                if MPI.COMM_WORLD.rank == 0:
                    print(f"iteration {i}, error {error_L2:.3e}, L2 {L2:.3e}, L2_bottom {L2_bottom:.3e},mom_{solver_kind}_its {momentum_its}, mom_{solver_kind}_reason {momentum_reason}")#, elastic time {self.momentum.elastic_time:.3e}, viscous time {self.momentum.viscous_time:.3e}")


                if momentum_reason == -3:
                    return -1,i

                if (solver_kind == "snes" and momentum_reason == -6
                        and momentum_its == 0 and error_L2 < self.tol):
                    stalled_passes += 1
                    if stalled_passes >= 3:
                        raise RuntimeError(
                            f"Momentum stalled at outer iteration {i}: three consecutive "
                            "zero-iteration line-search failures with damage below tolerance"
                        )
                else:
                    stalled_passes = 0

                if self._multirate is not None:
                    self._multirate.check_momentum(i, error_L2, momentum_reason, momentum_its)
                
                if stop_bottom and momentum_reason > 0 and L2_bottom > 0.05:
                    return 3, i


                i += 1
    
                converged = momentum_reason > 0 and self.damage_converged(i, error_L2, error_prev)
                # Some solvers check or correct momentum at the final damage.
                if converged and hasattr(self.momentum, "finish_stagger"):
                    converged = self.momentum.finish_stagger()

                if converged:
                    if L2_bottom > 0.05:
                        return 4, i

                    return 1, i
                
                error_prev = error_L2
            
            return 2,i


    def save_restart_state(self):
        """Save the coupled state into reusable, rank-local buffers.

        Call on every rank at a timestep boundary, before attempting
        the next physical timestep.

        Requires the same mesh and Function objects between save/restore.
        """
        if getattr(self, "_restart_state", None) is None:
            functions = []
            constants = []
            seen = set()

            # Find directly stored fields and constants once.
            # Deduplicate aliases such as momentum.w and momentum.du.
            for owner in (self, self.momentum, self.damage, self.params):
                for value in vars(owner).values():
                    if id(value) in seen:
                        continue

                    if isinstance(value, fem.Function):
                        functions.append(
                            (value, np.empty_like(value.x.array))
                        )
                        seen.add(id(value))

                    elif isinstance(value, fem.Constant):
                        constants.append(
                            (value, np.empty_like(np.asarray(value.value)))
                        )
                        seen.add(id(value))

            self._restart_state = {
                "geometry": np.empty_like(self.msh.geometry.x),
                "functions": functions,
                "constants": constants,
            }

        state = self._restart_state

        np.copyto(state["geometry"], self.msh.geometry.x)

        for function, saved in state["functions"]:
            np.copyto(saved, function.x.array)

        for constant, saved in state["constants"]:
            np.copyto(saved, np.asarray(constant.value))


    def restore_restart_state(self):
        """Restore the most recently saved coupled state on every rank.

        Re-enable multirate stepping after manually restoring this state.
        """
        self._restore_restart_state()
        if self._multirate is not None:
            self.momentum._update_cell_areas()
            self._multirate = None

    def _restore_restart_state(self):
        state = getattr(self, "_restart_state", None)
        if state is None:
            raise RuntimeError(
                "Call save_restart_state() before attempting the timestep."
            )

        np.copyto(self.msh.geometry.x, state["geometry"])

        for function, saved in state["functions"]:
            np.copyto(function.x.array, saved)

        for constant, saved in state["constants"]:
            constant.value = saved

        if hasattr(self.momentum, 'restore_geometry'):
            self.momentum.restore_geometry()

        # The restored coefficients invalidate any constitutive cache.
        for owner in (self.momentum, self.damage):
            problem = getattr(owner, "problem", None)
            if problem is not None and hasattr(problem, "_constitutive_x"):
                problem._constitutive_x = None

    def solve_timestep(
        self,
        save=False,
        stop_bottom=False,
        trial_step = 0.2,
        max_retries=30,
    ):
        """Attempt an ordinary step with retries and return the flag and iterations.

        RuntimeError, PETSc errors and flag 2 trigger rollback and a new trial
        at `trial_step` times the previous interval while retries remain. Other
        flags return directly. Exhaustion leaves the final trial available for
        diagnosis and returns flag 2 or the pair `(-1, -1)` on exception.

        Read `params.dt.value` for the interval in seconds. Call `timestep` once
        on flag 1 or 4 to accept the step. Errors during that commit are outside
        this retry loop.
        """
        self.save_restart_state()
        trial_dt = float(self.params.dt.value)

        for retry in range(max_retries + 1):
            try:
                flag, nits = self.fixed_point(
                    save=save,
                    stop_bottom=stop_bottom,
                )

                if flag == 2 and retry < max_retries:
                    raise RuntimeError(f"Outer fixed-point limit reached ({nits} iterations)")
                return flag, nits

            except (RuntimeError, PETSc.Error) as exc:
                PETSc.Sys.Print(
                    f"Solve failed at dt={trial_dt:.6g} s: {exc}"
                )

                # Preserve the last failed fields and dt for output.
                if retry == max_retries:
                    return -1, -1

                self._restore_restart_state()

                trial_dt *= trial_step
                self.params.dt.value = trial_dt

                self.momentum.solver.destroy()
                self.momentum.setup_solver()

                PETSc.Sys.Print(
                    f"Retry {retry + 1}: dt={trial_dt:.6g} s (dtstar={trial_dt / self.params.τ_float:g})"
                )
