from kraken import parameters, momentum, damage
from dolfinx import fem, mesh
import ufl
from mpi4py import MPI
import numpy as np
import adios4dolfinx
import kraken as kr
from petsc4py import PETSc

class Simulation:
    '''Base class for the simulation. Contains the mesh, parameters, and solvers for momentum and damage.'''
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
        self.newton_only = False
        self.newton_depth_z = 0.6
        self.linearised_l2_jump = 0.5

        self.basal_friction = False


        b_facets = mesh.locate_entities_boundary(self.msh, self.msh.topology.dim-1, lambda x: np.isclose(x[self.msh.geometry.dim-1], 0.0))
        mesh_tags = mesh.meshtags(self.msh, self.msh.topology.dim - 1, b_facets, 1)
        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=mesh_tags)
        self.ds_bottom = ds(1)

    @property
    def dx(self):
        return ufl.Measure(
            "dx",
            domain=self.msh,
            metadata={
                "quadrature_degree": self.quad_degree,
                "quadrature_rule": self.quad_scheme,
            },
        )


    def use_basal_friction(self,bottom_boundary,ocean_boundaries):
        self.marked_ds = kr.boundaryconditions.marked_ds(self.msh,[bottom_boundary,ocean_boundaries])
        self.basal_friction = True


    def setup(self,MomentumSolver=momentum.tensorquadrature.Tensor,
                    DamageSolver=damage.higherorder.AT2,
                    bc_funcs=[lambda V: [], lambda V: []]):
        '''Setup the simulation with the given momentum and damage solvers, and boundary condition functions.'''


        self._multirate = None
        self._restart_state = None
        self.bc_funcs = bc_funcs
        self.damage = DamageSolver(self)
        self.momentum = MomentumSolver(self)
        
        
        self.momentum.setup()
        self.damage.setup()
        

    def interpolate_from_parent(self, parent, parent_cells, bcs):
        '''Interpolate a state from a parent simulation (on a different mesh)
        to a child simulation (on a subset of the parent mesh).'''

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
                         **legacy):
        """Start adaptive stepping from the currently accepted shelf state.

        Set params.dt in seconds before calling. The first step uses backward
        Euler, including after restart. Later steps use variable-step BDF2.
        max_dtstar caps every proposal in units of tau. First-attempt convergence
        within growth_iterations (default 3) doubles the next step. A failure
        retries at one fifth of the trial size, up to max_retries times.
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
        )

    def advance_multirate(self):
        """Solve and commit one physical step.

        Returns dtstar, flag, iterations and attempts as attributes of the result.
        Flag 4 means the bottom-damage criterion was met at the accepted endpoint.
        """
        if self._multirate is None:
            raise RuntimeError("Call enable_multirate() on the initialised or restored simulation")
        return self._multirate.step()

    def timestep(self):
        """Commit a manually solved step and discard any adaptive history."""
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
        ''' Revert the simulation to the start of the timestep in the picard iteration loop'''
        self.damage.revert()
        self.momentum.revert()

        self.setup()
     
    
    def write_checkpoint(self, filename, t, append=True):
        if append:
            adios4dolfinx.write_mesh(filename, self.msh, time = t,
                                     mode = adios4dolfinx.adios2_helpers.adios2.Mode.Append)
        else:
            adios4dolfinx.write_mesh(filename, self.msh,time = t)
            
        self.momentum.write_checkpoint(filename, t) 
        self.damage.write_checkpoint(filename, t)

    def read_checkpoint(self, filename, t=0):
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
        delta = self.damage.d - self.damage.d_prev_it
        local = fem.assemble_scalar(fem.form(ufl.inner(delta, delta) * self.dx))
        return np.sqrt(self.msh.comm.allreduce(local, op=MPI.SUM)) / normalization

    def damage_converged(self, iteration, error, previous):
        """Same two consecutive, non-increasing errors as the 2D driver."""
        return (iteration >= self.min_its and error < self.tol
                and error <= previous and previous < self.tol)

    def fixed_point(self, save=False, stop_bottom=False, *, implicit_creep=None):
            '''Logic for performing fixed point iteration between
            the momentum and damage solvers.
            Returns a tuple of (flag, nits) where flag indicates the convergence status and nits is the number of iterations performed.
            #  1: converged normally
            #  2: maximum iterations reached
            #  3: bottom criterion reached before convergence
            #  4: converged and bottom criterion reached
            #  5: large damage L2 increase in linearised mode; retry with Newton
            # -1: solver failure
                        
            Takes in as input a boolean save which if True will save the state of the simulation at each iteration to an xdmf file.
            Takes in as input a boolean stop_bottom which if True will stop the iteration if the L2 norm of the damage field on the bottom boundary exceeds 0.12.
            
            '''

            area = self.damage_normalization()
            error_prev = 100
            stalled_passes = 0
            solver_kind = getattr(self.momentum, "solver_kind", "snes")
            check_l2_jump = (hasattr(self.momentum, "use_newton")
                             and not self.momentum.using_newton)
            if check_l2_jump:
                # Include jumps on iteration zero relative to timestep start.
                L2_rank = fem.assemble_scalar(fem.form(
                    ufl.inner(self.damage.d, self.damage.d) * ufl.dx
                ))
                L2_previous = np.sqrt(self.msh.comm.allreduce(L2_rank, op=MPI.SUM))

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
                
                if check_l2_jump:
                    # A relative increase is undefined for initially zero damage.
                    if (L2_previous > 0.0
                            and L2 > (1.0 + self.linearised_l2_jump) * L2_previous):
                        PETSc.Sys.Print(
                            f"Linearised damage L2 jump: {L2_previous:.3e} -> {L2:.3e}"
                        )
                        return 5, i
                    L2_previous = L2

                if stop_bottom and momentum_reason > 0 and L2_bottom > 0.05:
                    return 3, i


                i += 1
    
                converged = momentum_reason > 0 and self.damage_converged(i, error_L2, error_prev)
                # In the one-correction driver, KSP only reports on the
                # linear solve. Check the nonlinear force at the updated pair.
                if converged and solver_kind == "ksp" and hasattr(self.momentum, "finish_stagger"):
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
        """Solve a physical timestep without committing time/history.

        Linearised momentum gets one same-dt Newton retry. Other solvers retain
        the existing dt-reduction policy controlled by trial_step/max_retries.

        Returns the existing (flag, nits) pair.
        Does not advance time or commit timestep histories.
        Preserves the final failed fields if retries are exhausted.
        """
        if hasattr(self.momentum, "use_newton"):
            result = self._solve_timestep_with_newton(
                save, stop_bottom, trial_step, max_retries
            )
            if result[0] in (1, 4):
                self.check_crevasse_depth()
            return result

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
        

    def check_crevasse_depth(self):
        """Latch Newton for future timesteps after a converged damage solve.

        Uses nodal damage on the current, approximately unit-height mesh.
        The completed solve and its physical fields are left untouched.
        """
        if self.newton_only:
            return
        damage = self.damage
        n = damage.D.dofmap.index_map.size_local
        z = damage.D.tabulate_dof_coordinates()[:n, self.msh.geometry.dim - 1]
        if hasattr(damage, "d_to_W"):
            d = damage.w.x.array[damage.d_to_W[:n]]
        else:
            d = damage.d.x.array[:n]
        reached = np.any((d > 0.5) & (z < self.newton_depth_z))
        if self.msh.comm.allreduce(bool(reached), op=MPI.LOR):
            self.newton_only = True
            PETSc.Sys.Print(
                f"Damage below z={self.newton_depth_z:g}: using Newton from next timestep"
            )

    def _solve_timestep_with_newton(
        self, save=False, stop_bottom=False, trial_step=0.2, max_retries=30,
    ):
        """Retry linearised failures/L2 jumps with Newton at the same dt.

        Newton reduces dt on solver exceptions or outer iteration exhaustion
        and honours stop_bottom. All reduced-dt attempts remain on Newton.
        """
        if not self.newton_only:
            self.momentum.use_linearised()
        self.save_restart_state()
        trial_dt = float(self.params.dt.value)
        try:
            if not self.newton_only:
                try:
                    flag, nits = self.fixed_point(save=save, stop_bottom=stop_bottom)
                    if flag in (1, 3, 4):
                        return flag, nits
                    reason = "large damage L2 increase" if flag == 5 else f"outer flag {flag}"
                except (RuntimeError, PETSc.Error) as exc:
                    reason = str(exc)

                self.restore_restart_state()
                PETSc.Sys.Print(
                    f"Retrying timestep with Newton at unchanged dt={trial_dt:.6g} s: {reason}"
                )
            self.momentum.use_newton(rebuild=True)
            for retry in range(max_retries + 1):
                try:
                    flag, nits = self.fixed_point(save=save, stop_bottom=stop_bottom)
                    if flag == 2:
                        raise RuntimeError("Newton outer iteration limit reached")
                    return flag, nits
                except (RuntimeError, PETSc.Error) as exc:
                    PETSc.Sys.Print(f"Newton solve failed at dt={trial_dt:.6g} s: {exc}")
                    if retry == max_retries:
                        return -1, -1
                    self.restore_restart_state()
                    trial_dt *= trial_step
                    self.params.dt.value = trial_dt
                    # A callback exception can leave SNES work vectors locked.
                    # Recreate solver storage, retaining Newton for this retry.
                    self.momentum.use_newton(rebuild=True)
                    PETSc.Sys.Print(f"Newton retry {retry + 1}: dt={trial_dt:.6g} s")
        finally:
            # A depth-triggered switch persists; ordinary fallbacks do not.
            if not self.newton_only:
                self.momentum.use_linearised()
