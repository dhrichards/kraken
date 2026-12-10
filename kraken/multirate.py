"""Adaptive BDF2 stepping for a floating shelf with bounded fourth-order AT1 damage."""

from dataclasses import dataclass
from warnings import warn

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from .damage.higherorder import AT1Bounded
from .momentum.tensorquadrature_multirate import TensorMultirate


@dataclass(frozen=True)
class MultirateStep:
    """Elapsed time in units of tau, solve flag, accepted outer iterations and total trials."""

    dtstar: float
    flag: int
    iterations: int
    attempts: int

    @property
    def sweeps(self):
        warn("step.sweeps is deprecated. Use step.iterations.", DeprecationWarning, stacklevel=2)
        return self.iterations


@dataclass
class _State:
    mesh: np.ndarray
    damage: np.ndarray
    strain: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    fluidity: np.ndarray

    @classmethod
    def read(cls, sim):
        m = sim.momentum
        return cls(
            mesh=sim.msh.geometry.x.copy(),
            damage=sim.damage.w.x.array.copy(),
            strain=m.ε_e_prev_time.x.array.copy(),
            displacement=m.w_prev_time.x.array.copy(),
            velocity=m.velocity_prev_time.x.array.copy(),
            fluidity=m.fluidity_prev_it.x.array.copy(),
        )


class _RetryStep(Exception):
    """Repeat a trial after rollback with the existing nonlinear solvers."""


class MultirateStepper:
    """Time controller owned by a Simulation. Keep one previous accepted material state."""

    def __init__(self, sim, maximum, *, growth_iterations, max_retries):
        if not isinstance(getattr(sim, "momentum", None), TensorMultirate) or not isinstance(
                sim.damage, AT1Bounded):
            raise TypeError("Set up TensorMultirate and higherorder.AT1Bounded first")
        self.sim = sim
        self._check_shelf()
        if not (np.isfinite(maximum) and maximum > 0.):
            raise ValueError("max_dtstar must be finite and positive")
        initial_dtstar = float(sim.params.dt.value / sim.params.τ_float)
        if not (np.isfinite(initial_dtstar) and initial_dtstar > 0.):
            raise ValueError("Set a finite positive params.dt before enabling adaptive stepping")
        for name, value, minimum in (("growth_iterations", growth_iterations, 1),
                                     ("max_retries", max_retries, 0)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.comm = sim.msh.comm
        self.maximum = maximum
        self.growth_iterations = growth_iterations
        self.max_retries = int(max_retries)
        self.next_step = min(initial_dtstar, maximum)
        self.previous = self.last_step = None

        ncells = sim.msh.topology.index_map(2).size_local
        self.cells = sim.msh.geometry.dofmap[:ncells]
        if self.cells.shape[1] != 3:
            raise ValueError("Multirate stepping requires affine triangular cells")
        self.initial_det = self._det(sim.msh.geometry.x)
        if not self.comm.allreduce(bool(np.all(np.isfinite(self.initial_det)
                                               & (self.initial_det != 0.))), op=MPI.LAND):
            raise ValueError("Degenerate initial mesh")

    def _check_shelf(self):
        if not self.sim.damage_on or self.sim.basal_friction:
            raise ValueError("Multirate stepping requires a floating shelf with active damage")

    def _det(self, x):
        vertices = x[self.cells, :2]
        a, b = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def _valid_mesh(self, x):
        ratio = self._det(x) / self.initial_det
        valid = np.isfinite(x).all() and np.all(np.isfinite(ratio) & (ratio > 0.))
        return self.comm.allreduce(bool(valid), op=MPI.LAND)

    def _log(self, message):
        if self.comm.rank == 0:
            print(f"multirate {message}", flush=True)

    def _prepare_bdf2(self, start, h):
        """Set the BDF history and return the mesh origin and effective solve timestep."""
        sim, old = self.sim, self.previous
        m, d = sim.momentum, sim.damage
        r = h / self.last_step
        beta = r * r / (1. + 2. * r)
        dt = h - beta * self.last_step
        # Extrapolate mesh position and strain to the trial endpoint for loads
        # and spin. The BDF history already accounts for beta times the increment.
        mesh_change = start.mesh - old.mesh
        origin = start.mesh + beta * mesh_change
        extrap = dt / self.last_step
        offset = extrap * mesh_change
        trial_mesh = origin + offset
        if not self._valid_mesh(trial_mesh):
            raise _RetryStep("predicted mesh has an inverted, degenerate or non-finite cell")

        sim.msh.geometry.x[:] = trial_mesh
        m._update_cell_areas()
        m.geometry_offset.x.array[:] = offset[:, :2].ravel()
        strain_change = start.strain - old.strain
        m.rotation_offset.x.array[:] = extrap * strain_change
        m.ε_e_prev_time.x.array[:] = start.strain + beta * strain_change
        m.w_prev_time.x.array[:] = start.displacement + beta * (
            start.displacement - old.displacement)
        velocity_change = start.velocity - old.velocity
        # The acceleration uses the BDF history. The Newton initial guess
        # uses the velocity extrapolated all the way to the new time.
        m.velocity_prev_time.x.array[:] = start.velocity + beta * velocity_change
        m.fluidity_prev_it.x.array[:] = np.maximum(
            0., start.fluidity + r * (start.fluidity - old.fluidity))
        m.w.x.array[:] = dt * (start.velocity + r * velocity_change)
        d.w.x.array[:] = start.damage + r * (start.damage - old.damage)
        idx = d.d_to_W
        d.w.x.array[idx] = np.clip(d.w.x.array[idx], start.damage[idx], 1.)
        for work in (d.w_prev_it, d.w_prev_it2, d.w_prev_it3):
            work.x.array[:] = d.w.x.array
        # d.w_prev_time is the irreversibility floor at the accepted start.
        return origin, dt

    def _attempt(self, start, h):
        sim, m = self.sim, self.sim.momentum
        origin, dt = self._prepare_bdf2(start, h) if self.previous is not None else (None, h)
        sim.params.dt.value = dt * sim.params.τ_float
        flag, iterations = sim.fixed_point(implicit_creep=True)
        if flag == 2:
            raise _RetryStep(f"outer iteration limit reached ({iterations}), "
                             f"last momentum SNES reason={m.solver.getConvergedReason()}")
        if flag not in (1, 4):
            raise _RetryStep(f"coupled solve returned flag={flag} after {iterations} outer iterations")

        sim._commit_timestep(mesh_origin=origin)
        if not self._valid_mesh(sim.msh.geometry.x):
            raise _RetryStep("updated mesh has an inverted, degenerate or non-finite cell")
        fields = (sim.damage.w, m.ε_e_prev_time, m.w_prev_time,
                  m.velocity_prev_time, m.fluidity_prev_it)
        if not self.comm.allreduce(all(np.isfinite(f.x.array).all() for f in fields), op=MPI.LAND):
            raise _RetryStep("non-finite damage, elastic strain, displacement, velocity or fluidity")
        return flag, iterations

    def step(self):
        self._check_shelf()
        sim, m = self.sim, self.sim.momentum
        start = _State.read(sim)
        sim.save_restart_state()
        creep_weight = float(m.creep_newton_weight.value)
        h = self.next_step
        method = "BDF2" if self.previous is not None else "backward Euler"
        for attempts in range(1, self.max_retries + 2):
            self._log(f"attempt {attempts}, {method} dtstar={h:g}, max outer iterations={sim.max_its}")
            try:
                flag, iterations = self._attempt(start, h)
                break
            except Exception as exc:
                sim._restore_restart_state()
                m._update_cell_areas()
                if isinstance(exc, (RuntimeError, PETSc.Error)):
                    # A solver callback error can leave PETSc work vectors locked.
                    for component in (m, sim.damage):
                        component.solver.destroy()
                        component.setup_solver()
                elif not isinstance(exc, _RetryStep):
                    raise
                retry = h / 5.
                if attempts > self.max_retries or retry == 0.:
                    raise RuntimeError(f"{method} dtstar={h:g} failed "
                                       f"(attempts={attempts}): {exc}") from exc
                self._log(f"retry dtstar={retry:g} after {method} dtstar={h:g}: {exc}")
                h = retry

        m.geometry_offset.x.array.fill(0.)
        m.rotation_offset.x.array.fill(0.)
        m.creep_newton_weight.value = creep_weight
        self.previous, self.last_step = start, h
        sim.params.dt.value = h * sim.params.τ_float
        self.next_step = h
        if attempts == 1 and iterations <= self.growth_iterations:
            self.next_step = min(self.maximum, 2. * h)
        self._log(f"accepted dtstar={h:g}, flag={flag}, outer iterations={iterations}, "
                  f"attempts={attempts}, next proposed dtstar={self.next_step:g}")
        return MultirateStep(h, flag, iterations, attempts)
