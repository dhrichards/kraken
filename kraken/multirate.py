"""Adaptive BDF2 stepping for a floating shelf with bounded AT1 damage in 2D or 3D."""

from __future__ import annotations

from dataclasses import dataclass
from warnings import warn

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from .damage.higherorder import AT1Bounded
from .damage.lowerorder import AT1
from .momentum.quadrature import TensorQuadrature


@dataclass(frozen=True)
class MultirateStep:
    """Report one accepted adaptive step.

    `dtstar` is the elapsed interval in units of the material timescale.
    `flag` is 1 or 4. `iterations` counts outer iterations on the accepted
    trial and `attempts` includes all rejected trials for this step.
    """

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
    creep: np.ndarray | None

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
            creep=None if m.plane else m.q.x.array.copy(),
        )


class _RetryStep(Exception):
    """Repeat a trial after rollback with the existing nonlinear solvers."""


class _StalledMomentum(_RetryStep):
    """The force residual has stopped falling at steady damage."""


class MultirateStepper:
    """Retain one previous accepted state for adaptive BDF2.

    Use `Simulation.enable_multirate` to initialise the controller. A fresh
    controller always starts with a backward Euler step.
    """

    # A stall is `stall_passes` consecutive momentum solves that reach the SNES
    # iteration limit, change damage by less than `stall_damage` and leave the
    # force residual above `stall_ratio` times its value after the first.
    stall_passes = 3
    stall_ratio = 0.9
    stall_damage = 1.e-6

    def __init__(self, sim, maximum, *, growth_iterations, max_retries,
                 velocity_predictor="extrapolate", retry_stalled_momentum=False):
        if not isinstance(getattr(sim, "momentum", None), TensorQuadrature) or not isinstance(
                sim.damage, (AT1, AT1Bounded)):
            raise TypeError("Set up TensorQuadrature and lowerorder.AT1 or higherorder.AT1Bounded first")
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
        if velocity_predictor not in ("extrapolate", "last"):
            raise ValueError("velocity_predictor must be 'extrapolate' or 'last'")
        if retry_stalled_momentum and sim.momentum.solver_kind != "snes":
            raise ValueError("retry_stalled_momentum requires nonlinear='snes'")
        self.velocity_predictor = velocity_predictor
        self.retry_stalled_momentum = bool(retry_stalled_momentum)
        self._residuals = None
        self.comm = sim.msh.comm
        self.maximum = maximum
        self.growth_iterations = growth_iterations
        self.max_retries = int(max_retries)
        self.next_step = min(initial_dtstar, maximum)
        self.previous = self.last_step = None

    def _check_shelf(self):
        if not self.sim.damage_on or self.sim.basal_friction:
            raise ValueError("Multirate stepping requires a floating shelf with active damage")

    def _log(self, message):
        if self.comm.rank == 0:
            print(f"multirate {message}", flush=True)

    def _prepare_bdf2(self, start, h, guess):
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
        if not m.valid_mesh(trial_mesh):
            raise _RetryStep("predicted mesh has an inverted, degenerate or non-finite cell")

        sim.msh.geometry.x[:] = trial_mesh
        m._update_cell_areas()
        m.geometry_offset.x.array.reshape(-1, m.dim)[m.geometry_to_v] = offset[:, :m.dim]
        strain_change = start.strain - old.strain
        m.rotation_offset.x.array[:] = extrap * strain_change
        m.ε_e_prev_time.x.array[:] = start.strain + beta * strain_change
        if not m.plane:
            # Accumulated viscous strain is also a rotating material history.
            creep_change = start.creep - old.creep
            m.q.x.array[:] = start.creep + beta * creep_change
            m.q_offset.x.array[:] = extrap * creep_change
        m.w_prev_time.x.array[:] = start.displacement + beta * (
            start.displacement - old.displacement)
        velocity_change = start.velocity - old.velocity
        # The acceleration uses the BDF history. Only the Newton initial guess
        # depends on the predictor. "extrapolate" goes all the way to the new time.
        m.velocity_prev_time.x.array[:] = start.velocity + beta * velocity_change
        m.fluidity_prev_it.x.array[:] = np.maximum(
            0., start.fluidity + r * (start.fluidity - old.fluidity))
        if guess == "extrapolate":
            m.w.x.array[:] = dt * (start.velocity + r * velocity_change)
        elif guess == "last":
            m.w.x.array[:] = dt * start.velocity
        else:
            m.w.x.array[:] = 0.
        if m.total:
            m.w.x.array[:] += m.w_prev_time.x.array
        d.w.x.array[:] = start.damage + r * (start.damage - old.damage)
        idx = getattr(d, 'd_to_W', slice(None))
        d.w.x.array[idx] = np.clip(d.w.x.array[idx], start.damage[idx], 1.)
        for work in (d.w_prev_it, d.w_prev_it2, d.w_prev_it3):
            work.x.array[:] = d.w.x.array
        # d.w_prev_time is the irreversibility floor at the accepted start.
        return origin, dt

    def check_momentum(self, i, error, reason, iterations):
        """Raise once the force residual stalls in a step that can be restarted."""
        if self._residuals is None:
            return
        norm = self.sim.momentum.solver.getFunctionNorm()
        if (reason != PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT or iterations == 0
                or not error < min(self.stall_damage, self.sim.tol)
                or not np.isfinite(norm)):
            self._residuals = []
            return
        self._residuals = (self._residuals + [norm])[-self.stall_passes:]
        first, *later = self._residuals
        if len(self._residuals) == self.stall_passes and min(later) >= self.stall_ratio * first:
            raise _StalledMomentum(f"momentum stalled at outer iteration {i}, "
                                   f"damage change={error:.3e}, force residual={norm:.3e}")

    def _solve(self, start, h):
        """Solve one trial, restarting stalled BDF2 steps from simpler guesses."""
        sim, m = self.sim, self.sim.momentum
        if self.previous is None:
            sim.params.dt.value = h * sim.params.τ_float
            return None, *sim.fixed_point(implicit_creep=True)

        guesses = [self.velocity_predictor]
        if self.retry_stalled_momentum:
            guesses += ["last", "rest"] if guesses[0] == "extrapolate" else ["rest"]
        for guess, following in zip(guesses, guesses[1:] + [None]):
            origin, dt = self._prepare_bdf2(start, h, guess)
            sim.params.dt.value = dt * sim.params.τ_float
            self._residuals = [] if self.retry_stalled_momentum else None
            try:
                return origin, *sim.fixed_point(implicit_creep=True)
            except _StalledMomentum as exc:
                if following is None:
                    raise
                sim._restore_restart_state()
                m._update_cell_areas()
                self._log(f"restart dtstar={h:g} from velocity guess '{following}': {exc}")
            finally:
                self._residuals = None

    def _attempt(self, start, h):
        sim, m = self.sim, self.sim.momentum
        origin, flag, iterations = self._solve(start, h)
        if flag == 2:
            raise _RetryStep(f"outer iteration limit reached ({iterations}), "
                             f"last momentum {m.solver_kind.upper()} reason={m.solver.getConvergedReason()}")
        if flag not in (1, 4):
            raise _RetryStep(f"coupled solve returned flag={flag} after {iterations} outer iterations")

        sim._commit_timestep(mesh_origin=origin)
        if not m.valid_mesh(sim.msh.geometry.x):
            raise _RetryStep("updated mesh has an inverted, degenerate or non-finite cell")
        fields = (sim.damage.w, m.ε_e_prev_time, m.w_prev_time,
                  m.velocity_prev_time, m.fluidity_prev_it)
        if not self.comm.allreduce(all(np.isfinite(f.x.array).all() for f in fields), op=MPI.LAND):
            raise _RetryStep("non-finite damage, elastic strain, displacement, velocity or fluidity")
        return flag, iterations

    def step(self):
        """Try, roll back as needed and commit one interval with implicit creep."""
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
                elif not isinstance(exc, (_RetryStep, FloatingPointError)):
                    raise
                retry = h / 5.
                if attempts > self.max_retries or retry == 0.:
                    raise RuntimeError(f"{method} dtstar={h:g} failed "
                                       f"(attempts={attempts}): {exc}") from exc
                self._log(f"retry dtstar={retry:g} after {method} dtstar={h:g}: {exc}")
                h = retry

        m.geometry_offset.x.array.fill(0.)
        m.rotation_offset.x.array.fill(0.)
        if not m.plane:
            m.q_offset.x.array.fill(0.)
        m.creep_newton_weight.value = creep_weight
        self.previous, self.last_step = start, h
        sim.params.dt.value = h * sim.params.τ_float
        self.next_step = h
        if attempts == 1 and iterations <= self.growth_iterations:
            self.next_step = min(self.maximum, 2. * h)
        self._log(f"accepted dtstar={h:g}, flag={flag}, outer iterations={iterations}, "
                  f"attempts={attempts}, next proposed dtstar={self.next_step:g}")
        return MultirateStep(h, flag, iterations, attempts)
