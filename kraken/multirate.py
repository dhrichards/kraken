"""Adaptive BDF2 stepping for a floating shelf with bounded fourth-order AT1 damage."""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from .damage.higherorder import AT1Bounded
from .momentum.tensorquadrature_multirate import TensorMultirate


@dataclass(frozen=True)
class MultirateStep:
    """Elapsed time in units of tau, Kraken flag, accepted sweeps and controller attempts."""

    dtstar: float
    flag: int
    sweeps: int
    attempts: int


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


class MultirateStepper:
    """Time controller owned by a Simulation. Keep one previous accepted material state."""

    def __init__(self, sim, fine, maximum, startup, damage_limit, strain_limit, geometry_limit,
                 macro_sweeps, *, growth_sweeps=2):
        if not isinstance(getattr(sim, "momentum", None), TensorMultirate) or not isinstance(
                sim.damage, AT1Bounded):
            raise TypeError("Set up TensorMultirate and higherorder.AT1Bounded first")
        if not sim.damage_on or sim.basal_friction:
            raise ValueError("Multirate stepping requires a floating shelf with active damage")
        values = (fine, maximum, damage_limit, strain_limit, geometry_limit)
        if (not all(np.isfinite(v) and v > 0. for v in values) or fine > maximum
                or not isinstance(macro_sweeps, (int, np.integer)) or macro_sweeps < 2):
            raise ValueError("Invalid multirate step size, tolerance or sweep limit")
        if startup is not None and not (np.isfinite(startup) and 0. < startup <= fine):
            raise ValueError("startup_dtstar must be positive and at most fine_dtstar, or None")
        if (isinstance(growth_sweeps, bool) or not isinstance(growth_sweeps, (int, np.integer))
                or growth_sweeps < 1):
            raise ValueError("growth_sweeps must be a positive integer")
        self.sim = sim
        self.comm = sim.msh.comm
        self.fine, self.maximum, self.startup = fine, maximum, startup
        self.damage_limit, self.strain_limit = damage_limit, strain_limit
        self.geometry_limit, self.macro_sweeps = geometry_limit, macro_sweeps
        self.growth_sweeps = growth_sweeps
        self.next_step = self.last_step = fine
        self.previous = None

        ncells = sim.msh.topology.index_map(2).size_local
        self.cells = sim.msh.geometry.dofmap[:ncells]
        if self.cells.shape[1] != 3:
            raise ValueError("Multirate stepping requires affine triangular cells")
        self.initial_det = self._det(sim.msh.geometry.x)
        if not self.comm.allreduce(bool(np.all(np.isfinite(self.initial_det)
                                               & (self.initial_det != 0.))), op=MPI.LAND):
            raise ValueError("Degenerate initial mesh")
        dm = sim.momentum.E.dofmap
        self.owned_strain = dm.index_map.size_local * dm.index_map_bs

    def _det(self, x):
        vertices = x[self.cells, :2]
        a, b = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def _valid_mesh(self, x):
        ratio = self._det(x) / self.initial_det
        return self.comm.allreduce(bool(np.all(np.isfinite(ratio) & (ratio > 0.))), op=MPI.LAND)

    def _max(self, values):
        local = float(np.max(values, initial=0.))
        return self.comm.allreduce(local if np.isfinite(local) else np.inf, op=MPI.MAX)

    def _damage_change(self, start):
        d = self.sim.damage
        return self._max(abs(d.w.x.array[d.d_to_W] - start.damage[d.d_to_W]))

    def _accept(self, start, ratio):
        sim, old = self.sim, self.previous
        error = (sim.msh.geometry.x - start.mesh) - ratio * (start.mesh - old.mesh)
        mesh_error = self._max(np.linalg.norm(error, axis=1))
        length_scale = float(sim.params.l.value) / float(sim.params.H.value)
        n = self.owned_strain
        strain = sim.momentum.ε_e_prev_time.x.array[:n]
        bend = (strain - start.strain[:n]) - ratio * (start.strain[:n] - old.strain[:n])
        norms = np.array([bend @ bend, strain @ strain])
        self.comm.Allreduce(MPI.IN_PLACE, norms, op=MPI.SUM)
        strain_error = np.sqrt(norms[0] / max(norms[1], 1.e-24))
        return (self._damage_change(start) < self.damage_limit
                and mesh_error < self.geometry_limit * length_scale
                and strain_error < self.strain_limit)

    def _macro(self, start, h):
        sim, old = self.sim, self.previous
        m, d = sim.momentum, sim.damage
        r = h / self.last_step
        beta = r * r / (1. + 2. * r)
        dt = h - beta * self.last_step
        # BDF departure for displacement and strain. Evaluate area, traction,
        # pressure and spin on a prediction of the last fine-step geometry.
        mesh_change = start.mesh - old.mesh
        origin = start.mesh + beta * mesh_change
        extrap = max(0., dt - self.fine) / self.last_step
        offset = extrap * mesh_change
        trial_mesh = origin + offset
        if not self._valid_mesh(trial_mesh):
            return None

        sim.save_restart_state()
        original_max_its = sim.max_its
        original_creep = float(m.creep_newton_weight.value)
        accepted = False
        reset_solver = False
        try:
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
            sim.params.dt.value = dt * sim.params.τ_float
            sim.max_its = self.macro_sweeps
            flag, sweeps = sim.fixed_point(stop_bottom=False, implicit_creep=True)
            if flag != 1:
                return None
            sim._commit_timestep(mesh_origin=origin)
            accepted = self._valid_mesh(sim.msh.geometry.x) and self._accept(start, r)
            return sweeps if accepted else None
        except (RuntimeError, PETSc.Error):
            reset_solver = True
            return None
        finally:
            sim.max_its = original_max_its
            if accepted:
                m.geometry_offset.x.array.fill(0.)
                m.rotation_offset.x.array.fill(0.)
                m.creep_newton_weight.value = original_creep
            else:
                sim._restore_restart_state()
                m._update_cell_areas()
                if reset_solver:
                    # A PETSc callback failure can leave its work vectors locked.
                    m.solver.destroy()
                    m.setup_solver()

    def _fine(self, h):
        sim = self.sim
        previous_dt = float(sim.params.dt.value)
        requested_dt = h * sim.params.τ_float
        sim.params.dt.value = requested_dt
        # solve_timestep takes its own restart snapshot and handles fine-step cutbacks.
        try:
            flag, sweeps = sim.solve_timestep(stop_bottom=False)
            if flag not in (1, 4):
                raise RuntimeError(f"Kraken could not accept the fine step (flag {flag})")
            accepted_dt = float(sim.params.dt.value)
            elapsed = h if accepted_dt == requested_dt else accepted_dt / sim.params.τ_float
            sim._commit_timestep()
            if not self._valid_mesh(sim.msh.geometry.x):
                raise RuntimeError("Fine step produced an invalid mesh")
        except Exception:
            sim._restore_restart_state()
            sim.momentum._update_cell_areas()
            sim.params.dt.value = previous_dt
            raise
        return elapsed, flag, sweeps

    def step(self, remaining):
        if not remaining > 0.:
            raise ValueError("remaining must be positive")
        sim = self.sim
        if not sim.damage_on or sim.basal_friction:
            raise ValueError("Multirate stepping requires a floating shelf with active damage")
        start = _State.read(sim)
        attempts = 0
        while True:
            h = min(self.next_step, remaining)
            attempts += 1
            if self.previous is not None and h > self.fine * (1. + 1.e-10):
                sweeps = self._macro(start, h)
                if sweeps is None:
                    self.next_step = max(self.fine, h / 2.)
                    continue
                flag = 1
            else:
                target = h if self.startup is None else min(self.startup, remaining)
                h, flag, sweeps = self._fine(target)

            below_fine = h < self.fine * (1. - 1.e-10)
            if self.startup is not None and below_fine:
                self.next_step = self.fine
            elif sweeps <= self.growth_sweeps:
                self.next_step = min(self.maximum, 2. * h)
            elif below_fine:
                self.next_step = min(self.fine, 1.1 * h)
            else:
                self.next_step = h
            self.startup = None
            self.previous, self.last_step = start, h
            sim.params.dt.value = h * sim.params.τ_float
            return MultirateStep(h, flag, sweeps, attempts)
