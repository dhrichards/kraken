"""Displacement-controlled ramp and hold in a volume-meshed Maxwell–Glen shelf."""

import argparse
from time import perf_counter

import numpy as np
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from rift3d import Output, advance, build, comm, log, options


def configure(p):
    p.description = __doc__
    p.set_defaults(safe_after=45)
    p.add_argument("--updated", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--lift",
        action="store_true",
        help="extend the side displacement into the interior for the initial guess and use a line search for the first two corrections",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="N",
        help="store complete viscous state every N steps and at the end (0 disables)",
    )
    p.add_argument(
        "--cell-fields",
        action="store_true",
        help="export mean stress, viscous strain and driving energy per cell",
    )
    p.add_argument(
        "--equilibrium-only",
        action="store_true",
        help="stop at the equilibrated starter, with no imposed opening or creep interval",
    )
    p.add_argument("--ramp-days", type=float, default=10.0)
    p.add_argument("--ramp-mm", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=20, help="equal steps in the ramp")
    p.add_argument("--hold-days", type=float, default=2.0)
    p.add_argument("--hold-steps", type=int, default=10)
    p.add_argument("--A", type=float, default=3.56e-25, help="Glen rate factor in Pa^-3 s^-1")


def schedule(a):
    if a.equilibrium_only:
        if a.restart_from or not a.A > 0:
            raise ValueError("Initial equilibrium needs a new run and a positive rate factor")
        a.steps = a.hold_steps = 0
        a.ramp_days = a.hold_days = a.ramp_mm = 0.0
        a.times, a.loads = [0.0], [0.0]
        return
    if not (
        a.ramp_days > 0
        and a.steps > 0
        and a.ramp_mm >= 0
        and a.hold_days >= 0
        and (a.hold_days == 0 or a.hold_steps > 0)
        and a.A > 0
    ):
        raise ValueError("Invalid ramp, hold or rate factor")
    t = np.linspace(0.0, a.ramp_days, a.steps + 1)
    d = np.linspace(0.0, a.ramp_mm, a.steps + 1)
    if a.hold_days > 0:
        t = np.r_[t, a.ramp_days + np.linspace(0.0, a.hold_days, a.hold_steps + 1)[1:]]
        d = np.r_[d, np.full(a.hold_steps, a.ramp_mm)]
    a.loads = d.tolist()
    a.times = t.tolist()


class Diagnostics:
    def __init__(self, sim, a):
        m, p = sim.momentum, sim.params
        self.m = m
        L, W, H = a.box
        self.pc = float(p.g.value * p.ρc.value * H)
        self.force_scale = self.pc * H * H
        n = m.W.dofmap.index_map.size_local
        x, y, z = m.W.tabulate_dof_coordinates()[:n].T * H
        self.pattern = np.where(
            np.isclose(abs(y), W / 2),
            0.5 * np.sign(y) * (1 - x / L) * (1 + a.tilt * (2 * z / H - 1)),
            0.0,
        )
        np.testing.assert_allclose(comm.allreduce(m.weights.sum()) * H**3, L * W * H)
        self.H = H
        self.energy_scale = self.pc * float(p.ucstar_float)

    def evaluate(self):
        m = self.m
        # At the accepted pair, before imposing homogeneous correction BCs.
        with m.b.localForm() as b:
            b.set(0.0)
        petsc.assemble_vector(m.b, m._rhs)
        m.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        f = -self.pattern @ m.b.array_r[1::3]
        s = m._buffers[0][0]
        volumes = m.weights.ravel() * self.H**3
        work = np.einsum("ij,ij->i", s, m.increment)
        if comm.allreduce(work.min(initial=0.0), op=MPI.MIN) < -1.0e-10:
            raise RuntimeError("Negative viscous work")
        return {
            "reaction_MN": comm.allreduce(f) * self.force_scale / 1.0e6,
            "creep_J": comm.allreduce(work @ volumes) * self.energy_scale,
        }


class ViscoOutput(Output):
    def __init__(self, sim, a, scale, pc):
        super().__init__(sim, a, scale)
        self.pc = pc
        self.strain = float(sim.params.ucstar_float)

    def start_index(self, base, snap):
        a, m = self.a, self.sim.momentum
        if "viscous_gp" not in snap:
            raise ValueError("Restart needs a snapshot saved with --checkpoint-every N")
        i = int(snap["step"])
        if (
            not 0 <= i < len(a.times) - 1
            or base["A"] != a.A
            or base["n"] != 3
            or not np.array_equal(base["times"][: i + 1], a.times[: i + 1])
            or not np.array_equal(base["loads"][: i + 1], a.loads[: i + 1])
            or float(snap["opening_mm"]) != a.loads[i]
            or float(snap["time_days"]) != a.times[i]
        ):
            raise ValueError(
                "Supply matching material, times and displacements through the checkpoint and at least one new step"
            )
        m.history[:] = self.history(snap, "viscous_gp")
        m.sync_q()
        return i + 1

    def extra(self, i):
        a, m = self.a, self.sim.momentum
        fields = super().extra(i)
        n = int(np.prod(a.cells))
        if self.checkpoint(i):
            q = self.collect(self.qid, m.history, n * 8)
            if comm.rank == 0:
                fields["viscous_gp"] = q.reshape(*a.cells, 8, 6)
        if a.cell_fields:
            # Use the equilibrium geometry, before the mesh was advanced.
            values = np.column_stack(
                (
                    m._buffers[0][0] * (self.pc / 1000),
                    m.history * (self.strain * 1.0e6),
                    m._buffers[2][0] * (self.pc * self.strain),
                )
            )
            cells = values.reshape(-1, 8, 13)
            weights = m.last_weights
            avg = np.einsum("ij,ijk->ik", weights, cells) / weights.sum(axis=1)[:, None]
            mean = self.collect(self.cid, avg, n)
            if comm.rank == 0:
                v = mean.reshape(*a.cells, 13)
                fields.update(
                    stress_kPa=v[..., :6],
                    viscous_microstrain=v[..., 6:12],
                    psi_plus_Jm3=v[..., 12],
                )
        return fields


def opening_lift(m, a, scale):
    """Smooth initial guess per mm of opening. Leaves all interior DOFs free."""
    L, W, H = a.box
    x, y, z = m.W.tabulate_dof_coordinates().T * H
    factor = (1.0 + a.tilt * (2 * z / H - 1)) / scale
    trial = np.zeros_like(m.u.x.array).reshape(-1, 3)
    trial[:, 1] = (y / W) * (1.0 - x / L) * factor
    # Cancel leading xy shear in the continuum lift. Keep the far pins fixed.
    trial[:, 0] = (y * y - 0.25 * W * W) / (2 * W * L) * factor
    return trial.ravel()


def main():
    a = options(configure)
    schedule(a)
    if a.checkpoint_every < 0 or (a.no_fields and (a.cell_fields or a.checkpoint_every)):
        raise ValueError("Checkpoints and cell fields require field output")
    if a.restart_from and a.out.resolve() == a.restart_from.parent.resolve():
        raise ValueError("Use a distinct directory for the continuation")
    if comm.bcast((a.out / "steps.csv").exists() if comm.rank == 0 else None, root=0):
        raise FileExistsError(f"{a.out} already contains a run")
    started = perf_counter()
    sim, set_opening, scale = build(a)
    p = sim.params
    p.A0.value = a.A
    p.n.value = 3.0
    a.time_scale_s = float(p.τ_float)
    a.n = 3
    diag = Diagnostics(sim, a)
    out = ViscoOutput(sim, a, scale, diag.pc)
    lift = opening_lift(sim.momentum, a, scale) if a.lift else None
    first = out.restore() if a.restart_from else 0
    log(
        "setup_s",
        perf_counter() - started,
        "cells",
        a.cells,
        "ranks",
        comm.size,
        "tau_s",
        a.time_scale_s,
    )
    for i, (day, delta) in enumerate(zip(a.times, a.loads)):
        if i < first:
            continue
        dt = day - a.times[max(0, i - 1)]
        p.dt.value = dt * 86400.0
        if i and a.lift:
            sim.momentum.u.x.array[:] += (delta - a.loads[i - 1]) * lift
            sim.momentum.u.x.scatter_forward()
        set_opening(delta)
        comm.Barrier()
        t = perf_counter()
        # Reactions and work must be integrated on the equilibrium mesh.
        # Exclude diagnostics from both timings but charge the full commit.
        stats = advance(sim, a, commit=False)
        elapsed = perf_counter() - t
        measured = diag.evaluate()
        t = perf_counter()
        sim.timestep()
        elapsed += perf_counter() - t
        m = sim.momentum
        measured.update(
            max_trace_q=comm.allreduce(
                np.max(abs(m.history[:, :3].sum(1)), initial=0.0), op=MPI.MAX
            ),
        )
        stats.update(
            solve_s=comm.allreduce(elapsed, op=MPI.MAX), time_days=day, dt_days=dt, **measured
        )
        log(f"t={day:.5g} d  Q={stats['reaction_MN']:.4g} MN  creep={stats['creep_J']:.4g} J")
        out.save(i, delta, stats)
    if comm.rank == 0:
        out.file.close()
    comm.Barrier()
    log("total_s", perf_counter() - started)


if __name__ == "__main__":
    main()
