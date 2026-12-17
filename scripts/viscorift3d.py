"""Displacement-controlled ramp and hold in a volume-meshed Maxwell–Glen shelf."""

from time import perf_counter

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
from kraken.momentum.maxwell3d import Maxwell3D
from mpi4py import MPI
from petsc4py import PETSc
from rift3d import Output, advance, build, comm, log, options


def configure(p):
    p.description = __doc__
    p.set_defaults(safe_after=45)
    p.add_argument(
        "--updated",
        action="store_true",
        help="Q1 updated Lagrangian with Jaumann rotation (defaults to fourth-order AT1)",
    )
    p.add_argument(
        "--second",
        action="store_true",
        help="use bounded second-order AT1 with either kinematic formulation",
    )
    p.add_argument(
        "--no-jaumann",
        action="store_true",
        help="diagnostic only, suppress the spin correction on the updated mesh",
    )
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
        xyz = sim.msh.geometry.x[sim.msh.geometry.dofmap[: len(m.cells)]]
        # Axis-aligned hexahedra, 2x2x2 equal-weight Gauss rule.
        volume = np.prod(np.ptp(xyz, axis=1) * H, axis=1)
        nq = len(m.quad_points)
        if nq != 8:
            raise ValueError("Expected degree-two quadrature")
        self.V = np.repeat(volume / nq, nq)
        np.testing.assert_allclose(comm.allreduce(self.V.sum()), L * W * H)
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
        if hasattr(m, "weights"):
            self.V = m.weights.ravel() * self.H**3
        work = np.einsum("ij,ij->i", s, m.increment)
        if comm.allreduce(work.min(initial=0.0), op=MPI.MIN) < -1.0e-10:
            raise RuntimeError("Negative viscous work")
        return {
            "reaction_MN": comm.allreduce(f) * self.force_scale / 1.0e6,
            "creep_J": comm.allreduce(work @ self.V) * self.energy_scale,
            "max_trace_q": comm.allreduce(
                np.max(abs(m.history[:, :3].sum(axis=1)), initial=0.0), op=MPI.MAX
            ),
        }


class ViscoOutput(Output):
    def __init__(self, sim, a, scale, pc):
        super().__init__(sim, a, scale)
        self.pc = pc
        self.strain = float(sim.params.ucstar_float)
        if a.cell_fields or a.restart_from or a.checkpoint_every:
            m = sim.momentum
            points = fem.Expression(ufl.SpatialCoordinate(sim.msh), m.quad_points)
            xyz = points.eval(sim.msh, m.cells).reshape(-1, 3) * a.box[2]
            # Sort by physical Gauss point, independent of MPI partition
            # and the local orientation of a hexahedron.
            cells = [np.searchsorted(axis, v) - 1 for v, axis in zip(xyz.T, self.axes)]
            bits = [
                v > (axis[c] + axis[c + 1]) * 0.5 for v, axis, c in zip(xyz.T, self.axes, cells)
            ]
            ids = np.ravel_multi_index(cells, a.cells).reshape(-1, 8)
            self.cid = ids[:, 0]
            assert np.all(ids == self.cid[:, None])
            self.qid = 8 * ids.ravel() + np.ravel_multi_index(bits, (2, 2, 2))

    def start_index(self, base, snap):
        a, m = self.a, self.sim.momentum
        if (
            bool(base.get("updated", False)) != a.updated
            or bool(base.get("no_jaumann", False)) != a.no_jaumann
        ):
            raise ValueError("Cannot change kinematics on restart")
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
        q = snap["viscous_gp"]
        if q.shape != (*a.cells, 8, 6) or not np.isfinite(q).all():
            raise ValueError("Invalid Gauss point history")
        if a.updated:
            e = snap["elastic_gp"]
            if e.shape != q.shape or not np.isfinite(e).all():
                raise ValueError("Invalid elastic history")
            m.set_elastic_gp(e.reshape(-1, 6)[self.qid])
        m.history[:] = q.reshape(-1, 6)[self.qid]
        m.sync_q()
        m.q.x.scatter_forward()
        return i + 1

    def collect(self, ids, v, n):
        pieces = comm.gather((ids, v), root=0)
        if comm.rank:
            return None
        a = np.empty((n, v.shape[1]))
        for i, values in pieces:
            a[i] = values
        return a

    def extra(self, i):
        a, m = self.a, self.sim.momentum
        fields = {"step": i}
        n = int(np.prod(a.cells))
        if a.checkpoint_every and (i % a.checkpoint_every == 0 or i == len(a.times) - 1):
            if a.updated:
                e = self.collect(self.qid, m.elastic_gp(), n * 8)
                if comm.rank == 0:
                    fields["elastic_gp"] = e.reshape(*a.cells, 8, 6)
            q = self.collect(self.qid, m.history, n * 8)
            if comm.rank == 0:
                fields["viscous_gp"] = q.reshape(*a.cells, 8, 6)
        if a.cell_fields:
            # Equal quadrature weights in each affine cell. Engineering
            # shears are used for strain and physical shears for stress.
            values = np.column_stack(
                (
                    m._buffers[0][0] * (self.pc / 1000),
                    m.history * (self.strain * 1.0e6),
                    m._buffers[2][0] * (self.pc * self.strain),
                )
            )
            cells = values.reshape(-1, 8, 13)
            if a.updated:
                weights = m.last_weights
                avg = np.einsum("ij,ijk->ik", weights, cells) / weights.sum(axis=1)[:, None]
            else:
                avg = cells.mean(1)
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
    if a.no_jaumann and not a.updated:
        raise ValueError("--no-jaumann requires --updated")
    if a.second and a.fourth:
        raise ValueError("Choose --second or --fourth")
    cls = Maxwell3D
    if a.updated:
        from functools import partial

        from kraken.momentum.updated3d import UpdatedMaxwell3D

        cls = partial(UpdatedMaxwell3D, jaumann=not a.no_jaumann)
        a.fourth = not a.second
    sim, set_opening, scale = build(a, cls)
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
        stats = advance(sim, a, commit=not a.updated)
        elapsed = perf_counter() - t
        if a.updated:
            measured = diag.evaluate()
            t = perf_counter()
            sim.timestep()
            elapsed += perf_counter() - t
            m = sim.momentum
            measured.update(
                min_det_ratio=m.jmin,
                max_det_ratio=m.jmax,
                max_trace_q=comm.allreduce(
                    np.max(abs(m.history[:, :3].sum(1)), initial=0.0), op=MPI.MAX
                ),
            )
        else:
            measured = diag.evaluate()
        stats.update(
            solve_s=comm.allreduce(elapsed, op=MPI.MAX), time_days=day, dt_days=dt, **measured
        )
        log(f"t={day:.5g} d  Q={stats['reaction_MN']:.4g} MN  creep={stats['creep_J']:.4g} J")
        out.save(i, delta, stats, extra=out.extra(i))
    if comm.rank == 0:
        out.file.close()
    comm.Barrier()
    log("total_s", perf_counter() - started)


if __name__ == "__main__":
    main()
