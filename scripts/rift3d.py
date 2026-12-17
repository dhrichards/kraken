"""Run a volume-meshed, displacement-controlled 3D elastic rift in Kraken."""

import argparse
import csv
import json
import resource
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

import kraken as kr
from kraken.momentum import TensorQuadrature

comm = MPI.COMM_WORLD


def log(*args):
    if comm.rank == 0:
        print(*args, flush=True)


def options(configure=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--restart-from",
        type=Path,
        help="accepted stepNNN.npz from a matching run. Supply the original load sequence including any new loads.",
    )
    p.add_argument("--cells", type=int, nargs=3, default=(48, 25, 8))
    p.add_argument(
        "--grade-y",
        action="store_true",
        help="use hx for hy near the starter plane, then coarsen beyond 2 ell",
    )
    p.add_argument(
        "--axes-file",
        type=Path,
        help="JSON with material axes x, y and z (m), overriding --box and --cells",
    )
    p.add_argument(
        "--free-float",
        action="store_true",
        help="with --wet, allow hydrostatic heave and pitch, retain one x anchor",
    )
    p.add_argument("--box", type=float, nargs=3, default=(240.0, 120.0, 40.0), help="L W H in m")
    p.add_argument("--seed", type=float, default=60.0, help="initial edge crack length in m")
    p.add_argument("--ell", type=float, default=10.0, help="regularisation length in m")
    p.add_argument("--Kic", type=float, default=250.0, help="toughness in kPa sqrt(m)")
    p.add_argument(
        "--tilt", type=float, default=0.0, help="relative opening gradient through the thickness"
    )
    if configure is None:
        p.set_defaults(checkpoint_every=1, cell_fields=False)
        p.add_argument(
            "--loads",
            type=float,
            nargs="+",
            default=[0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
        )
    else:
        p.set_defaults(loads=[0.0])
    p.add_argument("--solver", choices=["amg", "lu"], default="amg")
    order = p.add_mutually_exclusive_group()
    order.add_argument("--second", action="store_true", help="bounded second-order AT1 (default)")
    order.add_argument("--fourth", action="store_true", help="mixed fourth-order AT1")
    p.add_argument(
        "--no-jaumann", action="store_true", help="disable the spin correction for diagnostics"
    )
    p.add_argument(
        "--safe-after",
        type=int,
        default=350,
        help="enable fresh tangents and line search after this many iterations",
    )
    p.add_argument(
        "--wet", action="store_true", help="include gravity, static ocean and crack pressure"
    )
    p.add_argument(
        "--plain", action="store_true", help="fresh Jacobian on every stagger and no extrapolation"
    )
    p.add_argument("--pc-period", type=int, default=15)
    p.add_argument("--max-its", type=int)
    p.add_argument(
        "--tol",
        type=float,
        help="normalised L2 damage tolerance",
    )
    p.add_argument(
        "--ftol",
        type=float,
        help="absolute norm of free nondimensional force residual",
    )
    p.add_argument("--ksp-rtol", type=float, default=3.0e-4)
    p.add_argument("--no-fields", action="store_true")
    if configure is not None:
        configure(p)
    a = p.parse_args()
    # The old viscoelastic --updated invocation selected fourth order unless
    # --second was explicit. Preserve that choice when replaying old commands.
    if getattr(a, "updated", False) and not a.second:
        a.fourth = True
    a.second = not a.fourth
    a.updated = True  # Checkpoint metadata. Only moving meshes are supported.
    if a.free_float and not a.wet:
        p.error("--free-float requires --wet")
    if a.axes_file:
        if a.grade_y:
            p.error("--axes-file already sets grading")
        raw = json.loads(a.axes_file.read_text())
        xyz = [np.array(raw[key], dtype=float) for key in "xyz"]
        if any(
            x.ndim != 1 or len(x) < 3 or not np.all(np.isfinite(x)) or not np.all(np.diff(x) > 0)
            for x in xyz
        ):
            p.error("Need three strictly increasing finite axes")
        if xyz[0][0] != 0 or xyz[2][0] != 0 or not np.allclose(xyz[1], -xyz[1][::-1]):
            p.error("Start x,z at 0 and centre y symmetrically")
        a.cells = [len(x) - 1 for x in xyz]
        a.box = [float(np.ptp(x)) for x in xyz]
        a.axes = [x.tolist() for x in xyz]
    _nx, ny, _nz = a.cells
    L, _W, _H = a.box
    if a.safe_after < 0 or any(
        v is not None and v <= 0 for v in (a.tol, a.ftol, a.ksp_rtol, a.max_its)
    ):
        p.error("Invalid tolerances or iteration count")
    if (
        min(a.box) <= 0
        or min(a.cells) < 2
        or not ny % 2
        or not 0 < a.seed < L
        or not np.isclose(grid(a)[0], a.seed, atol=1.0e-8, rtol=0).any()
    ):
        p.error("Need positive box, odd ny, and a starter tip on a mesh plane inside the strip")
    if (
        a.ell <= 0
        or a.Kic <= 0
        or abs(a.tilt) >= 1
        or a.loads[0] != 0
        or np.any(np.diff(a.loads) <= 0)
    ):
        p.error("Use positive ell and toughness, |tilt| < 1, and increasing loads from zero")
    return a


def grid(a):
    if getattr(a, "axes", None) is not None:
        return [np.asarray(v, dtype=float) for v in a.axes]
    axes = [np.linspace(b, b + l, n + 1) for b, l, n in zip([0, -a.box[1] / 2, 0], a.box, a.cells)]
    if a.grade_y:
        L, W, _ = a.box
        nx, ny, _ = a.cells
        step = L / nx
        core = 2.0 * a.ell
        y = (np.arange(ny + 1) - ny / 2) * step
        if not core < y[-1] < W / 2:
            raise ValueError("Grading needs 2 ell < (ny/2)*hx < W/2")
        t = np.maximum(abs(y) - core, 0.0) / (y[-1] - core)
        axes[1] = y + np.sign(y) * (W / 2 - y[-1]) * t**2
    return axes


class FourthOrder(kr.damage.higherorder.AT1Bounded):
    """Kraken's mixed AT1 with Delta d = 0 on all exterior faces."""

    def set_damage_bcs(self, new_bcs):
        self.bc_d = list(new_bcs(self.W.sub(0)))
        self.bc_d.append(
            kr.boundaryconditions.get_zero_bc(
                self.W.sub(1), lambda x: np.ones(x.shape[1], dtype=bool)
            )
        )


def damage_part(dmg, field):
    return field.x.array[dmg.d_to_W] if hasattr(dmg, "d_to_W") else field.x.array


def put_damage(dmg, values):
    dmg.w.x.array[getattr(dmg, "d_to_W", slice(None))] = values
    dmg.w.x.scatter_forward()


def build(a):
    L, W, H = a.box
    msh = mesh.create_box(
        comm,
        [np.array([0.0, -W / (2 * H), 0.0]), np.array([L / H, W / (2 * H), 1.0])],
        a.cells,
        cell_type=mesh.CellType.hexahedron,
    )
    yaxis = grid(a)[1]
    if getattr(a, "axes", None) is not None:
        for j, (ax, span, origin) in enumerate(zip(grid(a), a.box, [0.0, -W / 2, 0.0])):
            v = msh.geometry.x[:, j]
            idx = np.rint((v * H - origin) * a.cells[j] / span).astype(int)
            v[:] = ax[idx] / H
    elif a.grade_y:
        y = msh.geometry.x[:, 1]
        y[:] = yaxis[np.rint((y * H / W + 0.5) * a.cells[1]).astype(int)] / H
    sim = kr.base.Simulation(msh)
    sim.order, sim.quad_degree = 1, 2
    sim.rift_rebuild = a.pc_period
    p = sim.params
    p.H.value, p.l.value, p.Kic.value = H, a.ell, a.Kic * 1000
    # Zero creep interval for the elastic load path and the initial equilibrium.
    p.dt.value = 0.0
    mm_per_u = float(p.ucstar_float) * H * 1000
    side = []

    def bcs(V):
        # Opposite y displacements on the two long faces. The default uses three
        # scalar pins on the far edge to constrain x, z and rotation about y.
        sub = V.sub(1)
        space, _ = sub.collapse()
        side.append(fem.Function(space))
        ids = fem.locate_dofs_geometrical(
            (sub, space), lambda x: np.isclose(abs(x[1]), W / (2 * H))
        )
        bc = [fem.dirichletbc(side[0], ids, sub)]
        floating = getattr(a, "free_float", False)
        # With a moving wet surface, basal water pressure provides restoring
        # forces in heave and pitch. Side data remove the other rotations.
        for c in (0,) if floating else (0, 2):
            sub = V.sub(c)
            space, _ = sub.collapse()

            def pin(x, c=c):
                return (
                    np.isclose(x[0], L / H)
                    & np.isclose(x[1], W / (2 * H))
                    & (np.isclose(x[2], 0) | ((c == 0 and not floating) & np.isclose(x[2], 1)))
                )

            ids = fem.locate_dofs_geometrical((sub, space), pin)
            bc.append(fem.dirichletbc(fem.Function(space), ids, sub))
        return bc

    momentum = partial(
        TensorQuadrature,
        total=True,
        wet=a.wet,
        inertia=False,
        jaumann=not a.no_jaumann,
        linear=a.solver,
    )
    sim.setup(momentum, FourthOrder if a.fourth else kr.damage.lowerorder.AT1, [bcs, lambda V: []])
    mom, dmg = sim.momentum, sim.damage
    sim.max_its = a.max_its = sim.max_its if a.max_its is None else a.max_its
    sim.tol = a.tol = sim.tol if a.tol is None else a.tol
    mom.force_tolerance = a.ftol = mom.force_tolerance if a.ftol is None else a.ftol
    if a.wet:
        mom.initial_infinite_shelf()
    if not mom.direct:
        mom.solver.setTolerances(rtol=a.ksp_rtol)
        k = dmg.solver.getKSP()
        k.setType("gmres" if a.fourth else "cg")
        k.getPC().setType("bjacobi" if a.fourth else "jacobi")
        k.setTolerances(rtol=1.0e-9, max_it=300)
    X = dmg.D.tabulate_dof_coordinates() * H
    # Centre the slit on a full column of cells to avoid arbitrarily opening
    # one of two equivalent flanks of a single damaged row of nodes.
    seed = (X[:, 0] <= a.seed + 1.0e-8) & (abs(X[:, 1]) <= yaxis[len(yaxis) // 2] + 1.0e-8)
    put_damage(dmg, seed.astype(float))
    sim.timestep()
    # Damage outside the starter band is free to grow. Relax the initial
    # profile at zero imposed opening, including prestress in a wet case.
    xs = side[0].function_space.tabulate_dof_coordinates()
    pattern = 0.5 * np.sign(xs[:, 1]) * (1 - xs[:, 0] * H / L) * (1 + a.tilt * (2 * xs[:, 2] - 1))

    def set_opening(delta):
        side[0].x.array[:] = delta * pattern / mm_per_u
        side[0].x.scatter_forward()

    return sim, set_opening, mm_per_u


def mix(dmg, mom, history, err, prev):
    """Guarded Anderson extrapolation of recent staggered iterates.

    Minimise the combined damage increment in the owned nodal norm, and
    use the same coefficients for displacement. Never relax the bounds.
    Avoid reverse extrapolation along an unstable crack-growth direction.
    """
    d = damage_part(dmg, dmg.w)
    u = mom.u.x.array
    n = dmg.D.dofmap.index_map.size_local
    r = d[:n] - damage_part(dmg, dmg.w_prev_it)[:n]
    if err > prev * 1.2 or err > 0.12:
        history.clear()
    history.append((r, d.copy(), u.copy()))
    del history[:-5]
    if len(history) < 2 or err > prev or err > 0.05 or err < 1.0e-13:
        return
    R = np.stack([item[0] for item in history])
    G = np.empty((len(history),) * 2)
    comm.Allreduce(R @ R.T, G)
    A = G[:-1, :-1] - G[:-1, -1:] - G[-1:, :-1] + G[-1, -1]
    A += np.eye(len(A)) * max(1.0e-30, G[-1, -1] * 1.0e-6)
    c = np.linalg.solve(A, G[-1, -1] - G[:-1, -1])
    c = np.append(c, 1 - c.sum())
    if np.abs(c).sum() > 35.0 or c[-1] < 0.05:
        return
    candidate = sum(b * item[1] for b, item in zip(c, history))
    change = comm.allreduce(np.max(abs(candidate - d), initial=0.0), op=MPI.MAX)
    if change > min(0.12, 18 * err):
        return
    put_damage(dmg, np.clip(candidate, damage_part(dmg, dmg.w_prev_time), 1.0))
    u[:] = sum(b * item[2] for b, item in zip(c, history))
    mom.u.x.scatter_forward()


def advance(sim, a, *, commit=True):
    mom, dmg = sim.momentum, sim.damage
    history = []
    prev = np.inf
    normalization = sim.damage_normalization()
    previous_l2 = 100.0
    last = -10
    stats = np.array([mom.nmatrix, mom.nsetup, mom.nlinear])
    vi = 0
    for it in range(1, a.max_its + 1):
        safe = it > a.safe_after and not a.plain
        assemble = safe or a.plain or it <= 3 or it - last >= 6 or prev > 0.015
        if assemble:
            last = it
        early = getattr(a, "lift", False) and it <= 2 and not a.plain
        mom.solve(assemble, safeguard=safe or early)
        dmg.solve()
        vi += dmg.solver.getIterationNumber()
        err = comm.allreduce(
            np.max(abs(damage_part(dmg, dmg.w) - damage_part(dmg, dmg.w_prev_it)), initial=0.0),
            op=MPI.MAX,
        )
        # dmg.solve() already validated the VI status and its bounds. A
        # finite, admissible -5 can be used in the outer fixed point.
        if not np.isfinite(err + mom.pre_norm):
            raise RuntimeError("Bad damage or force residual")
        if it % 25 == 0:
            log(f"  iteration {it:3d}  max|dd| {err:.3g}  pre-correction |F| {mom.pre_norm:.3g}")
        error_l2 = sim.damage_increment(normalization)
        ready = sim.damage_converged(it, error_l2, previous_l2)
        previous_l2 = error_l2
        if ready:
            force = mom.residual()
            limit = mom.force_limit()
            if force <= limit:
                break
        if err > prev * 1.2:
            last = -10
        if not a.plain and not safe and not early:
            mix(dmg, mom, history, err, prev)
        prev = err
    else:
        raise RuntimeError(f"No equilibrium in {a.max_its} iterations. No load step committed.")
    d = damage_part(dmg, dmg.w)
    violation = comm.allreduce(
        np.max(np.maximum(damage_part(dmg, dmg.w_prev_time) - d, d - 1.0), initial=0.0), op=MPI.MAX
    )
    if violation > 1.0e-9:
        raise RuntimeError("Irreversibility or upper bound violated")
    if commit:
        sim.timestep()
    mat, setup, linear = np.array([mom.nmatrix, mom.nsetup, mom.nlinear]) - stats
    return {
        "iterations": it,
        "assemblies": mat,
        "pc_builds": setup,
        "linear_its": linear,
        "vi_its": vi,
        "dd_inf": err,
        "dd_l2": error_l2,
        "force_limit": limit,
        "force": force,
        "vi_res": dmg.solver.getFunctionNorm(),
        "bound_error": violation,
    }


def front(x, line, cut):
    """First descending threshold from the seed, interpolated in x."""
    below = np.flatnonzero(line < cut)
    if len(below) == 0:
        return x[-1]
    i = below[0]
    if i == 0:
        return x[0]
    return x[i - 1] + (x[i] - x[i - 1]) * (line[i - 1] - cut) / (line[i - 1] - line[i])


class Output:
    def __init__(self, sim, a, mm_per_u):
        self.sim, self.a, self.mm_per_u = sim, a, mm_per_u
        self.axes = grid(a)
        self.shape = tuple(n + 1 for n in a.cells)
        self.maps = []
        for space in (sim.damage.D, sim.momentum.W):
            n = space.dofmap.index_map.size_local
            pos = space.tabulate_dof_coordinates()[:n] * a.box[2]
            ijk = [np.searchsorted((x[:-1] + x[1:]) * 0.5, v) for v, x in zip(pos.T, self.axes)]
            self.maps.append((n, np.ravel_multi_index(ijk, self.shape)))
        if a.restart_from or (not a.no_fields and (a.checkpoint_every or a.cell_fields)):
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
        self.csv = None
        if comm.rank == 0:
            a.out.mkdir(exist_ok=True, parents=True)
            info = dict(
                vars(a),
                out=str(a.out),
                ranks=comm.size,
                E_Pa=float(sim.params.E.value),
                nu=float(sim.params.ν.value),
                mm_per_u=mm_per_u,
            )
            (a.out / "config.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    def start_index(self, base, snap):
        if "time_days" in snap:
            raise ValueError("Use viscorift3d.py for a Maxwell checkpoint")
        a = self.a
        load = float(snap["opening_mm"])
        start = a.loads.index(load) + 1
        if start == len(a.loads) or not np.array_equal(base["loads"][:start], a.loads[:start]):
            raise ValueError(
                "Supply the original loads through the restart followed by at least one new load"
            )
        return start

    def restore(self):
        # Restore on the original material grid, then move it to the saved
        # displacement once. The ordering also permits a change in MPI ranks.
        a, sim = self.a, self.sim
        path = a.restart_from
        base = json.loads((path.parent / "config.json").read_text())
        if not base.get("updated"):
            raise ValueError("Fixed-mesh snapshots lack the moving-mesh elastic history")
        for key in [
            "no_jaumann",
            "cells",
            "box",
            "seed",
            "ell",
            "Kic",
            "tilt",
            "wet",
            "grade_y",
            "fourth",
            "free_float",
        ]:
            if np.any(np.asarray(base.get(key, False)) != getattr(a, key)):
                raise ValueError(f"Restart differs in {key}")
        with np.load(path, allow_pickle=False) as snap:
            for k, v in zip("xyz", self.axes):
                np.testing.assert_allclose(snap[k], v, atol=1.0e-10, rtol=0.0)
            start = self.start_index(base, snap)
            sim.momentum.set_elastic_gp(self.history(snap, "elastic_gp"))
            d, u = snap["damage"], snap["u_mm"]
            if (
                d.shape != self.shape
                or u.shape != self.shape + (3,)
                or not np.isfinite(d).all()
                or not np.isfinite(u).all()
            ):
                raise ValueError("Invalid fields")
            (nd, di), (nu, ui) = self.maps
            local = np.zeros_like(damage_part(sim.damage, sim.damage.w))
            local[:nd] = d.ravel()[di]
            put_damage(sim.damage, local)
            sim.momentum.u.x.array.reshape(-1, 3)[:nu] = u.reshape(-1, 3)[ui] / self.mm_per_u
            sim.momentum.u.x.scatter_forward()
            sim.timestep()
        return start

    def history(self, snap, key):
        if key not in snap:
            raise ValueError(f"Restart requires a checkpoint containing {key}")
        values = snap[key]
        if values.shape != (*self.a.cells, 8, 6) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} history")
        return values.reshape(-1, 6)[self.qid]

    def collect(self, ids, v, n):
        pieces = comm.gather((ids, v), root=0)
        if comm.rank:
            return None
        a = np.empty((n, v.shape[1]))
        for i, values in pieces:
            a[i] = values
        return a

    def checkpoint(self, i):
        a = self.a
        return a.checkpoint_every and (i % a.checkpoint_every == 0 or i == len(a.loads) - 1)

    def extra(self, i):
        fields = {"step": i}
        if self.checkpoint(i):
            e = self.collect(
                self.qid, self.sim.momentum.elastic_gp(), 8 * int(np.prod(self.a.cells))
            )
            if comm.rank == 0:
                fields["elastic_gp"] = e.reshape(*self.a.cells, 8, 6)
        return fields

    def save(self, index, delta, stats):
        a, sim = self.a, self.sim
        d, u = damage_part(sim.damage, sim.damage.w), sim.momentum.u.x.array.reshape(-1, 3)
        (nd, id_d), (nu, id_u) = self.maps
        if a.no_fields:
            mid = np.abs(np.unravel_index(id_d, self.shape)[1] - a.cells[1] / 2) < 1
            pieces = comm.gather((id_d[mid], d[:nd][mid], None, None), root=0)
        else:
            pieces = comm.gather((id_d, d[:nd], id_u, u[:nu]), root=0)
            extra = self.extra(index)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        stats.update(
            min_det_ratio=sim.momentum.jmin,
            max_det_ratio=sim.momentum.jmax,
            peak_rank_MiB=comm.allreduce(peak, op=MPI.MAX),
            sum_peak_MiB=comm.allreduce(peak, op=MPI.SUM),
        )
        if comm.rank != 0:
            return
        D = np.empty(np.prod(self.shape))
        if not a.no_fields:
            U = np.empty((D.size, 3))
        for di, dv, ui, uv in pieces:
            D[di] = dv
            if not a.no_fields:
                U[ui] = uv
        D = D.reshape(self.shape)
        x, y, z = self.axes
        plane = D[:, len(y) // 2 - 1 : len(y) // 2 + 1, :].mean(axis=1)
        fronts = {k: np.array([front(x, v, k / 10.0) for v in plane.T]) for k in (5, 8, 9)}
        if not a.no_fields:
            U = self.mm_per_u * U.reshape(*self.shape, 3)
            np.savez_compressed(
                a.out / f"step{index:03d}.npz",
                x=x,
                y=y,
                z=z,
                opening_mm=delta,
                damage=D,
                u_mm=U,
                front80=fronts[8],
                **extra,
                **{k: stats[k] for k in ("time_days", "dt_days") if k in stats},
            )
        row = dict(
            opening_mm=delta,
            front80_min_m=fronts[8].min(),
            # Keep the legacy nodal statistic. Use the integrated mean on graded z.
            front80_mean_m=fronts[8].mean(),
            front80_depth_mean_m=np.dot(np.diff(z), fronts[8][1:] + fronts[8][:-1])
            / (2 * np.ptp(z)),
            front80_max_m=fronts[8].max(),
            front80_bottom_m=fronts[8][0],
            front80_top_m=fronts[8][-1],
            front50_mean_m=fronts[5].mean(),
            front90_mean_m=fronts[9].mean(),
            **stats,
        )
        if not self.csv:
            self.file = (a.out / "steps.csv").open("w", newline="")
            self.csv = csv.DictWriter(self.file, fieldnames=row)
            self.csv.writeheader()
        self.csv.writerow(row)
        self.file.flush()
        log(
            f"{delta:.3f} mm  front {fronts[8].min():6.1f} to {fronts[8].max():6.1f} m  "
            f"{stats['iterations']:3} its  {stats['solve_s']:.2f} s  sum peak {stats['sum_peak_MiB']:.0f} MiB"
        )


def main():
    a = options()
    started = perf_counter()
    if a.restart_from and a.out.resolve() == a.restart_from.parent.resolve():
        raise ValueError("Choose a distinct output directory for the continuation")
    if comm.bcast((a.out / "steps.csv").exists() if comm.rank == 0 else None, root=0):
        raise FileExistsError(f"{a.out} already contains a run. Choose a new output directory.")
    sim, set_opening, scale = build(a)
    out = Output(sim, a, scale)
    comm.Barrier()
    log(
        "setup_s",
        perf_counter() - started,
        "cells",
        a.cells,
        "ranks",
        comm.size,
        "solver",
        a.solver,
    )
    first = out.restore() if a.restart_from else 0
    for index, delta in enumerate(a.loads[first:], start=first):
        set_opening(delta)
        comm.Barrier()
        t = perf_counter()
        stats = advance(sim, a)
        stats["solve_s"] = comm.allreduce(perf_counter() - t, op=MPI.MAX)
        out.save(index, delta, stats)
    if comm.rank == 0:
        out.file.close()
    comm.Barrier()
    log("total_s", perf_counter() - started)


if __name__ == "__main__":
    main()
