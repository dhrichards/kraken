"""Intact, prestressed ice-shelf interior. Independent 2D and 3D Kraken solves."""

import argparse, json, time, resource, csv
from pathlib import Path
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh
from dolfinx.fem import petsc
import kraken as kr
from kraken.momentum.elastic import Elasticity
from kraken.momentum.updated3d import UpdatedMaxwell3D
from kraken.damage.lowerorder import AT1
from rift3d import mix

comm = MPI.COMM_WORLD


def log(*args):
    if comm.rank == 0:
        print(*args, flush=True)


def maximum(v):
    return comm.allreduce(float(np.max(v, initial=0.0)), op=MPI.MAX)


def grid_shape(length, spacing):
    n = int(round(length / spacing))
    if n <= 0 or abs(n * spacing - length) > 1.0e-7:
        raise ValueError("Incommensurate size")
    return n


class Plane(Elasticity):
    """Kraken's 2D plane-strain UFL stress, Jacobian and energy.
    Share the one-correction outer iteration and linear solve with 3D."""

    from kraken.momentum.elastic3d import Elasticity3D as _E

    residual = _E.residual
    solve = _E.solve

    def __init__(self, sim):
        super().__init__(sim)
        if sim.plane_jaumann:
            from kraken.numerics.maths_functions import L

            # Use the plane-strain velocity-gradient embedding and the same
            # first-order objective increment as in 3D. Differentiate the
            # full UFL residual, including its nonsymmetric terms, in 2D.
            spin = sim.params.ucstar * ufl.skew(L(self.u))
            e = self.ε_e_initial
            self.ε_e = self.ε_e + ufl.dot(spin, e) - ufl.dot(e, spin)

    def refresh(self, tangent=False):
        pass  # The 2D stress and drive are UFL expressions, evaluated at assembly.

    def setup_solver(self):
        self._rhs, self._a = fem.form(-self.F), fem.form(self.J)
        self.b, self.A = petsc.create_vector(self._rhs), petsc.create_matrix(self._a)
        self.correction = fem.Function(self.W)
        self.nlinear = self.nsetup = self.age = self.nmatrix = 0
        self.direct = not self.sim.iterative_plane
        self.rebuild = 12
        k = self.solver = PETSc.KSP().create(self.sim.msh.comm)
        k.setOperators(self.A)
        if self.direct:
            k.setType("preonly")
            k.getPC().setType("lu")
            k.getPC().setFactorSolverType("mumps")
        else:
            k.setType("cg")
            k.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            k.getPC().setType("gamg")
            self.A.setBlockSize(2)
            vec = self.A.createVecRight()
            n = vec.local_size // 2
            X = self.W.tabulate_dof_coordinates()[:n, :2].copy()
            X -= comm.allreduce(X.sum(axis=0)) / (vec.size // 2)
            vec.array[:] = X.ravel()
            self._rb = PETSc.NullSpace().createRigidBody(vec)
            self.A.setNearNullSpace(self._rb)
            vec.destroy()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dim", type=int, choices=[2, 3], required=True)
    cli.add_argument("--height", type=float, default=200)
    cli.add_argument("--length", type=float, default=240)
    cli.add_argument("--ell", type=float, default=10)
    cli.add_argument("--strength", type=float, default=100, help="kPa, nominal uniaxial AT1 onset")
    cli.add_argument("--h", type=float, default=5)
    cli.add_argument("--dx", type=float)
    cli.add_argument("--ny", type=int, default=2)
    cli.add_argument("--width", type=float)
    cli.add_argument(
        "--microstrain", type=float, default=0, help="Extra axial extension in microstrain"
    )
    cli.add_argument(
        "--jitter",
        type=float,
        default=0.0,
        help="fraction of h used to vary interior z coordinates, identical in the two meshes",
    )
    cli.add_argument("--mesh-key", type=int, default=1729)
    cli.add_argument("--ksp", type=float, default=1.0e-5)
    cli.add_argument("--maxit", type=int, default=450)
    cli.add_argument("--minit", type=int, default=1)
    cli.add_argument("--tol", type=float, default=1e-7)
    cli.add_argument("--ftol", type=float, default=2e-9)
    cli.add_argument("--no-mix", action="store_true")
    cli.add_argument("--first-only", action="store_true")
    cli.add_argument("--direct", action="store_true")
    cli.add_argument(
        "--plane-jaumann",
        action="store_true",
        help="include rotation of the prestress in the direct plane-strain check",
    )
    cli.add_argument(
        "--iterative-plane",
        action="store_true",
        help="use CG and GAMG on the 2D problem for a symmetry sensitivity check",
    )
    a = cli.parse_args()
    H, L, h, dx = a.height, a.length, a.h, a.dx or a.h
    two = a.dim == 2
    if a.plane_jaumann and (not two or a.iterative_plane):
        cli.error("--plane-jaumann requires --dim 2 with the direct solver")
    nx, nz = grid_shape(L, dx), grid_shape(H, h)
    ny = 0 if two else a.ny
    W = 0 if two else a.width or h * ny
    if not two:
        assert ny >= 2 and W > 0
    if a.out.exists():
        raise FileExistsError(a.out)
    tic = time.perf_counter()
    if two:
        m = mesh.create_rectangle(
            comm, [[0.0, 0.0], [L / H, 1.0]], [nx, nz], cell_type=mesh.CellType.quadrilateral
        )
    else:
        m = mesh.create_box(
            comm,
            [[0.0, 0.0, 0.0], [L / H, W / H, 1.0]],
            [nx, ny, nz],
            cell_type=mesh.CellType.hexahedron,
        )
    assert 0 <= a.jitter < 0.1
    Z = np.tile(np.linspace(0, H, nz + 1), (nx + 1, 1))
    if a.jitter:
        offset = np.random.default_rng(a.mesh_key).uniform(-1, 1, size=Z.shape)
        offset[:, 0] = offset[:, -1] = 0.0
        offset[:, np.isclose(Z[0], 0.9 * H)] = 0.0
        Z += h * a.jitter * offset
        P = m.geometry.x
        P[:, a.dim - 1] = (
            Z[np.rint(P[:, 0] * H / dx).astype(int), np.rint(P[:, a.dim - 1] * H / h).astype(int)]
            / H
        )
    sim = kr.base.Simulation(m)
    sim.iterative_plane = a.iterative_plane
    sim.plane_jaumann = a.plane_jaumann
    sim.order = 1
    sim.quad_degree = 2
    sim.rift_wet = True
    sim.rift_direct = a.direct
    sim.rift_rebuild = 12
    p = sim.params
    p.H.value = H
    p.l.value = a.ell
    p.σt.value = a.strength * 1.0e3
    p.dt.value = 0.0
    E, nu = float(p.E.value), float(p.ν.value)
    K = a.strength * np.sqrt(8 * a.ell / (3 * (1 - nu**2)))
    p.Kic.value = 1.0e3 * K
    scale = H * float(p.ucstar_float)
    strain = a.microstrain * 1.0e-6

    def ends(V):
        b = []
        for j, end in enumerate([L / H] if two else [L / H, W / H]):
            sub = V.sub(j)
            S, _ = sub.collapse()
            value = fem.Function(S)
            if j == 0:
                value.interpolate(lambda x: strain * H / scale * x[0])
            ids = fem.locate_dofs_geometrical(
                (sub, S), lambda x: np.isclose(x[j], 0.0) | np.isclose(x[j], end)
            )
            b.append(fem.dirichletbc(value, ids, sub))
        return b

    sim.setup(Plane if two else UpdatedMaxwell3D, AT1, [ends, lambda V: []])
    mom, damage = sim.momentum, sim.damage
    mom.initial_infinite_shelf()

    # Exact intact displacement from the prescribed axial extension, including
    # vertical Poisson contraction. The ocean supports the base at z = 0.
    def initial(x):
        v = np.zeros((a.dim, x.shape[1]))
        v[0] = strain * H / scale * x[0]
        v[-1] = -nu / (1 - nu) * strain * H / scale * x[a.dim - 1]
        return v

    mom.u.interpolate(initial)
    mom.u.x.scatter_forward()
    assert maximum(abs(damage.d.x.array)) == 0 and maximum(abs(damage.d_prev_time.x.array)) == 0
    damage.solver.setTolerances(atol=1.0e-13, rtol=1.0e-10, stol=0, max_it=120)
    dk = damage.solver.getKSP()
    dk.setType("cg")
    dk.getPC().setType("jacobi")
    dk.setTolerances(rtol=1.0e-11, max_it=600)
    if not mom.direct:
        mom.solver.setTolerances(rtol=a.ksp, atol=1.0e-13, max_it=450)
    residual = mom.residual
    # Always store in material order x,y,z. A 2D grid has one y sample.
    shape = nx + 1, ny + 1, nz + 1

    def mapper(V):
        n = V.dofmap.index_map.size_local
        X = V.tabulate_dof_coordinates()[:n] * H
        i = np.rint(X[:, 0] / dx).astype(int)
        j = np.zeros(n, int) if two else np.rint(X[:, 1] * ny / W).astype(int)
        k = np.rint(X[:, a.dim - 1] / h).astype(int)
        return n, np.ravel_multi_index((i, j, k), shape)

    dm, um = mapper(damage.D), mapper(mom.W)

    def array(field, ind, components=1):
        n, idx = ind
        data = comm.gather((idx, field.x.array.reshape(-1, components)[:n].copy()), root=0)
        if comm.rank == 0:
            vals = np.full((int(np.prod(shape)), components), np.nan)
            for ids, v in data:
                vals[ids] = v
            assert np.isfinite(vals).all()
            return vals.reshape(shape + (() if components == 1 else (components,)))

    startforce = residual()
    assert startforce < 1.0e-8, startforce
    # Sample the independently computed initial Gauss-point drive.
    pts = mom.quad_points
    cells = np.arange(m.topology.index_map(a.dim).size_local, dtype=np.int32)
    if two:
        drive = fem.Expression(mom.ψplus, pts).eval(m, cells).reshape(-1)
    else:
        drive = mom._buffers[2][0].copy().reshape(-1)
    zz = fem.Expression(ufl.SpatialCoordinate(m)[a.dim - 1], pts).eval(m, cells).reshape(-1) * H
    ratio = (
        drive
        * ((E / (2 * (1 + nu))) * float(p.ucstar_float) ** 2)
        / (a.strength**2 * 1.0e6 / (2 * E))
    )
    gauss = comm.gather(np.column_stack((zz, ratio)), root=0)
    cfg = dict(
        vars(a),
        out=a.out.name,
        H=H,
        L=L,
        W=W,
        nx=nx,
        ny=ny,
        nz=nz,
        K_kPa_sqrt_m=K,
        nu=nu,
        E=E,
        ranks=comm.size,
        cells=nx * max(1, ny) * nz,
        ndofs=int(np.prod(shape)) * (a.dim + 1),
        start_force=startforce,
    )
    if comm.rank == 0:
        pairs = np.concatenate(gauss)
        bins = np.rint(2 * pairs[:, 0] / h - 0.5).astype(int)
        gp = np.vstack([np.bincount(bins, weights=v) / np.bincount(bins) for v in pairs.T]).T
        assert len(gp) == 2 * nz and (a.jitter or np.max(abs(gp[bins, 1] - pairs[:, 1])) < 1.0e-7)
        a.out.mkdir(parents=True)
        if a.jitter:
            np.savez_compressed(a.out / "gauss.npz", z=pairs[:, 0], psi_ratio=pairs[:, 1])
        np.savetxt(a.out / "initial.csv", gp, delimiter=",", header="z_m,psi_ratio", comments="")
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    t0 = time.perf_counter()
    log("ready", a.out.name, shape, "force", startforce, "setup_s", t0 - tic)
    history = []
    prev = np.inf
    rows = []
    for it in range(1, a.maxit + 1):
        if it > 1:
            mom.solve(
                assemble=it <= 4 or prev > 0.015 or it % 5 == 0 or it > 240, safeguard=it > 240
            )
        damage.solve()
        dd = maximum(abs(damage.d.x.array - damage.d_prev_it.x.array))
        force = residual()
        if not np.isfinite(force + dd):
            raise ArithmeticError
        vi = damage.solver.getFunctionNorm()
        mx = maximum(damage.d.x.array)
        if it == 1:
            first = array(damage.d, dm)
        if it <= 3 or it % 20 == 0:
            log("it", it, "dd", dd, "force", force, "dmax", mx, "s", time.perf_counter() - t0)
        rows.append((it, dd, force, vi, mx, time.perf_counter() - t0))
        if a.first_only or (it >= a.minit and dd <= a.tol and force <= a.ftol):
            break
        if not a.no_mix and it < 240:
            mix(damage, mom, history, dd, prev)
        prev = dd
    else:
        raise RuntimeError(("No equilibrium", rows[-1]))
    assert maximum(-damage.d.x.array) < 1.0e-10 and mx <= 1 + 1.0e-10
    final = array(damage.d, dm)
    u = array(mom.u, um, a.dim)
    if not a.first_only:
        sim.timestep()
    elapsed = comm.allreduce(time.perf_counter() - t0, op=MPI.MAX)
    peaks = comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, op=MPI.SUM)
    if comm.rank == 0:
        with open(a.out / "history.csv", "w") as f:
            w = csv.writer(f)
            w.writerow(["iteration", "max_dd", "force", "VI", "dmax", "elapsed_s"])
            w.writerows(rows)
        np.savez_compressed(
            a.out / "fields.npz",
            x=np.linspace(0, L, nx + 1),
            y=np.linspace(0, W, ny + 1),
            z=np.linspace(0, H, nz + 1),
            Z=Z,
            initial_damage=first,
            damage=final,
            u_mm=u * scale * 1000,
        )
        cfg.update(
            solve_s=elapsed,
            peak_sum_MiB=peaks,
            initial_max=float(first.max()),
            final_max=float(final.max()),
            iterations=it,
            force=force,
            dd=dd,
            vi=vi,
            minJ=None if two or a.first_only else mom.jmin,
        )
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        log(
            "done",
            a.out.name,
            "it",
            it,
            "s",
            elapsed,
            "base/top",
            *(
                np.round([v.min(), v.max()], 6)
                for v in (first[:, :, 0], first[:, :, -1], final[:, :, 0], final[:, :, -1])
            ),
            "rangeY",
            np.ptp(final, axis=1).max(),
        )


if __name__ == "__main__":
    main()
