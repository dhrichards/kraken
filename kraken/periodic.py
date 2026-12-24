"""Affine-periodic constraints for ordinary 2D shelf stepping on one rank."""

from functools import partial

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from petsc4py import PETSc

from .damage.higherorder import AT1Bounded
from .momentum import TensorQuadrature


def _near(x, value):
    return np.isclose(x, value, atol=1e-10, rtol=0.0)


def _ends(x):
    """Pair material nodes once, before the two end profiles can warp."""

    def ordered(side):
        ids = np.flatnonzero(_near(x[:, 0], side))
        return ids[np.argsort(x[ids, 1])]

    left, right = ordered(x[:, 0].min()), ordered(x[:, 0].max())
    if (
        len(left) != len(right)
        or len(left) < 2
        or not _near(x[left, 1], x[right, 1]).all()
        or np.any(np.diff(x[left, 1]) <= 1e-10)
    ):
        raise ValueError("Periodic end nodes must match one-to-one in height")
    return left, right


def _physical_surfaces(domain):
    """Tag only top and bottom for exterior pressure, in the original geometry."""
    x = domain.geometry.x
    a, b = x[:, 0].min(), x[:, 0].max()
    if b - a <= 1e-10 or not _near(x[:, 1].min(), 0.0) or not _near(x[:, 1].max(), 1.0):
        raise ValueError("Expected a flat shelf with base z=0 and surface z=1")

    def face(axis, value):
        return mesh.locate_entities_boundary(domain, 1, lambda x: _near(x[axis], value))

    physical = np.concatenate((face(1, 0.0), face(1, 1.0)))
    ends = np.concatenate((face(0, a), face(0, b)))
    exterior = np.sort(mesh.exterior_facet_indices(domain.topology))
    if not np.array_equal(np.sort(np.concatenate((physical, ends))), exterior):
        raise ValueError("Periodic shelves require a rectangular initial boundary")
    tags = mesh.meshtags(
        domain, 1, exterior, np.isin(exterior, physical).astype(np.int32)
    )
    return ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)


class _Reduction:
    """Solve for y with x = P y + b on the moving mesh.

    The reduced residual P^T F adds the reactions of each pair, giving
    equal and opposite tractions. Its Jacobian is P^T J P. Only b changes
    as the shelf stretches, so the sparse prolongation P is reusable.
    """

    def __init__(self, problem, left, right, fixed):
        if problem.bcs:
            raise ValueError(
                "Additional Dirichlet data conflict with the periodic reduction"
            )
        self.problem = problem
        self.full = problem.u.x.petsc_vec.duplicate()
        n = self.full.getLocalSize()
        active = np.ones(n, dtype=bool)
        active[fixed] = False
        active[right] = False
        self.keep = np.flatnonzero(active)
        m = len(self.keep)

        # One entry for each free or tied row. A row tied to a fixed
        # master (the gauge or a corner Laplacian) is also zero.
        column = np.full(n, -1, dtype=PETSc.IntType)
        column[self.keep] = np.arange(m)
        column[right] = column[left]
        free = column >= 0
        indptr = np.r_[0, free.cumsum()].astype(PETSc.IntType)
        self.P = PETSc.Mat().createAIJ(
            size=(n, m),
            csr=(indptr, column[free], np.ones(free.sum())),
            comm=problem.u.function_space.mesh.comm,
        )
        self.P.assemble()
        self.y = self.P.createVecRight()
        self.residual = self.y.duplicate()
        self.full_residual = fem.petsc.create_vector(problem.L)
        self.full_J = fem.petsc.create_matrix(problem.a)
        # Preserve the sparsity pattern even when a coefficient initially vanishes.
        self.full_J.setOption(PETSc.Mat.Option.IGNORE_ZERO_ENTRIES, False)
        fem.petsc.assemble_matrix(self.full_J, problem.a)
        self.full_J.assemble()
        self.J = self.full_J.PtAP(self.P)
        self.shift = np.empty(0, dtype=np.int32)
        self.jump = 0.0

    def solver(self):
        snes = PETSc.SNES().create(self.P.comm)
        snes.setFunction(self._residual, self.residual)
        snes.setJacobian(self._jacobian, self.J)
        return snes

    def _expand(self, y):
        self.P.mult(y, self.full)
        self.full.array[self.shift] += self.jump

    def _residual(self, snes, y, f):
        self._expand(y)
        self.problem.F(snes, self.full, self.full_residual)
        self.P.multTranspose(self.full_residual, f)

    def _jacobian(self, snes, y, J, B):
        self._expand(y)
        self.problem.J(snes, self.full, self.full_J, self.full_J)
        self.full_J.PtAP(self.P, result=J)

    def solve(self, snes):
        self.y.array[:] = self.full.array_r[self.keep]
        snes.solve(None, self.y)
        self._expand(self.y)


class _ShelfMomentum(TensorQuadrature):
    periodic = True

    def __init__(self, sim, *, strain_rate, surfaces):
        super().__init__(sim, inertia=False, wet=True)
        self.default_implicit_creep = True
        self.creep_newton_weight.value = 1.0
        self.strain_rate = fem.Constant(sim.msh, float(strain_rate))
        self.ocean_ds = surfaces
        self._geometry_ends = _ends(self.x0)
        self._ends = _ends(self.W.tabulate_dof_coordinates())

    @property
    def period(self):
        """Current horizontal period divided by the reference thickness."""
        left, right = self._geometry_ends
        x = self.sim.msh.geometry.x
        return float(np.mean(x[right, 0] - x[left, 0]))

    def setup_solver(self):
        # setup_solver also runs after a rejected step. Always use material IDs.
        left, right = self._ends
        pin = 2 * left[len(left) // 2]

        def dofs(ids):
            return (2 * ids[:, None] + np.arange(2)).ravel()

        self._system = _Reduction(self.problem, dofs(left), dofs(right), [pin])
        self._system.shift = 2 * right
        self._snes_x = self._system.full
        self.solver = self._system.solver()
        self.solver.setType("newtonls")
        self.solver.setTolerances(rtol=1e-12, atol=self.force_tolerance, max_it=35)
        ksp = self.solver.getKSP()
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")

    def _solve_increment(self):
        p = self.sim.params
        strain = float(self.strain_rate.value) * float(p.dt.value)
        if not np.isfinite(strain) or strain <= -1.0:
            raise ValueError("Expected a finite strain increment greater than -1")
        self._system.jump = strain * self.period / p.ucstar_float
        self._system.solve(self.solver)

    def finish_stagger(self):
        """Equilibrate against the final damage before committing stress."""
        self.solve()
        return self.solver.getConvergedReason() > 0


class _ShelfDamage(AT1Bounded):
    def set_damage_bcs(self, new_bcs):
        # The mixed Laplacian vanishes on the two physical surfaces only.
        self.bc_d = list(new_bcs(self.W.sub(0)))

    def setup_solver(self):
        left, right = _ends(self.D.tabulate_dof_coordinates())
        self._left, self._right = self.d_to_W[left], self.d_to_W[right]
        space, aux = self.W.sub(1).collapse()
        aux = np.asarray(aux)
        x = space.tabulate_dof_coordinates()
        a, b = _ends(x)
        fixed = aux[_near(x[:, 1], 0.0) | _near(x[:, 1], 1.0)]
        self._system = _Reduction(
            self.problem, np.r_[self._left, aux[a]], np.r_[self._right, aux[b]], fixed
        )
        self._bounded_x = self._system.full
        self.solver = self._system.solver()
        self._lo = self._system.y.duplicate()
        self._hi = self._system.y.duplicate()
        self.update_bounds()
        self._configure_vi(self._lo, self._hi)

    def update_bounds(self):
        super().update_bounds()
        # A seed on either face must survive the identification of the pair.
        lower = self.lower_bound.x.array
        lower[self._left] = np.maximum(lower[self._left], lower[self._right])
        self._lo.array[:] = lower[self._system.keep]
        self._hi.array[:] = self.upper_bound.x.array[self._system.keep]

    def _solve_bounded(self):
        self._system.solve(self.solver)


def setup_shelf(sim, strain_rate, initial_stress_fraction):
    """Build the pair of solvers used by Simulation.setup_periodic_shelf."""
    if sim.msh.comm.size != 1 or MPI.COMM_WORLD.size != 1:
        raise ValueError("Periodic shelves require a single MPI rank")
    if sim.msh.geometry.dim != 2 or sim.msh.topology.dim != 2 or sim.basal_friction:
        raise ValueError(
            "Periodic shelves require a floating 2D section without basal friction"
        )
    if not np.isfinite(float(strain_rate)) or not np.isfinite(
        float(initial_stress_fraction)
    ):
        raise ValueError("Rate and initial stress fraction must be finite")
    _ends(sim.msh.geometry.x)
    surfaces = _physical_surfaces(sim.msh)
    sim.setup(
        partial(_ShelfMomentum, strain_rate=strain_rate, surfaces=surfaces),
        _ShelfDamage,
    )
    sim.momentum.initial_infinite_shelf(stress_fraction=float(initial_stress_fraction))
