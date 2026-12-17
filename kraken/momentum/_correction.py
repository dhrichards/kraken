"""PETSc displacement corrections for the staggered TensorQuadrature solver."""

from dolfinx import fem
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc


class Correction:
    """Assemble a symmetric mechanics correction and monitor the free residual."""
    def _setup_correction(self):
        self._rhs, self._a = fem.form(-self.F), fem.form(self.J)
        self.b, self.A = petsc.create_vector(self._rhs), petsc.create_matrix(self._a)
        self.correction = fem.Function(self.W)
        self.nlinear = self.nsetup = self.age = self.nmatrix = 0

    def _setup_ksp(self):
        k = self.solver = PETSc.KSP().create(self.sim.msh.comm)
        k.setOperators(self.A)
        k.setOptionsPrefix("rift_u_")
        self._configure_linear(k, self.A)
        k.setFromOptions()

    def _configure_linear(self, k, A, symmetric=True):
        # The exact SNES Jacobian includes spin and follower loads.
        # The staggered approximation retains a symmetric stiffness.
        dim = self.sim.msh.geometry.dim
        pc = k.getPC()
        if self.direct:
            k.setType("preonly")
            pc.setType("lu")
            pc.setFactorSolverType("mumps")
        else:
            k.setType("cg" if symmetric else "gmres")
            k.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            k.setTolerances(rtol=1.0e-7, atol=1.0e-13, max_it=180)
            pc.setType("gamg")
            A.setBlockSize(dim)
            # Rigid translations and rotations in the physical dimension.
            coords = A.createVecRight()
            n = coords.local_size // dim
            X = self.W.tabulate_dof_coordinates()[:n, :dim].copy()
            X -= self.sim.msh.comm.allreduce(X.sum(axis=0), op=MPI.SUM) / (coords.size // dim)
            coords.array[:] = X.ravel()
            self._rigid = PETSc.NullSpace().createRigidBody(coords)
            A.setNearNullSpace(self._rigid)
            coords.destroy()

    def residual(self, tangent=False):
        self.refresh(tangent)
        with self.b.localForm() as b:
            b.set(0.0)
        petsc.assemble_vector(self.b, self._rhs)
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        # Inhomogeneous data are set on u before assembly. Corrections vanish there.
        petsc.set_bc(self.b, self.bc_e, x0=self.w.x.petsc_vec)
        return self.b.norm()

    def _correct(self, assemble=True, safeguard=False):
        petsc.set_bc(self.w.x.petsc_vec, self.bc_e)
        self.w.x.scatter_forward()
        assemble = assemble or self.nmatrix == 0
        self.pre_norm = self.residual(tangent=assemble)
        if assemble:
            self.A.zeroEntries()
            petsc.assemble_matrix(self.A, self._a, bcs=self.bc_e)
            self.A.assemble()
            self.nmatrix += 1
        k = self.solver
        reuse = self.age > 0 and (not assemble or (not self.direct and self.age < self.rebuild))
        for attempt in range(2):
            k.getPC().setReusePreconditioner(reuse)
            if not reuse:
                self.nsetup += 1
                self.age = 0
            k.solve(self.b, self.correction.x.petsc_vec)
            self.nlinear += k.getIterationNumber()
            if k.getConvergedReason() > 0:
                break
            if not reuse:
                raise RuntimeError(f"Elastic KSP failed {k.getConvergedReason()}")
            reuse = False
        self.age = self.age + 1 if k.getIterationNumber() < 65 else self.rebuild
        step = self.correction.x.petsc_vec
        slope = self.b.dot(step) if safeguard else 0.0
        self.w.x.array[:] += self.correction.x.array
        self.w.x.scatter_forward()
        if safeguard and slope > 0.0:
            # At fixed damage the potential is convex along a Newton step.
            # Bisect its directional derivative when changing active branch
            # would take the full correction far beyond the minimum.
            lo, hi, alpha = 0.0, 1.0, 1.0
            for _ in range(20):
                self.residual()
                value = self.b.dot(step)
                if abs(value) <= 0.4 * slope or (alpha == 1.0 and value >= 0.0):
                    break
                if value < 0.0:
                    hi = alpha
                else:
                    lo = alpha
                new = 0.5 * (lo + hi)
                self.w.x.array[:] += (new - alpha) * self.correction.x.array
                self.w.x.scatter_forward()
                alpha = new
            else:
                raise RuntimeError("Elastic step length search failed")
        else:
            self.refresh()
        self.w_prev_it.x.array[:] = self.w.x.array
