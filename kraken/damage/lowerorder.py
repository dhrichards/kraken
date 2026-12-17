"""Second-order scalar phase-field models with first-degree continuous damage."""

import adios4dolfinx
from .base import Damage
import basix.ufl as bufl
import ufl
from dolfinx import fem, default_real_type, nls
from kraken.numerics import maths_functions as mf
from kraken.numerics import energy_splits as es
from kraken.numerics.maths_functions import ε
from kraken.numerics import solvers
from petsc4py import PETSc
from mpi4py import MPI
import numpy as np



class LowerOrder(Damage):
    """Store scalar damage, the accepted state and previous outer iterates."""

    def __init__(self, sim):
        super().__init__(sim)

        self.D = fem.functionspace(self.sim.msh, self.d_el)
        self.d = fem.Function(self.D, name="damage")
        self.w = self.d # for compatibility
        self.d_prev_time = fem.Function(self.D, name="damage_prev_time")
        self.w_prev_time = self.d_prev_time  # for compatibility

        self.d_prev_it = fem.Function(self.D, name="damage_prev_it")
        self.d_prev_it2 = fem.Function(self.D, name="damage_prev_it2")
        self.d_prev_it3 = fem.Function(self.D, name="damage_prev_it3")

        self.w_prev_it = self.d_prev_it
        self.w_prev_it2 = self.d_prev_it2
        self.w_prev_it3 = self.d_prev_it3


        

        self.bc_d = self.sim.bc_funcs[1](self.D)
        

    def solve(self):
        self.d_prev_it3.x.array[:] = self.d_prev_it2.x.array[:]
        self.d_prev_it2.x.array[:] = self.d_prev_it.x.array[:]
        self.d_prev_it.x.array[:] = self.d.x.array[:]
        self.solver.solve(None, self.d.x.petsc_vec)

        self.d.x.scatter_forward()
        
        assert self.solver.getConvergedReason() > 0, "Nonlinear solver did not converge"


   



class AT2(LowerOrder):
    """Second-order AT2 driven by a history of the thresholded positive energy."""
    def setup_weak_form(self):
        C3 = self.sim.params.C3; l = self.sim.params.lstar
        ν = self.sim.params.ν; ψcrit = self.sim.params.ψcritstar

        H = ufl.max_value(self.sim.momentum.ψplus - self.sim.params.ψcritstar, self.Hprev)
    

        v = ufl.TestFunction(self.D)

        
        self.F = (ufl.inner(self.d,v) + l**2*ufl.inner(ufl.grad(self.d), ufl.grad(v)) \
                - C3*l*2*(1-self.d)*H*v) * ufl.dx
        

        self.J = ufl.derivative(self.F,self.d,ufl.TrialFunction(self.D))


        self.problem = solvers.SNESProblem(self.F, self.d, bcs=self.bc_d)


class AT2Bounded(AT2):
    """Bound second-order AT2 damage between its accepted value and one.

    The drive is the non-negative part of the instantaneous difference
    between the positive energy and the critical energy.
    """


    keep_max_it = False

    def setup_weak_form(self):
        C3 = self.sim.params.C3
        l = self.sim.params.lstar
        dx = self.sim.momentum.dx

        H = ufl.max_value(
            self.sim.momentum.ψplus - self.sim.params.ψcritstar, 0.0
        )

        v = ufl.TestFunction(self.D)

        self.F = (
            self.d*v
            + l**2*ufl.inner(ufl.grad(self.d), ufl.grad(v))
            - 2*C3*l*(1-self.d)*H*v
        ) * dx

        self.J = ufl.derivative(
            self.F, self.d, ufl.TrialFunction(self.D)
        )
        self.problem = solvers.SNESProblem(
            self.F, self.d, bcs=self.bc_d
        )


    def __init__(self, sim):
        super().__init__(sim)
        self.previous_bound_tol = 1.e-3
        self.lower_bound = fem.Function(self.D, name="damage_lower_bound")
        self.upper_bound = fem.Function(self.D, name="damage_upper_bound")
        self.upper_bound.x.array[:] = 1.

    def update_bounds(self):
        previous = self.d_prev_time.x.array
        comm = self.sim.msh.comm
        if comm.allreduce(bool(np.any(~np.isfinite(previous))), op=MPI.LOR):
            raise RuntimeError("Previous damage contains non-finite values; invalid VI bounds")
        violation = comm.allreduce(
            float(np.max(np.maximum(-previous, previous-1.), initial=0.)), op=MPI.MAX)
        if violation > self.previous_bound_tol:
            raise RuntimeError(
                f"Previous damage is outside [0, 1]; invalid VI bounds: "
                f"maximum violation {violation:.6e}, "
                f"repair tolerance {self.previous_bound_tol:.6e}")
        self.lower_bound.x.array[:] = np.clip(previous, 0., 1.)
        self.lower_bound.x.scatter_forward()
        self.upper_bound.x.scatter_forward()

    def setup_solver(self):
        self.solver = PETSc.SNES().create(self.sim.msh.comm)
        self._F = fem.petsc.create_vector(fem.form(self.F))
        self._J = fem.petsc.create_matrix(fem.form(self.J))
        self._bounded_x = self.d.x.petsc_vec.duplicate()
        self.solver.setFunction(self.problem.F, self._F)
        self.solver.setJacobian(self.problem.J, self._J, P=None)
        self.update_bounds()
        self.solver.setType("vinewtonrsls")
        self.solver.setVariableBounds(self.lower_bound.x.petsc_vec,
                                      self.upper_bound.x.petsc_vec)
        self.solver.setTolerances(rtol=1.e-9, atol=1.e-9, stol=0., max_it=100)
        ksp = self.solver.getKSP()
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        prefix = "kraken_lowerorder_bounded_damage_"
        self.solver.setOptionsPrefix(prefix)
        options = PETSc.Options(prefix)
        key = "snes_linesearch_type"
        use_default = not options.hasName(key)
        if use_default:
            options[key] = "basic"
        try:
            self.solver.setFromOptions()
        finally:
            if use_default:
                del options[key]

    def solve(self):
        self.d_prev_it3.x.array[:] = self.d_prev_it2.x.array[:]
        self.d_prev_it2.x.array[:] = self.d_prev_it.x.array[:]
        self.d_prev_it.x.array[:] = self.d.x.array[:]
        self.update_bounds()
        try:
            self.d.x.petsc_vec.copy(self._bounded_x)
            self.solver.solve(None, self._bounded_x)
            self._bounded_x.copy(self.d.x.petsc_vec)
            self.d.x.scatter_forward()
            self._check_bounded_result(slice(None), keep_max_it=self.keep_max_it)
        except Exception:
            self.d.x.array[:] = self.d_prev_it.x.array[:]
            self.d.x.scatter_forward()
            raise

    def timestep(self):
        self.d_prev_time.x.array[:] = self.d.x.array[:]
        self.d_prev_time.x.scatter_forward()

    def read_checkpoint(self, filename, t=0):
        super().read_checkpoint(filename, t)
        self.d_prev_time.x.array[:] = self.d.x.array[:]
        self.d_prev_time.x.scatter_forward()

    def update_bcs(self, new_bcs):
        self.bc_d = list(new_bcs(self.D))
        self.setup()


class AT1(AT2Bounded):
    """Second-order AT1 with irreversible scalar damage and a PETSc variational inequality.

    The crack density is 3/8 times the sum of d/ℓ and ℓ times the squared
    damage gradient. The instantaneous positive energy drives fracture.
    Supply toughness and regularisation length explicitly. For a seed,
    initialise `d` and call the damage object's `timestep` to set its lower
    bound. Free surfaces have zero normal damage gradient.
    """

    keep_max_it = True

    def setup_weak_form(self):
        C3, l = self.sim.params.C3, self.sim.params.lstar
        dx = self.sim.dx
        self.total_energy = (
            (1/C3)*es.crack_density_function(self.d, l, lambda d: d, 8./3.)
            + self.g*self.sim.momentum.ψplus
        ) * dx
        # Differentiate the energy directly; spatial coefficients stay inside.
        self.F = ufl.derivative(
            self.total_energy, self.d, ufl.TestFunction(self.D))
        self.J = ufl.derivative(self.F, self.d, ufl.TrialFunction(self.D))
        self.problem = solvers.SNESProblem(self.F, self.d, bcs=self.bc_d)
