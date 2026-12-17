"""Shared damage fields, solver checks and checkpoint handling."""

from kraken.numerics import energy_splits as es
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
import dolfinx
from petsc4py import PETSc
from mpi4py import MPI
import ufl
import basix.ufl as bufl
import adios4dolfinx
import numpy as np

class Damage:
    """Common interface for phase-field damage.

    The scalar and mixed formulations expose `d` for use in forms and `w`
    for the full solution vector. History-driven AT2 updates `Hprev` on
    acceptance. Bounded AT1 uses accepted damage as its lower bound.
    """
    def __init__(self, sim):
        self.sim = sim

        self.d_el = bufl.element("CG", self.sim.msh.basix_cell(), 1)

        # self.H_space = fem.functionspace(self.sim.msh, ("DG", self.sim.order-1))

        self.H_el = bufl.quadrature_element(
            self.sim.msh.basix_cell(),
            value_shape=(),
            scheme=self.sim.quad_scheme,
            degree=self.sim.quad_degree,
        )
        self.H_space = fem.functionspace(self.sim.msh, self.H_el)

        
        self.Hprev = fem.Function(self.H_space, name="history")
        self.Hupdated = fem.Function(self.H_space, name="updated history")


    def _check_bounded_result(self, damage_indices, *, keep_max_it):
        """Use the calving solver's VI policy for scalar and mixed AT1."""
        reason = self.solver.getConvergedReason()
        if reason > 0:
            return
        residual = self.solver.getFunctionNorm()
        message = (
            f"Bounded damage solve: SNES reason {reason}, "
            f"iterations {self.solver.getIterationNumber()}, VI residual {residual:.6e}"
        )
        if not keep_max_it or reason != PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT:
            raise RuntimeError(message)
        # An exhausted VI can supply the next outer iterate only when the
        # residual and the entire field are finite and damage obeys its bounds.
        comm = self.sim.msh.comm
        finite = np.isfinite(residual) and np.isfinite(self.w.x.array).all()
        if not comm.allreduce(bool(finite), op=MPI.LAND):
            raise RuntimeError(message + "; non-finite iterate or residual")
        d = self.w.x.array[damage_indices]
        lower = self.lower_bound.x.array[damage_indices]
        upper = self.upper_bound.x.array[damage_indices]
        local = np.max(np.maximum(lower - d, d - upper), initial=0.)
        violation = comm.allreduce(float(local), op=MPI.MAX)
        if violation > 1.e-9:
            raise RuntimeError(message + f"; bound violation {violation:.6e}")
        if comm.rank == 0:
            print("WARNING: " + message +
                  "; continuing with the last bounded iterate (not converged).",
                  flush=True)

    def setup(self):
        self.setup_weak_form()
        self.setup_solver()
        # self.setup_history()

    @property
    def g(self):
        """Quadratic degradation with a residual stiffness given by `params.ge_tol`."""
        return es.degradation(self.d,self.sim.params.ge_tol)


    def setup_weak_form(self):
        raise NotImplementedError("This method should be implemented in subclasses.")
    
    def setup_solver(self):
        '''Set up the nonlinear solver for the damage problem.'''

        self.solver = PETSc.SNES().create(MPI.COMM_WORLD)
        # self.solver.setFunction(self.problem.F,dolfinx.fem.petsc.create_vector(fem.extract_function_spaces(fem.form(self.F))))
        self.solver.setFunction(self.problem.F, dolfinx.fem.petsc.create_vector(fem.form(self.F)))
        self.solver.setJacobian(self.problem.J, dolfinx.fem.petsc.create_matrix(fem.form(self.J)),P=None)
        
        self.solver.setType("newtonls")
        
        self.solver.setTolerances(rtol=1.0e-9, max_it=50)
        self.solver.getKSP().setType("preonly")
        self.solver.getKSP().setTolerances(rtol=1.0e-9)
        self.solver.getKSP().getPC().setType("lu")


    def interpolate_from_parent(self, parent):
        '''Interpolate history from parent simulation'''
        self.Hprev.interpolate(parent.damage.Hprev, cells0=self.sim.parent_cells, cells1=self.sim.cells)
        




    
    def timestep(self):
        """Update the running maximum of the thresholded drive for history-based AT2."""
        self.H_func = ufl.max_value(self.sim.momentum.ψplus - self.sim.params.ψcritstar, self.Hprev)
        self.Hupdated.interpolate(
            fem.Expression(
                self.H_func,
                self.sim.momentum.quad_points,
                # self.H_space.element.interpolation_points()
            )
        )
        self.Hupdated.x.scatter_forward()
        self.Hprev.x.array[:] = self.Hupdated.x.array
        # self.Hprev.x.scatter_forward()

    def write_checkpoint(self, filename, t=0):
        adios4dolfinx.write_function(filename, self.w, name = "w_damage",time = t)
        adios4dolfinx.write_function(filename, self.Hprev, name = "Hprev_damage", time = t)
        adios4dolfinx.write_function(filename, self.w_prev_it, name = "w_prev_it_damage", time = t)
        adios4dolfinx.write_function(filename, self.w_prev_it2, name = "w_prev_it2_damage", time = t)

    def read_checkpoint(self, filename, t=0):
        adios4dolfinx.read_function(filename, self.w, name = "w_damage", time = t)
        adios4dolfinx.read_function(filename, self.Hprev, name = "Hprev_damage", time = t)
        adios4dolfinx.read_function(filename, self.w_prev_it, name = "w_prev_it_damage", time = t)
        adios4dolfinx.read_function(filename, self.w_prev_it2, name = "w_prev_it2_damage", time = t)



        # H = self.history_problem.solve()
        # self.Hprev.x.array[:] = H.x.array[:]
        





