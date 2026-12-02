import numpy as np
import ufl
from dolfinx import fem

from .tensorquadrature import Tensor


class TensorExactBranches(Tensor):
    """Try an analytic creep increment and certify it against the local residual.

    For the standard no-tension split, the intact deviatoric stress law
    applies at g=1 and wherever the positive stress vanishes. On either
    branch, Q = 2*dt*f*dev(e_trial - Q). For fixed fluidity the update is
    linear. For fully implicit cubic creep the elastic deviator is a scalar
    multiple of the trial deviator. Other stress splits can reuse the same
    candidate: the current material law determines which cells can accept it.
    """

    def setup_momentum(self):
        super().setup_momentum()
        self._linear_creep = self.sim.params.n.value == 1.0
        f = 1.0 if self._linear_creep else self.fluidity_prev_it
        dt = self.sim.params.dtstar
        a = 2.0 * dt * f
        self._branch_candidate = self._candidate_expression(a / (1.0 + a), ufl.ge(a, 0.0))
        self._implicit_candidate = None
        if self.sim.params.n.value == 3.0:
            # If dev(e) = t*D with D = dev(e_trial), the backward-Euler
            # equation is t+c*t**3=1. This positive root avoids subtracting
            # similar cube roots and is well-defined at zero trial stress.
            D = ufl.dev(self.ε_trial)
            c = 4.0 * dt * ufl.inner(D, D)
            b = (27.0 / 4.0) * c
            u = (ufl.sqrt(1.0 + b) + ufl.sqrt(b)) ** (2.0 / 3.0)
            t = 3.0 / (1.0 + u + 1.0 / u)
            self._implicit_candidate = self._candidate_expression(c * t**3, ufl.ge(c, 0.0))

    def _candidate_expression(self, scale, valid):
        increment = scale * ufl.dev(self.ε_trial)
        q = ufl.as_vector((increment[0, 0], increment[2, 2], increment[0, 2]))

        residual = ufl.replace(self.r_local, {self.dq: q})
        residual_sq = ufl.conditional(valid, ufl.inner(residual, residual), -1.0)
        expression = ufl.as_vector((q[0], q[1], q[2], residual_sq))
        return fem.Expression(expression, self.quad_points)

    def update_constitutive_state(self):
        if self._linear_creep or self.creep_newton_weight.value == 0.0:
            expression = self._branch_candidate
        elif self.creep_newton_weight.value == 1.0 and self._implicit_candidate is not None:
            expression = self._implicit_candidate
        else:
            return super().update_constitutive_state()

        cells = self._local_cells
        nqp = len(self.quad_points)
        blocks = self._q_blocks.reshape(len(cells), nqp)
        q_values = self.dq.x.array.reshape(-1, 3)
        exact_cells = np.zeros(len(cells), dtype=bool)
        if len(cells):
            candidate = expression.eval(self.sim.msh, cells).reshape(-1, nqp, 4)
            # The original Newton tolerance is atol + rtol*|r(0)|, so the
            # absolute test alone is sufficient and avoids evaluating r(0).
            residual_sq = candidate[:, :, 3]
            eligible = ((residual_sq >= 0.0) & (residual_sq <= self.local_atol**2)
                        & np.isfinite(candidate).all(axis=2))
            exact_cells = np.all(eligible, axis=1)
            exact_blocks = blocks[exact_cells]
            previous = q_values[exact_blocks].copy()
            q_values[exact_blocks] = candidate[exact_cells, :, :3]
        # The parent solver handles mixed cells, collective failure and the
        # final ghost update, including on ranks with zero unresolved cells.
        try:
            self._update_constitutive_cells(cells[~exact_cells], blocks[~exact_cells].ravel())
        except RuntimeError:
            if len(cells):
                q_values[exact_blocks] = previous
            self.dq.x.scatter_forward()
            raise
