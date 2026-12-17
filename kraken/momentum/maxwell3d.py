"""Quasistatic 3D Maxwell–Glen momentum on a fixed reference mesh."""

import numpy as np
from dolfinx import fem

from ..numerics.maths_functions import viscous_strain
from .elastic3d import Elasticity3D


class Maxwell3D(Elasticity3D):
    """Small strain, fully implicit n=3 creep driven by degraded stress.

    Set params.dt in seconds before each step. Re-evaluating a trial (u,d)
    never advances the viscous history. Call residual at the converged pair
    before committing via sim.timestep(). A zero dt gives the elastic limit.
    """

    def __init__(self, sim):
        from ._elastic3d import maxwell

        super().__init__(sim)
        self.u.name = "displacement adjustment"
        self.kernel = maxwell
        self.update = self._integrate

    def setup_momentum(self):
        # Capture initial strain plus sym grad u in the compiled predictor.
        super().setup_momentum()
        self.history = np.zeros_like(self._buffers[0][0])
        self.increment = np.zeros_like(self.history)
        self._pending = False
        self.q = fem.Function(self._s.function_space, name="viscous engineering strain")
        self.ε_e = self.ε_e - viscous_strain(self.q)

    def _integrate(self, data, s, D, h, nu):
        p = self.sim.params
        if float(p.n.value) != 3.0 or not float(p.A0.value) > 0:
            raise ValueError("Maxwell3D requires positive A0 and n=3")
        data[:, :6] -= self.history
        self.kernel(data, s, D, h, self.increment, nu, float(p.dt.value) / float(p.τ_float))
        self._pending = True
        self.sync_q()

    def sync_q(self):
        ids = self._buffers[0][1]
        view = self.q.x.array.reshape(-1, 6)
        view[slice(len(self.history)) if ids is None else ids] = (
            self.history + self.increment if self._pending else self.history
        )

    def timestep(self):
        super().timestep()
        if self._pending:
            self.history += self.increment
            self._pending = False
            self.q.x.scatter_forward()

    def revert(self):
        super().revert()
        self._pending = False
        self.sync_q()
        self.q.x.scatter_forward()

    def write_checkpoint(self, filename, t=0):
        raise NotImplementedError("Use the viscorift3d driver to save the complete creep state")

    def read_checkpoint(self, filename, t=0):
        raise NotImplementedError("Use the viscorift3d driver for restarts with creep history")
