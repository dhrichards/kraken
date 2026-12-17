"""Compatibility adapter for the original total-displacement rift scripts."""

from ..numerics.maths_functions import viscous_strain as tensor
from .quadrature import TensorQuadrature
from .tensorquadrature import rotate

__all__ = ["UpdatedMaxwell3D", "rotate", "tensor"]


class UpdatedMaxwell3D(TensorQuadrature):
    """Preserve material-coordinate supports and the original dry default."""

    def __init__(self, sim, *, jaumann=True):
        if sim.msh.geometry.dim != 3:
            raise ValueError("UpdatedMaxwell3D needs a 3D mesh")
        super().__init__(
            sim, total=True, jaumann=jaumann, wet=getattr(sim, "rift_wet", False), inertia=False
        )
