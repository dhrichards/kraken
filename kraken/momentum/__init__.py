"""Momentum solvers for the coupled simulation.

TensorQuadrature is the compiled moving-mesh solver for plane strain
and full 3D. TensorUFL names the plane-strain reference implementation.
Use elastic.Elasticity for a static adjustment.
"""

from . import base, elastic, tensor, tensorquadrature
from .quadrature import TensorQuadrature
from .tensorquadrature import Tensor as TensorUFL
from . import tensorquadrature_multirate
