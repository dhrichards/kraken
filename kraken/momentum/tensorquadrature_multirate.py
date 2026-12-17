"""Legacy import of TensorMultirate as an alias of TensorQuadrature.

Use `Simulation.enable_multirate` to select adaptive time integration.
"""

from .quadrature import TensorQuadrature

TensorMultirate = TensorQuadrature
