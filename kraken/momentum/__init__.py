from . import base, elastic, tensor, tensorquadrature, tensorlinearised, elasticlinearised
from .quadrature import TensorQuadrature
from .tensorquadrature import Tensor as TensorUFL
from . import tensorquadrature_multirate
from . import elastic3d, maxwell3d, updated3d

# Defer the optional JAX dependency until its adapter is requested.
def __getattr__(name):
    if name == "tensorjax":
        from importlib import import_module
        return import_module(".tensorjax", __name__)
    raise AttributeError(name)
