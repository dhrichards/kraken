"""Scalar and mixed phase-field formulations for fracture in ice."""

from importlib.util import find_spec

from . import base, lowerorder, higherorder, hageman

if find_spec(f"{__name__}.omega") is not None:
    from . import omega
