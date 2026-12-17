# Choose a model

A `kraken.base.Simulation` holds the mesh, parameters, momentum solver
and damage model. Choose the spatial discretisation first and the time
integrator separately.

| Task | Momentum solver | Damage model in the tutorial | How to advance |
| --- | --- | --- | --- |
| [Elastic iceberg](../tutorials/1_elastic_iceberg.py) | `kr.momentum.elastic.Elasticity` | `kr.damage.higherorder.AT1Bounded` | One static `fixed_point()` solve |
| [Thin-edge calving](../tutorials/iceshelf_calving.py) | `kr.momentum.TensorQuadrature` | `kr.damage.higherorder.AT1Bounded` | `advance_multirate()` or ordinary steps |
| [Viscoelastic rift](../tutorials/rift3d.py) | `kr.momentum.TensorQuadrature` with `total=True` | `kr.damage.lowerorder.AT1` | Prescribed openings with `fixed_point()` and `timestep()` |

Calling `sim.setup()` with no arguments selects the plane-strain
`TensorUFL` reference solver, `higherorder.AT2` and empty boundary lists.
Pass the solver classes explicitly to reproduce a tutorial.

## A small plane-strain example

This example creates a 40 m long, 20 m thick floating section to check
the API. The mesh spans two thicknesses horizontally. Fix horizontal
motion at the left and leave vertical displacement free. The initial
stress comes from the infinite-shelf solution.

```python
import numpy as np
from dolfinx import mesh
from mpi4py import MPI

import kraken as kr


def left_support(V):
    return [kr.boundaryconditions.get_zero_bc(
        V.sub(0), lambda x: np.isclose(x[0], 0.0)
    )]


def make_model(msh):
    sim = kr.base.Simulation(msh)
    sim.order, sim.quad_degree = 1, 2
    p = sim.params
    p.H.value = 20.0
    p.l.value = 5.0
    p.Kic.value = 350e3
    p.dt.value = 0.01 * p.τ_float
    sim.setup(kr.momentum.TensorQuadrature, kr.damage.lowerorder.AT1,
              [left_support, lambda V: []])
    return sim


msh = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [2.0, 1.0]], [16, 8])
sim = make_model(msh)
sim.momentum.initial_infinite_shelf()
```

Continue with **one** of the [stepping examples](base.md). To revisit
an accepted solution later, use the same `make_model` function on the
[restored mesh](plotting.md#restart-from-a-checkpoint).

## What to set before setup

1. Create the [mesh](meshes.md) in units of $H$. Set `sim.order` and
   `sim.quad_degree` separately. Changing one does not change the other.
2. Set the [parameters](parameters.md) in physical units. Calculate the
   timestep in seconds after setting the material scales.
3. Pass two [boundary callbacks](boundaryconditions.md) to `setup`.
   The first operates on displacement and the second on damage.
4. Initialise stress and any seed damage, or load a checkpoint.
   Repeating `setup` creates new solver objects and clears adaptive history.

For the numerical choices, see [momentum](momentum.md), [damage](damage.md)
and the [tensor and integration conventions](numerics.md).
