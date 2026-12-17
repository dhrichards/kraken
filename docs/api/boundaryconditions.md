# Boundary conditions

`sim.setup(momentum, damage, [u_bc, d_bc])` calls each function with
a function space. Return a list of DOLFINx Dirichlet conditions. An empty
list means that the callback imposes no Dirichlet data. The solver still
assembles its natural loads and any auxiliary boundary conditions.

## Displacement

For `Elasticity`, `TensorUFL` and `TensorQuadrature` the first callback
receives the vector displacement space. The following condition fixes
horizontal motion at the initial left face.

```python
import numpy as np
from kraken import boundaryconditions as bc


def u_bc(V):
    return [bc.get_zero_bc(V.sub(0), lambda x: np.isclose(x[0], 0.0))]
```

The vertical component is `V.sub(1)` in a vertical section and `V.sub(2)`
in 3D. Coordinates passed to markers have shape `(3, n)`, including
the unused third row for a 2D mesh. A facet is selected when all its
vertices satisfy the marker.

For `TensorQuadrature`, divide prescribed displacement in metres by
$H$ times `p.ucstar_float`. For a symmetric opening apply half the
relative displacement on each side with opposite signs. With
`total=True`, repeating a value holds a material point in place.
With incremental data, a hold requires zero additional displacement.
See the [3D loading schedule](../tutorials/rift3d.py#prescribe-the-opening)
for mutable `fem.Constant` values attached to the original faces.

## Damage

For scalar AT1 the callback receives the scalar space. For mixed AT1
it receives the damage subspace, so the callback can use the same
pattern. To suppress damage in cells outside the shelf's refinement
region, use the `fracture_region` function from
[thin-edge calving](../tutorials/iceshelf_calving.py).

```python
def d_bc(V):
    return [bc.internal_bc(V, lambda x: ~fracture_region(x), 0.0)]
```

`internal_bc` defaults to whole cells. Degrees of freedom shared with
a constrained cell are constrained too. To initialise an irreversible
crack that may grow, set and accept a [damage seed](damage.md#initialise-and-inspect-damage)
before solving.

## Facet tags

`marked_ds` assigns tags starting at one, in the order supplied. Provide
disjoint markers. For ordinary viscoelastic stepping,
`sim.use_basal_friction(bottom, ocean)` uses tag 1 for linear drag and
tag 2 for ocean traction. Set `p.β.value` before setup. The separate
`sim.ds_bottom` measure used by the stopping criterion is tagged when
the simulation is created.

## Reference

::: kraken.boundaryconditions
    options:
      show_root_heading: false
      members: [get_zero_bc, get_bc, get_bc_func, internal_bc, internal_bc_func, get_boundary_dofs, marked_ds]
