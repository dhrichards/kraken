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

## Periodic shelf

Use `sim.setup_periodic_shelf` in place of `sim.setup` for an initially
intact, floating 2D shelf. The initial mesh must be a rectangle with
$0 \le z/H \le 1$ and matching nodes on its two ends. Run on **one MPI
rank** and use [ordinary time stepping](base.md#ordinary-stepping).

The prescribed longitudinal strain rate is in inverse seconds. For
current length $L$ and physical timestep $\Delta t$, the displacement
increments on corresponding right and left nodes satisfy

$$
\Delta u_x^R-\Delta u_x^L=\dot\epsilon\,L\,\Delta t,
\qquad
\Delta u_z^R-\Delta u_z^L=0.
$$

The ends can warp together. One horizontal degree of freedom removes
rigid translation. Only the top and bottom carry the exterior ocean load.
The bounded fourth-order AT1 solve pairs both damage and its Laplacian
across the seam. The Laplacian vanishes on the top and bottom. Damage
can nucleate anywhere, including at the seam.

This example takes one step for $H=200$ m, $L=2H$ and a strain rate of
$0.46\%$ per year. The solver uses implicit creep and omits inertia.
The initial membrane stress defaults to half the freely spreading value
$T_f = (1-\rho_i/\rho_w)\rho_i gH/4$. Set `initial_stress_fraction=1.0`
for the full value. The overburden stays the same.

```python
import ufl
from dolfinx import mesh
from mpi4py import MPI

from kraken.base import Simulation
from kraken.parameters import secperyr

grid = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [2.0, 1.0]], [81, 40])
sim = Simulation(grid)
sim.order = 1
sim.max_its = 800
p = sim.params
p.H.value = 200.0
p.ρc = 90.0
p.l.value = 5.0
p.σt.value = 100e3
p.Kic = ufl.sqrt(2 * p.l * p.σt**2 / (1 - p.ν**2))
p.A0.value = 20e-18 / secperyr
p.patm.value = 0.0
p.crack_level_above_sea.value = 0.0
p.dt.value = 2 * p.τ_float
sim.setup_periodic_shelf(strain_rate=0.0046 / secperyr)

flag, iterations = sim.solve_timestep()
if flag not in (1, 4):
    raise RuntimeError(f"Unaccepted step with flag {flag}")
sim.timestep()
```

Each retry recomputes the jump for the reduced timestep. The periodic
solver equilibrates momentum once more with the converged damage before
returning success. After acceptance,
`sim.momentum.period` gives the new $L/H$ using the reference thickness.
To change the loading between steps, set `sim.momentum.strain_rate.value`.
The solver keeps the original node pairs as the mesh deforms. Rebuilding
them from a deformed checkpoint is unsupported.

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
