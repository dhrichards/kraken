# Meshes

Give `Simulation` a DOLFINx mesh in units of $H$. A vertical section
uses $(x,z)$ and a volume uses $(x,y,z)$. Place the initial base at zero
to use the built-in bottom-damage criterion. Use `MPI.COMM_WORLD` for
the coupled solvers.

## Local refinement

The [thin-edge example](../tutorials/iceshelf_calving.py) starts with
125 × 25 intervals over 2.5 km × 500 m. Its three passes reduce the
spacing in the selected region from 20 m to 2.5 m. The region includes
the last $0.3H$ through the full thickness and the upper $0.15H$ over
the last $3H$. Its separate [damage constraint](boundaryconditions.md)
keeps the coarse interior intact. Refining cells alone places no
restriction on where an unseeded crack can form.

`refine_by_area` calls the selection function with cell midpoints on each
pass. Return a Boolean array with one entry per cell. Refine the mesh
**before** constructing the simulation so that fields, boundary tags
and material history are created on the final mesh.

## Refine a 3D rift path

For a tetrahedral mesh, `refine_by_area` marks edges of selected
tetrahedra. Neighbouring cells can also split to keep faces conforming.
The following example builds a 1,200 × 600 × 200 m block. It starts
with 40 m intervals and targets 5 m spacing through the full thickness
within 20 m of the centreline. This gives $h=\ell/2$ for $\ell=10$ m.

```python
import numpy as np
from dolfinx import mesh
from mpi4py import MPI

import kraken as kr

L, W, H = 1200.0, 600.0, 200.0
ell = 10.0
levels = 3
coarse = (ell / 2) * 2**levels
msh = mesh.create_box(
    MPI.COMM_WORLD,
    [[0.0, -W / (2 * H), 0.0], [L / H, W / (2 * H), 1.0]],
    [round(size / coarse) for size in (L, W, H)],
    cell_type=mesh.CellType.tetrahedron,
)
msh = kr.meshes.refine_by_area(msh, lambda x: np.abs(x[1]) < 20.0 / H, levels)
if msh.comm.rank == 0:
    print("Tetrahedra", msh.topology.index_map(3).size_global)
```

With DOLFINx 0.9 on two ranks this produced 636,600 tetrahedra, compared
with 6,912,000 for a uniform 5 m subdivision. The spacing refers to the
Cartesian grid intervals. Diagonal edges can be longer. Inspect the
transition region if you change the box or the selection rule.

Pass the returned mesh to `kr.base.Simulation`, set `params.H.value` and
`params.l.value` to the physical lengths and follow the
[3D setup](../tutorials/rift3d.py). Here the centreline contains nodes,
so a through-thickness starter can use `np.isclose(x[1], 0.0)` together
with the desired length condition. Widen the fine band if a rift may
turn away from the centreline.

## Moving meshes

The compiled solver uses first-order geometry. In 2D the displacement
may have higher degree than the geometry. In 3D use P1 tetrahedra or
Q1 hexahedra with `sim.order = 1` and `sim.quad_degree = 2`. The
[rift example](../tutorials/rift3d.py) uses 16 × 11 × 4 cells and a
single cell across the fully damaged starter strip.

The solver moves existing nodes on acceptance and checks the signed
Jacobian relative to the initial mesh. This preserves material labels
without remeshing. Save original coordinates before the first step to
measure crack growth in a material frame.

## Reference

::: kraken.meshes.refine_by_area

::: kraken.meshes.fenicsx_refined_mesh
