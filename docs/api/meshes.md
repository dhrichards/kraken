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

## Moving meshes

The compiled solver uses first-order geometry. In 2D the displacement
may have higher degree than the geometry. In 3D use Q1 hexahedra with
`sim.order = 1` and `sim.quad_degree = 2`. The
[rift example](../tutorials/rift3d.py) uses 16 × 11 × 4 cells and a
single cell across the fully damaged starter strip.

The solver moves existing nodes on acceptance and checks the signed
Jacobian relative to the initial mesh. This preserves material labels
without remeshing. Save original coordinates before the first step to
measure crack growth in a material frame.

## Reference

::: kraken.meshes.refine_by_area

::: kraken.meshes.fenicsx_refined_mesh
