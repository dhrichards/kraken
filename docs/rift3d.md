# Moving 3D meshes

The [3D rift tutorial](tutorials/rift3d.py) uses a floating
80 × 55 × 20 m block with 5 m Q1 hexahedra. The prescribed transverse
displacement is uniform along each long side. The initial 20 m rift
extends through the full thickness. The loading schedule fixes the
relative displacement of the sides. Measure local aperture from the
relative displacement across the rift.

![Rift damage before and after reloading](tutorials/images/rift.png)

## State update

For the prescribed time grid, `TensorQuadrature` evaluates equilibrium
on the last accepted configuration. With `total=True` the displacement
increment is the difference between the trial and accepted total
displacements at the same material points. In dimensional variables,

$$
L=\nabla_{x_n}(u_{n+1}-u_n),\qquad W=\tfrac12(L-L^\mathsf{T}).
$$

The first-order Jaumann correction and implicit cubic creep update are

$$
\begin{aligned}
e_{\rm tr} &= e_n+\operatorname{sym}L+W e_n-e_n W,\\
e_{n+1} &= e_{\rm tr}-\Delta q,\\
\Delta q &= A\,\Delta t\,\tfrac12(s:s)\,s .
\end{aligned}
$$

Here $e$ is elastic strain and $s$ is the deviator of the final
damage-dependent stress. The local update acts at eight quadrature
points per hexahedron or four per [tetrahedron](api/meshes.md#refine-a-3d-rift-path).
The mechanical solve has only nodal displacement
unknowns. The accumulated viscous strain is rotated and retained as
a diagnostic. The example starts at zero duration to establish a wet
elastic equilibrium, then uses 0.1 day intervals.

## Loads and mesh motion

The ice density entering the body force scales inversely with each
cell's volume change. Exterior water pressure uses the trial elevation
and a normal from the assembly mesh. Crack pressure uses the assembly
mesh elevation. The default flotation level for the tutorial is $0.9H$.

At acceptance the solver updates the geometry and checks the signed
Jacobian relative to the original cell. Hexahedra are checked at the
quadrature points and corners. Each P1 tetrahedron has a constant
Jacobian, so one check covers the whole cell.
A sign reversal or non-finite value rejects the candidate. The mesh
retains its connectivity. For the separate adaptive controller,
[variable-step BDF2](api/base.md#adaptive-stepping-for-a-floating-shelf)
uses an extrapolated trial geometry.

## Reading the results

The XDMF series contains the deformed mesh in units of $H$, accumulated
displacement in millimetres, nodal damage and the cell-averaged
transverse viscous strain in microstrain. To reconstruct the original
positions in metres from the tutorial output, subtract
$10^{-3}u_{\rm mm}$ from $H x_{\rm mesh}$.

The tutorial reports the furthest material node with $d\geq0.8$ at
any depth. It can include isolated cracks ahead of the starter.
For depth-dependent propagation, inspect the connected component of
the starter and report a crossing at each depth. The starter already
intersects the bottom, so flag 4 alone cannot indicate rift growth.

## Archived experiments

The [original rift commands and NPZ format](https://github.com/dhrichards/kraken/blob/bbd74b1b2e684af66b36fa7b68e17536af12b205/docs/rift3d.md)
belong to revision `bbd74b1`. Those drivers used different dimensions,
a tapered opening and their own checkpoint format. The
[graded 200 m experiment](rift200.md) records the larger geometry and
loading histories. For a current restart use [ADIOS checkpoints](api/plotting.md).
