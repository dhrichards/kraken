# Momentum

## Setting up a simulation

For static elastic adjustment in a vertical section use
`kraken.momentum.elastic.Elasticity`. For moving-mesh Maxwell–Glen
viscoelasticity use `kraken.momentum.TensorQuadrature`. The compiled
solver selects plane strain or full 3D from the mesh.

Pass solver options with `functools.partial`. For example, to prescribe
total opening in the [3D rift](../tutorials/rift3d.py), use the following
factory as the first argument to `sim.setup`.

```python
from functools import partial
from kraken.momentum import TensorQuadrature

rift_solver = partial(TensorQuadrature, total=True, wet=True, inertia=False)
```

| `TensorQuadrature` setting | Plane strain | Full 3D |
| --- | --- | --- |
| Coordinates | $x,z$ | $x,y,z$ |
| Geometry | Straight triangles or bilinear quadrilaterals | Affine tetrahedra or trilinear hexahedra |
| Displacement and quadrature | The shelf uses P2 triangles and degree six. P1 and Q1 are also supported. | Set `sim.order = 1` and `sim.quad_degree = 2` |
| Tangent columns | $xx, zz, 2xz$ | $xx, yy, zz, 2yz, 2xz, 2xy$ |
| Tangent per quadrature point | 3 × 3, 72 bytes | 6 × 6, 288 bytes |
| Default mechanics | SNES with MUMPS | Staggered correction with CG and GAMG |
| Default inertia | On | Off |
| Default cubic creep in ordinary steps | Lagged fluidity | Implicit |
| Adaptive creep | Implicit | Implicit |

Both paths require real double precision, $0<\nu<0.5$, a positive
rate factor and $n=1$ or $3$. They keep the full elastic strain tensor.
Only the material tangent has the storage cost shown above. The
plane-strain path processes output in batches of up to 8,192 points per
rank. See [tensor conventions](numerics.md) and the
[200 m shelf comparison](../quadrature-checks.md).

The 3D default quadrature rule has four points per P1 tetrahedron and
eight per Q1 hexahedron. Splitting each brick into six tetrahedra triples
the number of constitutive updates per evaluation at fixed grid spacing.
Use [local refinement](meshes.md#refine-a-3d-rift-path) to concentrate the
fine tetrahedra where you expect fracture.

## Loads and kinematics

- `wet=True` includes gravity, hydrostatic ocean loading and crack pressure.
  `wet=False` switches off those loads. Initialise a prestress explicitly
  with `sim.momentum.initial_infinite_shelf()` if appropriate.
- The unknown is a displacement increment by default. `total=True`
  prescribes accumulated displacement on material points. See
  [boundary conditions](boundaryconditions.md) for scaling.
- `jaumann=True` applies a first-order rotation to the elastic strain.
  Changing the rotation option leaves mesh motion enabled. See
  [the moving-mesh update](../rift3d.md).
- To equilibrate elastically before a timed run, set `inertia=False` and
  `sim.params.dt.value = 0.0` with basal friction disabled. Solve with
  `fixed_point()` and commit once on success. Set a positive timestep
  before starting creep. `elastic.Elasticity` keeps the
  initial mesh fixed throughout a static adjustment.

## Viscosity in broken ice

Fully broken ice has almost no stiffness, so the momentum solve can stall
there. Set a small viscosity before `sim.setup` to resist its motion.

```python
sim.params.ηcrack.value = 300.0  # Pa s
```

The added stress is $2\eta_{crack}\dot{\varepsilon}$, or
$2\eta^*\nabla^s\Delta u^*/\Delta t^*$ in model units with
$\eta^*=\eta_{crack}/(\mu\tau)$. It acts where the last accepted damage is
one. The broken region therefore stays fixed during a solve. Rigid
motion gives no stress. The term enters the force balance and its tangent.
The elastic strain, creep rate and fracture energy exclude it.

The default is zero, which leaves the term out of the forms. The option
applies to `TensorQuadrature` and `TensorUFL` and has been tested in plane
strain only.

## Linear and nonlinear solvers

`nonlinear="snes"` uses the full Jacobian with spin and load derivatives.
`nonlinear="staggered"` takes one symmetric displacement correction per
outer iteration. It retains vertical hydrostatic stiffness and lags the
spin and lateral pressure derivatives in the matrix. The residual still
includes these terms.

`linear="lu"` selects MUMPS. `linear="amg"` uses PETSc GAMG with GMRES
for SNES or CG for the symmetric correction. This choice applies to
momentum. Bounded AT1 damage has its own reduced-space Newton solver.

## Convergence and retries

The coupled solve requires a positive momentum reason and two successive
normalised damage changes below `sim.tol` (default `5e-6`). The second
change must be no larger than the first. The error is the $L^2$ norm of
the change divided by the $L^2$ norm of one over the current mesh.
The default outer limits are `min_its=2` and `max_its=300`. The calving
tutorial sets its own limits and tolerance.

| PETSc SNES reason | Momentum | Bounded AT1 damage |
| --- | --- | --- |
| −5, iteration limit | Continue the outer iteration. A later positive reason is required. | Warn and retain the iterate only if the whole field and residual are finite and the largest bound violation is at most $10^{-9}$. Otherwise fail. |
| −6, line search | Continue unless three consecutive −6 exits each have zero SNES iterations and damage change below tolerance. Then fail the attempt. | Restore the preceding damage iterate and fail the attempt. |

Other momentum exits reset the −6 stall counter. A momentum SNES reason
of −3 fails the solve. KSP uses separate linear convergence reasons.
After a staggered correction, Kraken also checks the nonlinear force
residual at the updated displacement and damage. Its limit is the larger
of $10^{-10}$ and $10^{-8}$ times the residual norm before correction.

The SNES solver balances forces before the damage solve in each outer
iteration. The last damage change is therefore below `sim.tol` but is not
rechecked. Set `sim.check_force = True` to accept a step only when the
force residual at the final damage is also at most $10^{-10}$. Otherwise
the outer iteration continues, which costs extra passes. The option covers
`TensorQuadrature` and `TensorUFL`.

See [return flags and retries](base.md#return-flags) for how the coupled
solver reports a trial to the time integrator.

## Adaptive stepping for a floating shelf

`TensorQuadrature` supports both ordinary and adaptive steps.
`sim.enable_multirate()` selects the adaptive controller.
[Compare the two stepping loops](base.md) before choosing where to
commit a step. Prescribed opening experiments usually use a fixed
schedule and `total=True`.

## Existing models

`kraken.momentum.TensorUFL` and `kraken.momentum.tensorquadrature.Tensor`
name the same plane-strain UFL reference class. It is still the default
for `Simulation.setup()`. The older import
`kraken.momentum.tensorquadrature_multirate.TensorMultirate` aliases
`TensorQuadrature`. Importing the alias does not enable BDF2.

The mixed formulations in `kraken.momentum.tensor` use a different
boundary space. They predate the current coupled driver. Use the
[model selection guide](index.md) for new simulations.

## Reference

::: kraken.momentum.quadrature.TensorQuadrature
    options:
      members: [__init__, refresh, timestep, read_checkpoint]

::: kraken.momentum.elastic.Elasticity
    options:
      members: [timestep]

::: kraken.momentum.tensorquadrature.Tensor
    options:
      members: false

::: kraken.momentum.base.Momentum.initial_infinite_shelf
