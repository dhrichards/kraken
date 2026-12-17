# Quadrature momentum in 2D and 3D

Use `kraken.momentum.TensorQuadrature` for the compiled moving-mesh Maxwell–Glen
solver. The mesh selects plane strain or a full volume calculation.
`sim.enable_multirate()` controls time integration separately.

## Setting up a simulation

The following example assumes a DOLFINx mesh and two boundary callbacks.
The momentum callback receives the vector displacement space. Its default
data are displacement increments in Kraken units. The damage callback receives
the damage space. Set dimensions, material parameters and the quadrature
rule before calling `setup`.

```python
from functools import partial
from kraken.base import Simulation
from kraken.damage.lowerorder import AT1
from kraken.momentum import TensorQuadrature

sim = Simulation(mesh)
sim.order, sim.quad_degree = 1, 2
p = sim.params
p.H.value, p.l.value = 200., 10.
p.Kic.value = 546040.
p.A0.value = 3.56e-25
p.dt.value = 0.01 * p.τ_float
model = partial(TensorQuadrature, wet=True, inertia=False,
                nonlinear="staggered", linear="amg")
sim.setup(model, AT1, [u_bc, d_bc])
sim.momentum.initial_infinite_shelf()
sim.enable_multirate(max_dtstar=100.)
step = sim.advance_multirate()
```

For a complete unseeded example run `python3 scripts/check_quadrature.py` on
one rank. The test sets the physical and numerical parameters identically
in 2D and 3D, applies reflection conditions to the end faces, leaves the
vertical motion free and compares every node on the two grids. Use
`--linear lu` or `--nonlinear snes` to change the mechanics solver.
The comparison uses 5 m spacing and a 10 m regularisation length.

| Setting | Plane strain | Full 3D |
| --- | --- | --- |
| Geometry | Linear triangles or bilinear quadrilaterals | Q1 hexahedra |
| Displacement | Existing P2 triangles or first-order elements | Q1 with degree-two quadrature |
| Kinematic components | x, z | x, y, z |
| Tangent columns | xx, zz, 2xz | xx, yy, zz, 2yz, 2xz, 2xy |
| Tangent per point, real float64 | 3 × 3, 72 bytes | 6 × 6, 288 bytes |
| Default mechanics | SNES and MUMPS | Staggered correction and CG/GAMG |
| Default inertia | On | Off |
| Default creep in ordinary fixed-point steps | Lagged | Implicit |
| Creep in adaptive steps | Implicit | Implicit |

Both dimensions retain a full three-dimensional elastic strain, including
the transverse normal component in plane strain. The 2D viscous increment
stores xx, zz and tensor xz, with yy obtained by zero trace. The 3D
increment uses engineering shear. Stresses use physical shear.
The storage figures refer only to the finite element material tangent.
Plane-strain scratch space holds at most 8,192 rows of 15 doubles per rank.

The principal no-tension branches, scalar creep solve and its tangent
correction live in `kraken/momentum/_quadrature.c`. Both mappings use the
same scalar Newton loop as the 2D calving code at `b26eb29`. It stops when
`abs(delta_a) < 1e-7 * (1 + a)`, applies the correction and evaluates the
stress and tangent at the corrected creep multiplier. A zero correction
stops immediately. There are at most 80 corrections. The plane uses an analytic in-plane eigensystem
and the volume uses a three-axis Jacobi eigensolver. Supported Glen
exponents are 1 and 3. The native solvers require real double precision.

## Mechanics and time integration

- `linear="lu"` selects MUMPS. `linear="amg"` selects PETSc GAMG.
- `nonlinear="snes"` uses the consistent Jacobian with spin and load
  derivatives. Its iterative option uses GMRES.
- `nonlinear="staggered"` takes one symmetric mechanics correction per
  damage iteration. The tangent lags the spin and lateral pressure terms.
  The residual retains both. The final nonlinear residual is checked against
  the same absolute and relative tolerances as the 2D momentum SNES. Its
  iterative option uses CG.
- `wet=True` includes gravity, exterior hydrostatic pressure and pressure
  in cracks. `wet=False` disables those loads for prescribed dry tests.
  The mesh moves on acceptance. `jaumann=True` is the default in both
  dimensions. Use `total=True` to prescribe cumulative material displacement.
- A manually controlled step calls `sim.fixed_point(implicit_creep=True)`
  and then `sim.timestep()` once on convergence (flag 1 or 4). Use
  `implicit_creep=False` to lag the cubic fluidity in the outer iteration.
  A zero-duration elastic solve requires no inertia or basal friction.
- Adaptive stepping supports a floating shelf with active bounded AT1
  damage, either scalar `lowerorder.AT1` or mixed `higherorder.AT1Bounded`.
  During BDF2 the increment BC belongs to the effective solve interval.
  For time-dependent prescribed openings on material labels the existing
  [rift driver](../rift3d.md) uses total displacement and a prescribed
  time grid. It retains the original loading schedule.

## Convergence and retries

The coupled solver requires a positive momentum reason, at least two
outer iterations and two consecutive normalised L2 changes in damage
below `sim.tol` (default `5e-6`). The second change must be no larger than
the first. Normalisation divides by the L2 norm of one on the current mesh.
The default outer limit is 300 iterations.

| SNES reason | Momentum | Bounded AT1 damage |
| --- | --- | --- |
| −5, iteration limit | Continue the outer iteration. A later positive momentum reason is required. | Keep the last iterate and warn if the whole iterate and residual are finite and the maximum bound violation is at most 1e-9. Otherwise fail. |
| −6, line search | Continue the outer iteration. Three consecutive −6 exits with zero SNES iterations and damage change below tolerance fail the attempt. Other exits reset that counter. | Restore the previous damage iterate and fail the attempt. |

These are SNES reason codes. The staggered KSP is a linear correction
and uses PETSc's separate KSP reason codes. Its nonlinear force threshold
is the larger of the 2D absolute tolerance `1e-10` and `1e-8` times the
residual before correction. A failed adaptive attempt rolls back and
retries at one fifth of the proposed timestep. A prescribed rift load
sequence stops on failure without committing the failed step.

## Compatibility

`TensorMultirate` is an alias of `TensorQuadrature`.
The original 2D UFL solver remains available as `kraken.momentum.TensorUFL`
or `kraken.momentum.tensorquadrature.Tensor`. Existing calls to
`Simulation.setup()` without a solver still select that reference.

Both 3D rift drivers use `TensorQuadrature` with `total=True`, `inertia=False`
and the chosen value of `wet`. For an elastic step set `sim.params.dt.value = 0.0`.
Use a positive interval in seconds for Maxwell–Glen creep.

## Adaptive stepping for a floating shelf

This example keeps the original fourth-order 2D calving configuration.
Set the physical parameters and the displacement and damage boundary
conditions first.

```python
from kraken.damage.higherorder import AT1Bounded
from kraken.momentum import TensorQuadrature

sim.setup(TensorQuadrature, AT1Bounded, [u_bc, d_bc])
sim.momentum.initial_infinite_shelf()
sim.params.dt.value = 0.01 * sim.params.τ_float
sim.enable_multirate(max_dtstar=16.)

tstar = 0.
for i in range(nt):
    step = sim.advance_multirate()
    tstar += step.dtstar
    if step.flag == 4:
        break
```

Set the initial physical timestep in the driver before enabling adaptive stepping.
Kraken reads it once, converts it to units of `params.τ_float`, and caps it at
`max_dtstar` (default 512). It takes one implicit backward Euler step to build the
history, then uses variable-step BDF2 with implicit creep at every step size.
The BDF2 mesh predictor extrapolates to the proposed endpoint. After restoring
a checkpoint, set the desired first timestep and enable adaptive stepping again.

A trial can take up to `sim.max_its` outer momentum–damage iterations. First-attempt
convergence in at most `growth_iterations` (default 3) doubles the next timestep,
up to the maximum. A slower convergence, or any successful retry, holds the
accepted size. Solver failure, iteration exhaustion, invalid geometry or non-finite
fields cause rollback and a retry at one fifth of the failed timestep.
After `max_retries` (default 30) retries, Kraken restores the last accepted state
and raises an error.

`advance_multirate()` commits damage history and mesh motion once. `step.dtstar`
is the accepted elapsed time, `step.iterations` counts its outer iterations, and
`step.attempts` counts all trials. Flag 4 reports bottom damage at the accepted
endpoint. The interval from the preceding step bounds the timing resolution.
The driver handles output scheduling.


For an ADIOS checkpoint, read the deformed mesh at the checkpoint time,
set up the same model and physical parameters on that mesh and call
`sim.read_checkpoint(filename, t)`. The reference cell measures and
material coordinates are recovered from the saved mass ratios and
displacement. The first subsequent adaptive step uses backward Euler.
The [rift drivers](../rift3d.md) use NPZ checkpoints with material coordinates and strain history.

## API

:::kraken.momentum.quadrature

:::kraken.momentum.elastic

:::kraken.momentum.tensorquadrature

:::kraken.momentum.tensorlinearised
