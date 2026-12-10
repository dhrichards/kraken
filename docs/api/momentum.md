:::kraken.momentum.elastic

:::kraken.momentum.tensorquadrature

:::kraken.momentum.tensorlinearised

## Adaptive stepping for a floating shelf

`TensorMultirate` uses the plane-strain no-tension split on an affine triangular
mesh, with Glen exponent 1 or 3 and higher-order bounded AT1 damage. Select it in
the existing shelf setup after setting the physical parameters and boundary conditions.

```python
from kraken.damage.higherorder import AT1Bounded
from kraken.momentum.tensorquadrature_multirate import TensorMultirate

sim.setup(TensorMultirate, AT1Bounded, [u_bc, d_bc])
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
