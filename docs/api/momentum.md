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
sim.enable_multirate(fine_dtstar=2., max_dtstar=512.)

tstar = 0.
while tstar < end_star:
    step = sim.advance_multirate(remaining=end_star - tstar)
    tstar += step.dtstar
    if step.flag == 4:
        break
```

`advance_multirate` solves and commits one step, including the damage history
and mesh motion. Its return value gives the elapsed time in units of `params.τ_float`.
Pass the time to your next output as `remaining` to land on that output.
Flag 4 indicates a converged step that reached Kraken's bottom-damage criterion.

The controller starts at `startup_dtstar=0.01`, then tries `fine_dtstar`.
After startup, an accepted step that converges in at most `growth_sweeps=2`
outer momentum–damage sweeps doubles the next trial, up to `max_dtstar`.
The iteration log starts at zero. Set `growth_sweeps=3` to include solves
that finish on the line labelled `iteration 2`. A slower accepted step keeps
its size, or grows by 10% towards `fine_dtstar` when recovering below it.
Kraken uses variable-step BDF2 above `fine_dtstar`. It accepts a long step
when the coupled solve converges normally, the damage, elastic strain and
mesh coordinates are finite, and the cells retain their orientation.
If a trial fails or reaches the bottom-damage criterion, Kraken restores the
last accepted state and halves the trial step down to `fine_dtstar`. The
ordinary coupled solver handles any further cuts and can report flag 4.

Rank zero prints the trial method and `dtstar` before its outer iterations.
Each rejected BDF2 trial reports the cause and the smaller step to be tried.
Solver exceptions identify the failed solver and its zero-based outer iteration.
The accepted-step line reports elapsed `dtstar`, flag, outer iteration count,
controller attempts and the next proposal. The ordinary solver prints its own
retries within a fine attempt.

On restart, restore the checkpoint mesh and fields first, then call
`sim.enable_multirate(startup_dtstar=None, ...)` with your chosen step sizes.
The next fine step rebuilds the two-step history. The same call starts a new
adaptive interval after a manually committed step or a manual rollback.
