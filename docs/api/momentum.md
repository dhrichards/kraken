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
Kraken uses variable-step BDF2 above `fine_dtstar`. It rejects a long step if the
coupled iteration fails or the mesh inverts. It also limits the
maximum nodal damage increment (`damage_limit=0.03`), the relative
elastic-strain change from linear extrapolation (`strain_limit=0.05`), and
the mesh-position change from linear extrapolation in units of the
regularisation length (`geometry_limit=0.01`). Rejected steps are retried
from the last accepted state. At `fine_dtstar` the ordinary coupled solver
handles any further timestep cuts.

On restart, restore the checkpoint mesh and fields first, then call
`sim.enable_multirate(startup_dtstar=None, ...)` with your chosen step sizes.
The next fine step rebuilds the two-step history. The same call starts a new
adaptive interval after a manually committed step or a manual rollback.
