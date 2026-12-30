# Simulation and time stepping

Start with the [initialised section](index.md#a-small-plane-strain-example).
The examples below are alternatives. Each starts from the same initial
state. Set `sim.params.dt.value` in seconds.

| Method | What it does | What the caller does |
| --- | --- | --- |
| `fixed_point()` | Attempts one coupled solve at the prescribed interval | Check the flag. For a moving mesh, call `timestep()` once on success. |
| `solve_timestep()` | Saves the state, calls `fixed_point()` and can retry at shorter intervals | Check the flag, read the actual interval, then call `timestep()` once. |
| `advance_multirate()` | Chooses an interval, solves, retries if needed and commits the accepted state | Advance the clock with `step.dtstar`. The mesh and material history are already updated. |

The static `Elasticity` solver only needs `fixed_point()` for a single
adjustment. Its mesh and initial strain stay fixed.

## Ordinary stepping

```python
time_s = 0.0
for _ in range(2):
    flag, iterations = sim.solve_timestep()
    if flag not in (1, 4):
        raise RuntimeError(f"Unaccepted step with flag {flag}")
    dt_s = float(sim.params.dt.value)
    sim.timestep()
    time_s += dt_s
    if flag == 4:
        break
```

`solve_timestep` retries exceptions from the solve and flag 2, reducing
the trial interval by `trial_step` (default 0.2). The default limit is
30 retries. It returns other flags directly. On exhaustion it leaves
the final trial available for diagnosis. A failure during the subsequent
`timestep()` call is outside this retry loop.

For a prescribed load history, set each boundary value and use
`fixed_point()` directly. A shorter interval with the same displacement
target would change the loading rate. The [3D rift](../tutorials/rift3d.py)
uses this approach. Set `implicit_creep=True` or `False` on `fixed_point`
to override the [ordinary creep update](momentum.md) for that solve.

## Adaptive stepping for a floating shelf

```python
sim.enable_multirate(max_dtstar=32.0)
time_s = 0.0
for _ in range(2):
    step = sim.advance_multirate()
    time_s += step.dtstar * sim.params.τ_float
    if step.flag == 4:
        break
```

Use `TensorQuadrature` with active `lowerorder.AT1` or
`higherorder.AT1Bounded` damage and no basal friction. Set a positive
initial interval before enabling the controller. It reads that interval
once and limits the proposal to `max_dtstar` in units of $\tau$.
The library default cap is 512. The calving tutorial uses 32.

- The first accepted step uses backward Euler. Later steps use variable-step
  BDF2 with implicit creep. The BDF2 predictor updates the geometry for
  loads and the elastic strain for rotation.
- A first-attempt success within `growth_iterations` outer iterations
  (default 3) doubles the next interval up to the cap. A slower success
  or a successful retry keeps the accepted interval.
- A failed solve, exhausted outer loop, invalid mesh or non-finite state
  triggers rollback and a retry at one fifth of the proposed interval.
  After `max_retries` (default 30), the controller restores the last
  accepted state and raises `RuntimeError`.

Two options change how a BDF2 step starts its momentum solve. Neither
changes the equations or tolerances.

- `velocity_predictor="last"` starts from the last accepted velocity. The
  default `"extrapolate"` uses the last two.
- `retry_stalled_momentum=True` watches for three successive momentum
  solves that reach the iteration limit with steady damage and a force
  residual that falls by less than 10%. It then restarts the step at the
  same interval from the last velocity, and next from rest. If those also
  stall, the usual reduction follows. A restart is not counted in
  `step.attempts`. This option needs the SNES momentum solver.

`step.dtstar` is the elapsed dimensionless time. The interval used
internally for the BDF2 constitutive solve can differ. `step.iterations`
counts outer iterations on the accepted attempt and `step.attempts`
includes failed attempts. Restarting the controller starts a fresh
backward Euler step.

## Return flags

These belong to `Simulation`. PETSc reports separate
[solver reasons](momentum.md#convergence-and-retries).

| Flag | Meaning |
| --- | --- |
| `1` | Converged. The bottom criterion is below or at the threshold. |
| `4` | Converged. The bottom criterion exceeds the threshold. |
| `3` | Early exit requested by `stop_bottom=True` after a positive momentum reason. Coupled convergence has yet to be checked. |
| `2` | Outer iteration limit reached. |
| `-1` | Solver failure. Direct calls to `fixed_point` can also raise exceptions. |

The bottom criterion is $\left(\int_{\Gamma_b} d^2\,ds\right)^{1/2}>0.05$
in scaled coordinates. Kraken initially tags facets at zero elevation.
The criterion measures damage on those facets. It cannot establish that
a piece of ice has detached. A through-thickness starter rift can trigger
flag 4 from the first equilibrium solve.

## Roll back a trial

For a custom loop around `fixed_point()`, call `sim.save_restart_state()`
before the trial and `sim.restore_restart_state()` on rejection. These
collective calls reuse the same mesh and field objects. The next save
overwrites the previous one. A manual restore clears the adaptive
controller, so enable it again before resuming adaptive stepping.

The older `sim.revert()` calls `setup()` with the default solvers.
To continue in a new process use a [checkpoint](plotting.md#restart-from-a-checkpoint).

## Reference

::: kraken.base.Simulation
    options:
      members: [setup, use_basal_friction, fixed_point, solve_timestep, timestep, enable_multirate, advance_multirate, save_restart_state, restore_restart_state, write_checkpoint, read_checkpoint, damage_normalization, damage_increment, damage_converged]

::: kraken.multirate.MultirateStep
    options:
      members: false
