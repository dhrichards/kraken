# Output and restart

Use XDMF for visualisation and an ADIOS checkpoint to resume a
simulation. Both operations are collective. All MPI ranks should use
the same path and time. The following examples continue the
[small section](index.md#a-small-plane-strain-example) after either
[stepping loop](base.md).

## Write an accepted state

```python
from pathlib import Path

out = Path("outputs")
out.mkdir(parents=True, exist_ok=True)
p, m = sim.params, sim.momentum
kr.plotting.write_xdmf(
    str(out / "section.xdmf"), sim.msh,
    [sim.damage.d, m.u_prev_time * (1000 * p.uc)],
    ["damage", "displacement_mm"],
    t=time_s / 86400,
    quadrature_degree=sim.quad_degree,
)
```

Each call opens the file in write mode. Use distinct names such as
`section_0001.xdmf` for a sequence, and keep the matching HDF5 files
beside them. The time argument is a label. The tutorials use days for
XDMF and the example below uses seconds for checkpoints.

- After a moving-mesh step, `m.u_prev_time` holds cumulative
  displacement. The geometry includes that displacement already.
  Multiply the mesh coordinates by $H$ for metres.
- `m.du` is a trial increment. Save it before committing if needed.
  For a single static `Elasticity` solve, use `m.u` for the adjustment.
- Ordinary fields are interpolated to continuous degree one. Expressions
  containing quadrature fields are averaged per cell with physical
  integration weights. Provide the matching `quadrature_degree`.
  These averages can hide local peaks.

## Restart from a checkpoint

Write at an accepted timestep boundary. Use `append=False` to create
a fresh file and `append=True` to add later states at distinct times.

```python
import adios4dolfinx

filename = out / "section.bp"
sim.write_checkpoint(filename, time_s, append=False)
grid = adios4dolfinx.read_mesh(filename, sim.msh.comm, time=time_s)
restored = make_model(grid)
restored.read_checkpoint(filename, t=time_s)
```

Recreate the same spaces, physical inputs, solver options and boundary
data before reading fields. `read_checkpoint` expects the deformed mesh
for the same timestamp. `TensorQuadrature` recovers the reference
geometry using the cumulative displacement and saved cell measure ratios.
Keep the input configuration and loading schedule with the checkpoint.

Check any boundary markers that depend on coordinates. For example,
`Simulation` locates bottom facets at zero elevation when it is created.
If the base has moved, re-establish the material boundary tags for
`ds_bottom` before relying on flag 4. Likewise, recreate supports on the
intended material faces.

For an adaptive restart choose the next initial interval and call
`restored.enable_multirate(max_dtstar=32.0)`. The first step uses
backward Euler because the previous BDF2 state is absent. For ordinary
stepping, continue with the prescribed schedule.

## Local post-processing

The array helpers return values on the current MPI rank, including
ghosts. They do not assemble a global plot. On a single rank use
`get_triangulation` for a Matplotlib triangulation of a linear triangular
mesh and `get_outline` for boundary segments. For distributed or 3D
meshes the XDMF files preserve connectivity across partitions.

## Reference

::: kraken.plotting
    options:
      show_root_heading: false
      members: [write_xdmf, scalar_to_array, vector_to_array, dolfinx_to_array, get_triangulation, get_outline]
