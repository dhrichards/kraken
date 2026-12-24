# Kraken

Kraken models crevasse formation, calving and rift growth in floating ice
with phase-field fracture and FEniCSx. It supports static elastic
adjustment and moving-mesh Maxwell–Glen viscoelasticity. The compiled
solver handles plane strain and full 3D.

[Documentation](https://dhrichards.github.io/kraken/) · [Installation](docs/install.md) · [Solver selection](docs/api/index.md) · [Verification](docs/quadrature-checks.md)

![Evolution of the phase-field damage in a vertical section of ice](damage.gif)

## Run a tutorial

Follow the [installation guide](docs/install.md) to set up DOLFINx 0.9
and build the material extension. From the repository root, run the
small 3D example with Python or MPI.

```bash
python3 docs/tutorials/rift3d.py
```

| Example | Model | Resolution |
| --- | --- | --- |
| [Elastic iceberg](docs/tutorials/1_elastic_iceberg.py) | Static adjustment of half a 250 m thick iceberg, fourth-order AT1 | 5 m regularisation length, 2.5 m spacing |
| [Thin-edge calving](docs/tutorials/iceshelf_calving.py) | Initially intact 500 m thick shelf, fourth-order AT1, adaptive stepping | 5 m regularisation length, 2.5 m near the surface and front |
| [3D rift](docs/tutorials/rift3d.py) | A 20 m starter rift in an 80 × 55 × 20 m block, second-order AT1, prescribed opening | 10 m regularisation length, 5 m spacing |

Open the XDMF files under `outputs/` in ParaView. The tutorials include the
boundary conditions, parameter choices and explanations of the output.

## Choose the mechanics

- `kraken.momentum.elastic.Elasticity` solves a static adjustment on a fixed mesh.
- `kraken.momentum.TensorQuadrature` selects plane strain or full 3D from
  the mesh. In 3D it supports Q1 hexahedra and [locally refined P1
  tetrahedra](docs/api/meshes.md#refine-a-3d-rift-path). The mesh moves
  on acceptance and Jaumann rotation is enabled by default. Both ordinary
  and adaptive stepping use this same class.
- `kraken.momentum.TensorUFL` is the 2D reference solver and the default
  when `Simulation.setup()` is called without arguments.
- [Periodic shelves](docs/api/boundaryconditions.md#periodic-shelf) use
  `sim.setup_periodic_shelf(strain_rate=...)` to prescribe mean extension
  while allowing local bending and fracture in 2D on one MPI rank.

See [time stepping](docs/api/base.md) for the return flags and retry
rules, [damage models](docs/api/damage.md) for the AT1 toughness
conventions and [output and restart](docs/api/plotting.md) for checkpoints.

## Reproducibility

Record the commit from `git rev-parse HEAD` along with the run configuration.
Include the damage formulation, length scale, toughness, mesh spacing and
time-stepping settings when comparing simulations. See the [licence](LICENSE).
