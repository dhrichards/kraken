# Kraken

Kraken uses FEniCSx to model how floating ice bends, creeps and fractures.
It solves momentum balance and phase-field damage in a vertical section
or a three-dimensional volume. Gravity, ocean pressure and water pressure
in cracks can act alongside prescribed loading.

[Install Kraken](install.md) or go straight to the
[model selection guide](api/index.md) for an existing installation.

## Choose a tutorial

| Tutorial | What to inspect | Mesh and loading |
| --- | --- | --- |
| [Elastic iceberg](tutorials/1_elastic_iceberg.py) | Bending and surface damage in a single static solve | A 250 m thick symmetric iceberg, 2.5 m spacing |
| [Thin-edge calving](tutorials/iceshelf_calving.py) | Crevasse initiation and the bottom-damage criterion | A 500 m thick shelf, 2.5 m near the front and upper surface, adaptive time steps |
| [A viscoelastic rift in 3D](tutorials/rift3d.py) | Creep during a hold and propagation on reloading | 704 hexahedra, 5 m spacing, a prescribed opening across the block |

The two cross-sections use $\ell=5$ m and fourth-order AT1. The small
3D problem uses $\ell=10$ m and second-order AT1. All three use
$h=\ell/2$ where fracture is studied. Each page includes the Python source.

Run one file from the repository root. The 3D rift has the smallest mesh.

```bash
python3 docs/tutorials/rift3d.py
mpirun -n 2 python3 docs/tutorials/1_elastic_iceberg.py
mpirun -n 4 python3 docs/tutorials/iceshelf_calving.py
```

Open the XDMF files in `outputs/` with ParaView. Keep each file beside
its HDF5 partner. Use a fresh directory when comparing runs of different
lengths. The moving-mesh examples report time in days.

## Work with an existing model

- [Set material properties and convert units](api/parameters.md). Mesh
  coordinates are scaled by the thickness and input timesteps are in seconds.
- [Choose the mechanics](api/momentum.md) and [damage formulation](api/damage.md).
  The compiled solver uses a compact plane-strain tangent in 2D.
- [Advance the solution](api/base.md). Prescribed stepping and adaptive
  stepping differ in who accepts the step and moves the mesh.
- [Save or restart a run](api/plotting.md). Use XDMF for visualisation
  and ADIOS checkpoints to recover the material state.
- [Review verification results](quadrature-checks.md), including the
  plane-strain limit of a 200 m thick 3D shelf.

The [source repository](https://github.com/dhrichards/kraken) contains the
library, the tutorials and the tests. Historical experiment drivers are
linked from the [archived rift study](rift200.md).
