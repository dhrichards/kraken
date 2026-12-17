# Kraken

Kraken is a finite element framework for phase-field fracture using
FEniCSx.

## Features

- Phase-field modelling of crevasses and calving events
- Long timescale viscoelastic deformation
- Incorporation of pore pressure into free energy split to represent basal crevasses

## Tutorials

After [installing Kraken](install.md), choose a tutorial. Each is a
standalone Python file with cells you can run in order.

1. [Elastic iceberg](tutorials/1_elastic_iceberg.py) solves for the bending and damage of a floating iceberg in a single static calculation.
2. [Thin-edge calving](tutorials/iceshelf_calving.py) follows an initially intact shelf as it creeps and cracks near the front.
3. [A viscoelastic rift in 3D](tutorials/rift3d.py) opens a through-thickness rift, holds the sides fixed and then reloads the block.

Run an example from the repository root with Python or MPI.

```bash
python3 docs/tutorials/1_elastic_iceberg.py
python3 docs/tutorials/iceshelf_calving.py
mpirun -n 2 python3 docs/tutorials/rift3d.py
```

Open the XDMF files under `outputs/` in ParaView. Keep each file beside
its matching HDF5 file. Times in the two evolving examples are in days.
Use a fresh output directory when comparing runs of different lengths.
