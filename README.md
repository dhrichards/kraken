## Kraken
Phase field visco-elastic solver in Fenicsx

![til](damage.gif)

## Moving-mesh viscoelasticity

Use `kraken.momentum.TensorQuadrature` for plane strain and full 3D.
See the [build instructions](docs/install.md), [solver guide](docs/api/momentum.md)
and [200 m shelf comparison](docs/quadrature-checks.md).

## Tutorials

After [installing Kraken](docs/install.md), run any example from the
repository root with `python3` or `mpirun -n 2 python3`.

- [Elastic iceberg](docs/tutorials/1_elastic_iceberg.py) solves the static adjustment of a floating iceberg.
- [Thin-edge calving](docs/tutorials/iceshelf_calving.py) follows surface damage and bending at a floating shelf front.
- [A viscoelastic rift in 3D](docs/tutorials/rift3d.py) opens a starter rift and measures creep during a hold.

The [Kraken documentation](https://dhrichards.github.io/kraken/) includes
the walkthroughs and the API reference.


## Citing
...
