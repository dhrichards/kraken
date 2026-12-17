## Installation

Kraken currently works with dolfinx 0.9.0, please install this version of dolfinx and its dependencies. The easiest way to do this is to use conda:


```commandline
conda create -n fenicsx-env
conda activate fenicsx-env
conda install -c conda-forge fenics-dolfinx=0.9.0
```

Once this conda environment is set up, you can then install this from source:

```
pip install .
```

The compiled `TensorQuadrature` solver uses two C extensions. Rebuild both
in the same environment as DOLFINx after applying a source patch. The
working tree also imports `adios4dolfinx`. The tests use `pytest`.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 setup.py build_ext --inplace --force
python3 -c 'from kraken.momentum import _multirate_material, _elastic3d'
python3 -m pytest -q tests
mpirun -n 2 python3 -m pytest -q tests
python3 scripts/check_quadrature.py
```

See the [quadrature solver guide](api/momentum.md) for the dimension,
creep and linear solver options.
