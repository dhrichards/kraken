# Install Kraken

## Prepare the environment

The tested configuration uses DOLFINx 0.9.0, Basix 0.9.0, PETSc 3.22
with real double precision, MPI, MUMPS, ADIOS2 2.10 and
`adios4dolfinx` 0.9.3. Use the same MPI implementation for DOLFINx,
PETSc, ADIOS2, mpi4py and the launcher.

If you already have this stack on a cluster, load it before building
Kraken. For a new environment, one option is conda-forge.

```bash
conda create -n kraken -c conda-forge \
    fenics-dolfinx=0.9.0 "petsc=*=real*" mpi4py petsc4py \
    "adios2=2.10.*=mpi_*" matplotlib-base numpy pip setuptools c-compiler pytest
conda activate kraken
python3 -m pip install adios4dolfinx==0.9.3
```

Kraken imports `adios4dolfinx` and Matplotlib at package import time.
The Python package metadata and `requirements.txt` alone do not install
the numerical environment. MUMPS is also used for the bounded damage
solve when the 3D displacement solve uses GAMG.

## Install from source

```bash
git clone https://github.com/dhrichards/kraken.git
cd kraken
python3 -m pip install -e .
```

The editable install builds the C extension for `TensorQuadrature` when
the compiler and Python headers are available. Because the extension
is optional for the UFL path, check both compiled functions explicitly.

```bash
python3 - <<'PY'
from mpi4py import MPI
import dolfinx
import numpy as np
from petsc4py import PETSc
import kraken
from kraken.momentum._quadrature import plane_strain, volume

print("Kraken", kraken.__file__)
print("DOLFINx", dolfinx.__version__, "PETSc", PETSc.Sys.getVersion())
assert PETSc.ScalarType == np.float64
assert PETSc.Sys.hasExternalPackage("mumps")
PY
```

If the extension is missing or you have changed `_quadrature.c`, rebuild
from the repository root in the environment used to run the model.

```bash
python3 setup.py build_ext --inplace --force
python3 -c 'from kraken.momentum._quadrature import plane_strain, volume'
```

## Check the installation

Run these commands from the repository root. One numerical library thread
per rank is a useful starting point when running several MPI processes.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q tests
mpirun -n 2 python3 -m pytest -q tests
```

The [small 3D rift](tutorials/rift3d.py) exercises the compiled solver,
mesh motion and output. The two 2D tutorials use 2.5 m spacing in the
fracture region and require larger solves.

## Build the documentation

The site reads the tutorial files as Jupytext cells. Building it does
not run the simulations. The API reference reads docstrings from the
checkout. Run the build at the repository root.

```bash
python3 -m pip install mkdocs-material "mkdocs-jupyter>=0.27" "mkdocstrings[python]"
python3 -m mkdocs build --strict
```

Use `python3 -m mkdocs serve` to preview changes locally.
