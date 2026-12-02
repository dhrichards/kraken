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

Installing Kraken with a C compiler builds the no-tension material routine used by
`TensorMultirate`. For development in a local checkout, use
`python -m pip install -e .` in the same environment that runs the simulation.
