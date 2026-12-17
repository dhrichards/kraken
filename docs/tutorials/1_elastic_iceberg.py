# %% [markdown]
# # Elastic iceberg
#
# How does a floating iceberg bend when ocean pressure acts on its end?
# Solve for the elastic adjustment and damage in a vertical section through
# the iceberg. This is a single static solve, so there is no time loop.
#
# ![Vertical displacement and surface damage on the right half of the iceberg](images/iceberg.png)
#
# <a href="1_elastic_iceberg.py" download>Download the Python example</a>
#
# From the root of an installed Kraken checkout, run
# `python3 docs/tutorials/1_elastic_iceberg.py`. You can also run the cells
# in order in a Python editor that supports `# %%` cells.

# %%
from pathlib import Path

import numpy as np
from dolfinx import mesh
from mpi4py import MPI

import kraken as kr

# %% [markdown]
# ## Mesh the right half
#
# The iceberg is 1 km long and 250 m thick. Symmetry lets us model just the
# 500 m between the centre and the right end. Kraken scales coordinates
# by the thickness $H$. The base is at $z/H=0$ and the surface at $z/H=1$.
# Use two cell intervals per regularisation length $\ell$.

# %%
comm = MPI.COMM_WORLD
H = 250.0  # m
half_length = 500.0  # m
ell = 25.0  # m
h = ell / 2

msh = mesh.create_rectangle(
    comm,
    [[0.0, 0.0], [half_length / H, 1.0]],
    [round(half_length / h), round(H / h)],
    cell_type=mesh.CellType.triangle,
)

# %% [markdown]
# ## Set the material and supports
#
# Use first-order displacement and the bounded fourth-order AT1 damage
# model. For this AT1 formulation we choose the fracture toughness from
# the tensile strength $\sigma_t$ and Poisson's ratio $\nu$ using
# $K_{Ic}=\sigma_t\sqrt{2\ell/(1-\nu^2)}$.
#
# Fix only horizontal motion at the centre. The iceberg can move vertically
# against the buoyancy supplied by the ocean. Damage is free on every edge.

# %%
model = kr.base.Simulation(msh)
model.order = 1
model.quad_degree = 2
p = model.params
p.H.value = H
p.l.value = ell
p.σt.value = 100e3  # Pa
p.Kic.value = float(p.σt.value) * np.sqrt(2 * ell / (1 - float(p.ν.value) ** 2))


def symmetry(V):
    return [
        kr.boundaryconditions.get_zero_bc(V.sub(0), lambda x: np.isclose(x[0], 0.0))
    ]


model.setup(
    kr.momentum.elastic.Elasticity,
    kr.damage.higherorder.AT1Bounded,
    [symmetry, lambda V: []],
)

# %% [markdown]
# ## Solve for the adjustment
#
# Start with the stress of an infinite floating shelf. Its stress at the
# newly exposed end differs from the ocean traction. Kraken alternates
# between elastic equilibrium and damage until the damage field converges.
# The displacement is relative to this initial state.

# %%
model.momentum.initial_infinite_shelf()
flag, iterations = model.fixed_point()
if flag not in (1, 4):
    raise RuntimeError(
        f"Elastic solve failed with flag {flag} after {iterations} iterations"
    )

# %% [markdown]
# ## Inspect the solution
#
# Open `outputs/iceberg/iceberg.xdmf` in ParaView. Colour by `damage`
# ($0$ is intact and $1$ is fully damaged) or the vertical component of
# `displacement_mm`. The mesh stays in its original position. The fields
# are written on that mesh, with coordinates in units of $H$.
#
# With these parameters the peak damage is about 0.21. The exposed end
# moves down by about 6 mm while the centre rises by about 3 mm.
# The black contour in the figure marks zero vertical displacement.

# %%
out = Path("outputs/iceberg")
out.mkdir(parents=True, exist_ok=True)
displacement_mm = model.momentum.u * (1000 * p.uc)
kr.plotting.write_xdmf(
    str(out / "iceberg.xdmf"),
    msh,
    [model.damage.d, displacement_mm],
    ["damage", "displacement_mm"],
)

damage = kr.plotting.scalar_to_array(msh, model.damage.d)
peak = comm.allreduce(damage.max(initial=0.0), op=MPI.MAX)
if comm.rank == 0:
    print(f"Converged in {iterations} iterations. Peak damage = {peak:.3f}")
