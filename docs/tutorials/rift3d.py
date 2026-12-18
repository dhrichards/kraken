# %% [markdown]
# # A viscoelastic rift in 3D
#
# Pull the two sides of a floating block apart, pause, then pull again.
# The pause lets us see creep while the imposed displacement stays fixed.
# A short rift already cuts through the thickness at one end.
#
# ![Damage on the moving mesh before and after the final opening increment](images/rift.png)
#
# Run `python3 docs/tutorials/rift3d.py` from the repository root.
# For two MPI ranks use `mpirun -n 2 python3 docs/tutorials/rift3d.py`.
#
# <a href="rift3d.py" download>Download the Python example</a>

# %%
from functools import partial
from pathlib import Path

import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

import kraken as kr
from kraken.numerics.maths_functions import rate_factor_np

# %% [markdown]
# ## Make a floating block
#
# The rift runs along $x$ and opens in $y$. The base is at $z=0$.
# Divide lengths by the thickness $H$ when constructing the mesh.
# The 16 × 11 × 4 hexahedra have 5 m sides. An odd number across the
# block places the centreline halfway between two rows of nodes.
# To use P1 tetrahedra on the same grid, change `cell_type` below to
# `mesh.CellType.tetrahedron`. Each brick then splits into six tetrahedra.

# %%
comm = MPI.COMM_WORLD
L, W, H = 80.0, 55.0, 20.0  # m
seed_length = 20.0  # m
ell = 10.0  # m
h = ell / 2
msh = mesh.create_box(
    comm,
    [[0.0, -W / (2 * H), 0.0], [L / H, W / (2 * H), 1.0]],
    [round(size / h) for size in (L, W, H)],
    cell_type=mesh.CellType.hexahedron,
)

# %% [markdown]
# Use first-order elements, degree-two quadrature and bounded
# second-order AT1. For a nominal tensile strength of 100 kPa the
# second-order relation $K_{Ic}=\sigma_t\sqrt{8\ell/[3(1-\nu^2)]}$
# gives approximately 546 kPa $\sqrt{\mathrm{m}}$. The temperature sets
# the rate factor for Glen creep with exponent three.

# %%
model = kr.base.Simulation(msh)
model.order = 1
model.quad_degree = 2
p = model.params
p.H.value = H
p.l.value = ell
p.Kic.value = 546.04e3  # Pa sqrt(m)
p.T.value = -10.0  # degrees Celsius
p.A0.value = float(rate_factor_np(float(p.T.value)))
p.n.value = 3.0
p.dt.value = 0.0

# %% [markdown]
# ## Prescribe the opening
#
# Hold $u_x=0$ at the back ($x=L$). Pull the two long sides uniformly
# in opposite directions, each by half the specified opening. We can
# change the two constants between steps without rebuilding the solver.
# Gravity and ocean pressure act on the floating block. Vertical motion is free.
#
# With `total=True` the boundary values specify total displacement.
# Repeating a value holds the sides still. The solver rotates the elastic
# strain with the material using the Jaumann correction.

# %%
upper = fem.Constant(msh, 0.0)
lower = fem.Constant(msh, 0.0)


def supports(V):
    back = kr.boundaryconditions.get_zero_bc(
        V.sub(0), lambda x: np.isclose(x[0], L / H)
    )
    bcs = [back]
    for y, value in [(W / 2, upper), (-W / 2, lower)]:
        faces = mesh.locate_entities_boundary(
            msh, 2, lambda x, side=y: np.isclose(x[1], side / H)
        )
        dofs = fem.locate_dofs_topological(V.sub(1), 2, faces)
        bcs.append(fem.dirichletbc(value, dofs, V.sub(1)))
    return bcs


momentum = partial(kr.momentum.TensorQuadrature, total=True, wet=True, inertia=False)
model.setup(momentum, kr.damage.lowerorder.AT1, [supports, lambda V: []])
model.momentum.initial_infinite_shelf()

# %% [markdown]
# ## Seed a through-thickness rift
#
# Set $d=1$ on the two rows beside the centreline from $x=0$ to 20 m
# at every depth. Accept this field as the lower bound for irreversible
# damage. Keep a copy of the original coordinates to measure growth
# independently of the motion of the mesh.

# %%
damage = model.damage
X = damage.D.tabulate_dof_coordinates() * H
seed = (X[:, 0] <= seed_length + 1e-8) & (np.abs(X[:, 1]) <= h / 2 + 1e-8)
damage.d.x.array[seed] = 1.0
damage.d.x.scatter_forward()
damage.timestep()

# %% [markdown]
# ## Load, hold and reload
#
# First equilibrate at zero elapsed time. Each subsequent step lasts
# 0.1 days. Convert the opening from millimetres to metres and divide by
# Kraken's displacement scale. After a converged solve, `model.timestep()`
# updates the strain history and moves the mesh once.
#
# Flag 4 indicates convergence with damage on the base. Our starter
# already reaches the base, so both 1 and 4 are successful here.

# %%
openings_mm = [0.0, 0.25, 0.50, 0.50, 0.50, 0.75]
step_days = 0.1
out = Path("outputs/rift")
out.mkdir(parents=True, exist_ok=True)
m = model.momentum

for step, opening in enumerate(openings_mm):
    days = step * step_days
    p.dt.value = 0.0 if step == 0 else step_days * 86400
    half_opening = 0.5 * opening * 1e-3 / (H * p.ucstar_float)
    upper.value = half_opening
    lower.value = -half_opening

    flag, iterations = model.fixed_point()
    if flag not in (1, 4):
        raise RuntimeError(f"Rift step {step} failed with flag {flag}")
    model.timestep()

    extent = X[damage.d.x.array >= 0.8, 0].max(initial=0.0)
    extent = comm.allreduce(extent, op=MPI.MAX)
    if comm.rank == 0:
        print(
            f"Day {days:.1f}, opening {opening:.2f} mm, furthest d >= 0.8 at {extent:.1f} m"
        )

    kr.plotting.write_xdmf(
        str(out / f"rift_{step:02d}.xdmf"),
        msh,
        [damage.d, m.u_prev_time * (1000 * p.uc), m.q[1] * (1e6 * p.ucstar)],
        ["damage", "displacement_mm", "viscous_yy_microstrain"],
        t=days,
        quadrature_degree=model.quad_degree,
    )

# %% [markdown]
# ## Read the result
#
# Open the `outputs/rift/rift_*.xdmf` series in ParaView. Compare the
# cell-averaged transverse viscous strain at days 0.2 and 0.4, when both
# openings are 0.50 mm. Then colour by `damage` and look along $z$ to see
# how far the rift has advanced after reloading. The mesh already includes
# the displacement and its coordinates are scaled by $H$.
#
# The printed distance is the largest original $x$ with $d\geq0.8$ at
# any depth. It estimates the tip to the nearest mesh interval while there
# is a single connected rift. A separate crack ahead would also count.
#
# In the hexahedral run, the peak cell average of `viscous_yy_microstrain`
# rises from 0.48 to 1.18 during the hold. The damaged length stays at
# 20 m during that interval and reaches 80 m in the last step. Try changing
# the last opening to 0.50 mm to continue the hold instead.
