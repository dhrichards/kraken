# %% [markdown]
# # Thin-edge calving
#
# Start with an intact, floating shelf in plane strain. Gravity and water
# pressure load the ice. As the front bends and the ice creeps, damage can
# develop at the surface and propagate towards the base. There is no seed
# crack or imposed opening.
#
# ![Damage near the surface in the first step and along the front at the stopping point](images/calving.png)
#
# This example adapts [iceshelf.py from Icebergpaperfigures](https://github.com/dhrichards/Icebergpaperfigures/blob/94e5f02dc5236926ae9ca88bc73276f907e470ff/scripts/iceshelf.py).
# It uses a shorter shelf, a larger regularisation length and Kraken's
# compiled `TensorQuadrature` solver to keep the run small.
# Run `python3 docs/tutorials/iceshelf_calving.py` from the repository root.
#
# <a href="iceshelf_calving.py" download>Download the Python example</a>

# %%
from pathlib import Path

import numpy as np
import ufl
from dolfinx import mesh
from mpi4py import MPI

import kraken as kr
from kraken.numerics.maths_functions import rate_factor_np

# %% [markdown]
# ## Choose the resolution
#
# The shelf is 500 m thick and 2.5 km long. The coordinates below are
# $(x/H,z/H)$, with $z=0$ at the base. Aim for $h=\ell/2$ in the
# fracture region and roughly $0.2H$ elsewhere. Each refinement halves
# the local spacing. The two passes here take it from 100 m to 25 m.

# %%
comm = MPI.COMM_WORLD
H = 500.0  # m
length_over_H = 5.0
ell = 50.0  # m
strength = 100e3  # Pa
temperature = -10.0  # degrees Celsius

fine = ell / (2 * H)
levels = max(0, int(np.log2(0.2 / fine)))
coarse = fine * 2**levels
msh = mesh.create_rectangle(
    comm,
    [[0.0, 0.0], [length_over_H, 1.0]],
    [int(np.ceil(length_over_H / coarse)), int(np.ceil(1 / coarse))],
    cell_type=mesh.CellType.triangle,
)


def fracture_region(x):
    near_front = x[0] > length_over_H - 0.3
    near_surface = (x[1] > 0.85) & (x[0] > length_over_H - 3.0)
    return near_front | near_surface


msh = kr.meshes.refine_by_area(msh, fracture_region, levels)

# %% [markdown]
# ## Set up the shelf
#
# Follow the paper driver with quadratic displacement, degree-six
# quadrature and bounded fourth-order AT1. The density scale
# $\rho_c=0.1\rho_i$ sets the stress and time units. Changing $\ell$ at
# fixed strength also changes $K_{Ic}$ in this formulation.

# %%
model = kr.base.Simulation(msh)
model.order = 2
model.quad_degree = 6
model.tol = 5e-5
model.min_its = 1
model.max_its = 300

p = model.params
p.H.value = H
p.l.value = ell
p.T.value = temperature
p.A0.value = float(rate_factor_np(temperature))
p.n.value = 3.0
p.ρc = 0.1 * float(p.ρi.value)
p.σt.value = strength
p.Kic = ufl.sqrt(2 * p.l * p.σt**2 / (1 - p.ν**2))
p.crack_level_above_sea.value = 0.0

# %% [markdown]
# Fix the horizontal displacement at the upstream end. Constrain damage
# to zero in the coarse interior, as in the paper driver. This confines
# potential basal cracking to the last $0.3H$ while allowing surface
# cracks over the last $3H$. Start from the infinite-shelf stress field.


# %%
def upstream(V):
    return [
        kr.boundaryconditions.get_zero_bc(V.sub(0), lambda x: np.isclose(x[0], 0.0))
    ]


def intact_interior(V):
    return [kr.boundaryconditions.internal_bc(V, lambda x: ~fracture_region(x), 0.0)]


model.setup(
    kr.momentum.TensorQuadrature,
    kr.damage.higherorder.AT1Bounded,
    [upstream, intact_interior],
)
model.momentum.initial_infinite_shelf()

# %% [markdown]
# ## Advance the moving mesh
#
# Both paths start with damage active and $\Delta t^*=0.01$, where
# $\Delta t^*=\Delta t/\tau$. The default uses backward Euler for the
# first step and adaptive BDF2 afterwards. `advance_multirate()` already
# advances the mesh and the material history.
#
# Set `adaptive = False` to follow the ordinary stepping in `iceshelf.py`.
# That path tries $\Delta t^*=2$ from step two, regrows the step after a
# retry, and needs one explicit `model.timestep()` per successful solve.
# Use the accepted time increment for the clock in either case.

# %%
adaptive = True
max_steps = 1500
p.dt.value = 0.01 * p.τ_float
if adaptive:
    model.enable_multirate(max_dtstar=32.0)

out = Path("outputs/calving")
out.mkdir(parents=True, exist_ok=True)
time_s = 0.0

for step in range(1, max_steps + 1):
    if step == 2:
        model.max_its = 150
    if adaptive:
        result = model.advance_multirate()
        flag = result.flag
        time_s += result.dtstar * p.τ_float
    else:
        if step == 2:
            p.dt.value = 2.0 * p.τ_float
        flag, iterations = model.solve_timestep(stop_bottom=False)
        if flag not in (1, 4):
            raise RuntimeError(f"Shelf step {step} failed with flag {flag}")
        dt = float(p.dt.value)
        time_s += dt
        model.timestep()
        p.dt.value = min(1.1 * dt, 2.0 * p.τ_float)

    days = time_s / 86400
    if step == 1 or step % 10 == 0 or step == max_steps or flag == 4:
        kr.plotting.write_xdmf(
            str(out / f"shelf_{step:04d}.xdmf"),
            msh,
            [model.damage.d, model.momentum.u_prev_time * (1000 * p.uc)],
            ["damage", "displacement_mm"],
            t=days,
        )
        if comm.rank == 0:
            print(f"Saved step {step} at {days:.4f} days")

    if flag == 4:
        if comm.rank == 0:
            print(f"Bottom damage criterion reached at {days:.4f} days")
        break
else:
    if comm.rank == 0:
        print(f"Stopped at {max_steps} steps before reaching the bottom criterion")

# %% [markdown]
# ## Interpret the stopping point
#
# In ParaView, open the `outputs/calving/shelf_*.xdmf` series and colour
# by `damage` on a fixed scale of 0 to 1. Compare the surface at the first
# step with the region near the front in the final step. The coordinates
# already include mesh motion. Multiply them by $H$ to obtain metres.
#
# Flag 4 means the converged field has $\sqrt{\int_{\rm base} d^2\,ds}>0.05$
# in scaled coordinates. In the example run this happens after about
# 63.5 days. At this coarse resolution the damaged band follows the front
# face down to the base. The flag alone cannot tell us whether a distinct
# iceberg has detached. Kraken leaves the damaged ice in the mesh.
#
# For a finer experiment, set `length_over_H = 10.0` and `ell = 5.0`
# to match the paper driver's default geometry and length scale. This
# tutorial keeps the target spacing at $h=\ell/2$ in the refined region.
# Both the mesh spacing and the toughness change in this experiment,
# so the stopping time can change too.
