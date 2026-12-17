# Updated Lagrangian 3D rift

The updated driver calls the [shared quadrature solver](api/momentum.md)
through the total-displacement adapter. It keeps the prescribed time grid
and original rift output format. Build the same two C extensions and use the same FEniCSx 0.9 environment as in [viscorift3d.md](viscorift3d.md). From the Kraken root, run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 setup.py build_ext --inplace
mpirun -n 2 python3 tests/test_updated3d_patch.py
mpirun -n 3 python3 scripts/viscorift3d.py --wet --updated --cells 48 25 8 \
  --ramp-days 10 --steps 20 --hold-days 2 --hold-steps 10 --out updated10
```

The option `--updated` selects Q1 displacement, Jaumann rotation and mixed fourth-order AT1 by default. Add `--second` to use the bounded, single-field second-order AT1 with the same moving geometry and rotation. See [the 200 m example](rift200.md) for mesh grading and buoyancy support. To compare on a fixed mesh use `--fourth` alone, or omit both flags for the original second-order AT1. The diagnostic `--updated --no-jaumann` keeps mesh motion and the water loads and sets the spin increment to zero. Use a new output folder for every run. Omit `--wet` only for dry checks.

## Convergence

The updated driver shares the [2D convergence and retry rules](api/momentum.md#convergence-and-retries)
for the creep return, bounded AT1 and coupled stopping checks. The prescribed
load schedule does not adapt. Use `--tol` for the normalised L2 damage change
(default 5e-6), `--ftol` for the absolute nonlinear force tolerance (default
1e-10) and `--max-its` for the outer limit (default 300). The output keeps
the maximum nodal change in `dd_inf` and records the stopping quantities in
`dd_l2` and `force_limit`. The fixed-mesh comparisons retain their own
stopping settings.

## State update

The unknown is cumulative displacement on material labels, in the same units as the fixed-grid driver. At a trial iterate, the current displacement minus its accepted value gives the increment. In dimensional variables let
\[
 L=\nabla_{x_n}(u_{n+1}-u_n),\qquad W=\tfrac12(L-L^T).
\]
The local backward Euler solve uses the predictor and return
\[
 e_{\mathrm{tr}}= e_n+\operatorname{sym} L+W e_n-e_n W,
 \qquad e_{n+1}=e_{\mathrm{tr}}-\Delta q,\qquad
 \Delta q=A\Delta t\,\tfrac12(s:s)\,s.
\]
Here \(e\) is elastic strain and \(s\) is the deviator of the final degraded stress. This is the first-order Jaumann correction used in the plane-strain tensor solver. The same 3D no-tension split, implicit Glen return, and positive energy as in the fixed case apply. Viscous strain is also rotated as a diagnostic. The accepted elastic strain suffices for material history. Eight volume Gauss points per element store the local tensors. The global solution has no new nodal rheology variables.

During each step the momentum and damage forms are evaluated on the last accepted geometry. Exterior water pressure uses the trial elevation. Its normal is on the accepted geometry. Crack pressure uses the accepted Gauss point elevation, following the tensor formulation. Water level is prescribed at 0.9H. The initial zero-opening equilibrium uses a zero creep interval and also advances the mesh when accepted. The body force uses the initial ice mass per element divided by its current volume. Volume is integrated with the Q1 mapping. The prescribed side displacement stays attached to the initial material labels. Mesh coordinates are reconstructed from reference coordinates plus cumulative displacement after convergence. The implementation rejects nonpositive relative Jacobians at the eight Gauss points or the eight corners.

With fourth-order AT1, the mixed damage fields are continuous Q1 damage and auxiliary Laplacian. The auxiliary field is zero on the exterior and the damage VI bounds are the accepted damage and one. Crack driving energy is instantaneous. The comparison holds toughness and length fixed, so switching between AT1 formulations also changes nominal nucleation strength.

The displacement correction uses CG with GAMG. The symmetric quasi-Newton matrix retains the material tangent and vertical hydrostatic stiffness. The lateral pressure and spin derivatives are omitted from that matrix. Every residual includes all terms. The pressure stiffness stabilises the weakly restrained vertical motion. The fourth-order damage solver uses reduced-space SNES with GMRES and block Jacobi. Every accepted step checks the free force residual, damage change and bounds. Reactions and work use the geometry on which equilibrium was solved. This driver uses a prescribed time grid with quasistatic backward Euler and has no adaptive multirate stepping, inertia, pressure connectivity model, remeshing or large-rotation integration.

## Checkpoint, reconstruction and diagnostics

The axes in the NPZ files are material coordinates in metres. The displacement array is cumulative in millimetres. Current coordinates can be reconstructed as follows.

```python
import numpy as np
with np.load("updated10/step020.npz") as s:
    X = np.stack(np.meshgrid(s["x"], s["y"], s["z"], indexing="ij"), axis=-1)
    x_current_m = X + 0.001 * s["u_mm"]
```

Use `--checkpoint-every N` for restart files. The accepted elastic and viscous tensors are stored as `elastic_gp` and `viscous_gp` in model units with engineering shears. Restart with `--restart-from /path/to/stepNNN.npz`, the same mesh, physics, loading history to that time and a fresh `--out` directory. A different rank count is supported. The regular benchmark snapshots contain the visualisation fields. Only runs with checkpointing enabled carry the full tensors.

A compact wet check with every step saved can be run as follows.

```bash
mpirun -n 2 python3 scripts/viscorift3d.py --wet --updated --cells 24 13 4 \
  --ramp-mm 1.2 --steps 12 --ramp-days 6 --hold-days .4 --hold-steps 2 \
  --cell-fields --checkpoint-every 1 --out wet_check
python3 scripts/check_updated3d.py wet_check
```

The NumPy check independently reconstructs the deformed gradients, the rotation and creep increments, the pressure-shifted principal response, the volume-weighted cell stresses, the damage drive and the viscous work. It requires a complete run starting at equilibrium with the default ice and water densities. The affine test checks noncommuting rotation, shear, relaxation, material transport, trial rejection, volume change and cell inversion detection on a distributed mesh.
