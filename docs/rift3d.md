# Moving-mesh 3D rifts

The elastic and viscoelastic drivers use the same [TensorQuadrature solver](api/momentum.md).
Both move the mesh after each accepted load step and apply a first-order Jaumann
rotation. The displacement and damage fields use Q1 hexahedra. In the elastic
driver every opening increment has zero duration, so the viscous strain increment
vanishes. The viscoelastic driver uses physical time during the ramp and hold.

## Run a case

Use the [DOLFINx 0.9 environment](install.md) with real double precision PETSc,
MPI and a C compiler. From the Kraken repository root run the following commands
with new output directories.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 setup.py build_ext --inplace --force
mpirun -n 2 python3 tests/test_updated3d_patch.py

case_args=(--wet --second --free-float --box 80 50 20 --seed 20 \
  --cells 16 11 4 --ell 10 --Kic 546.04)
python3 scripts/rift3d.py "${case_args[@]}" --loads 0 .333 .667 --out elastic
mpirun -n 2 python3 scripts/viscorift3d.py "${case_args[@]}" \
  --ramp-mm 1 --steps 3 --ramp-days .4 --hold-days .08 --hold-steps 1 \
  --cell-fields --checkpoint-every 1 --out visco
python3 scripts/check_updated3d.py visco
```

The example uses a small 80 × 50 × 20 m shelf. For a graded grid see the
[200 m thick shelf](rift200.md). By default the drivers use a 240 × 120 × 40 m
box with 48 × 25 × 8 cells and a 60 m through-thickness starter. An odd transverse
cell count centres the starter on a column of cells. The tip must fall on an
x mesh plane. At zero tilt, the two long sides have prescribed displacements
\(u_y = \pm \Delta(t)(1-X/L)/2\). The opening \(\Delta\) is in millimetres
at the loaded end. The crack aperture evolves with the solution.

- Both scripts default to bounded second-order AT1. Use `--fourth` for mixed
  fourth-order AT1. Older viscoelastic commands with `--updated` alone still
  select fourth order, and `--updated --second` retains second order.
- `--wet` includes prestress, gravity and water pressure. With `--free-float`
  the ocean restores heave and pitch. Dry runs use the mechanical loading alone.
- For a timed run, `--A` sets the Glen rate factor in Pa⁻³ s⁻¹ (default
  3.56 × 10⁻²⁵). Set `--ramp-mm 0` for stationary supports or `--hold-days 0`
  to stop at the end of the ramp. The exponent is 3.
- Use `--no-jaumann` to disable the spin correction for a diagnostic run.
  Mesh motion remains active.

## Convergence

Both drivers share the [2D convergence criteria](api/momentum.md#convergence-and-retries)
for the creep return, bounded AT1 and coupled stopping checks. Each driver stops if a prescribed
load step fails to converge. Use `--tol` for the normalised L2 damage change
(default 5e-6), `--ftol` for the absolute nonlinear force tolerance (default
1e-10) and `--max-its` for the outer limit (default 300). The output keeps
the maximum nodal change in `dd_inf` and records the stopping quantities in
`dd_l2` and `force_limit`.

## State update

The unknown is cumulative displacement on material labels. At a trial iterate, the current displacement minus its accepted value gives the increment. In dimensional variables let
\[
 L=\nabla_{x_n}(u_{n+1}-u_n),\qquad W=\tfrac12(L-L^T).
\]
The local backward Euler solve uses the predictor and return
\[
 e_{\mathrm{tr}}= e_n+\operatorname{sym} L+W e_n-e_n W,
 \qquad e_{n+1}=e_{\mathrm{tr}}-\Delta q,\qquad
 \Delta q=A\Delta t\,\tfrac12(s:s)\,s.
\]
Here \(e\) is elastic strain and \(s\) is the deviator of the final degraded stress. This is the first-order Jaumann correction used in the plane-strain tensor solver. Viscous strain is also rotated as a diagnostic. The accepted elastic strain suffices for material history. Eight volume Gauss points per element store the local tensors. The global solution has no new nodal rheology variables.

During each step the momentum and damage forms are evaluated on the last accepted geometry. Exterior water pressure uses the trial elevation. Its normal is on the accepted geometry. Crack pressure uses the accepted Gauss point elevation, following the tensor formulation. Water level is prescribed at 0.9H. The initial zero-opening equilibrium uses a zero creep interval and also advances the mesh when accepted. The body force uses the initial ice mass per element divided by its current volume. Volume is integrated with the Q1 mapping. The prescribed side displacement stays attached to the initial material labels. Mesh coordinates are reconstructed from reference coordinates plus cumulative displacement after convergence. The implementation rejects nonpositive relative Jacobians at the eight Gauss points or the eight corners.

With fourth-order AT1, the mixed damage fields are continuous Q1 damage and auxiliary Laplacian. The auxiliary field is zero on the exterior and the damage VI bounds are the accepted damage and one. Crack driving energy is instantaneous. The comparison holds toughness and length fixed, so switching between AT1 formulations also changes nominal nucleation strength.

The displacement correction uses CG with GAMG. The symmetric quasi-Newton matrix retains the material tangent and vertical hydrostatic stiffness. The lateral pressure and spin derivatives are omitted from that matrix. Every residual includes all terms. The pressure stiffness stabilises the weakly restrained vertical motion. The fourth-order damage solver uses reduced-space SNES with GMRES and block Jacobi. Every accepted step checks the free force residual, damage change and bounds. Reactions and work use the geometry on which equilibrium was solved. This driver uses a prescribed time grid with quasistatic backward Euler and has no adaptive multirate stepping, inertia, pressure connectivity model, remeshing or large-rotation integration.

## Checkpoint, reconstruction and diagnostics

The axes in the NPZ files are material coordinates in metres. The displacement array is cumulative in millimetres. Current coordinates can be reconstructed as follows.

```python
import numpy as np
with np.load("visco/step003.npz") as s:
    X = np.stack(np.meshgrid(s["x"], s["y"], s["z"], indexing="ij"), axis=-1)
    x_current_m = X + 0.001 * s["u_mm"]
```

Elastic snapshots save `elastic_gp` at each step. For timed runs use
`--checkpoint-every N` to save both `elastic_gp` and `viscous_gp` every N steps
and at the end. Both arrays use model units with engineering shears.
`--cell-fields` adds volume-averaged stress, viscous strain and driving energy
for visualisation. Use `--no-fields` to write only the configuration and CSV
diagnostics and avoid gathering full fields on rank zero.

Restart with `--restart-from path/to/stepNNN.npz`, the same mesh, physics and
load history up to that step, and a fresh `--out` directory. The elastic
`--loads` sequence must include the original loads and at least one further
opening. A different MPI rank count is supported. Previous moving-mesh
checkpoints remain usable. Earlier fixed-mesh snapshots lack the elastic
history required to continue on a moving mesh.

The NumPy check independently reconstructs the deformed gradients, the rotation and creep increments, the pressure-shifted principal response, the volume-weighted cell stresses, the damage drive and the viscous work. It requires a complete run starting at equilibrium with the default ice and water densities. The affine test checks noncommuting rotation, shear, relaxation, material transport, trial rejection, volume change and cell inversion detection on a distributed mesh.
