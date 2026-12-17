# Moving 3D rift with second-order AT1

Run these examples from the Kraken source directory using DOLFINx 0.9, real PETSc, mpi4py, NumPy and a C compiler. The wrapper builds the two C extensions and saves the material grid axes. Each experiment needs a new output directory. By default it uses three MPI ranks. Set NP or PYTHON to select the rank count or interpreter.

```bash
bash scripts/run_rift200.sh results fast onsetWide
bash scripts/run_rift200.sh results halfDt z10
bash scripts/run_rift200.sh results s100 s100wide
bash scripts/run_rift200.sh results tests200
python3 scripts/check_updated3d.py results/tests200
```

An equivalent direct command for the small 200 m case is

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 setup.py build_ext --inplace
python3 scripts/make_rift_grids.py --out axes
mpirun -n 3 python3 scripts/viscorift3d.py \
    --wet --updated --second --free-float --Kic 546.04 --ell 10 \
    --axes-file axes/strip.json --seed 300 --ramp-mm 5 --ramp-days .4 \
    --steps 10 --hold-days .08 --hold-steps 2 --safe-after 400 \
    --max-its 600 --checkpoint-every 9 --out small200
```

## Model

Use `--updated --second` for the updated Lagrangian Q1 Maxwell–Glen solver with first-order Jaumann rotation and Kraken's bounded lower-order AT1. The irreversible damage field is scalar Q1, with free normal derivative on the exterior. Its local crack density is \(3(d/\ell + \ell |\nabla d|^2)/8\). There is no auxiliary Laplacian. The code retains the rotation, ice mass conservation, moving water loads and convergence checks described in [updated3d.md](updated3d.md). The original `--updated` option alone still selects fourth-order AT1.

The shelf measures 1200 by 600 by 200 m in the x, y and z directions. The base starts at z = 0 and the waterline is at 180 m. A fully damaged strip extends from x = 0 to 300 m through the thickness between y = −5 and +5 m. The damage lower bound preserves the starter. Damage may grow anywhere. The refinement pattern assumes forward propagation along y = 0 and will underresolve fracture that turns into the coarse cells. The grid moves with the material throughout the calculation. There is no remeshing.

At y = ±300 m the prescribed side displacements are ±Δ(t)(1 − X/1200)/2, where X is the reference position. The prescribed Δ is the relative opening at the loaded edge of these faces. Actual crack aperture is a separate quantity. For wet runs, `--free-float` retains only the x pin at (1200, 300, 0) in addition to the side conditions. This lets flotation restore vertical translation and pitch. Omit the flag to restore the old additional x and z constraints. Use `--equilibrium-only` for an initial gravity and water equilibrium calculation with no creep increment.

The material parameters are E = 9.33 GPa, ν = 0.325, n = 3, A = 3.56 × 10⁻²⁵ Pa⁻³ s⁻¹, ice density 900 kg m⁻³, water density 1000 kg m⁻³ and ℓ = 10 m. The nominal homogeneous uniaxial AT1 onset strength for the energy convention in this solver is

\[
  \sigma_t = \sqrt{3 E G_c/(8\ell)}
           = K_{Ic}\sqrt{3(1-\nu^2)/(8\ell)} .
\]

This follows from the first variation at d = 0 with quadratic degradation. The earlier 250 kPa √m gives 45.8 kPa. The 200 m propagation cases use 546.04 kPa √m for a nominal 100 kPa. The actual local initiation criterion depends on the stress split and water pressure. Changing toughness also changes fracture energy.

## Resolution and load histories

| Input | Hexahedra | Width of largest y cell | Use |
| --- | ---: | ---: | --- |
| strip | 55 × 15 × 11 | 116.8 m | fast, halfDt, pin and oldK |
| stripWide | 55 × 23 × 11 | 59.4 m | onsetWide |
| stripZ | 55 × 15 × 20 | 116.8 m | z10 |
| path10 | 78 × 15 × 17 | 116.8 m | s100 |
| path10wide | 78 × 23 × 17 | 59.4 m | s100wide |

The first three meshes have 10 m spacing for 270 ≤ x ≤ 600 m and |y| ≤ 25 m. The largest x cell is 80 m. The first two have 10 m vertical spacing at the base and surface, increasing to 30 m inside. The z10 variant uses 10 m throughout. The two longer runs resolve 220 ≤ x ≤ 780 m at 10 m with 5 m spacing near the surfaces. The JSON files list every nodal plane in metres. Custom files need monotonically increasing x, y and z vectors, symmetric y with an odd cell count, x and z starting at zero, and a plane at the starter tip.

The fast pair applies 5 mm over 0.4 days then holds for 0.08 days with a 0.04 day step. The halfDt control uses 0.02 day steps. The s100 pair applies 10 mm over 10 days in daily steps then holds for two days in half-day steps. These are prescribed scenarios. Interpreting the difference as a pure loading-rate effect would conflate amplitude, rate, vertical spacing, and time discretisation.

## Front and output

Each field file contains material axes in metres, cumulative nodal displacements in mm and nodal damage. Reconstruct current positions with X + 0.001 u_mm. At each z plane the d = 0.8 front is the first descending crossing along the material centreline from the mouth, using linear interpolation. Check for damage disconnected from the starter separately. The legacy front80_mean_m column is the arithmetic mean across nodal planes. New runs also write front80_depth_mean_m, the trapezoidal mean over height, appropriate to unequal layer thicknesses.

A run is complete when the number of rows in steps.csv equals the number of scheduled states in config.json and the driver finishes successfully. Only committed steps are written. `--max-its` sets the staggered iteration budget and `--safe-after` selects when to stop Anderson mixing and apply safeguarded corrections. They leave the force, irreversibility and damage tolerances unchanged.
