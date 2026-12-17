# Full 3D elastic rift in Kraken

The solver uses a hexahedral volume mesh, three displacement components and a damage field that varies in all three directions. The optional fourth-order formulation adds a scalar Laplacian. All load steps are quasi-static. The geometry and initial elastic strain stay fixed.

## Build and run

Start from the Kraken repository root in an environment with **DOLFINx 0.9**, real double precision PETSc with GAMG and MUMPS, MPI, NumPy, mpi4py, petsc4py, Matplotlib, ADIOS2 with MPI, adios4dolfinx 0.9 and a C compiler. Use the same MPI implementation for the Python packages and launcher. The tests here used DOLFINx and Basix 0.9.0, PETSc 3.22.5, petsc4py 3.22.4, mpi4py 4.0.3, adios4dolfinx 0.9.6 and Python 3.13 on Linux. JAX is optional for this solver.

The following commands build both C extensions in place, run the material and affine patch tests and launch a 5 m wet run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 setup.py build_ext --inplace
python3 -c 'from kraken.momentum import _elastic3d'
python3 tests/test_elastic3d.py
mpirun -n 2 python3 tests/test_elastic3d_patch.py
mpirun -n 3 python3 scripts/rift3d.py --wet --out output_wet5
```

Each run writes to a fresh directory. An editable installation with `python3 -m pip install -e . --no-build-isolation` can also build the extension where pip and setuptools are available. From a machine using Slurm, use the MPI launcher configured for the allocation. Extra BLAS threads per rank cause unnecessary contention here.

### Reproduce the main cases

```bash
python3 scripts/rift3d.py --cells 24 13 4 --wet --out output_wet10
mpirun -n 2 python3 scripts/rift3d.py --out output_dry5
mpirun -n 5 python3 scripts/rift3d.py --wet --cells 96 31 16 --grade-y --out output_wet2p5
mpirun -n 3 python3 scripts/rift3d.py --wet --fourth --out output_fourth5
python3 scripts/rift3d.py --wet --cells 24 13 4 --plain --solver lu --loads 0 .4 .5 .6 .7 .8 .9 1 --out output_lu
```

For the 10 m dry and fourth-order cases use the same flags as for 5 m with `--cells 24 13 4` on one rank. To run an opening gradient, add e.g. `--tilt 0.3`. The tested dry and wet comparisons all use zero tilt. To reduce output, `--no-fields` collects just the two rows bracketing the centre plane for the front diagnostics and skips field files. It leaves no restart snapshots.

### Resume and visualise

Each NPZ is an accepted equilibrium. To continue, specify the same geometry, material, wet/dry flag and formulation. Keep the opening sequence through the saved level, then add new levels. The original directory must contain its config.json. The continuation uses a different output directory and can change the MPI rank count. The last damage bound and the elastic displacement are restored. The mixed auxiliary field is recovered in the next damage solve.

```bash
mpirun -n 3 python3 scripts/rift3d.py --wet --restart-from output_wet5/step007.npz --out output_continue
python3 scripts/view_rift3d.py output_wet5 --paraview pv5 --still load1.png --opening 1 --movie wet5.mp4
```

The viewer needs NumPy, SciPy, Matplotlib and VTK. FFmpeg with H.264 is needed only for the movie. The viewer can run in a separate Python environment. Load `pv5/rift.pvd` in ParaView. The time coordinate is imposed opening in mm. A Contour of `damage` at 0.8 and a Slice normal to y at y = 0 show the front. The grid uses metres and `displacement_mm` uses millimetres. Use a warp scale of 0.001 for physical displacements on this grid.

Each snapshot contains coordinate vectors x, y, z in metres, scalar `opening_mm`, `damage[ix,iy,iz]`, displacement `u_mm[ix,iy,iz,component]`, and `front80[iz]` in metres. The latter is the first downward crossing of 0.8 along x starting from the mouth on the y = 0 plane, interpolated within the trilinear element. The reported mean is the arithmetic mean over vertical nodes. The CSV also reports 0.5 and 0.9 thresholds. The finite width of a phase field places the initial contour slightly ahead of the nominal seed.

## Experiment

The default slab spans x = 0 to 240 m, y = −60 to 60 m and z = 0 to 40 m. The initial rift is a through-thickness band, one cell wide, with d = 1 at the two bounding node layers up to x = 60 m. Odd ny places the band centre at y = 0. A single layer of damaged nodes had two equivalent opening directions, and small numerical perturbations could select either adjacent element. No constraint steers the growing tip. A zero-opening solve establishes the diffuse damage profile before loading. The seed length must coincide with an x mesh plane. The graded grid holds the central transverse spacing at about hx within two regularisation lengths and stretches it smoothly farther away.

The imposed relative opening at the two long sides is

```text
u_y(x, ±W/2, z) = ± (Delta/2) (1 − x/L) [1 + tilt (2z/H − 1)].
```

Delta is the relative side displacement at x = 0 and mid-height. It is a loading parameter, distinct from the opening measured across the rift. Prescribing a taper stabilises incremental advance in the strip. At x = L and y = W/2, x and z displacement vanish at the bottom corner, and x displacement vanishes at the top corner to remove the remaining rigid motions. Other components are free apart from the external loads. The slab is stationary under small strain. There is no creep, inertia or moving mesh.

The dry test starts stress free without gravity or pressure. The wet test uses Kraken's initial infinite-shelf strain, full gravity, exterior hydrostatic traction on the initial geometry and hydrostatic crack pressure below z = 0.9 H. Both water levels are fixed. The pressure shift is applied locally in the positive energy and stress, without modelling water transport or connectivity. The initial normal stresses in x, y, z are (2T − P, T − P, −P), with P = ρᵢg(H − z) and T = (1 − ρᵢ/ρw)ρᵢgH/4. The elastic solve re-equilibrates this state on the finite, supported slab. Several loads change between wet and dry cases, so their difference cannot be attributed to water pressure alone.

Material values are E = 9.33 GPa, ν = 0.325, ρᵢ = 900 kg/m³, ρw = 1000 kg/m³, g = 9.81 m/s², ℓ = 10 m, and K_Ic = 250 kPa√m, giving Gc = K_Ic²(1−ν²)/E. The residual stiffness is 1e−12. These are exploratory settings. In particular, ℓ/H = 0.25 is large. Neither AT1 option uses a separate tensile-strength threshold. The two crack-density formulations can have different nucleation behaviour at the same ℓ and Gc.

## Numerical method and cost

* Use `kraken.momentum.elastic3d.Elasticity3D`. The original elastic UFL no-tension path uses a plane-strain eigensystem for a 3×3 tensor. The new compiled kernel diagonalises the full shifted strain including xy, yz and xz. It evaluates Kraken's four no-tension branches, the undegraded positive energy, degraded stress and consistent 6×6 tangent at quadrature points. Pressure is removed after evaluating the shifted stress. The numerical material test checks all branches against independent NumPy principal stresses, energies and stress differences.
* The volume elements are trilinear Q1 for displacement and damage with 2×2×2 Gauss points. This is a quadrature choice, particularly for the nonlinear split. The 3D driver avoids the cost of full quadratic displacement. The default damage equation is Kraken's bounded second-order AT1. The fourth-order option subclasses `higherorder.AT1Bounded` and sets the auxiliary Laplacian to zero on every exterior face. Both use the previous accepted damage as lower bound and 1 as upper bound.
* Each stagger takes one Newton correction for displacement and solves the reduced-space damage variational inequality. The displacement solver uses CG and PETSc GAMG with the six rigid body modes supplied. Damage uses CG/Jacobi for the scalar equation and GMRES/block Jacobi for the mixed equation. Use `--solver lu --plain` for fresh MUMPS solves without acceleration.
* The accelerated path reuses the preconditioner, refreshes the Jacobian during rapid growth and periodically near equilibrium, and mixes up to five recent iterates with guarded Anderson extrapolation. The actual stress and residual are always evaluated at the current fields. The default inner CG relative tolerance is 3×10⁻⁴. The outer stopping tests require a nodal damage increment ≤ 2×10⁻⁵ and a freshly assembled dimensionless free-force residual norm ≤ 10⁻⁷, plus successful linear and VI solves. The latter norm is an absolute algebraic criterion, so reassess it when changing scales or mesh. Unconverged steps are not written.
* If active-set changes lead to oscillation, try `--safe-after 30` to switch to fresh tangents, a directional line search and no mixing after 30 iterations. Its default of 350 leaves this switch inactive at the usual iteration cap. Use smaller load increments if needed, restarting from the last accepted state. The CLI also accepts `--max-its`, `--pc-period`, `--tol`, `--ftol`, and `--ksp-rtol`.
* Each log gives setup and total elapsed times inside the driver. CSV `solve_s` excludes setup and field output. Peak memory is Linux process high-water RSS. The sum of per-rank peaks is conservative because peaks may occur at different times and shared pages can be counted repeatedly. The full output gathers four nodal values per point on rank zero. For larger runs, account for that extra memory or use `--no-fields`. The assembled matrices, multigrid hierarchy and 36 tangent coefficients per quadrature point still cost memory.

### Compare a single fresh mechanical solve

Run both commands on one rank using the same saved state at 0.9 mm. The benchmark measures a single correction towards 1 mm including residual and matrix assembly and preconditioner or factor construction. It reports the true relative linear residual and saves the correction in mm in coordinate order. It does not advance damage.

```bash
python3 scripts/bench_rift3d.py --wet --solver amg --ksp-rtol 1e-8 --restart-from output_wet5/step006.npz --out bench_amg
python3 scripts/bench_rift3d.py --wet --solver lu --restart-from output_wet5/step006.npz --out bench_lu
```
