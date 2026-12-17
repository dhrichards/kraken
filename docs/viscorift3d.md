# Full 3D Maxwell–Glen rift in Kraken

For moving Q1 hexahedra with Jaumann rotation and fourth-order AT1, see [updated3d.md](updated3d.md). The examples below use fixed geometry.

## Run a case

Start in the repository root with the DOLFINx 0.9 environment described in [rift3d.md](rift3d.md). Use an MPI launcher consistent with DOLFINx. Rebuild both extensions after applying the patch or changing their shared header.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PYTHONPATH"
python3 setup.py build_ext --inplace --force
python3 -c 'from kraken.momentum._elastic3d import maxwell'
python3 tests/test_maxwell3d.py
mpirun -n 2 python3 tests/test_maxwell3d_patch.py
mpirun -n 3 python3 scripts/viscorift3d.py --wet --ramp-days 10 \
    --steps 40 --hold-days 2 --hold-steps 20 --cell-fields \
    --checkpoint-every 20 --out run10
```

This example gives 40 increments from 0 to 2 mm over ten days and then 20 hold steps. The first solve equilibrates the initial state at time zero with creep disabled. Subsequent steps use physical time. Each case uses a fresh output directory.

* A cheap pilot uses `--cells 24 13 4` and one rank. The default grid is `48 25 8`. For the finer grid use `--cells 96 31 16 --grade-y --lift --safe-after 35 --max-its 450`. Grading keeps 2.5 m cells near the plane and stretches them laterally away from it.
* Select `--fourth` for Kraken's mixed bounded fourth-order AT1 with zero auxiliary Laplacian on every exterior face. The default is bounded second-order AT1. Both use instantaneous positive energy and the previous accepted damage as lower bound.
* Set `--A` in Pa⁻³ s⁻¹. The default 3.56e-25 is prescribed directly. No temperature equation or temperature conversion is active. The exponent is fixed at 3.
* Set `--ramp-mm 0` to hold the supports fixed throughout. Omit `--wet` for a dry test with no prestress, gravity or pressure. Use `--hold-days 0` to stop at the ramp end.
* `--no-fields` writes scalar diagnostics only. `--cell-fields` and `--checkpoint-every N` require field output. For large problems keep them off unless needed.

## Geometry and model

The wet experiment uses the same 240 × 120 × 40 m slab, side taper, three scalar anchors, flotation level at 0.9H and shelf prestress as [the elastic case](rift3d.md). The initial 60 m through-thickness starter band has width one element, so its physical width changes with resolution. Damage is free to vary in x, y and z. At zero tilt the sides carry `u_y = ± Δ(t)(1 − x/L)/2`. The reported opening Δ is the relative side displacement at x = 0. Gravity, hydrostatic exterior loads and crack pressure stay active during ramp and hold. The water pressure uses fixed geometry without tracking connectivity or drainage.

The material inputs are E = 9.33 GPa, ν = 0.325, ℓ = 10 m, K_Ic = 250 kPa√m, ρᵢ = 900 kg/m³, ρw = 1000 kg/m³ and gravity 9.81 m/s². At all eight Gauss points of every Q1 hexahedron, the dimensional backward Euler equations are

$$
\begin{aligned}
\varepsilon^e_{k+1}&=\varepsilon^e_0+\operatorname{sym}\nabla u_{k+1}-q_{k+1},\\
e &=\varepsilon^e_{k+1}+p_w I/(3K),\\
\widetilde\sigma &=g(d)\sigma_+(e)+\sigma_-(e)-p_w I,\qquad
s=\operatorname{dev}\widetilde\sigma,\\
q_{k+1}-q_k&=\Delta t\,A\,(\tfrac12 s:s)s.
\end{aligned}
$$

Here q is viscous strain, p_w is water pressure and K is the bulk modulus. The positive energy driving damage uses the returned, pressure-shifted elastic strain. The degraded stress drives creep. The residual stiffness in g(d) = (1 − κ)(1 − d)² + κ is κ = 10⁻¹². The stress unit is p_c = ρᵢgH = 353.16 kPa, the strain unit is p_c/μ and the time unit is 1/(A μ p_c²) = 6396.924 s for these inputs.

In the principal frame of the shifted trial strain the implicit update reduces to the scalar root a = Δt* (s*:s*)/2. A bracketed Newton solve with a check on the active branch gives the elastic strain and stress. The consistent 6 × 6 tangent differentiates both the scalar root and the principal directions. The plane-strain and 3D kernels share the same four no-tension branches in `kraken/momentum/_principal.h`.

The mesh is fixed, strain is infinitesimal and motion is quasi-static. There is no advection, objective stress rotation, inertia or freeboard evolution. Elapsed time depends on the imposed loading history. These runs do not establish an intrinsic crack speed. The relatively large ℓ/H = 0.25, Q1 displacement and finite starter width warrant resolution checks before extrapolating to a real shelf.

## Cost and convergence

Creep is eliminated at each Gauss point. Six doubles per point hold accepted viscous strain on the owning rank, with separate workspace for trials. CG with GAMG and six rigid near-null modes solves for the three displacement components. The solver reuses the preconditioner and sometimes the tangent. Before calling `sim.timestep()` to commit the most recent increment, the driver checks damage bounds, variational inequality convergence, the change in damage (≤ 2 × 10⁻⁵) and a fresh free-force residual norm after the damage solve (≤ 10⁻⁷ in model units).

After `--safe-after 45` iterations the default viscoelastic algorithm stops Anderson extrapolation, forms fresh tangents and uses a directional line search. On fine meshes `--lift` spreads the initial guess for each side displacement increment smoothly through the interior and safeguards the first two corrections. Only the prescribed boundary data and pins are enforced. Failed steps terminate without writing an accepted state. Avoid oversubscribing cores with concurrent MPI solves.

## Fields and restart

`steps.csv` includes the generalised force `reaction_MN` conjugate to Δ, obtained by projecting the constrained residual on the unit taper of both side displacements. It includes exterior traction and can be negative under initial restraint. `creep_J` is end-of-step stress contracted with the viscous strain increment and integrated over the volume. `max_trace_q` is dimensionless.

The front is the first downward crossing of d = 0.8 along positive x at y = 0 at each vertical node. The mean weights all vertical nodes equally, including both endpoints. The CSV includes alternate contours at 0.5 and 0.9. Position is measured from the loaded end. Subtract the equilibrated first contour to calculate advance.

Snapshots contain the nodal fields in [rift3d.md](rift3d.md) plus `time_days` and `dt_days`. Optional cell averages include stress (kPa), viscous strain (microstrain) and positive energy (J/m³). NPZ order is xx, yy, zz, yz, xz, xy with engineering shear in strain and tensor shear in stress. Complete checkpoints add `viscous_gp[ix,iy,iz,gauss,component]` in model strain units. Gauss indices are the three low/high bits of x, y and z with z varying fastest. A complete snapshot and its `config.json` permit restarting on a different MPI partition. The mixed auxiliary field is recomputed. Use the manual driver and its NPZ restart. Kraken's multirate moving mesh and generic ADIOS restart paths are separate.

To extend the hold, retain the times and openings through the checkpoint. The example resumes at the ramp end.

```bash
mpirun -n 2 python3 scripts/viscorift3d.py --wet --ramp-days 10 \
    --steps 40 --hold-days 4 --hold-steps 40 --checkpoint-every 20 \
    --restart-from run10/step040.npz --out extended
python3 scripts/check_viscorift3d.py run10
python3 scripts/view_rift3d.py run10 --paraview pv --movie run10.mp4 --still day5.png --day 5
```

Open `pv/rift.pvd` in ParaView. Time is in days, displacement in mm and mesh coordinates in metres. Cell tensor components use xx, yy, zz, xy, yz, xz with tensor shears for strain. The movie assigns equal screen time to each saved state, so physical playback speed changes with the step size. The viewer uses NumPy, Matplotlib, SciPy, VTK and FFmpeg for movies. The independent NumPy reconstruction assumes the exterior 5 × 5 quadrature generated for the wet Q1 run by the tested DOLFINx 0.9 stack.
