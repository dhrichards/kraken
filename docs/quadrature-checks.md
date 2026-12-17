# Verification of the shared quadrature solver

## Checks in the repository

See the [installation guide](install.md#check-the-installation) for the
serial and MPI test commands. These tests use small meshes. They do not
run the 5 m regularisation-length iceberg and calving tutorials.

| Question | Tests |
| --- | --- |
| Does the 2D compiled response match the reference, and do both dimensions support each solver combination and restart? | [Quadrature paths](https://github.com/dhrichards/kraken/blob/main/tests/test_quadrature.py) |
| Do the two dimensions apply the same stopping rules, including −5 and −6? | [Convergence policy](https://github.com/dhrichards/kraken/blob/main/tests/test_convergence_policy.py) |
| How are timestep growth, retries and BDF2 history handled? | [Adaptive stepping](https://github.com/dhrichards/kraken/blob/main/tests/test_multirate.py) |
| Does the 3D material update recover the expected elastic and creep responses? | [Elasticity](https://github.com/dhrichards/kraken/blob/main/tests/test_elastic3d.py) and [Maxwell creep](https://github.com/dhrichards/kraken/blob/main/tests/test_maxwell3d.py) |
| Can the distributed solver reproduce prescribed deformations and reject inverted cells? | [Elastic](https://github.com/dhrichards/kraken/blob/main/tests/test_elastic3d_patch.py), [viscoelastic](https://github.com/dhrichards/kraken/blob/main/tests/test_maxwell3d_patch.py) and [moving-mesh](https://github.com/dhrichards/kraken/blob/main/tests/test_updated3d_patch.py) patch tests |

The tests used a real float64 DOLFINx 0.9 build with PETSc 3.22, MPI,
MUMPS and GAMG. All 39 tests passed on one rank and on two ranks. The
test suite includes the 2D UFL reference, all four no-tension branches,
finite-difference tangents, linear and cubic creep, Jaumann rotation,
variable-step BDF2, mesh rejection, rollback, checkpoint recovery, and
all four combinations of nonlinear and linear mechanics solvers.

The tests inject −5 and −6 exits into the momentum and bounded damage
solvers in both dimensions. They cover the momentum stall counter,
rejection of out-of-bounds or nonfinite damage, and rollback and retry at
one fifth of the failed timestep. An independent simple-shear calculation
checks the final Newton correction.

## Archived benchmarks

The following results come from separate comparison runs with the
[archived drivers](https://github.com/dhrichards/kraken/blob/bbd74b1b2e684af66b36fa7b68e17536af12b205/docs/quadrature-checks.md).
In a direct comparison with
the original 2D C extension, all 15 outputs (three increments, three stress
components, nine tangent entries) agreed bit for bit on 32,768 sampled
points at both Δt* = 0.01 and 100.

## Matched 200 m shelf

The comparison used one MPI rank and one thread per numerical library.
The shelf is 240 m long and 200 m thick. The
3D extrusion is 10 m wide. Both sections use 5 m cells, a 10 m length
scale, 100 kPa nominal strength, degree-two quadrature, first-order
displacement, second-order bounded AT1 and no seed. The initial stress is
the intact infinite-shelf stress. Horizontal normal motion is restrained
on the end and side faces. Vertical motion is free. Both solves include
self-weight and hydrostatic loads and omit inertia.

| Measurement | Plane strain | 3D |
| --- | ---: | ---: |
| Cells | 1,920 | 3,840 |
| Quadrature points | 7,680 | 30,720 |
| Tangent entries per point | 9 | 36 |
| Tangent field only, MiB | 0.527 | 8.438 |
| Accepted steps | 15 | 15 |
| Retried steps | 0 | 0 |
| Last step at Δt* = 100, s | 0.045 | 0.574 |

These are single-run wall times for the final coupled step including mesh
motion. Both used the staggered CG/GAMG solve and took two outer iterations.
Setup, compilation and output are excluded. The volume has four times as
many quadrature points, more degrees of freedom and a different stiffness
matrix. This timing cannot isolate the cost of the tangent or predict a
production calving run.

The steps grew from Δt* = 0.01 to 100. The largest in-plane displacement
difference across all nodes and times was 4.51 × 10⁻⁹ mm. Neither case
developed damage. This verifies the moving, intact plane-strain limit.
The fracture comparisons below use separate cases.

## Regression against the previous solvers

| Case | Result on the shared code |
| --- | --- |
| Original 2D adaptive shelf | Four accepted steps at Δt* = 0.1, 0.2, 0.4, 0.4. Peak absolute difference in nondimensional elastic strain 7.39 × 10⁻¹⁶, no change to the damage field. |
| Intact 240 × 10 × 450 m shelf | Both faces cracked. Against the archived `thick450_3` run the first damage solution was identical. Final maximum absolute damage difference 2.24 × 10⁻¹³ or less, 56 iterations in both runs. |
| Wet seeded 3D rift | On two ranks the maximum damage difference across five states was 4.67 × 10⁻⁷. The final d = 0.8 front ran from 26.021 to 26.801 m across the depth. |
| Rift restarted on one rank | After restarting at state 2 the maximum front difference from the uninterrupted two-rank run was 1.85 × 10⁻⁸ m or less. |

The 2D test used a 60 m square, 12 × 12 squares divided into triangles,
P2 displacement, degree-four quadrature, mixed fourth-order bounded AT1,
a 10 m length scale, 546.04 kPa √m toughness and initial damage 0.01.
It exercises time integration with inactive damage.

The rift comparison used the two-pass normalised L2 criterion and
the 2D momentum tolerances. Relative to the earlier 3D driver the largest
change of the d = 0.8 front was 6.78 × 10⁻⁶ m over the five states.

After removing the intermediate 3D solvers, the first two-rank comparison
with `12296ae` reproduced every array at all five rift states exactly.
Across repeat launches the largest differences from that run were
3.92 × 10⁻⁸ in damage and 3.16 × 10⁻⁸ m in the front position. The 450 m
test reproduced the nodal and Gauss point arrays exactly on one rank.
The combined C extension also reproduced both earlier compiled material
updates exactly for 32,768 random points per dimension at each of
Δt* = 0, 0.01 and 100.

The 450 m shelf test is an instantaneous, zero-duration equilibrium with
5 m cells and the same small mesh perturbation as the archived calculation.
It tests reproducibility on this mesh. Crack positions may change on other
meshes. The rift uses positive-duration implicit creep after initial
equilibrium. Its nominal in-plane spacing is 5 m in x and 50/11 m in y.
These small checks do not establish mesh convergence or timestep accuracy
for a propagating production rift.

## Reproducing the comparisons

The [original benchmark instructions](https://github.com/dhrichards/kraken/blob/bbd74b1b2e684af66b36fa7b68e17536af12b205/docs/quadrature-checks.md)
refer to Kraken revision `bbd74b1`, which includes the experiment drivers.
The [installation guide](install.md) describes how to run the current test suite.
