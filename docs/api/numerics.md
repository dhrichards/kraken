# Numerics

## Tensor conventions

Plane strain uses the $(x,z)$ section of a three-dimensional material.
`maths_functions.L` embeds the displacement gradient in $(x,y,z)$
order with a zero $y$ row and column. Elastic strain can still have
a nonzero $yy$ component.

| Quantity | Plane strain | Full 3D |
| --- | --- | --- |
| Displacement | $u_x,u_z$ | $u_x,u_y,u_z$ |
| Stored viscous increment `dq` | $xx,zz,xz$ | $xx,yy,zz,2yz,2xz,2xy$ |
| Tangent input | $xx,zz,2xz$ | $xx,yy,zz,2yz,2xz,2xy$ |
| Stress used for assembly | $xx,zz,xz$ | $xx,yy,zz,yz,xz,xy$ |

`viscous_strain` reconstructs the missing $yy$ increment in plane strain
from zero trace. In 3D it divides engineering shears by two. The extra
3D field `momentum.q` holds accumulated viscous strain in the same
six-component convention. The accepted elastic strain is
`momentum.ε_e_prev_time`.

## Stress and damage drive

The no-tension split evaluates the degradable stress and energy after
shifting the elastic strain by $p_\mathrm{crack} I/(3K)$, where $K$ is
the bulk modulus. In physical units the stress has the form

$$
\widetilde{\sigma}=\sigma_0(\varepsilon_e)
    + [g(d)-1]\,\sigma_+\!\left(\varepsilon_e+
       \frac{p_\mathrm{crack}}{3K}I\right).
$$

`momentum.σ` and `momentum.ψplus` are in
[model units](parameters.md#coordinates-and-scales). The UFL no-tension
helpers use the plane-strain eigensystem for embedded $3\times3$ tensors.
For a general 3D state use `TensorQuadrature`, whose volume kernel
diagonalises the full symmetric tensor.

The UFL module also provides Drucker–Prager (`_dp`) and fixed-normal
(`_steinke`) energy and stress pairs for custom forms. The compiled
solver uses its own no-tension split in both dimensions.

## Constitutive update

The plane and volume mappings share the Maxwell–Glen update in
`kraken/momentum/_quadrature.c`. The implicit cubic solve updates the
scalar creep multiplier until $|\Delta a|<10^{-7}(1+a)$, with up to 80
corrections. It uses the corrected multiplier for the stress and tangent.
The plane path uses an analytic in-plane eigensystem and the volume path
uses a Jacobi eigensolver. See the [verification cases](../quadrature-checks.md)
for independent checks of the tangent, creep and rotation.

## Reference

::: kraken.numerics.maths_functions
    options:
      show_root_heading: true
      members: [L, viscous_strain, tr_e, viscosity, viscosity_stress, rate_factor, rate_factor_np, water_pressure, water_pressure_static, body_force, corotational_increment]

::: kraken.numerics.energy_splits
    options:
      members: [cauchy_stress, free_energy, free_energy_plus_nt, stress_plus_nt, free_energy_plus_dp, stress_plus_dp, free_energy_plus_steinke, stress_plus_steinke, degradation, crack_density_function]

::: kraken.numerics.invariants
    options:
      members: [eigenstate, eigenstate_plane_strain, matrix_function]

::: kraken.numerics.solvers
    options:
      members: [SNESProblem, SNESProblemMOD]
