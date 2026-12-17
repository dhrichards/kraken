# Damage

The phase field $d$ ranges from intact ice ($d=0$) to fully damaged
ice ($d=1$). The no-tension split applies
$g(d)=(1-k)(1-d)^2+k$ to the degradable part of the stress, with
$k$ given by `params.ge_tol`. The order of the damage equation and
the degree of the displacement elements are independent choices.

## Choose an AT1 formulation

| Class under `kraken.damage` | Discretisation | Irreversibility | Adaptive stepping |
| --- | --- | --- | --- |
| `lowerorder.AT1` | Second order, scalar continuous degree one | PETSc variational inequality | Yes |
| `higherorder.AT1Bounded` | Fourth order, mixed damage and Laplacian, both continuous degree one | PETSc variational inequality | Yes |
| `higherorder.AT1` | Same mixed fourth-order energy | Augmented Lagrangian | No |
| `hageman.HagemanAT1Bounded` and `hageman.HagemanAT1` | Fourth-order Hessian energy with quadratic Bernstein coefficients on simplices | Variational inequality or augmented Lagrangian, respectively | No |

The bounded solvers use the last accepted damage as the lower bound
and one as the upper bound. The mixed auxiliary Laplacian has no
inequality bounds. In the mixed squared-Laplacian models Kraken adds a
zero Laplacian condition on exterior facets selected by
`~np.isclose(x[0], 0.0)`. User callbacks constrain the damage component.
The Hessian models impose their own natural boundary terms and keep
a projected Laplacian for diagnostics. Their spaces differ from the
mixed first-degree spaces, so checkpoints are incompatible.

## Set strength and toughness consistently

AT1 uses the instantaneous positive energy and the supplied toughness.
Setting `p.σt.value` alone does not calibrate AT1. The tutorials use
$G_c=(1-\nu^2)K_{Ic}^2/E$ and the following nominal uniaxial onset
relations for the two crack densities.

| Formulation | Toughness for a chosen $\sigma_t$ |
| --- | --- |
| Second-order AT1 | $K_{Ic}=\sigma_t\sqrt{8(1-k)\ell/[3(1-\nu^2)]}$ |
| Mixed fourth-order AT1 | $K_{Ic}=\sigma_t\sqrt{2\ell/(1-\nu^2)}$ |

With $\nu=0.325$ and $\sigma_t=100$ kPa the 2D tutorials use
$\ell=5$ m and $K_{Ic}\approx334.4$ kPa $\sqrt{\mathrm{m}}$.
The 3D rift uses $\ell=10$ m and $K_{Ic}\approx546.0$ kPa
$\sqrt{\mathrm{m}}$. The effect of the default $k=10^{-12}$ on the
second value is negligible. Local initiation depends on the stress state
and crack pressure. To study mesh convergence, vary $h$ while holding
$\ell$ and the material parameters fixed.

## Initialise and inspect damage

- For `lowerorder.AT1`, nodal values are in `sim.damage.d.x.array`.
  After seeding, call `sim.damage.d.x.scatter_forward()` and
  `sim.damage.timestep()` to initialise the lower bound. See the
  [through-thickness starter](../tutorials/rift3d.py).
- For `higherorder.AT1Bounded`, `sim.damage.d` is a UFL component of
  `sim.damage.w`. Use `sim.damage.w.x.array[sim.damage.d_to_W]` for its
  values in the collapsed damage space. Apply the seed to the damage
  entries only, scatter `w` and initialise the lower bound.
- Pass `sim.damage.d` directly to [XDMF output](plotting.md) for either
  model. The peak alone gives no information about the crack path.

## AT2 alternatives

`lowerorder.AT2` and `higherorder.AT2` use the maximum of the previous
history and $\psi_+-\psi_\mathrm{crit}$, where
$\psi_\mathrm{crit}=\sigma_t^2/(2E)$ in physical units.
`lowerorder.AT2Bounded` uses the non-negative part of the instantaneous
difference. `higherorder.Bounded` and `higherorder.AugmentedLagrangian`
retain its sign and enforce irreversibility with bounds.

## Reference

::: kraken.damage.lowerorder
    options:
      members: [AT1, AT2, AT2Bounded]

::: kraken.damage.higherorder
    options:
      members: [AT1Bounded, AT1, AT2, Bounded, AugmentedLagrangian]

::: kraken.damage.hageman
    options:
      members: [HagemanAT1Bounded, HagemanAT1]
