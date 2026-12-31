# Parameters and units

Each `Simulation` creates a `Params` instance on its own mesh. Set physical
values before `sim.setup`. For scalar DOLFINx constants use `.value`.
The two overrides `p.ρc` and `p.sea_level` are property assignments.
The distinction matters because existing UFL forms refer to the original
coefficient objects.

## Physical inputs

| Attribute on `p = sim.params` | Default | Meaning |
| --- | ---: | --- |
| `H` | 100 m | Length scale, usually the initial thickness |
| `l` | 0.5 m | Phase-field regularisation length $\ell$ |
| `dt` | 86,400 s | Physical step or first adaptive proposal |
| `ρi`, `ρw`, `ρm` | 900, 1,000, 1,000 kg m⁻³ | Ice, ocean and meltwater densities |
| `g` | 9.81 m s⁻² | Gravitational acceleration |
| `E`, `ν` | 9.33 GPa, 0.325 | Young's modulus and Poisson's ratio |
| `T` | −20 °C | Temperature stored by the model |
| `A0`, `n` | $1.2\times10^{-25}$ Pa⁻³ s⁻¹, 3 | Glen rate factor and exponent |
| `Kic` | 100,000 Pa √m | Fracture toughness |
| `σt` | 200,000 Pa | Strength used in the AT2 energy threshold |
| `crack_level_above_sea` | 0 m | Crack water level relative to sea level |
| `patm` | 0 Pa | Atmospheric pressure offset |
| `β` | 0 Pa s m⁻¹ | Linear basal drag coefficient when enabled |
| `ηcrack` | 0 Pa s | [Viscosity added inside fully broken ice](momentum.md#viscosity-in-broken-ice) |
| `ge_tol` | $10^{-12}$ | Residual elastic stiffness fraction |

These are library defaults. The tutorials set their own values.
For AT1 see [strength and toughness](damage.md#set-strength-and-toughness-consistently).
Setting `T` leaves `A0` unchanged. For example, to specify the cubic
creep law for ice at −10 °C before setup, use

```python
from kraken.numerics.maths_functions import rate_factor_np

p = sim.params
p.T.value = -10.0
p.n.value = 3.0
p.A0.value = float(rate_factor_np(float(p.T.value)))
p.dt.value = 0.01 * p.τ_float
```

The rate-factor units depend on the exponent. Supply an appropriate
rate factor in Pa⁻¹ s⁻¹ when using $n=1$. The compiled kernel reads
scalar material constants such as `n` and `ν` directly.

## Coordinates and scales

Use mesh coordinates divided by $H$. With the initial base at zero,
`p.sea_level` defaults to $H\rho_i/\rho_w$. The default crack water level
equals sea level. The current shelf pressure law uses `ρw` for both
ocean and crack pressure. The exterior load follows the trial elevation,
whereas the crack pressure uses the coordinates of the assembly mesh.

The reference density `p.ρc` defaults to the ice density. The calving
tutorial sets `p.ρc = 0.1 * float(p.ρi.value)`. This sets the units of
stress and time without reducing the physical ice density.

| Multiply model values by | To recover | Scale |
| --- | --- | --- |
| `p.H` | Position in m | $H$ |
| `p.pc` | Stress in Pa | $p_c=\rho_c gH$ |
| `p.ucstar` | Strain | $p_c/\mu$ |
| `p.uc` | Displacement in m | $H p_c/\mu$ |
| `p.Hc` | Energy density in J m⁻³ | $p_c^2/\mu$ |
| `p.τ` | Time in s | $1/(A_0\mu p_c^{n-1})$ |
| `p.ηc` | Viscosity in Pa s | $\mu\tau$ |

Here $\mu=E/[2(1+\nu)]$. Use `p.τ_float` and `p.ucstar_float` in
numerical Python expressions. Use the UFL properties in forms and output
expressions. Calculate a new physical `dt` after changing a scale if
you want to keep $\Delta t^*$ fixed.

## Reference

::: kraken.parameters.Params
    options:
      members: [sea_level, ρc, Gc, ψcrit, pc, uc, ucstar, ucstar_float, τ, τ_float, dtstar, lstar, C3]
