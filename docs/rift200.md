# Archived 200 m rift experiment

This page records the larger 3D propagation experiment at revision
[`bbd74b1`](https://github.com/dhrichards/kraken/tree/bbd74b1b2e684af66b36fa7b68e17536af12b205).
Use that revision's [mesh generator and run instructions](https://github.com/dhrichards/kraken/blob/bbd74b1b2e684af66b36fa7b68e17536af12b205/docs/rift200.md)
to reproduce the files. The [current 3D tutorial](tutorials/rift3d.py)
uses a smaller mesh and uniform side displacement. The
[200 m plane-strain check](quadrature-checks.md#matched-200-m-shelf)
is a separate, initially intact experiment.

## Geometry and material

The shelf measured 1,200 × 600 × 200 m in $x,y,z$. The base started
at $z=0$ and the waterline at 180 m. A fully damaged strip extended
from $x=0$ to 300 m through the thickness between $y=-5$ and $+5$ m.
The accepted damage floor preserved the starter. Damage was free to
grow anywhere, but a crack turning away from the centreline could
enter under-resolved cells. The grid moved with the ice without remeshing.

At $y=\pm300$ m the prescribed transverse displacements were
$\pm\Delta(t)(1-X/1200)/2$, with $X$ the original material coordinate.
The relative opening $\Delta$ was specified at the loaded end. In the
free-floating case, a pin at $(1200,300,0)$ restrained $x$ motion in
addition to the side conditions. Buoyancy restored vertical motion.

The calculation used Q1 Maxwell–Glen mechanics with first-order
Jaumann rotation, bounded second-order AT1 and $\ell=10$ m. Material
parameters were $E=9.33$ GPa, $\nu=0.325$, $n=3$,
$A=3.56\times10^{-25}$ Pa⁻³ s⁻¹ and ice and ocean densities of 900
and 1,000 kg m⁻³. The main propagation cases used
$K_{Ic}=546.04$ kPa $\sqrt{\mathrm m}$ for a nominal 100 kPa strength.
The earlier 250 kPa $\sqrt{\mathrm m}$ case corresponds to 45.8 kPa.
See [AT1 calibration](api/damage.md#set-strength-and-toughness-consistently).

## Resolution and load histories

| Grid | Hexahedra | Largest transverse cell | Cases |
| --- | --- | --- | --- |
| strip | 55 × 15 × 11 | 116.8 m | fast, halfDt, pin and oldK |
| stripWide | 55 × 23 × 11 | 59.4 m | onsetWide |
| stripZ | 55 × 15 × 20 | 116.8 m | z10 |
| path10 | 78 × 15 × 17 | 116.8 m | s100 |
| path10wide | 78 × 23 × 17 | 59.4 m | s100wide |

The first three meshes used 10 m spacing for $270\leq x\leq600$ m
and $|y|\leq25$ m, with $x$ spacing up to 80 m elsewhere. The first
two used 10 m vertical spacing at the top and base, increasing to
30 m inside. The z10 grid used 10 m throughout the thickness. The longer
grids resolved $220\leq x\leq780$ m at 10 m with 5 m vertical spacing
near the surfaces.

The fast case imposed 5 mm over 0.4 days, then held for 0.08 days
with a 0.04 day step. The halfDt control used 0.02 day steps. The
s100 pair imposed 10 mm over 10 days in daily steps, then held for
two days in half-day steps. Amplitude, loading rate, vertical resolution
and timestep all differ between these groups.

## Interpreting archived files

The NPZ files store material axes in metres, cumulative displacement
in mm and nodal damage. Recover current positions with $X+0.001u_{\rm mm}$.
At each depth the front was the first descending $d=0.8$ crossing along
the material centreline from the mouth, with linear interpolation.
`front80_mean_m` is the arithmetic mean across nodal planes.
`front80_depth_mean_m` uses a trapezoidal mean over height, which
accounts for unequal layer thicknesses.

For a complete run the rows of `steps.csv` correspond to the scheduled
states in `config.json`. Only accepted states were written.
