"""Independent NumPy reconstruction at saved Gauss point checkpoints.

Usage: python scripts/check_viscorift3d.py RUN_DIR
Requires --cell-fields and --checkpoint-every N, zero loading tilt.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def reconstruct(s, c):
    nu = c["nu"]
    E = c["E_Pa"]
    mu = E / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    L, W, H = c["box"]
    pc = 900 * 9.81 * H
    h = [np.diff(s[j]) for j in "xyz"]
    d = s["damage"]
    u = s["u_mm"] * 0.001
    ng = 8
    q = s["viscous_gp"] * pc / mu
    cart = np.array(list(itertools.product([0, 1], repeat=3)))
    gp = 0.5 + (cart - 0.5) / np.sqrt(3)
    X, Y, Z = [s[j][:-1] for j in "xyz"]
    v = np.prod(np.stack(np.meshgrid(*h, indexing="ij")), axis=0)
    lengths = np.stack(np.meshgrid(*h, indexing="ij"), axis=-1)
    stress = np.zeros(q.shape[:-2] + (6,))
    energy = np.zeros(q.shape[:-2])
    Q = 0.0
    T = 0.1 * pc / 4
    ii = [0, 1, 2, 1, 0, 0]
    jj = [0, 1, 2, 2, 2, 1]
    for k, xi in enumerate(gp):
        # Shape functions and their physical gradients on every cell.
        grad = np.zeros(q.shape[:-2] + (3, 3))
        damage = np.zeros_like(energy)
        for vertex in cart:
            phi = np.where(vertex, xi, 1.0 - xi)
            slices = tuple(slice(j, j + n) for j, n in zip(vertex, c["cells"]))
            N = phi.prod()
            grad += u[slices][..., None] * ((2 * vertex - 1) * N / phi / lengths)[..., None, :]
            damage += N * d[slices]
        x = (X + h[0] * xi[0])[:, None, None]
        y = (Y + h[1] * xi[1])[None, :, None]
        z = (Z + h[2] * xi[2])[None, None, :]
        strain = 0.5 * (grad + grad.swapaxes(-2, -1))
        strain[..., ii, jj] -= q[..., k, :] / [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        strain[..., jj[3:], ii[3:]] = strain[..., ii[3:], jj[3:]]
        pressure = 0.0
        if c["wet"]:
            pressure = 1000 * 9.81 * np.maximum(0.0, 0.9 * H - z)
            init = np.array([2 * T, T, 0.0]) - 900 * 9.81 * (H - z[..., None])
            tr0 = init.sum(-1, keepdims=True) / (2 * mu + 3 * lam)
            strain[..., [0, 1, 2], [0, 1, 2]] += (init - lam * tr0) / (2 * mu) + pressure[
                ..., None
            ] / (2 * mu + 3 * lam)
        e, R = np.linalg.eigh(strain)
        a, b, _ = e.transpose(3, 0, 1, 2)
        principal = lam * e.sum(axis=-1, keepdims=True) + 2 * mu * e
        plus = principal.copy()
        one = (a <= 0) & (b + nu * a > 0)
        two = (a <= 0) & (~one) & (principal[..., 2] > 0)
        plus[..., 0][one] -= E * a[one]
        plus[two] = principal[..., 2][two][:, None] * [nu / (1 - nu), nu / (1 - nu), 1.0]
        plus[(a <= 0) & (~one) & (~two)] = 0.0
        g = (1.0 - 1.0e-12) * (1.0 - damage) ** 2 + 1.0e-12
        sigma = principal + (g[..., None] - 1) * plus
        if c["wet"]:
            sigma -= pressure[..., None]
        tensor = (R * sigma[..., None, :]) @ R.swapaxes(-1, -2)
        stress += tensor[..., ii, jj] * 0.001 / ng
        energy += 0.5 * (plus * e).sum(-1) / ng
        # Virtual displacement v_y=y/W*(1-x/L) has the imposed trace.
        # Integrate full stress plus the ocean traction on the two y faces.
        Q += (
            v * (tensor[..., 1, 1] * (1 - x / L) / W - tensor[..., 0, 1] * y / (W * L))
        ).sum() / ng
    if c["wet"]:
        # DOLFINx 0.9 generated 5x5 points on the exterior quadrilateral
        # faces. In the waterline cell the ramp in z has a kink.
        roots, weights = np.polynomial.legendre.leggauss(5)
        heights = Z[:, None] + 0.5 * h[2][:, None] * (1.0 + roots)
        pside = 1000 * 9.81 * np.maximum(0.9 * H - heights, 0.0)
        Q += L / 2 * np.sum(pside * 0.5 * h[2][:, None] * weights)
    return stress, energy, q.mean(-2) * 1.0e6, Q / 1.0e6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    folder = p.parse_args().run
    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("updated", False):
        from check_updated3d import check

        return check(folder)
    assert cfg["tilt"] == 0.0 and cfg.get("cell_fields") and cfg.get("checkpoint_every")
    rows = np.genfromtxt(folder / "steps.csv", names=True, delimiter=",", ndmin=1)
    checked = 0
    for row, path in zip(rows, sorted(folder.glob("step*.npz"), key=lambda f: int(f.stem[4:]))):
        with np.load(path) as s:
            if "viscous_gp" not in s:
                continue
            stress, energy, creep, Q = reconstruct(s, cfg)
            errs = [
                np.max(abs(a - s[key]))
                for a, key in zip(
                    (stress, energy, creep), ("stress_kPa", "psi_plus_Jm3", "viscous_microstrain")
                )
            ]
            print(
                f"{path.name}  max absolute errors in cell stress (kPa), energy (J/m^3), viscous strain (microstrain)",
                *[f"{v:.4g}" for v in errs],
                f" Q (MN) {Q:.7f}   Q - FE reaction (MN) {Q - row['reaction_MN']:+.5g}",
                flush=True,
            )
            assert max(errs) < 1.0e-6
            # With nonzero residual at the free DOFs this is an independent
            # check of a weighted sum, not a bitwise identity.
            assert abs(Q - row["reaction_MN"]) < 0.01
            checked += 1
    assert checked > 0


if __name__ == "__main__":
    main()
