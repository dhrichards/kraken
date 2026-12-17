"""Independently check the wet updated 3D solution in SI units using NumPy.

Run with the ordinary water level, --cell-fields and --checkpoint-every 1.
Requires a continuous record of steps starting at zero, including the hold.
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def matrix(v):
    a = v.reshape(-1, 6)[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]]
    return (a * [1, 0.5, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 1]).reshape(-1, 3, 3)


def transpose(g):
    return g.swapaxes(-1, -2)


def check(folder):
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["updated"] and cfg["wet"] and cfg["cell_fields"] and cfg["checkpoint_every"] == 1
    rows = list(csv.DictReader((folder / "steps.csv").read_text().splitlines()))
    H = cfg["box"][2]
    nu = cfg["nu"]
    E = cfg["E_Pa"]
    mu = E / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    pc = 900 * 9.81 * H
    eye = np.eye(3)
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    points = 0.5 + (corners - 0.5) / np.sqrt(3.0)
    factors = np.where(corners[None, :, :], points[:, None, :], 1 - points[:, None, :])
    N = np.prod(factors, axis=-1)
    dN = N[:, :, None] * (2 * corners - 1) / factors

    def gather(arr):
        pieces = [
            arr[tuple(slice(j, j + n) for j, n in zip(offset, cfg["cells"]))] for offset in corners
        ]
        return np.stack(pieces, axis=3).reshape(-1, 8, arr.shape[-1])

    errors = np.zeros(5)
    for i, row in enumerate(rows):
        with np.load(folder / f"step{i:03d}.npz") as s:
            if i == 0:
                X = np.stack(np.meshgrid(*[s[k] for k in "xyz"], indexing="ij"), axis=-1)
                prev = np.zeros_like(X)
            xprev = gather(X + prev)
            u = s["u_mm"] * 0.001
            J = np.einsum("cni,gnj->cgij", xprev, dN).reshape(-1, 3, 3)
            weights = np.linalg.det(J).reshape(-1, 8) / 8
            assert weights.min() > 0
            du = np.einsum("cni,gnj->cgij", gather(u - prev), dN).reshape(-1, 3, 3)
            G = du @ np.linalg.inv(J)
            spin = 0.5 * (G - transpose(G))
            if cfg.get("no_jaumann", False):
                spin.fill(0.0)
            z = (xprev[..., 2] @ N.T).ravel()
            if i == 0:
                T = pc * 0.1 / 4
                sigma0 = np.array([2 * T, T, 0.0])[None, :] - 900 * 9.81 * (H - z[:, None])
                strain0 = (sigma0 - lam * sigma0.sum(1, keepdims=True) / (2 * mu + 3 * lam)) / (
                    2 * mu
                )
                e0 = strain0[:, :, None] * eye
                q0 = np.zeros_like(e0)
            e = matrix(s["elastic_gp"]) * pc / mu
            q = matrix(s["viscous_gp"]) * pc / mu
            dq = q - (q0 + spin @ q0 - q0 @ spin)
            pred = e0 + spin @ e0 - e0 @ spin + 0.5 * (G + transpose(G)) - dq
            d = (gather(s["damage"][..., None])[..., 0] @ N.T).ravel()
            pressure = 1000 * 9.81 * np.maximum(0.9 * H - z, 0)
            shifted = e + pressure[:, None, None] * eye / (2 * mu + 3 * lam)
            eig, R = np.linalg.eigh(shifted)
            a, b, _ = eig.T
            sig = 2 * mu * eig + lam * eig.sum(axis=-1, keepdims=True)
            plus = sig.copy()
            one = (a <= 0) & (b + nu * a > 0)
            two = (a <= 0) & ~one & (sig[:, 2] > 0)
            plus[one, 0] -= E * a[one]
            plus[two] = sig[two, 2, None] * [nu / (1 - nu), nu / (1 - nu), 1.0]
            plus[(a <= 0) & ~one & ~two] = 0.0
            g = (1 - 1e-12) * (1 - d) ** 2 + 1e-12
            sigma = (R * (sig + (g - 1)[:, None] * plus)[:, None, :]) @ transpose(R) - pressure[
                :, None, None
            ] * eye
            dev = sigma - np.trace(sigma, axis1=1, axis2=2)[:, None, None] * eye / 3
            creep = (
                cfg["A"]
                * float(row["dt_days"])
                * 86400
                * 0.5
                * (dev**2).sum((1, 2))[:, None, None]
                * dev
            )
            psi = 0.5 * (plus * eig).sum(axis=1)
            work = np.sum((sigma * dq).sum((1, 2)).reshape(-1, 8) * weights)
            voigt = sigma[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]] / 1000.0
            w = weights / weights.sum(axis=1, keepdims=True)
            stress = np.einsum("cg,cgi->ci", w, voigt.reshape(-1, 8, 6))
            power = (psi.reshape(-1, 8) * w).sum(1)
            errors = np.maximum(
                errors,
                [
                    abs(pred - e).max(),
                    abs(dq - creep).max(),
                    abs(stress - s["stress_kPa"].reshape(-1, 6)).max(),
                    abs(power - s["psi_plus_Jm3"].ravel()).max(),
                    abs(work - float(row["creep_J"])),
                ],
            )
            prev, e0, q0 = u, e, q
    print("States checked", len(rows))
    print("Largest absolute differences [strain, creep, stress kPa, energy J/m3, work J]", errors)
    assert (errors < [1.0e-11, 1.0e-11, 1.0e-6, 1.0e-7, 1.0e-5]).all(), errors


if __name__ == "__main__":
    check(Path(sys.argv[1]))
