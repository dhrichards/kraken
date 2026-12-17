"""Check the bundled rift series and write one line of results per run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(folder):
    c = json.loads((folder / "config.json").read_text())
    t = np.genfromtxt(folder / "steps.csv", delimiter=",", names=True, ndmin=1)
    if c.get("updated"):
        assert t["min_det_ratio"].min() > 0
        assert c["fourth"] == (not c.get("second", False))
    timed = "time_days" in t.dtype.names
    if timed:
        np.testing.assert_allclose(t["time_days"], c["times"])
        assert np.all(np.diff(t["time_days"]) > 0)
        assert t["max_trace_q"].max() < 1.0e-9 and t["creep_J"].min() >= -1.0e-8
    np.testing.assert_allclose(t["opening_mm"], c["loads"])
    for name in t.dtype.names:
        assert np.isfinite(t[name]).all(), (folder, name)
    k = c["steps"] if timed else len(t) - 1
    if "dd_l2" in t.dtype.names:
        assert np.all(t["force"] <= t["force_limit"])
        assert t["dd_l2"].max() < c["tol"]
        bound_tol = 1.0e-9
    else:
        assert t["force"].max() <= c["ftol"]
        assert t["dd_inf"].max() <= c["tol"]
        bound_tol = 1.0e-10
    assert t["bound_error"].max() <= bound_tol
    for key in ("front80_mean_m", "front80_top_m", "front80_bottom_m"):
        assert np.all(np.diff(t[key]) >= -1.0e-7)
    if not c["no_fields"]:
        previous = None
        for i, row in enumerate(t):
            with np.load(folder / f"step{i:03}.npz") as s:
                d = s["damage"]
                assert d.min() >= -bound_tol and d.max() <= 1.0 + bound_tol
                assert np.isfinite(s["u_mm"]).all()
                if previous is not None:
                    assert (d - previous).min() >= -bound_tol
                previous = d
                assert abs(s["opening_mm"] - row["opening_mm"]) < 1.0e-10
                if timed:
                    assert abs(s["time_days"] - row["time_days"]) < 1.0e-10
                if c.get("cell_fields"):
                    for arr in ("stress_kPa", "psi_plus_Jm3", "viscous_microstrain"):
                        assert np.isfinite(s[arr]).all()
                if c.get("checkpoint_every") and (
                    i % c["checkpoint_every"] == 0 or i == len(t) - 1
                ):
                    if timed:
                        assert np.isfinite(s["viscous_gp"]).all()
                    if c.get("updated"):
                        assert np.isfinite(s["elastic_gp"]).all()
                # Recover the centre plane from the two flanking node layers.
                j = d.shape[1] // 2
                line = d[:, j - 1 : j + 1, :].mean(axis=1)
                assert np.all(line[0] > 0.8)
                front = []
                for col in line.T:
                    hit = np.flatnonzero(col < 0.8)
                    if not len(hit):
                        front.append(s["x"][-1])
                    else:
                        m = hit[0]
                        front.append(
                            np.interp(0.8, [col[m], col[m - 1]], [s["x"][m], s["x"][m - 1]])
                        )
                np.testing.assert_allclose(front, s["front80"], atol=1.0e-9, rtol=0)
                np.testing.assert_allclose(
                    np.mean(front), row["front80_mean_m"], atol=1.0e-9, rtol=0
                )
                if "front80_depth_mean_m" in t.dtype.names:
                    f = np.asarray(front)
                    z = s["z"]
                    depth_mean = (np.diff(z) * (f[1:] + f[:-1])).sum() / (2 * np.ptp(z))
                    np.testing.assert_allclose(
                        depth_mean, row["front80_depth_mean_m"], atol=1.0e-9, rtol=0
                    )
    return {
        "case": folder.name,
        "ramp_days": c.get("ramp_days", ""),
        "ramp_steps": k,
        "hold_days": c.get("hold_days", ""),
        "hold_steps": c.get("hold_steps", ""),
        "cells": int(np.prod(c["cells"])),
        "hx_m": c["box"][0] / c["cells"][0],
        "hz_m": c["box"][2] / c["cells"][2],
        "order": 4 if c["fourth"] else 2,
        "opening_mm": t["opening_mm"][k],
        "initial_mean_m": t["front80_mean_m"][0],
        "base_m": t["front80_bottom_m"][k],
        "surface_m": t["front80_top_m"][k],
        "mean_m": t["front80_mean_m"][k],
        "advance_m": t["front80_mean_m"][k] - t["front80_mean_m"][0],
        "hold_advance_m": t["front80_mean_m"][-1] - t["front80_mean_m"][k] if timed else "",
        "mean_d50_m": t["front50_mean_m"][k],
        "mean_d90_m": t["front90_mean_m"][k],
        "reaction_ramp_end_MN": t["reaction_MN"][k] if timed else "",
        "reaction_hold_end_MN": t["reaction_MN"][-1] if timed else "",
        "creep_work_J": t["creep_J"].sum() if timed else "",
        "mpi_ranks": c["ranks"],
        "peak_rank_MiB": t["peak_rank_MiB"].max(),
        "sum_rss_peaks_MiB": t["sum_peak_MiB"].max(),
        "solve_s": t["solve_s"].sum(),
        "iterations": int(t["iterations"].sum()),
        "max_force_norm": t["force"].max(),
        "max_d_change_at_acceptance": t["dd_inf"].max(),
        "bound_error": t["bound_error"].max(),
        "max_nondim_trace_viscous": t["max_trace_q"].max() if timed else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    rows = []
    for folder in sorted(a.runs.iterdir()):
        if not folder.is_dir():
            continue
        row = audit(folder)
        print(
            f"{folder.name:25s}  mean {row['mean_m']:8.3f} m  solve {row['solve_s']:6.1f} s  peak sum {row['sum_rss_peaks_MiB']:6.1f} MiB",
            flush=True,
        )
        rows.append(row)
    with a.output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
