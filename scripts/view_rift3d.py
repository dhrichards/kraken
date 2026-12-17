"""Make a movie of the actual load steps and/or a ParaView VTR series.

Usage: python scripts/view_rift3d.py RUN_DIR --movie rift.mp4 --paraview pv
Dependencies: numpy, matplotlib, scipy, vtk. A movie also needs ffmpeg.
"""

import argparse
import csv
import itertools
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.interpolate import RegularGridInterpolator
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

ink = "#142e44"
sub = "#466477"
teal = "#007879"
red = "#c74321"
outline = "#abc1ce"
cmap = LinearSegmentedColormap.from_list(
    "damage",
    [
        (0, "#edf5f8"),
        (0.12, "#b8dce6"),
        (0.32, "#479fb6"),
        (0.52, "#215784"),
        (0.67, "#393867"),
        (0.8, "#9c2851"),
        (0.92, "#e54627"),
        (1, "#ff982b"),
    ],
)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"],
        "font.size": 14,
        "text.color": ink,
        "axes.labelcolor": sub,
        "xtick.color": sub,
        "ytick.color": sub,
        "axes.edgecolor": "#7292a4",
        "axes.linewidth": 0.8,
        "mathtext.fontset": "dejavusans",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)


def grid(xyz, d, u=None):
    m = vtk.vtkRectilinearGrid()
    m.SetDimensions(*d.shape)
    for assign, a in zip([m.SetXCoordinates, m.SetYCoordinates, m.SetZCoordinates], xyz):
        assign(numpy_to_vtk(np.ascontiguousarray(a), deep=True))
    scalar = numpy_to_vtk(d.ravel(order="F"), deep=True)
    scalar.SetName("damage")
    m.GetPointData().SetScalars(scalar)
    if u is not None:
        vec = numpy_to_vtk(np.ascontiguousarray(u.transpose(2, 1, 0, 3).reshape(-1, 3)), deep=True)
        vec.SetName("displacement_mm")
        m.GetPointData().SetVectors(vec)
    return m


def paraview(files, folder):
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for path in files:
        with np.load(path) as s:
            g = grid([s[k] for k in "xyz"], s["damage"], s["u_mm"])
            time = float(s["time_days"] if "time_days" in s else s["opening_mm"])
            for key in ("stress_kPa", "viscous_microstrain", "psi_plus_Jm3"):
                if key not in s:
                    continue
                v = s[key]
                if v.ndim == 4:
                    v = v.transpose(2, 1, 0, 3).reshape(-1, 6)
                    v = v[:, [0, 1, 2, 5, 3, 4]]  # xx yy zz xy yz xz
                    if key == "viscous_microstrain":
                        v[:, 3:] *= 0.5  # physical tensor for ParaView
                else:
                    v = v.ravel(order="F")
                arr = numpy_to_vtk(np.ascontiguousarray(v), deep=True)
                arr.SetName(key)
                g.GetCellData().AddArray(arr)
            name = path.stem + ".vtr"
            w = vtk.vtkXMLRectilinearGridWriter()
            w.SetInputData(g)
            w.SetFileName(str(folder / name))
            w.SetCompressorTypeToZLib()
            if not w.Write():
                raise OSError(name)
            lines.append(f'    <DataSet timestep="{time:.12g}" group="" part="0" file="{name}"/>')
    (folder / "rift.pvd").write_text(
        "\n".join(
            [
                '<?xml version="1.0"?>',
                '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
                "  <Collection>",
                *lines,
                "  </Collection>",
                "</VTKFile>",
                "",
            ]
        )
    )


def render_solid(ax, xyz, d):
    # Pad with a vanishing exterior cell to close the d=0.8 isosurface.
    x, y, z = xyz
    pad = [np.r_[a[0] - 1.0e-6, a, a[-1] + 1.0e-6] for a in xyz]
    g = grid(pad, np.pad(d, 1))
    c = vtk.vtkContourFilter()
    c.SetInputData(g)
    c.SetValue(0, 0.8)
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(c.GetOutputPort())
    tri.Update()
    p = tri.GetOutput()
    points = vtk_to_numpy(p.GetPoints().GetData())
    faces = vtk_to_numpy(p.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    # True orthographic projection, equal distance units in all directions.
    a, b = np.deg2rad([25.0, 26.0])
    right = np.array([np.cos(a), np.sin(a), 0.0])
    up = np.array([-np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.cos(b)])
    view = np.cross(right, up)
    P = np.stack([right, up, view], axis=1)
    L, W, H = x[-1], np.ptp(y), z[-1]
    corners = np.array(list(itertools.product([0, L], [-W / 2, W / 2], [0, H])))

    def poly(q, fc, ec="none", lw=1, zorder=0):
        a = np.asarray(q) @ P
        ax.fill(a[:, 0], a[:, 1], fc=fc, ec=ec, lw=lw, zorder=zorder)

    def line(q, col=outline, lw=1, ls="-", zorder=1):
        a = np.asarray(q) @ P
        ax.plot(a[:, 0], a[:, 1], color=col, lw=lw, ls=ls, zorder=zorder)

    poly(corners[[0, 4, 6, 2]], "#e2edf2")
    poly(corners[[2, 3, 7, 6]], "#f0f6f8")
    poly(corners[[0, 1, 3, 2]], "#edf3f7")
    for xx in np.linspace(0, L, 13):
        line([[xx, y[0], 0], [xx, y[-1], 0], [xx, y[-1], H]], "#c1d4df", 0.5)
    for yy in np.linspace(y[0], y[-1], 7):
        line([[0, yy, H], [0, yy, 0], [L, yy, 0]], "#c1d4df", 0.5)
    for i, j in itertools.combinations(range(8), 2):
        if (i ^ j) in [1, 2, 4]:
            line(corners[[i, j]], "#7799ac", 1.0, zorder=4 if i == 4 or j == 4 else 1)
    pts = points[faces]
    n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    n /= np.maximum(1.0e-20, np.linalg.norm(n, axis=1)[:, None])
    q = pts @ P
    idx = np.argsort(q[:, :, 2].mean(axis=1))
    light = np.array([0.6, -0.15, 0.78])
    t = np.abs(n @ light).clip(0.0, 1.0)
    colors = (
        np.array(to_rgb("#b6263c"))[None, :] * (1 - t[:, None])
        + np.array(to_rgb("#ff982b"))[None, :] * t[:, None]
    )
    ax.add_collection(
        PolyCollection(
            q[idx, :, :2],
            facecolors=colors[idx],
            edgecolors="face",
            linewidths=0.35,
            antialiased=True,
            zorder=3,
        )
    )
    q = corners @ P
    ax.set_xlim(q[:, 0].min() - 5, q[:, 0].max() + 5)
    ax.set_ylim(q[:, 1].min() - 6, q[:, 1].max() + 4)
    ax.set_aspect("equal")
    ax.axis("off")


def field(ax, x, y, d, aspect, wetsealevel=None):
    # Bilinear interpolation of Q1 nodal fields on the displayed plane.
    xq = np.linspace(x[0], x[-1], 1200)
    yq = np.linspace(y[0], y[-1], round(1200 / aspect))
    a = RegularGridInterpolator((x, y), d)((xq[None, :], yq[:, None]))
    ax.imshow(
        a,
        origin="lower",
        extent=(x[0], x[-1], y[0], y[-1]),
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="bilinear",
    )
    lines = [[(u, y[0]), (u, y[-1])] for u in x] + [[(x[0], v), (x[-1], v)] for v in y]
    ax.add_collection(LineCollection(lines, colors="#124868", lw=0.44, alpha=0.19))
    ax.contour(xq, yq, a, levels=[0.8], colors=["#202744"], linewidths=1.1)
    if wetsealevel is not None:
        ax.axhline(wetsealevel, color="#123653", lw=1.1, ls=(0, (5, 4)), alpha=0.85)
    ax.tick_params(length=3, pad=5)


def frame(config, rows, s, path, complete=True):
    x, y, z = [s[k] for k in "xyz"]
    d = s["damage"]
    k = len(y) // 2
    mid = 0.5 * (d[:, k - 1, :] + d[:, k, :])
    delta = float(s["opening_mm"])
    wet = config["wet"]
    timed = "time_days" in s
    if timed:
        time = float(s["time_days"])
        phase = "Ramp" if time <= config["ramp_days"] else "Hold"
        times = np.array([float(r["time_days"]) for r in rows])
        active = times <= time + 1.0e-10
        forces = np.array([float(r["reaction_MN"]) for r in rows])
        Q = forces[active][-1]
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="#ffffff")

    def label(x, y, t, sz=14, **kw):
        return fig.text(x, y, t, fontsize=sz, **kw)

    def rule(x1, y1, x2, y2):
        fig.add_artist(
            plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure, color="#cfdee4", lw=0.95)
        )

    label(
        0.055,
        0.948,
        "KRAKEN    /    3D MAXWELL ICE    /    GLEN  n = 3"
        if timed
        else "KRAKEN    /    3D ELASTICITY",
        12,
        color=teal,
        weight="bold",
    )
    label(
        0.054,
        0.892,
        (
            "Rift growth and stress relaxation"
            if timed
            else (
                "Rift propagation in a floating ice slab"
                if wet
                else "Rift propagation in a dry ice slab"
            )
        ),
        26,
        weight="bold",
    )
    if timed:
        for xx, title, value in [
            (0.635, phase, f"Day {time:.2f}"),
            (0.79, "Side opening", f"{delta:.2f} mm"),
            (0.95, "Reaction", f"{Q:.2f} MN"),
        ]:
            label(xx, 0.945, title, 13, ha="right", color=sub)
            label(xx, 0.895, value, 20, weight="bold", ha="right", color=teal)
    else:
        label(0.95, 0.945, "Imposed opening at the loaded end", 13, ha="right", color=sub)
        label(0.95, 0.892, f"{delta:.2f} mm", 26, weight="bold", ha="right", color=teal)
    rule(0.055, 0.865, 0.95, 0.865)
    left = 0.074
    width = 0.515
    label(left, 0.822, "Surface damage", 16, weight="bold")
    label(0.636, 0.822, "Highly damaged ice", 16, weight="bold")
    label(0.95, 0.822, "d ≥ 0.8", 13, ha="right", color=sub)
    ax = fig.add_axes([left, 0.342, width, 0.458])
    field(ax, x, y, d[:, :, -1], 2)
    ax.set_ylabel("Across rift, y (m)")
    ax.set_yticks(np.linspace(y[0], y[-1], 5))
    ax.set_xticks(np.linspace(0, x[-1], 7))
    ax.tick_params(labelbottom=False)
    seed = config["seed"]
    ax.plot([0, seed], [-0.45 * y[-1]] * 2, color=ink, lw=1.1)
    ax.plot([seed, seed], [-0.5 * y[-1], -0.4 * y[-1]], color=ink, lw=1.1)
    ax.text(
        0.5 * seed,
        -0.52 * y[-1],
        f"{seed:g} m seed",
        va="top",
        ha="center",
        color=ink,
        fontsize=12,
    )
    vol = fig.add_axes([0.625, 0.487, 0.336, 0.313])
    render_solid(vol, [x, y, z], d)
    label(left, 0.288, "Vertical section along the rift", 16, weight="bold")
    if wet:
        label(left + width, 0.288, "Dashed line at sea level", 12, ha="right", color=sub)
    sec = fig.add_axes([left, 0.112, width, 0.153])
    field(sec, x, z, mid, 6, 0.9 * z[-1] if wet else None)
    sec.set_ylabel("Height, z (m)")
    sec.set_yticks(np.linspace(0, z[-1], 3))
    sec.set_xticks(np.linspace(0, x[-1], 7))
    sec.set_xlabel("Distance from the loaded end, x (m)", labelpad=4)
    cb = fig.add_axes([0.397, 0.824, 0.191, 0.011])
    cb.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto", extent=(0, 1, 0, 1), cmap=cmap)
    cb.set_yticks([])
    cb.set_xticks([])
    cb.set_frame_on(False)
    label(0.391, 0.822, "d = 0", 11, ha="right", color=sub)
    label(0.594, 0.822, "1", 11, color=sub)
    rule(0.612, 0.07, 0.612, 0.835)
    label(0.636, 0.455, "Front position at d = 0.8", 16, weight="bold")
    bottom, top = s["front80"][[0, -1]]
    for t, v, col, x0 in [("Base", bottom, red, 0.637), ("Surface", top, teal, 0.79)]:
        label(x0, 0.405, f"{t}  {v:.1f} m", 15, weight="bold", color=col)
    g = fig.add_axes([0.682, 0.112, 0.266, 0.255])
    if timed:
        ramp = config["ramp_days"]
        g.axhline(0, color="#8ba6b1", lw=0.9)
        if ramp < times[-1]:
            g.axvspan(ramp, times[-1], color="#deefef")
            g.axvline(ramp, color=teal, lw=0.9, ls=":")
            if ramp / times[-1] < 0.91:
                g.text(
                    0.5 * (ramp + times[-1]),
                    0.91,
                    "Hold",
                    transform=g.get_xaxis_transform(),
                    ha="center",
                    color=teal,
                    size=11,
                )
        if complete:
            g.plot(times, forces, color="#b8ced9", lw=1.8)
        g.plot(times[active], forces[active], color=ink, lw=2.3)
        g.plot(time, Q, "o", mec="white", mew=1.1, color=teal, ms=10, zorder=5)
        g.set_xlabel("Time (days)", labelpad=4)
        g.set_ylabel("Reaction (MN)")
        g.set_xlim(-0.02 * times[-1], 1.02 * times[-1])
        pad = max(0.1, np.ptp(forces) * 0.08)
        g.set_ylim(min(forces) - pad, max(forces) + pad)
    else:
        loads = np.array([float(r["opening_mm"]) for r in rows])
        for key, col, style in [("front80_bottom_m", red, "-"), ("front80_top_m", teal, "--")]:
            values = np.array([float(r[key]) for r in rows])
            keep = loads <= delta + 1.0e-9
            if complete:
                g.plot(loads, values, style, color=col, lw=1.7, alpha=0.22)
            g.plot(loads[keep], values[keep], style, color=col, marker="o", ms=4, lw=2.0)
            g.plot(
                loads[keep][-1],
                values[keep][-1],
                "o",
                mec="white",
                mew=1.25,
                color=col,
                ms=9,
                zorder=5,
            )
    g.grid(axis="y", color="#d8e4eb", lw=0.9)
    g.set_axisbelow(True)
    if not timed:
        g.set_ylabel("Position, x (m)")
        g.set_xlabel("Imposed opening (mm)", labelpad=4)
        g.set_xlim(-0.03, max(config["loads"]) * 1.02)
        g.set_ylim(
            0.8 * seed,
            0.87 * x[-1]
            if max(float(r["front80_max_m"]) for r in rows) < 0.85 * x[-1]
            else 1.03 * x[-1],
        )
    g.spines[["right", "top"]].set_visible(False)
    label(
        0.055,
        0.018,
        f"{len(x) - 1} × {len(y) - 1} × {len(z) - 1} hexahedra    /    ℓ = {config['ell']:g} m    /    "
        + r"$K_\mathrm{Ic}$"
        + f" = {config['Kic']:g} kPa√m",
        11,
        color=sub,
    )
    label(
        0.95,
        0.018,
        (
            "One frame per time step   •   Undeformed geometry"
            if timed
            else "Quasi-static load steps   •   Undeformed geometry"
        ),
        11,
        color=sub,
        ha="right",
    )
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--movie", type=Path)
    p.add_argument("--paraview", type=Path)
    p.add_argument("--still", type=Path)
    p.add_argument("--opening", type=float, default=1.0)
    p.add_argument("--day", type=float, help="choose the closest physical time for the still")
    p.add_argument("--fps", type=float, help="accepted states per second for the movie")
    a = p.parse_args()
    config = json.loads((a.run / "config.json").read_text())
    with (a.run / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    files = sorted(a.run.glob("step*.npz"), key=lambda path: int(path.stem[4:]))
    if len(files) != len(rows):
        raise ValueError("Need one saved field per row")
    if a.paraview:
        paraview(files, a.paraview)
    if a.still:
        key, value = ("time_days", a.day) if a.day is not None else ("opening_mm", a.opening)
        i = np.argmin([abs(float(r[key]) - value) for r in rows])
        with np.load(files[i]) as snap:
            frame(config, rows, snap, a.still)
    if a.movie:
        with TemporaryDirectory() as temp:
            for i, path in enumerate(files):
                with np.load(path) as snap:
                    frame(config, rows, snap, Path(temp) / f"{i:04d}.png")
            # No interpolation of crack locations.
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-framerate",
                    str(a.fps or (4 if "time_days" in rows[0] else 1)),
                    "-i",
                    temp + "/%04d.png",
                    "-vf",
                    "fps=20,tpad=stop_mode=clone:stop_duration=1",
                    "-vcodec",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "15",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(a.movie),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
