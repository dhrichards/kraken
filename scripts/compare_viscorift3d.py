"""Plot wet, matched-opening run directories from the Maxwell rift bundle."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

navy = "#102e46"
sub = "#446074"
teal = "#00827e"
cases = [
    ("elastic", "Elastic", navy, "--"),
    ("day1", "1 day", "#2e78b9", "-"),
    ("day10", "10 days", teal, "-"),
    ("day30", "30 days", "#ce5a1c", "-"),
    ("day100", "100 days", "#864e91", "-"),
]
plt.rcParams.update(
    {
        "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"],
        "font.size": 12,
        "text.color": navy,
        "axes.labelcolor": sub,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#8195a2",
        "xtick.color": sub,
        "ytick.color": sub,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 0.9,
        "axes.labelpad": 5,
    }
)


def load_runs(folder):
    runs = []
    for name, title, c, style in cases:
        p = folder / name
        rows = np.genfromtxt(p / "steps.csv", names=True, delimiter=",")
        idx = np.flatnonzero(rows["opening_mm"] >= 2.0)[0]
        with np.load(p / f"step{idx:03}.npz") as s:
            runs.append((title, c, style, rows, idx, s["front80"], s["z"]))
        np.testing.assert_allclose(rows[: idx + 1]["opening_mm"], np.linspace(0.0, 2.0, 21))
    return runs


def comparison(folder, file):
    runs = load_runs(folder)
    fig = plt.figure(figsize=(13, 7.5), facecolor="white")

    def label(x, y, t, size=13, **kw):
        fig.text(x, y, t, fontsize=size, **kw)

    label(
        0.055,
        0.937,
        "KRAKEN    /    3D MAXWELL ICE    /    GLEN  n = 3",
        11,
        weight="bold",
        color=teal,
    )
    label(0.055, 0.867, "Slower opening reduces rift growth", 25, weight="bold")
    label(
        0.055,
        0.813,
        "Each ramp opens the sides by 2 mm at the loaded end. The Maxwell runs include a two-day hold at fixed opening.",
        13,
        color=sub,
    )
    a = fig.add_axes([0.087, 0.188, 0.403, 0.495])
    b = fig.add_axes([0.585, 0.455, 0.375, 0.228])
    g = fig.add_axes([0.585, 0.18, 0.375, 0.152])
    for ax in a, b, g:
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.75, color="#d5e3ea")
        ax.tick_params(length=3)
    a.set_title("Mean front along the centre plane", loc="left", fontsize=14, pad=12)
    a.set(
        xlim=(0.0, 2.03),
        ylim=(55, 191),
        xlabel="Imposed side opening (mm)",
        ylabel="Front position, x (m)",
        xticks=np.arange(0.0, 2.1, 0.4),
        yticks=np.arange(60, 190, 20),
    )
    b.set_title("Front through the ice at 2 mm opening", loc="left", fontsize=14, pad=12)
    b.set(
        xlim=(53, 194),
        ylim=(-1, 41),
        ylabel="Height (m)",
        xticks=np.arange(60, 190, 20),
        yticks=[0, 20, 40],
    )
    b.set_xlabel("Front position, x (m)", labelpad=2)
    g.set_title("Reaction during the hold", loc="left", fontsize=14, pad=8)
    g.set(
        xlim=(-0.02, 2.02),
        ylim=(3, 31),
        ylabel="Force (MN)",
        xticks=[0.0, 0.5, 1.0, 1.5, 2.0],
        yticks=[5, 15, 25],
    )
    g.set_xlabel("Time since ramp ended (days)", labelpad=2)
    for j, (title, c, style, rows, i, front, z) in enumerate(runs):
        a.plot(
            rows["opening_mm"][: i + 1],
            rows["front80_mean_m"][: i + 1],
            color=c,
            ls=style,
            lw=2.45 if j else 1.95,
            zorder=10 if j == 0 else 5,
            label=title,
        )
        b.plot(front, z, color=c, ls=style, lw=2.35 if j else 1.85, zorder=10 if j == 0 else 5)
        if j:
            v = rows[i:]
            g.plot(v["time_days"] - v["time_days"][0], v["reaction_MN"], lw=2.4, color=c)
    a.legend(
        loc="upper left",
        frameon=False,
        ncol=1,
        fontsize=11,
        handlelength=2.8,
        borderaxespad=0.35,
        labelspacing=0.45,
    )
    label(
        0.055,
        0.051,
        "Wet slab   •   240 × 120 × 40 m   •   5 m mesh   •   60 m seed   •   ℓ = 10 m   •   Front at d = 0.8   •   Mean over nine vertical nodes",
        11,
        color=sub,
    )
    fig.savefig(file, dpi=175, facecolor="white")
    plt.close(fig)


def rate_frame(folder, runs, index, output):
    """Vertical centre-plane slices at exactly matching boundary displacements."""
    from view_rift3d import field

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")

    def label(x, y, t, size=13, **kw):
        fig.text(x, y, t, fontsize=size, **kw)

    label(
        0.055,
        0.944,
        "KRAKEN    /    3D MAXWELL ICE    /    LOADING RATE",
        12,
        weight="bold",
        color=teal,
    )
    label(0.055, 0.885, "Rift growth at the same side opening", 25, weight="bold")
    label(0.948, 0.945, "Side opening", 13, ha="right", color=sub)
    label(0.948, 0.885, f"{index / 10:.2f} mm", 25, ha="right", weight="bold", color=teal)
    fig.add_artist(
        plt.Line2D([0.055, 0.95], [0.855, 0.855], transform=fig.transFigure, color="#cfdee4", lw=1)
    )
    label(0.079, 0.815, "Mean front position", 16, weight="bold")
    label(0.495, 0.815, "Ramp", 15, weight="bold")
    label(0.580, 0.815, "Vertical section along each rift", 15, weight="bold")
    a = fig.add_axes([0.079, 0.158, 0.368, 0.623])
    a.set(
        xlim=(-0.02, 2.04),
        ylim=(53, 190),
        xlabel="Side opening (mm)",
        ylabel="Front position, x (m)",
        xticks=np.arange(0, 2.1, 0.4),
        yticks=np.arange(60, 190, 20),
    )
    a.grid(axis="y", color="#d5e3ea", lw=0.9)
    a.set_axisbelow(True)
    a.axvline(index / 10, color="#9bb2bf", lw=1.1, ls=":")
    for j, (title, c, style, rows, i, front, z) in enumerate(runs):
        x = rows["opening_mm"][: i + 1]
        y = rows["front80_mean_m"][: i + 1]
        a.plot(x, y, color=c, ls=style, lw=1.65, alpha=0.21)
        a.plot(
            x[: index + 1],
            y[: index + 1],
            color=c,
            ls=style,
            lw=2.65,
            zorder=8 if j == 0 else 4,
            label=title,
        )
        a.plot(x[index], y[index], "o", color=c, mec="white", mew=1, ms=8, zorder=10)
        base = 0.674 - 0.133 * j
        label(0.495, base + 0.062, title, 14, color=c, weight="bold")
        label(0.495, base + 0.023, f"{y[index]:.1f} m", 13, color=sub)
        panel = fig.add_axes([0.58, base, 0.37, 0.108])
        with np.load(folder / cases[j][0] / f"step{index:03}.npz") as snap:
            k = len(snap["y"]) // 2
            plane = snap["damage"][:, k - 1 : k + 1, :].mean(1)
            field(panel, snap["x"], snap["z"], plane, 6, 0.9 * z[-1])
        panel.set_yticks([])
        panel.set_xticks(np.arange(0, 241, 40))
        if j == 4:
            panel.set_xlabel("Distance from loaded end, x (m)")
        else:
            panel.tick_params(labelbottom=False, bottom=False)
        for spine in panel.spines.values():
            spine.set_visible(True)
    a.legend(
        frameon=False, fontsize=13, loc="upper left", ncol=1, borderaxespad=0.7, handlelength=3.0
    )
    label(
        0.055,
        0.027,
        "Same 60 m seed and 5 m mesh   •   Mean of the d = 0.8 front over depth",
        11,
        color=sub,
    )
    label(
        0.95, 0.027, "Sections at y = 0   •   Dashed line at sea level", 11, color=sub, ha="right"
    )
    fig.savefig(output, dpi=120, facecolor="white")
    plt.close(fig)


def rate_movie(folder, path):
    import subprocess
    from tempfile import TemporaryDirectory

    runs = load_runs(folder)
    with TemporaryDirectory() as temp:
        for i in range(21):
            rate_frame(folder, runs, i, Path(temp) / f"{i:04}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "2",
                "-i",
                str(Path(temp) / "%04d.png"),
                "-vf",
                "fps=20,tpad=start_mode=clone:start_duration=0.5:stop_mode=clone:stop_duration=2.5",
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
                str(path),
            ],
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--movie", type=Path)
    args = p.parse_args()
    comparison(args.runs, args.output)
    if args.movie:
        rate_movie(args.runs, args.movie)


if __name__ == "__main__":
    main()
