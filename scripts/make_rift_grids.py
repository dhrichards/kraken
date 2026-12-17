"""Conforming Q1 grids. Refine across the prospective crack and near the surfaces."""

from pathlib import Path
import json
import numpy as np
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("axes"))
dest = parser.parse_args().out
dest.mkdir(exist_ok=True, parents=True)


def transverse(h, extra, W=600.0):
    inner = np.arange(0.5 * h, 2 * 10.0 + h, h)
    lo, hi = 1.0, 4.0
    for _ in range(80):
        r = (lo + hi) / 2.0
        outside = np.cumsum(h * r ** np.arange(1, extra + 1)) + inner[-1]
        if outside[-1] < W / 2:
            lo = r
        else:
            hi = r
    outside[-1] = W / 2
    pos = np.r_[inner, outside]
    assert np.diff(pos).min() > 0 and lo > 1
    return np.r_[-pos[::-1], pos]


def save(name, x, y, z):
    axes = {k: v.tolist() for k, v in zip("xyz", map(lambda a: np.asarray(a, float), (x, y, z)))}
    assert 300 in axes["x"] and 180 in axes["z"]
    assert all(np.min(np.diff(a)) > 0 for a in axes.values())
    (dest / f"{name}.json").write_text(json.dumps(axes, indent=2) + "\n")
    n = [len(a) - 1 for a in axes.values()]
    print(name, n, np.prod(n), [round(float(max(np.diff(a))), 2) for a in axes.values()])


x0 = [0, 10, 25, 45, 75, 115, 155, 185, 205, 220]
xf = [780, 795, 815, 845, 885, 945, 1015, 1075, 1115, 1145, 1165, 1180, 1190, 1200]
z0 = [0, 5, 10, 20, 35, 55, 80, 110, 135, 150, 160, 170, 175, 180, 185, 190, 195, 200]
x1 = np.r_[x0, np.arange(230, 780, 10), xf]
save("path10", x1, transverse(10, 5), z0)
save("path10wide", x1, transverse(10, 9), z0)
# Target the region surrounding the seeded front. Keep a waterline at z=180 m.
z1 = [0, 10, 20, 40, 70, 100, 130, 155, 170, 180, 190, 200]
xleft = [0, 20, 50, 95, 145, 190, 220, 240, 255, 270]
xright = [600, 615, 635, 665, 710, 770, 845, 925, 1000, 1060, 1110, 1150, 1180, 1200]
localized = np.r_[xleft, np.arange(280, 600, 10), xright]
save("strip", localized, transverse(10, 5), z1)
save("stripWide", localized, transverse(10, 9), z1)
save("stripZ", localized, transverse(10, 5), np.arange(0, 201, 10))
