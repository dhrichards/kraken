"""Numerical checks away from the switching surfaces of the 3D split."""

import numpy as np
from kraken.momentum._quadrature import volume

NU = 0.325
LAM = 2 * NU / (1 - 2 * NU)


def reference(x):
    a = np.empty((len(x), 3, 3))
    i, j = [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]
    a[:, i, j] = a[:, j, i] = x[:, :6] / [1, 1, 1, 2, 2, 2]
    e, v = np.linalg.eigh(a)
    s0 = LAM * e.sum(1)[:, None] + 2 * e
    sp = s0.copy()
    branch = np.zeros(len(e), int)
    for t, (u, w, z) in enumerate(e):
        if u > 0:
            continue
        if w + NU * u > 0:
            branch[t] = 1
            sp[t, 0] -= 2 * (1 + NU) * u
        elif (1 - NU) * z + NU * (u + w) > 0:
            branch[t] = 2
            sp[t] = s0[t, 2] / (1 - NU) * np.array([NU, NU, 1 - NU])
        else:
            branch[t] = 3
            sp[t] = 0
    s = s0 - (1 - x[:, 6:7]) * sp - x[:, 7:8]
    stress = (v * s[:, None, :]) @ v.swapaxes(1, 2)
    return stress[:, i, j], 0.5 * (e * sp).sum(1), branch


def test_elastic3d():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1000, 8))
    x[:, 6:] = rng.uniform(size=(len(x), 2))
    x[:4, :6] = [[1, 1, 1, 0, 0, 0], [-1, -1, -1, 0, 0, 0], [0] * 6, [-1, -1, 2, 0, 0, 0]]
    s, D, psi = np.empty((len(x), 6)), np.empty((len(x), 6, 6)), np.empty(len(x))
    dq = np.empty_like(s)
    volume(x, s, D, psi, dq, NU, 0.0)
    np.testing.assert_array_equal(dq, 0.0)
    s_ref, psi_ref, branch = reference(x)
    assert len(set(branch)) == 4
    np.testing.assert_allclose(s, s_ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(psi, psi_ref, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(D, D.transpose(0, 2, 1), atol=1.0e-13)
    assert np.linalg.eigvalsh(D).min() >= -1.0e-10
    # Independent directional finite differences, including all three shears.
    err = []
    for k in range(6):
        h = np.zeros_like(x)
        h[:, k] = 1.0e-6
        fd = (reference(x + h)[0] - reference(x - h)[0]) / (2.0e-6)
        err.append(np.abs(fd[4:] - D[4:, :, k]).max())
    assert max(err) < 5.0e-7
    print(
        "states",
        len(x),
        "branches",
        np.bincount(branch),
        "max abs stress, psi+, tangent errors",
        np.abs(s - s_ref).max(),
        np.abs(psi - psi_ref).max(),
        max(err),
    )


if __name__ == "__main__":
    test_elastic3d()
