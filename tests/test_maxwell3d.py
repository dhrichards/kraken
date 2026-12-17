"""Run directly with Python, or via pytest."""

import numpy as np
from kraken.momentum._elastic3d import maxwell, update
from kraken.momentum._multirate_material import update_checked
from test_elastic3d import LAM, NU, reference


def solve(x, dt, tangent=True):
    n = len(x)
    s, h, dq = np.empty((n, 6)), np.empty(n), np.empty((n, 6))
    D = np.empty((n, 6, 6)) if tangent else None
    maxwell(x, s, D, h, dq, NU, dt)
    return s, D, h, dq


def cases():
    rng = np.random.default_rng(612)
    x = rng.normal(size=(512, 8))
    x[:, 6:] = rng.uniform(size=(len(x), 2))
    x[:5, :6] = [
        [1, 1, 1, 0, 0, 0],
        [-1, -1, -1, 0, 0, 0],
        [0] * 6,
        [-1, -1, 2, 0, 0, 0],
        [2, 1, 1, 0, 0, 0],
    ]
    x[-20:, 6] = 1.0e-12
    return x


def test_maxwell():
    x = cases()
    weights = np.array([1, 1, 1, 2, 2, 2])
    for dt in (0.0, 0.05, 5.0, 150.0):
        s, D, h, dq = solve(x, dt)
        s1, _, h1, dq1 = solve(x, dt, False)
        for both in [(s, s1), (h, h1), (dq, dq1)]:
            np.testing.assert_array_equal(*both)
        y = x.copy()
        y[:, :6] -= dq
        sr, hr, branches = reference(y)
        assert len(set(branches)) == 4
        np.testing.assert_allclose(s, sr, atol=1.0e-10, rtol=1.0e-11)
        np.testing.assert_allclose(h, hr, atol=1.0e-10, rtol=1.0e-11)
        dev = s.copy()
        dev[:, :3] -= s[:, :3].mean(axis=1, keepdims=True)
        I = (dev**2 * weights).sum(1, keepdims=True) * 0.5
        eq = dq - dt * I * dev * weights
        assert abs(eq).max() < 2.0e-10
        assert abs(dq[:, :3].sum(1)).max() < 1.0e-10
        assert np.min((s * dq).sum(1)) >= -1.0e-12
        np.testing.assert_allclose(D, D.transpose(0, 2, 1), atol=1.0e-11)
        assert np.min(np.linalg.eigvalsh(D)) > -1.0e-9
        if dt == 0:
            se, De, he = np.empty_like(s), np.empty_like(D), np.empty_like(h)
            update(x, se, De, he, NU)
            for both in [(s, se), (h, he), (D, De)]:
                np.testing.assert_allclose(*both, atol=1.0e-10)
        err = []
        for i in range(6):
            step = np.zeros_like(x)
            step[:, i] = 1.0e-6
            fd = (solve(x + step, dt, False)[0] - solve(x - step, dt, False)[0]) / (2.0e-6)
            mask = np.arange(len(x)) != 2
            err.append(np.max(abs(fd[mask] - D[mask, :, i])))
        print(
            f"dt* {dt:g}, branches {np.bincount(branches)}, stress {abs(sr - s).max():.3g}, psi+ {abs(hr - h).max():.3g}, flow {abs(eq).max():.3g}, tangent {max(err):.3g}"
        )
        assert max(err) < 1.0e-6


def test_plane():
    x = cases()[5:].copy()
    x[:, [3, 5]] = 0.0
    shift = x[:, 7] / (2 + 3 * LAM)
    inputs = np.column_stack(
        (x[:, :3] - shift[:, None], x[:, 4] * 0.5, x[:, 6], shift, np.zeros(len(x)))
    )
    out = np.empty((len(x), 15))
    for dt in (0.1, 10.0, 100.0):
        assert update_checked(inputs, out, dt, NU, 1.0)
        s, D, _, q = solve(x, dt)
        i = [0, 2, 4]
        exact = np.column_stack((q[:, i] / [1, 1, 2], s[:, i], D[:, i, :][:, :, i].reshape(-1, 9)))
        print(
            f"2D limit dt* {dt:g}, max abs errors in strain, stress, tangent",
            *[np.max(abs(out[:, j:k] - exact[:, j:k])) for j, k in [(0, 3), (3, 6), (6, 15)]],
        )
        np.testing.assert_allclose(out, exact, rtol=1.0e-8, atol=1.0e-9)


def test_relaxation():
    # Uniform strain hold. Exact physical shear stress at 1 day in Pa.
    mu = 9.33e9 / (2 * (1 + NU))
    pc = 900 * 9.81 * 40
    A = 3.56e-25
    stress0 = 100.0e3
    seconds = 86400.0
    target = stress0 / np.sqrt(1 + 4 * mu * A * stress0**2 * seconds)
    errors = []
    for n in (10, 20, 40, 80, 160, 320):
        x = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, stress0 / pc, 1.0, 0.0]])
        for _ in range(n):
            s, _, _, q = solve(x, seconds / n * mu * A * pc**2)
            x[:, :6] -= q
        stress = pc * s.item(5)
        errors.append(abs(stress / target - 1))
        print(
            f"1 day simple shear, nsteps {n}, stress {stress:.6f} Pa, exact {target:.6f} Pa, rel error {errors[-1]:.4g}"
        )
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert min(rates) > 0.90 and max(rates) < 1.05 and errors[-1] < 0.002


if __name__ == "__main__":
    test_maxwell()
    test_plane()
    test_relaxation()


def test_lagged_and_linear_plane_limit():
    """A unit frozen fluidity is n=1. Also compare Picard and blended tangents."""
    x = cases()[5:].copy()
    x[:, [3, 5]] = 0.0
    shift = x[:, 7] / (2 + 3 * LAM)
    inputs = np.column_stack(
        (x[:, :3] - shift[:, None], x[:, 4] / 2, x[:, 6], shift, np.ones(len(x)))
    )
    out = np.empty((len(x), 15))
    s, D, h, q = solve(x, 0.0)
    for theta, f in [
        (0.0, None),
        (0.0, np.linspace(0.01, 1.0, len(x))),
        (0.6, np.linspace(0.0, 2.0, len(x))),
    ]:
        inputs[:, 6] = 1.0 if f is None else f
        assert update_checked(inputs, out, 3.0, NU, theta)
        maxwell(x, s, D, h, q, NU, 3.0, theta, f)
        i = [0, 2, 4]
        expected = np.column_stack(
            (q[:, i] / [1.0, 1.0, 2.0], s[:, i], D[:, i, :][:, :, i].reshape(-1, 9))
        )
        np.testing.assert_allclose(out, expected, atol=1.0e-10, rtol=1.0e-9)
        previous = out.copy()
        out.fill(np.nan)
        assert update_checked(inputs, out, 3.0, NU, theta, False)
        np.testing.assert_array_equal(out[:, :6], previous[:, :6])
        assert np.isnan(out[:, 6:]).all()
