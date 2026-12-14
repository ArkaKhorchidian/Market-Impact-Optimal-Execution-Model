"""optimal_trajectory must be the exact minimiser of U(λ) on the discrete grid."""

import numpy as np
import pytest

from src.almgren_chriss import optimal_trajectory

X, T = 1_000_000.0, 1.0
SIGMA, ETA = 0.02, 2.5e-6


def _ac_utility(h, sigma, gamma, eta, lam):
    """AC2001 eq. 4 utility: ½γX² + (η − ½γτ)/τ Σn² + λσ²τ Σx_k²."""
    N = len(h) - 1
    tau = T / N
    n = -np.diff(h)
    ec = 0.5 * gamma * h[0] ** 2 + (eta - 0.5 * gamma * tau) * np.sum(n**2) / tau
    var = sigma**2 * tau * np.sum(h[1:] ** 2)
    return ec + lam * var


def _exact_minimiser(N, sigma, gamma, eta, lam):
    """Solve the (quadratic) problem for x_1..x_{N-1} as a linear system."""
    tau = T / N
    a = (eta - 0.5 * gamma * tau) / tau
    b = lam * sigma**2 * tau
    m = N - 1
    A = np.zeros((m, m))
    rhs = np.zeros(m)
    for i in range(m):
        A[i, i] = 2 * a + b
        if i > 0:
            A[i, i - 1] = -a
        if i < m - 1:
            A[i, i + 1] = -a
    rhs[0] = a * X
    return np.r_[X, np.linalg.solve(A, rhs), 0.0]


@pytest.mark.parametrize("N,lam,gamma", [
    (4, 2e-2, 0.0),
    (10, 1e-1, 0.0),
    (4, 2e-2, 2.5e-7),
    (6, 5e-2, 5e-6),
])
def test_trajectory_matches_exact_discrete_minimiser(N, lam, gamma):
    _, h = optimal_trajectory(X, T, N, SIGMA, gamma, ETA, lam)
    h_star = _exact_minimiser(N, SIGMA, gamma, ETA, lam)
    np.testing.assert_allclose(h, h_star, rtol=1e-9, atol=1e-6)


def test_no_better_neighbouring_schedule():
    N, lam = 4, 2e-2
    _, h = optimal_trajectory(X, T, N, SIGMA, 0.0, ETA, lam)
    u0 = _ac_utility(h, SIGMA, 0.0, ETA, lam)
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = h.copy()
        g[1:-1] += rng.normal(scale=500.0, size=N - 1)
        assert _ac_utility(g, SIGMA, 0.0, ETA, lam) >= u0 - 1e-6


def test_fine_grid_still_matches_continuous_limit():
    lam, N = 1e-2, 390
    t, h = optimal_trajectory(X, T, N, SIGMA, 0.0, ETA, lam)
    k = np.sqrt(lam * SIGMA**2 / ETA)
    np.testing.assert_allclose(h, X * np.sinh(k * (T - t)) / np.sinh(k * T), rtol=1e-4, atol=1.0)
