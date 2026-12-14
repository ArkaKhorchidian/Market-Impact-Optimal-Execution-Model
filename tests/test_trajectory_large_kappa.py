"""optimal_trajectory must stay finite for large κT (strong risk aversion)."""

import numpy as np
import pytest

from src.almgren_chriss import optimal_trajectory
from src.utils import validate_trajectory

X, T, N = 1_000_000.0, 1.0, 10
GAMMA, ETA = 2.5e-7, 2.5e-6


@pytest.mark.parametrize("lam", [1.0, 10.0, 1e6])
def test_large_kappa_does_not_raise(lam):
    # sigma = $2/day (2 % of a $100 stock): κT = sqrt(lam*4/2.5e-6) ≥ 1265
    _, h = optimal_trajectory(X, T, N, 2.0, GAMMA, ETA, lam)
    assert np.all(np.isfinite(h))
    validate_trajectory(h, X)
    # Essentially everything is sold in the first interval.
    assert h[1] < 1e-3 * X


@pytest.mark.parametrize("lam", [1e-4, 1e-2, 1e-1])
def test_moderate_kappa_is_still_a_sinh_profile(lam):
    # Any x_j = X sinh(c(N-j))/sinh(cN) satisfies
    # (x_{j-1} + x_{j+1}) / x_j = 2 cosh(c), the same for every interior j.
    _, h = optimal_trajectory(X, T, N, 0.02, GAMMA, ETA, lam)
    ratios = (h[:-2] + h[2:]) / h[1:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-10)
    assert ratios[0] > 2.0


def test_tiny_kappa_is_twap():
    _, h = optimal_trajectory(X, T, N, 0.02, GAMMA, ETA, 1e-16)
    np.testing.assert_allclose(h, X * (1 - np.arange(N + 1) / N), rtol=1e-6, atol=1e-3)
