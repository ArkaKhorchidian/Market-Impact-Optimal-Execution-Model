"""GARCH(1,1) forecasts must follow the standard recursion."""

import numpy as np
import pytest

from src.utils import log_returns
from src.vol_estimator import GARCH11


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(1)
    prices = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(500)))
    return GARCH11().fit(prices), prices


def test_one_step_forecast_uses_last_shock(fitted):
    g, prices = fitted
    eps_T = log_returns(prices)[-1] - g.mu_
    expected = g.omega_ + g.alpha_ * eps_T**2 + g.beta_ * g.conditional_variances_[-1]
    assert g.forecast(1)[0] == pytest.approx(expected, rel=1e-12)


def test_multi_step_forecast_recursion(fitted):
    g, _ = fitted
    f = g.forecast(5)
    ab = g.alpha_ + g.beta_
    # E[σ²_{T+h+1}] = ω + (α+β)·E[σ²_{T+h}] for h ≥ 1
    for i in range(1, 5):
        assert f[i] == pytest.approx(g.omega_ + ab * f[i - 1], rel=1e-12)


def test_consecutive_forecasts_are_not_duplicated(fitted):
    g, _ = fitted
    f = g.forecast(3)
    assert f[0] != pytest.approx(f[1], rel=1e-9)


def test_long_horizon_converges_to_unconditional(fitted):
    g, _ = fitted
    assert g.forecast(5000)[-1] == pytest.approx(g.unconditional_vol**2, rel=1e-6)
