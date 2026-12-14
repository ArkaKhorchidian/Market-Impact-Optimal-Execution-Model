"""E[C] from cost_of_trajectory must equal the simulator's mean shortfall."""

import numpy as np
import pytest

from src.almgren_chriss import cost_of_trajectory, optimal_trajectory, twap_trajectory
from src.execution_sim import simulate_execution

X, T, S0 = 1_000_000.0, 1.0, 100.0
GAMMA, ETA = 2.5e-7, 2.5e-6


@pytest.mark.parametrize("N", [1, 5, 50])
def test_expected_cost_equals_noise_free_shortfall_twap(N):
    h = twap_trajectory(X, N, T)
    # With sigma = 0 the simulated IS is deterministic and equals E[C].
    sim = simulate_execution(h, T, S0, 0.0, GAMMA, ETA, rng=np.random.default_rng(0))
    ec = cost_of_trajectory(h, T, 0.0, GAMMA, ETA, X)["expected_cost"]
    assert ec == pytest.approx(sim.is_cost, rel=1e-10)


def test_expected_cost_equals_noise_free_shortfall_front_loaded():
    _, h = optimal_trajectory(X, T, 10, 0.02, GAMMA, ETA, lam=1e-2)
    sim = simulate_execution(h, T, S0, 0.0, GAMMA, ETA, rng=np.random.default_rng(0))
    ec = cost_of_trajectory(h, T, 0.0, GAMMA, ETA, X)["expected_cost"]
    assert ec == pytest.approx(sim.is_cost, rel=1e-10)


def test_block_trade_pays_no_permanent_impact_on_itself():
    # Selling everything in one interval: the only trade executes at S0 minus
    # temporary impact, so the cost is eta * X^2 / T with no permanent term.
    h = np.array([X, 0.0])
    ec = cost_of_trajectory(h, T, 0.0, GAMMA, ETA, X)["expected_cost"]
    assert ec == pytest.approx(ETA * X**2 / T, rel=1e-12)
