"""compare_strategies must build the AC schedule from the volatility it simulates."""

import numpy as np

import src.execution_sim as sim
from src.almgren_chriss import optimal_trajectory

X, T, N, S0 = 1e5, 1.0, 20, 100.0
SIGMA, GAMMA, ETA = 0.02, 2.5e-7, 2.5e-6   # sigma is fractional (2 %/day)
LAM = 5.6e-6                               # κT ≈ 3 with dollar vol 0.02 * 100


def test_ac_schedule_uses_dollar_volatility(monkeypatch):
    seen = []

    def spy(X_, T_, N_, sigma_, gamma_, eta_, lam_):
        seen.append(sigma_)
        return optimal_trajectory(X_, T_, N_, sigma_, gamma_, eta_, lam_)

    monkeypatch.setattr(sim, "optimal_trajectory", spy)
    sim.compare_strategies(X=X, T=T, N=N, sigma=SIGMA, gamma=GAMMA, eta=ETA,
                           lam=LAM, S0=S0, n_sims=2, seed=0)
    assert seen == [SIGMA * S0]


def test_ac_beats_twap_on_simulated_mean_variance_utility():
    stats = sim.compare_strategies(X=X, T=T, N=N, sigma=SIGMA, gamma=GAMMA,
                                   eta=ETA, lam=LAM, S0=S0, n_sims=2000, seed=0)

    def u(name):
        dollars = stats[name].is_bps_all * X * S0 / 1e4
        return dollars.mean() + LAM * dollars.var()

    # The AC schedule is the mean-variance optimum for the simulated dynamics,
    # so it must clearly beat TWAP on E[IS] + λ·Var[IS].
    assert u("AC2001") < 0.9 * u("TWAP")
