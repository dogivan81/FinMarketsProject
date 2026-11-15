"""Shared API behavior needed by the future CRR implementation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from measure import recover


def test_generic_solver_with_discounted_two_state_prices():
    s0, u, d, rate, dt = 100., 1.2, 0.8, 0.05, 0.25
    states = np.array([d*s0, u*s0])
    discount = np.exp(-rate * dt)
    result = recover(
        payoffs=np.zeros((0, 2)), target_prices=np.array([]),
        exact_payoffs=states[None, :], exact_targets=np.array([s0]),
        discount=discount,
    )
    q_up = (np.exp(rate * dt) - d) / (u - d)
    np.testing.assert_allclose(result.probabilities, [1-q_up, q_up], atol=1e-8)
    assert result.martingale_error < 1e-8


def test_shared_solver_accepts_arbitrary_payoff_matrix():
    states = np.array([80., 100., 120.])
    q = np.array([.2, .5, .3])
    P = np.array([[0., 5., 15.], [8., 3., 1.]])
    target = P @ q
    result = recover(P, target, states[None, :], np.array([states @ q]))
    np.testing.assert_allclose(result.fitted_prices, target, atol=1e-7)
