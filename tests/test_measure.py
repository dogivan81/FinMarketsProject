"""Tests for the shared risk-neutral measure solver and Part I pricing."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from measure import recover
from recovery import call_payoffs, gap_price, recover_calls, terminal_grid


def test_two_state_exact_and_reuse_in_crr():
    states = np.array([80.0, 120.0])
    result = recover(
        np.empty((0, 2)), np.empty(0), states[None, :], np.array([100.0])
    )
    np.testing.assert_allclose(result.probabilities, [0.5, 0.5], atol=1e-8)


def test_synthetic_prices_reproduced():
    strikes = np.array([80, 90, 100, 110, 120])
    states = terminal_grid(100, 0.03, 0.25, strikes, 110, 21)
    probabilities = np.zeros(len(states))
    forward = 100 * np.exp(0.03 * 0.25)
    probabilities[5] = (states[15] - forward) / (states[15] - states[5])
    probabilities[15] = 1 - probabilities[5]
    prices = np.exp(-0.03 * 0.25) * call_payoffs(states, strikes) @ probabilities

    result = recover_calls(100, 0.03, 0.25, states, strikes, prices)
    np.testing.assert_allclose(result.fitted_prices, prices, atol=1e-6)
    assert np.min(result.probabilities) >= -1e-9
    assert abs(result.probabilities.sum() - 1) < 1e-8


def test_tie_breaking_closest_to_uniform():
    states = np.array([80.0, 100.0, 120.0])
    result = recover(
        call_payoffs(states, [100.0]),
        np.array([20 / 3]),
        states[None, :],
        np.array([100.0]),
    )
    np.testing.assert_allclose(result.probabilities, [1 / 3] * 3, atol=1e-7)
    np.testing.assert_allclose(result.fitted_prices, [20 / 3], atol=1e-8)


def test_first_stage_known_unique_optimum():
    result = recover(
        np.array([[0.0, 20.0]]),
        np.array([12.0]),
        np.array([[80.0, 120.0]]),
        np.array([100.0]),
    )
    np.testing.assert_allclose(result.probabilities, [0.5, 0.5], atol=1e-7)
    np.testing.assert_allclose(result.fitted_prices, [10.0], atol=1e-6)
    np.testing.assert_allclose(result.objective, 4.0, atol=1e-5)
    np.testing.assert_allclose(result.first_stage_objective, 4.0, atol=1e-5)


def test_inexact_mid_price_with_free_state():
    result = recover(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([-2.0]),
        np.empty((0, 3)),
        np.empty(0),
    )
    np.testing.assert_allclose(result.probabilities, [0.5, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(result.objective, 4.0, atol=1e-5)


def test_recover_calls():
    result = recover_calls(100.0, 0.0, 1.0, [80.0, 120.0], [100.0], [10.0])
    np.testing.assert_allclose(result.probabilities, [0.5, 0.5], atol=1e-8)


def test_gap_formula():
    assert gap_price([80, 120], [0.5, 0.5], 0, 1, 100, 110) == 10.0


def test_infeasible():
    with pytest.raises(ValueError):
        recover(
            np.empty((0, 2)),
            np.empty(0),
            np.array([[80.0, 120.0]]),
            np.array([200.0]),
        )
