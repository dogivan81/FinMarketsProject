import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pytest
from bounds import gap_price_bounds
from recovery import call_payoffs, gap_price


def test_exact_two_state_bounds_equal_price():
    states = np.array([80., 120.])
    strikes = np.array([100.])
    prices = call_payoffs(states, strikes) @ np.array([.5,.5])
    answer = gap_price_bounds(states, strikes, prices, prices, 100, 0., 1., 100., 110.)
    assert abs(answer.lower - 10.) < 1e-8
    assert abs(answer.upper - 10.) < 1e-8


def test_incomplete_market_gives_interval_and_contains_sample():
    states = np.array([80., 100., 120.])
    strikes = np.array([90.])
    q = np.array([.25, .5, .25])
    prices = call_payoffs(states, strikes) @ q
    interval = gap_price_bounds(states, strikes, prices - 0.5, prices + 0.5,
                                100., 0., 1., 100., 110.)
    sample = gap_price(states, q, 0., 1., 100., 110.)
    assert interval.lower <= sample + 1e-8
    assert sample <= interval.upper + 1e-8
    assert interval.upper > interval.lower


def test_incompatible_spread_is_reported():
    with pytest.raises(ValueError, match='No bid-ask-consistent'):
        gap_price_bounds([80., 120.], [100.], [100.], [101.], 100., 0., 1., 100., 110.)
