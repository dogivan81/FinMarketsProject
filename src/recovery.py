"""Part I: recover terminal probabilities from call quotes and price gap options.

This module depends on the reusable finite-state solver, never the reverse.
"""
import numpy as np
from measure import recover


def terminal_grid(spot, rate, maturity, strikes, trigger, n=101, scale=1.0):
    strikes = np.asarray(strikes, float)
    if spot <= 0 or maturity <= 0 or n < 2 or len(strikes) < 1 or trigger <= 0 or np.any(strikes <= 0):
        raise ValueError('Invalid spot, maturity, strike, trigger or grid size')
    forward = spot * np.exp(rate * maturity)
    smax = max(2 * forward, strikes.max() + strikes.max() - strikes.min(), 1.25 * trigger) * scale
    return np.linspace(0., smax, n)


def call_payoffs(states, strikes):
    return np.maximum(np.asarray(states)[None, :] - np.asarray(strikes)[:, None], 0.0)


def recover_calls(spot, rate, maturity, states, strikes, mids):
    discount = np.exp(-rate*maturity)
    return recover(call_payoffs(states, strikes), np.asarray(mids),
                   np.asarray(states)[None, :], np.array([spot]), discount)


def gap_price(states, probabilities, rate, maturity, pay_strike, trigger):
    h = (np.asarray(states)-pay_strike) * (np.asarray(states)>trigger)
    return float(np.exp(-rate*maturity) * (np.asarray(probabilities)@h))
