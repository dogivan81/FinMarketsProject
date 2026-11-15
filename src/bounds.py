"""No-arbitrage interval for a terminal payoff under observed call bid/ask quotes.

Separate from the least-squares estimator: no change to the recovery algorithm.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from recovery import call_payoffs


@dataclass(frozen=True)
class PriceBounds:
    lower: float
    upper: float
    lower_probabilities: np.ndarray
    upper_probabilities: np.ndarray


def gap_price_bounds(states, strikes, bid, ask, spot, rate, maturity,
                     pay_strike, trigger, tolerance=1e-6):
    """Find min/max discounted gap payoffs over probabilities consistent with quotes.

    Conditions: q >= 0, sum(q) = 1, exp(-rT) * s @ q = spot,
    bid <= exp(-rT) * call_payoffs @ q <= ask.

    Requires the same no-dividend market assumption as the LSQ calculation.
    """
    s = np.asarray(states, dtype=float)
    k = np.asarray(strikes, dtype=float)
    bids, asks = np.asarray(bid, dtype=float), np.asarray(ask, dtype=float)
    if (s.ndim != 1 or k.ndim != 1 or bids.shape != k.shape or asks.shape != k.shape
            or len(s) < 2 or np.any(~np.isfinite(s)) or np.any(~np.isfinite(k))
            or np.any(~np.isfinite(bids)) or np.any(~np.isfinite(asks))
            or np.any(bids < 0) or np.any(asks < bids) or spot <= 0 or maturity <= 0
            or pay_strike > trigger):
        raise ValueError('Invalid market data or payoff parameters')
    discount = np.exp(-rate * maturity)
    option_prices = discount * call_payoffs(s, k)
    gap = discount * (s - pay_strike) * (s > trigger)

    # Row scaling improves LP conditioning; it does not change the feasible set.
    row_scale = np.maximum(1.0, np.maximum(np.abs(bids), np.abs(asks)))
    A_ub = np.vstack((option_prices / row_scale[:, None],
                      -option_prices / row_scale[:, None]))
    b_ub = np.r_[asks / row_scale, -bids / row_scale]
    price_scale = max(1., abs(spot))
    A_eq = np.vstack((np.ones(len(s)), discount * s / price_scale))
    b_eq = np.array([1., spot / price_scale])
    obj_scale = max(1., float(np.max(np.abs(gap))))

    def solve(direction):
        res = linprog(direction * gap / obj_scale, A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method='highs')
        if not res.success:
            raise ValueError('No bid-ask-consistent risk-neutral distribution: ' + res.message)
        q = res.x
        fitted = option_prices @ q
        max_spread_violation = max(0., float(np.max(bids - fitted)),
                               float(np.max(fitted - asks)))
        if (abs(np.sum(q) - 1.) > tolerance
                or abs(discount * (s @ q) - spot) > tolerance * max(1., abs(spot))
                or max_spread_violation > tolerance):
            raise RuntimeError('LP solution failed primal feasibility verification')
        return float(gap @ q), q

    lower, q_lower = solve(1.)
    upper, q_upper = solve(-1.)
    if lower > upper + tolerance:
        raise RuntimeError('Inconsistent LP extrema')
    return PriceBounds(lower, upper, q_lower, q_upper)
