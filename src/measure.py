"""Finite-state risk-neutral measure recovery shared by both project parts."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, lsq_linear
from scipy import sparse
import osqp


@dataclass
class RecoveryResult:
    probabilities: np.ndarray
    fitted_prices: np.ndarray
    objective: float
    first_stage_objective: float
    norm_error: float
    martingale_error: float


def call_payoffs(states, strikes):
    """Return payoff matrix: rows = strikes, columns = terminal states."""
    states = np.asarray(states, dtype=float)
    strikes = np.asarray(strikes, dtype=float)
    return np.maximum(states[None, :] - strikes[:, None], 0.0)


def _project_to_feasible(q, M, v):
    """Find an L1-nearest vector satisfying the exact linear constraints.

    This removes small numerical bound violations from the QP solution before
    constructing the fitted-price equalities used by the second stage.
    """
    n = len(q)
    identity = np.eye(n)
    inequalities = np.block([
        [identity, -identity],
        [-identity, -identity],
    ])
    equalities = np.hstack((M, np.zeros((M.shape[0], n))))
    result = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=inequalities,
        b_ub=np.r_[q, -q],
        A_eq=equalities,
        b_eq=v,
        bounds=[(0.0, 1.0)] * n + [(0.0, None)] * n,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Feasibility projection failed: {result.message}")
    return result.x[:n]


def recover(payoffs, target_prices, exact_payoffs, exact_targets, discount=1.0, tol=1e-8):
    """Recover probabilities using constrained LSQ and numerical tie-breaking.

    Rows of ``payoffs``/``exact_payoffs`` are *terminal* instrument payoffs.
    Both target arrays are time-zero prices, so the discount factor is applied
    to both matrices. Probabilities are nonnegative and sum to one.

    Stage 1 minimizes equal-weight squared pricing errors subject to linear
    constraints. Stage 2 approximately selects a distribution closest to
    uniform while preserving the first-stage fitted prices. Numerical
    constraint residuals are checked against ``tol``.
    """
    P = np.asarray(payoffs, dtype=float)
    E = np.asarray(exact_payoffs, dtype=float)
    y = np.asarray(target_prices, dtype=float).reshape(-1)
    z = np.asarray(exact_targets, dtype=float).reshape(-1)
    if P.ndim != 2 or E.ndim != 2:
        raise ValueError("Payoff matrices must have two dimensions")
    n = P.shape[1]
    if n == 0 or E.shape[1] != n or len(y) != P.shape[0] or len(z) != E.shape[0]:
        raise ValueError("Inconsistent matrix dimensions")
    if not np.isfinite(discount) or discount <= 0 or tol <= 0:
        raise ValueError("discount and tol must be positive and finite")
    if not all(np.all(np.isfinite(a)) for a in (P, E, y, z)):
        raise ValueError("Inputs must contain only finite numbers")

    # Normalize rows of the exact equations for numerical conditioning.
    exact_matrix = np.vstack((np.ones((1, n)), discount * E))
    exact_values = np.r_[1.0, z]
    row_scales = np.maximum(1.0, np.max(np.abs(exact_matrix), axis=1))
    M = exact_matrix / row_scales[:, None]
    v = exact_values / row_scales

    feasible = linprog(np.zeros(n), A_eq=M, b_eq=v,
                       bounds=(0.0, 1.0), method="highs")
    if not feasible.success:
        raise ValueError("No feasible risk-neutral distribution for exact constraints")

    A = discount * P
    price_scale = max(1.0, float(np.max(np.abs(y), initial=0.0)))
    D = A / price_scale
    target = y / price_scale
    uniform = np.full(n, 1.0 / n)

    # Stage 1: split-variable convex QP. x = [q, residual],
    # minimize 0.5 * ||residual||^2 while D @ q - residual = target.
    # This avoids forming D.T @ D, which can be poorly conditioned.
    m = len(y)
    first_P = sparse.block_diag(
        (sparse.csc_matrix((n, n)), sparse.eye(m, format="csc")),
        format="csc",
    )
    first_A = sparse.vstack([
        sparse.hstack([sparse.csc_matrix(D), -sparse.eye(m, format="csc")]),
        sparse.hstack([sparse.csc_matrix(M), sparse.csc_matrix((M.shape[0], m))]),
        sparse.hstack([sparse.eye(n, format="csc"), sparse.csc_matrix((n, m))]),
    ], format="csc")
    first_l = np.r_[target, v, np.zeros(n)]
    first_u = np.r_[target, v, np.ones(n)]
    first_seed = np.clip(feasible.x, 0.0, 1.0)
    first_solver = osqp.OSQP()
    first_solver.setup(
        P=first_P, q=np.zeros(n + m), A=first_A,
        l=first_l, u=first_u,
        eps_abs=1e-9, eps_rel=1e-9, max_iter=200000,
        polishing=True, adaptive_rho=True, verbose=False,
    )
    first_solver.warm_start(x=np.r_[first_seed, D @ first_seed - target])
    first = first_solver.solve(raise_error=False)
    if first.x is None or first.info.status not in ("solved", "solved inaccurate"):
        raise RuntimeError(f"First-stage least squares failed: {first.info.status}")
    first_q = first.x[:n]
    first_residual = first.x[n:]
    first_errors = (
        float(np.max(np.abs(M @ first_q - v))),
        float(np.max(np.abs(D @ first_q - first_residual - target))) if m else 0.0,
        float(max(0.0, -first_q.min(), first_q.max() - 1.0)),
    )
    # Use tol for exact equalities; allow limited roundoff in box constraints.
    if max(first_errors) > tol:
        raise RuntimeError(
            f"First-stage OSQP returned insufficiently feasible solution: "
            f"status={first.info.status}, residuals={first_errors}"
        )

    # Remove small numerical violations of the first-stage constraints.
    first_q = _project_to_feasible(first_q, M, v)

    # All exact LSQ minimizers share the same fitted-price vector.
    # Work with the numerically computed first-stage fitted prices.
    fit = D @ first_q
    stack = np.vstack((M, D))
    _, singular_values, Vt = np.linalg.svd(stack, full_matrices=False)
    rank = int(np.sum(singular_values > 1e-10 * max(1.0, singular_values[0])))
    B = Vt[:rank, :]
    c = B @ first_q

    # Stage 2: approximate projection onto the
    # optimal fitted-price set.
    weight = 1e6

    projection = lsq_linear(
        np.vstack([
            weight * B,
            np.eye(n),
        ]),
        np.r_[
            weight * c,
            uniform,
        ],
        bounds=(0.0, 1.0),
        method="bvls",
        tol=1e-12,
        max_iter=3000,
    )

    if not projection.success:
        raise RuntimeError(
            f"Tie-breaking projection failed: {projection.message}"
        )

    q = projection.x

    second_errors = (
        float(np.max(np.abs(M @ q - v))),
        float(np.max(np.abs(D @ q - fit))) if m else 0.0,
        float(max(0.0, -q.min(), q.max() - 1.0)),
    )
    if max(second_errors) > tol:
        raise RuntimeError(
            f"Tie-breaking failed to preserve constraints: "
            f"residuals={second_errors}"
        )

    first_sse = float(np.sum((A @ first_q - y) ** 2))
    final_sse = float(np.sum((A @ q - y) ** 2))

    fitted = A @ q
    return RecoveryResult(
        probabilities=q,
        fitted_prices=fitted,
        objective=final_sse,
        first_stage_objective=first_sse,
        norm_error=float(abs(q.sum() - 1.0)),
        martingale_error=float(np.max(np.abs(discount * E @ q - z))) if E.shape[0] else 0.0,
    )


def recover_calls(spot, rate, maturity, states, strikes, mids):
    discount = np.exp(-rate * maturity)
    return recover(call_payoffs(states, strikes), np.asarray(mids),
                   np.asarray(states)[None, :], np.array([spot]), discount)


def gap_price(states, probabilities, rate, maturity, pay_strike, trigger):
    h = (np.asarray(states) - pay_strike) * (np.asarray(states) > trigger)
    return float(np.exp(-rate * maturity) * (np.asarray(probabilities) @ h))
