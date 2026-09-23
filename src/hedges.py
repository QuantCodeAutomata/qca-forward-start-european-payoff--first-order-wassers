"""
Optimal hedge functions for forward-start and American put experiments.

Reference: "First-order Martingale model risk and semi-static hedging"
All hedge formulas are custom — Context7 found no library equivalent.
"""

from __future__ import annotations

import numpy as np
from src.models import ModelSample
from src.payoffs import exceedance_prob_analytical, forward_start_indicator


# ---------------------------------------------------------------------------
# Forward-start hedges
# ---------------------------------------------------------------------------

def adapted_martingale_hedge_fs(
    x1_grid: np.ndarray,
    sigma: float,
    model: str,
) -> np.ndarray:
    """
    Adapted martingale hedge for the forward-start payoff.

    h_ad_M(X1) = 0.5 * E[(partial_x1 - partial_x2) delta_m g | X1]
               = 0.5 * E[-2I | X1] = -q(X1)

    Since q is constant for both BS and Bachelier, the hedge is a constant.

    Parameters
    ----------
    x1_grid : np.ndarray
    sigma : float
    model : str

    Returns
    -------
    np.ndarray of shape (len(x1_grid),)
    """
    q = exceedance_prob_analytical(sigma, model)
    return np.full(len(x1_grid), -q)


def first_marginal_hedge_fs(
    x1_grid: np.ndarray,
    sigma: float,
    model: str,
) -> np.ndarray:
    """
    Adapted first-marginal constrained hedge for the forward-start payoff.

    f_m1(X1) = -E[partial_x1 delta_m g | X1] = E[I|X1] = q(X1)

    Parameters
    ----------
    x1_grid : np.ndarray
    sigma : float
    model : str

    Returns
    -------
    np.ndarray of shape (len(x1_grid),)
    """
    q = exceedance_prob_analytical(sigma, model)
    return np.full(len(x1_grid), q)


def verify_hedge_zero_cost(sample: ModelSample, h_vals: np.ndarray) -> dict:
    """
    Verify the dynamic hedge has zero cost: E[h(X1)*(X2-X1)] ≈ 0.

    Parameters
    ----------
    sample : ModelSample
    h_vals : np.ndarray  h(X1) values on sample paths

    Returns
    -------
    dict with 'hedge_cost', 'passed'
    """
    cost = float(np.mean(h_vals * (sample.X2 - sample.X1)))
    return {"hedge_cost": cost, "passed": abs(cost) < 0.05}


# ---------------------------------------------------------------------------
# American put hedges
# ---------------------------------------------------------------------------

def adapted_martingale_hedge_ap(
    x1_grid: np.ndarray,
    sigma: float,
    model: str,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Adapted martingale hedge for the American put.

    h_ad_M(X1) = 0.5 * E[(partial_x1 - partial_x2) l_{tau_hat}(X) | X1]

    Since tau_hat is deterministic in X1, and with analytical conditional distributions,
    this can be evaluated without regression.

    h_ad_M(x1) = 0.5 * (a1(x1) - a2(x1))
    where:
      a1(x1) = E[partial_x1 l_{tau_hat} | X1 = x1] = -1_{tau_hat=1} * 1_{x1 < K1}
      a2(x1) = E[partial_x2 l_{tau_hat} | X1 = x1] = -1_{tau_hat=2} * P(X2 < K2 | X1=x1)

    Parameters
    ----------
    x1_grid : np.ndarray
    sigma : float
    model : str
    K, rho : float

    Returns
    -------
    np.ndarray of shape (len(x1_grid),)
    """
    from src.stopping import (
        stopping_rule,
        partial_x1_conditional,
        partial_x2_conditional,
    )

    tau = stopping_rule(x1_grid, sigma, model, K, rho)
    a1 = partial_x1_conditional(x1_grid, tau, K, rho)
    a2 = partial_x2_conditional(x1_grid, sigma, tau, model, K, rho)
    return 0.5 * (a1 - a2)


def martingale_plus_m1_hedge_ap(
    x1_grid: np.ndarray,
    sigma: float,
    model: str,
    K: float = 1.3,
    rho: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adapted martingale + first-marginal constrained hedges for the American put.

    h_M_m1(X1) = -E[partial_x2 l_{tau_hat} | X1]
    f_M_m1(X1) = h_M_m1(X1) - E[partial_x1 l_{tau_hat} | X1]

    Parameters
    ----------
    x1_grid : np.ndarray
    sigma, K, rho : float
    model : str

    Returns
    -------
    (h_M_m1, f_M_m1) : np.ndarray of shape (len(x1_grid),)
    """
    from src.stopping import (
        stopping_rule,
        partial_x1_conditional,
        partial_x2_conditional,
    )

    tau = stopping_rule(x1_grid, sigma, model, K, rho)
    a1 = partial_x1_conditional(x1_grid, tau, K, rho)
    a2 = partial_x2_conditional(x1_grid, sigma, tau, model, K, rho)
    h_M_m1 = -a2
    f_M_m1 = h_M_m1 - a1
    return h_M_m1, f_M_m1
