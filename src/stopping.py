"""
Two-date American put optimal stopping problem.

Reference: "First-order Martingale model risk and semi-static hedging" §4 / Exp 2.
All routines are custom — Context7 found no library equivalent (paper §4).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from src.models import ModelSample
from src.payoffs import (
    continuation_value_bs,
    continuation_value_bachelier,
    american_put_payoffs,
)


def stopping_rule(
    x1: np.ndarray,
    sigma: float,
    model: str,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Optimal stopping rule: tau_hat(x1) in {1, 2}.

    Stop at t=1 if immediate exercise value l1(x1) <= continuation value c(x1).

    Parameters
    ----------
    x1 : np.ndarray
    sigma : float
    model : str  'BS' or 'Bachelier'
    K, rho : float

    Returns
    -------
    np.ndarray of shape (len(x1),) with values 1 or 2
    """
    K1 = np.exp(-rho) * K
    l1 = np.maximum(K1 - x1, 0.0)

    if model == "BS":
        c = continuation_value_bs(x1, sigma, K, rho)
    elif model == "Bachelier":
        c = continuation_value_bachelier(x1, sigma, K, rho)
    else:
        raise ValueError(f"Unknown model: {model}")

    # Holder maximises payoff: stop at 1 when immediate ≥ continuation.
    # g(mu) = sup_{tau} E[l_tau] — tie-breaking in favour of stopping.
    tau = np.where(l1 >= c, 1, 2).astype(int)
    return tau


def stopped_payoff(
    sample: ModelSample,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Pathwise stopped payoff l_{tau_hat}(X).

    Parameters
    ----------
    sample : ModelSample
    K, rho : float

    Returns
    -------
    np.ndarray of shape (N,)
    """
    l1, l2 = american_put_payoffs(sample, K, rho)
    tau = stopping_rule(sample.X1, sample.sigma, sample.model, K, rho)
    return np.where(tau == 1, l1, l2)


def reference_value_ap(
    sample: ModelSample,
    K: float = 1.3,
    rho: float = 0.05,
) -> float:
    """
    Monte Carlo estimate of g(mu) = E[l_{tau_hat}(X)].

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    float
    """
    return float(np.mean(stopped_payoff(sample, K, rho)))


def partial_x1_conditional(
    x1: np.ndarray,
    tau: np.ndarray,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Conditional expectation of partial_x1 l_{tau_hat}(X) given X1.

    Since partial_x1 depends only on X1 (through tau and the put indicator):
      E[partial_x1 l_{tau_hat} | X1 = x1]
        = -1_{tau(x1)=1} * 1_{x1 < K1}

    Parameters
    ----------
    x1 : np.ndarray
    tau : np.ndarray  stopping rule values (1 or 2) at x1
    K, rho : float

    Returns
    -------
    np.ndarray of shape same as x1
    """
    K1 = np.exp(-rho) * K
    in_money = (x1 < K1).astype(float)
    return -(tau == 1).astype(float) * in_money


def partial_x2_conditional(
    x1: np.ndarray,
    sigma: float,
    tau: np.ndarray,
    model: str,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Conditional expectation of partial_x2 l_{tau_hat}(X) given X1.

    partial_x2 l_{tau_hat}(X) = -1_{tau=2} * 1_{X2 < K2}
    E[partial_x2 | X1 = x1] = -1_{tau(x1)=2} * P(X2 < K2 | X1 = x1)

    Computed analytically from the conditional distribution.

    Parameters
    ----------
    x1 : np.ndarray
    sigma, K, rho : float
    tau : np.ndarray  stopping rule at x1
    model : str

    Returns
    -------
    np.ndarray of shape same as x1
    """
    K2 = np.exp(-2.0 * rho) * K
    stop_at_2 = (tau == 2).astype(float)

    if model == "BS":
        # Conditional on X1=x1, X2 ~ LogNormal with mean x1
        # log(X2/x1) ~ N(-sigma^2/2, sigma^2) => X2 < K2 iff Z2 < (log(K2/x1)+sigma^2/2)/sigma
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(
                x1 > 0,
                (np.log(K2 / x1) + 0.5 * sigma**2) / sigma,
                np.inf,
            )
        prob = norm.cdf(d)
    elif model == "Bachelier":
        # Conditional on X1=x1, X2 = x1 + sigma*Z => X2 < K2 iff Z < (K2-x1)/sigma
        d = (K2 - x1) / sigma
        prob = norm.cdf(d)
    else:
        raise ValueError(f"Unknown model: {model}")

    return -stop_at_2 * prob


# ---------------------------------------------------------------------------
# Sensitivities for American put
# ---------------------------------------------------------------------------

def ap_sensitivities(
    sample: ModelSample,
    K: float = 1.3,
    rho: float = 0.05,
) -> dict[str, float]:
    """
    All adapted first-order sensitivities for the American put.

    Returns
    -------
    dict with keys:
      S_ad        : unconstrained adapted sensitivity
      S_ad_m1     : adapted first-marginal constrained
      S_ad_M      : adapted martingale constrained
      S_ad_M_m1   : adapted martingale + first-marginal constrained
      h_ad_M_mean : mean of optimal adapted-martingale hedge
    """
    X1 = sample.X1
    tau = stopping_rule(X1, sample.sigma, sample.model, K, rho)

    a1 = partial_x1_conditional(X1, tau, K, rho)  # E[d/dx1 | X1]
    a2 = partial_x2_conditional(
        X1, sample.sigma, tau, sample.model, K, rho
    )  # E[d/dx2 | X1]

    # Pathwise partial_x2 (depends on X2)
    K2 = np.exp(-2.0 * rho) * K
    dX2 = -(tau == 2).astype(float) * (sample.X2 < K2).astype(float)

    # Unconstrained adapted: sqrt(E[a1^2 + dX2^2])
    S_ad = float(np.sqrt(np.mean(a1**2 + dX2**2)))

    # First-marginal constrained: S_ad_m1 = ||partial_x2||_{L2}
    S_ad_m1 = float(np.sqrt(np.mean(dX2**2)))

    # Adapted martingale: h_ad_M = 0.5*(a1 - a2)
    h_ad_M = 0.5 * (a1 - a2)  # function of X1
    # Adjusted gradient: [a1 + (-1)*h_ad_M, dX2 + h_ad_M] = [a1 - h, dX2 + h]
    # With J=(-1,1): adjusted = [a1 - h_ad_M, dX2 + h_ad_M]
    adj1 = a1 - h_ad_M
    adj2 = dX2 + h_ad_M
    S_ad_M = float(np.sqrt(np.mean(adj1**2 + adj2**2)))

    # Martingale + first marginal: h_M_m1 = -a2, f_M_m1 = h_M_m1 - a1
    h_M_m1 = -a2
    # Adjusted second component: dX2 + h_M_m1
    adj2_m1 = dX2 + h_M_m1
    S_ad_M_m1 = float(np.sqrt(np.mean(adj2_m1**2)))

    return {
        "S_ad": S_ad,
        "S_ad_m1": S_ad_m1,
        "S_ad_M": S_ad_M,
        "S_ad_M_m1": S_ad_M_m1,
        "h_ad_M_mean": float(np.mean(h_ad_M)),
    }
