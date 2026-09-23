"""
Payoff functions and their pathwise derivatives.

Reference: "First-order Martingale model risk and semi-static hedging"
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from src.models import ModelSample


# ---------------------------------------------------------------------------
# Forward-start European payoff
# ---------------------------------------------------------------------------

def forward_start_payoff(sample: ModelSample) -> np.ndarray:
    """
    Pathwise payoff for the forward-start European call:
        delta_m g(mu, x) = (x2 - x1)^+

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    np.ndarray of shape (N,), non-negative
    """
    return np.maximum(sample.X2 - sample.X1, 0.0)


def forward_start_indicator(sample: ModelSample) -> np.ndarray:
    """
    Indicator I = 1_{X2 > X1}.

    At the tie set X2 = X1, we use the convention I = 0
    (probability-zero event under continuous models).

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    np.ndarray of shape (N,), values in {0, 1}
    """
    return (sample.X2 > sample.X1).astype(float)


def forward_start_gradient(sample: ModelSample) -> tuple[np.ndarray, np.ndarray]:
    """
    Pathwise gradient of delta_m g at x:
        partial_x1 delta_m g = -I
        partial_x2 delta_m g =  I

    where I = 1_{X2 > X1}.

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    (grad_x1, grad_x2) : each np.ndarray of shape (N,)
    """
    I = forward_start_indicator(sample)
    return -I, I


def forward_start_reference_value(sample: ModelSample) -> float:
    """
    Monte Carlo estimate of g(mu) = E[(X2 - X1)^+].

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    float
    """
    return float(np.mean(forward_start_payoff(sample)))


# ---------------------------------------------------------------------------
# Conditional exceedance probability q(X1) = E[I | X1]
# ---------------------------------------------------------------------------

def exceedance_prob_analytical(sigma: float, model: str) -> float:
    """
    Analytical constant value of q = E[1_{X2 > X1} | X1].

    For Black-Scholes:
        X2 > X1 iff exp(-sigma^2/2 + sigma*Z2) > 1 iff Z2 > sigma/2
        => q = 1 - Phi(sigma/2)  [constant in X1]

    For Bachelier:
        X2 > X1 iff Z2 > 0
        => q = 1/2  [constant in X1]

    Parameters
    ----------
    sigma : float
    model : str  'BS' or 'Bachelier'

    Returns
    -------
    float
    """
    if model == "BS":
        return float(1.0 - norm.cdf(sigma / 2.0))
    elif model == "Bachelier":
        return 0.5
    else:
        raise ValueError(f"Unknown model: {model}")


def exceedance_prob_mc(sample: ModelSample) -> np.ndarray:
    """
    Monte Carlo estimate of q(X1) = E[I|X1] via sample mean.

    Since q is constant for both BS and Bachelier, this should be
    close to the analytical value.

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    np.ndarray of shape (N,), the estimated q at each sample path
    """
    I = forward_start_indicator(sample)
    return np.full(len(I), float(np.mean(I)))


# ---------------------------------------------------------------------------
# American put payoffs (Exp 2)
# ---------------------------------------------------------------------------

def american_put_payoffs(
    sample: ModelSample,
    K: float = 1.3,
    rho: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Immediate and terminal exercise values for the two-date American put.

    l1(x1) = (e^{-rho}*K - x1)^+
    l2(x2) = (e^{-2rho}*K - x2)^+

    Parameters
    ----------
    sample : ModelSample
    K : float  Strike
    rho : float  Discount parameter

    Returns
    -------
    (l1, l2) : each np.ndarray of shape (N,)
    """
    K1 = np.exp(-rho) * K
    K2 = np.exp(-2.0 * rho) * K
    l1 = np.maximum(K1 - sample.X1, 0.0)
    l2 = np.maximum(K2 - sample.X2, 0.0)
    return l1, l2


def continuation_value_bs(
    x1: np.ndarray,
    sigma: float,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Continuation value c(x1) = E[l2(X2) | X1 = x1] in the Black-Scholes model.

    Conditional on X1 = x1, X2 = x1 * exp(-sigma^2/2 + sigma*Z2)
    (one-step conditional lognormal with log-return ~ N(-sigma^2/2, sigma^2)).

    c(x1) = E[(K2 - x1*R)^+] where R = exp(-sigma^2/2 + sigma*Z) ~ LogNormal.
    This is a standard European put formula under the risk-neutral measure.

    Parameters
    ----------
    x1 : np.ndarray
    sigma : float
    K, rho : float

    Returns
    -------
    np.ndarray of shape same as x1
    """
    K2 = np.exp(-2.0 * rho) * K
    x1 = np.asarray(x1)
    # E[(K2 - x1*R)^+] where R ~ LogNormal(mu=-sigma^2/2, sig=sigma)
    # This equals the BS put price with spot=x1, strike=K2, vol=sigma, r=0, T=1
    # d2 = (log(x1/K2) - sigma^2/2) / sigma ; d1 = d2 + sigma
    # Put = K2 * Phi(-d2) - x1 * Phi(-d1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = np.where(
            x1 > 0,
            (np.log(x1 / K2) - 0.5 * sigma**2) / sigma,
            -np.inf,
        )
    d1 = d2 + sigma
    c = K2 * norm.cdf(-d2) - x1 * norm.cdf(-d1)
    return np.maximum(c, 0.0)


def continuation_value_bachelier(
    x1: np.ndarray,
    sigma: float,
    K: float = 1.3,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Continuation value c(x1) = E[l2(X2) | X1 = x1] in the Bachelier model.

    Conditional on X1 = x1, X2 = x1 + sigma*Z2 ~ N(x1, sigma^2).
    c(x1) = E[(K2 - x1 - sigma*Z)^+] for Z ~ N(0,1).

    Bachelier put closed form:
        c(x1) = (K2 - x1) * Phi(d) + sigma * phi(d),  d = (K2-x1)/sigma

    Parameters
    ----------
    x1 : np.ndarray
    sigma : float
    K, rho : float

    Returns
    -------
    np.ndarray of shape same as x1
    """
    K2 = np.exp(-2.0 * rho) * K
    x1 = np.asarray(x1)
    d = (K2 - x1) / sigma
    c = (K2 - x1) * norm.cdf(d) + sigma * norm.pdf(d)
    return np.maximum(c, 0.0)
