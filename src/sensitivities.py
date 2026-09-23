"""
First-order Wasserstein sensitivity formulas.

Implements unconstrained and constrained sensitivities for:
  - Standard Wasserstein (p=2)
  - Adapted Wasserstein (p=2)
  - Adapted + first-marginal constrained
  - Adapted + martingale constrained
  - Adapted + martingale + first-marginal constrained
  - Classical standard-Wasserstein martingale constrained

Reference: "First-order Martingale model risk and semi-static hedging"
All formulas are custom — Context7 found no library equivalent (paper §3).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from src.models import ModelSample
from src.payoffs import (
    forward_start_indicator,
    exceedance_prob_analytical,
)


# ---------------------------------------------------------------------------
# Forward-start: closed-form sensitivities (Bachelier / BS)
# ---------------------------------------------------------------------------

def closed_form_sensitivities(sigma: float, model: str) -> dict[str, float]:
    """
    Closed-form first-order sensitivities for the forward-start payoff.

    Let p = q = E[1_{X2>X1}|X1] (constant for both model families).

    Sensitivities (all positive, paper §3):
      S_std      = sqrt(2p)
      S_ad       = sqrt(p + p^2)
      S_ad_m1    = sqrt(p)
      S_ad_M     = sqrt(p - p^2)  = sqrt(p*(1-p)) = sqrt(Var(Bernoulli(p)))
      S_ad_M_m1  = sqrt(p - p^2)  (same as martingale for this payoff)

    Parameters
    ----------
    sigma : float
    model : str  'BS' or 'Bachelier'

    Returns
    -------
    dict with keys 'p', 'S_std', 'S_ad', 'S_ad_m1', 'S_ad_M', 'S_ad_M_m1'
    """
    p = exceedance_prob_analytical(sigma, model)
    return {
        "p": p,
        "S_std": float(np.sqrt(2.0 * p)),
        "S_ad": float(np.sqrt(p + p**2)),
        "S_ad_m1": float(np.sqrt(p)),
        "S_ad_M": float(np.sqrt(p - p**2)),
        "S_ad_M_m1": float(np.sqrt(p - p**2)),
    }


# ---------------------------------------------------------------------------
# Forward-start: Monte Carlo sensitivities
# ---------------------------------------------------------------------------

def mc_sensitivity_std(sample: ModelSample) -> float:
    """
    Unconstrained standard Wasserstein (p=2) sensitivity.

    Formula: S_std = sqrt(E[||grad_x delta_m g||^2])
           = sqrt(E[I^2 + I^2]) = sqrt(2*E[I])

    Custom — Context7 found no library equivalent (paper §3.1, Eq unconstrained).

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    float
    """
    I = forward_start_indicator(sample)
    return float(np.sqrt(2.0 * np.mean(I)))


def mc_sensitivity_adapted(sample: ModelSample, q: float | None = None) -> float:
    """
    Unconstrained adapted Wasserstein (p=2) sensitivity.

    Adapted gradient: [-E[I|X1], I] = [-q, I]
    Formula: S_ad = sqrt(E[q(X1)^2 + I^2])

    Custom — Context7 found no library equivalent (paper §3.2, Prop. 3.x).

    Parameters
    ----------
    sample : ModelSample
    q : float or None
        Constant exceedance probability. If None, use sample mean of I.

    Returns
    -------
    float
    """
    I = forward_start_indicator(sample)
    if q is None:
        q = float(np.mean(I))
    # q is constant for both BS and Bachelier
    q_arr = np.full(len(I), q)
    return float(np.sqrt(np.mean(q_arr**2 + I**2)))


def mc_sensitivity_adapted_m1(sample: ModelSample) -> float:
    """
    Adapted first-marginal constrained sensitivity (Prop. 3.15, p=2).

    The first-marginal hedge f_m1(X1) = q(X1) cancels the first component,
    leaving only the second component I.
    Formula: S_ad_m1 = sqrt(E[I^2]) = sqrt(E[I])

    Custom — Context7 found no library equivalent (paper Prop. 3.15).

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    float
    """
    I = forward_start_indicator(sample)
    return float(np.sqrt(np.mean(I)))


def mc_sensitivity_adapted_martingale(
    sample: ModelSample, q: float | None = None
) -> float:
    """
    Adapted martingale constrained sensitivity (Prop. 3.3, p=2).

    Optimal hedge: h_ad_M(X1) = -q(X1)
    Adjusted gradient: [0, I - q(X1)]
    Formula: S_ad_M = sqrt(E[(I - q)^2]) = sqrt(Var(I))

    Custom — Context7 found no library equivalent (paper Prop. 3.3).

    Parameters
    ----------
    sample : ModelSample
    q : float or None

    Returns
    -------
    float
    """
    I = forward_start_indicator(sample)
    if q is None:
        q = float(np.mean(I))
    return float(np.sqrt(np.mean((I - q) ** 2)))


def mc_sensitivity_adapted_martingale_m1(
    sample: ModelSample, q: float | None = None
) -> float:
    """
    Adapted martingale + first-marginal constrained sensitivity (Prop. 3.15, p=2).

    h_M_m1(X1) = -q(X1), f_M_m1(X1) = 0
    Formula: same as adapted martingale = sqrt(E[(I-q)^2])

    Custom — Context7 found no library equivalent (paper Prop. 3.15).

    Parameters
    ----------
    sample : ModelSample
    q : float or None

    Returns
    -------
    float
    """
    return mc_sensitivity_adapted_martingale(sample, q)


def mc_sensitivity_classical_martingale_numerical(
    sample: ModelSample,
    n_basis: int = 8,
    lambda_reg: float = 0.0,
    x1_transform: str = "log",
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Classical standard-Wasserstein martingale constrained sensitivity.

    Minimizes U^M(h) = E[(−I + h'(X1)(X2−X1) − h(X1))^2 + (I + h(X1))^2]
    over h in a polynomial / spline basis expansion.

    Custom — Context7 found no library equivalent (paper Prop. 3.11).

    Parameters
    ----------
    sample : ModelSample
    n_basis : int
        Number of polynomial basis functions.
    lambda_reg : float
        L2 regularization on coefficients (stability).
    x1_transform : str
        'log' for Black-Scholes (transforms to normal domain),
        'identity' for Bachelier.

    Returns
    -------
    (S_std_M, h_vals, x1_grid)
        S_std_M : float, minimized sensitivity
        h_vals  : np.ndarray, hedge values on x1_grid
        x1_grid : np.ndarray
    """
    X1 = sample.X1
    X2 = sample.X2
    I = forward_start_indicator(sample)
    N = len(X1)

    # Transform X1 to basis domain
    if x1_transform == "log":
        u = np.log(X1)
    else:
        u = X1.copy()

    # Standardize u to [-1, 1] for numerical stability
    u_min, u_max = np.percentile(u, 1), np.percentile(u, 99)
    u_std = 2.0 * (u - u_min) / (u_max - u_min + 1e-12) - 1.0

    # Polynomial basis: h(u) = sum_k c_k * T_k(u), T_k Chebyshev polynomials
    def cheby(u_std: np.ndarray, deg: int) -> np.ndarray:
        """Chebyshev polynomial of degree deg on standardized domain."""
        if deg == 0:
            return np.ones_like(u_std)
        elif deg == 1:
            return u_std.copy()
        else:
            T_prev2 = np.ones_like(u_std)
            T_prev1 = u_std.copy()
            for _ in range(2, deg + 1):
                T_curr = 2.0 * u_std * T_prev1 - T_prev2
                T_prev2 = T_prev1
                T_prev1 = T_curr
            return T_curr

    # Derivative of Chebyshev polynomial w.r.t. u_std (chain rule handled below)
    def cheby_deriv(u_std: np.ndarray, deg: int) -> np.ndarray:
        """Derivative of T_deg w.r.t. u_std."""
        if deg == 0:
            return np.zeros_like(u_std)
        elif deg == 1:
            return np.ones_like(u_std)
        else:
            # Use recurrence for Chebyshev derivative: T'_n = n*U_{n-1}
            # U_n Chebyshev of 2nd kind satisfies U_0=1, U_1=2x, U_n=2x*U_{n-1}-U_{n-2}
            U_prev2 = np.ones_like(u_std)
            U_prev1 = 2.0 * u_std
            for k in range(2, deg):
                U_curr = 2.0 * u_std * U_prev1 - U_prev2
                U_prev2 = U_prev1
                U_prev1 = U_curr
            return deg * U_prev1

    # Build design matrices: Phi[i, k] = T_k(u_std_i), DPhi[i,k] = T_k'(u_std_i)
    Phi = np.column_stack([cheby(u_std, k) for k in range(n_basis)])  # (N, n_basis)
    DPhi_std = np.column_stack(
        [cheby_deriv(u_std, k) for k in range(n_basis)]
    )  # (N, n_basis)

    # h(X1) = Phi @ c, h'(X1) = DPhi @ c * du_std/du * du/dX1
    du_std_du = 2.0 / (u_max - u_min + 1e-12)
    if x1_transform == "log":
        du_dX1 = 1.0 / (X1 + 1e-12)
    else:
        du_dX1 = np.ones(N)

    # Full derivative w.r.t. X1
    DPhi = DPhi_std * du_std_du * du_dX1[:, None]  # (N, n_basis)

    # The objective is quadratic in c; solve via normal equations (n_basis x n_basis system).
    # min_{c}  (1/N) * [||A1 @ c - b1||^2 + ||A2 @ c - b2||^2]
    # where  A1 = DPhi*(X2-X1)[:,None] - Phi,  b1 = I  (term1 residual)
    #        A2 = -Phi,                          b2 = -I (term2 residual)
    # Normal equations: (A1.T A1 + A2.T A2) c = A1.T b1 + A2.T b2
    # Build A1 column-wise to avoid materialising the full (N, n_basis) intermediate twice.
    diff = X2 - X1
    A1 = DPhi * diff[:, None] - Phi          # (N, n_basis)
    A2 = -Phi                                 # (N, n_basis)
    b1 = I.astype(float)
    b2 = -I.astype(float)

    ATA = (A1.T @ A1 + A2.T @ A2) / N       # (n_basis, n_basis)
    ATb = (A1.T @ b1 + A2.T @ b2) / N       # (n_basis,)

    if lambda_reg > 0:
        ATA += lambda_reg * np.eye(n_basis)

    c_opt = np.linalg.solve(ATA, ATb)

    # Evaluate objective at solution
    def objective(c: np.ndarray) -> float:
        h = Phi @ c
        dh = DPhi @ c
        term1 = (-I + dh * (X2 - X1) - h) ** 2
        term2 = (I + h) ** 2
        return float(np.mean(term1 + term2))

    sensitivity = float(np.sqrt(objective(c_opt)))

    # Evaluate hedge on a grid
    x1_grid = np.linspace(
        np.percentile(X1, 1), np.percentile(X1, 99), 200
    )
    if x1_transform == "log":
        u_grid = np.log(x1_grid)
    else:
        u_grid = x1_grid.copy()
    u_std_grid = 2.0 * (u_grid - u_min) / (u_max - u_min + 1e-12) - 1.0
    Phi_grid = np.column_stack([cheby(u_std_grid, k) for k in range(n_basis)])
    h_vals = Phi_grid @ c_opt

    return sensitivity, h_vals, x1_grid


def mc_vega(
    Z1: np.ndarray,
    Z2: np.ndarray,
    sigma: float,
    model: str,
    payoff_fn,
    eps: float | None = None,
) -> float:
    """
    Central finite-difference Vega: dg/dsigma.

    Uses common random numbers for variance reduction.

    Custom — Context7 found no library equivalent (paper does not prescribe).

    Parameters
    ----------
    Z1, Z2 : np.ndarray
    sigma : float
    model : str
    payoff_fn : callable
        Function ModelSample -> float, the reference criterion.
    eps : float or None
        Perturbation size. Defaults to max(1e-4, 1e-3*sigma).

    Returns
    -------
    float
    """
    from src.models import black_scholes_sample, bachelier_sample

    if eps is None:
        eps = max(1e-4, 1e-3 * sigma)

    sigma_up = sigma + eps
    sigma_dn = sigma - eps

    if model == "BS":
        s_up = black_scholes_sample(Z1, Z2, sigma_up)
        s_dn = black_scholes_sample(Z1, Z2, sigma_dn)
    elif model == "Bachelier":
        s_up = bachelier_sample(Z1, Z2, sigma_up)
        s_dn = bachelier_sample(Z1, Z2, sigma_dn)
    else:
        raise ValueError(f"Unknown model: {model}")

    g_up = payoff_fn(s_up)
    g_dn = payoff_fn(s_dn)
    return float((g_up - g_dn) / (2.0 * eps))
