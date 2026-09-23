"""
Almost worst-case target distribution construction via displaced transport.

Reference: "First-order Martingale model risk and semi-static hedging" §3.
Custom — Context7 found no library equivalent (paper §3, Prop. 3.x).
"""

from __future__ import annotations

import numpy as np
from src.models import ModelSample
from src.payoffs import forward_start_indicator, exceedance_prob_analytical


# ---------------------------------------------------------------------------
# Transport directions for forward-start payoff
# ---------------------------------------------------------------------------

def transport_direction_std(sample: ModelSample) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Wasserstein worst-case transport direction.

    Direction: T = grad_x delta_m g = (-I, I), normalized to unit L2 norm.

    Parameters
    ----------
    sample : ModelSample

    Returns
    -------
    (T1, T2) : normalized transport components, shape (N,)
    """
    I = forward_start_indicator(sample)
    T1 = -I
    T2 = I
    # L2 norm under standard metric: sqrt(E[T1^2 + T2^2]) = sqrt(2*E[I])
    norm_val = float(np.sqrt(np.mean(T1**2 + T2**2)))
    if norm_val < 1e-10:
        return T1, T2
    return T1 / norm_val, T2 / norm_val


def transport_direction_adapted(
    sample: ModelSample, q: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adapted Wasserstein worst-case transport direction.

    Adapted gradient: [-q(X1), I] where q = E[I|X1].
    Normalized under the adapted L2 norm: sqrt(E[q^2 + I^2]).

    Parameters
    ----------
    sample : ModelSample
    q : float or None  constant exceedance probability

    Returns
    -------
    (T1, T2) : normalized transport components, shape (N,)
    """
    I = forward_start_indicator(sample)
    if q is None:
        q = float(np.mean(I))
    T1 = -np.full(len(I), q)
    T2 = I
    norm_val = float(np.sqrt(np.mean(T1**2 + T2**2)))
    if norm_val < 1e-10:
        return T1, T2
    return T1 / norm_val, T2 / norm_val


def transport_direction_adapted_martingale(
    sample: ModelSample, q: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adapted martingale worst-case transport direction.

    After optimal hedge h_ad_M = -q applied with J=(-1,1):
    Adjusted gradient: [0, I - q].
    Normalized under the adapted L2 norm: sqrt(E[(I-q)^2]).

    Parameters
    ----------
    sample : ModelSample
    q : float or None

    Returns
    -------
    (T1, T2) : normalized transport components, shape (N,)
    """
    I = forward_start_indicator(sample)
    if q is None:
        q = float(np.mean(I))
    T1 = np.zeros(len(I))
    T2 = I - q
    norm_val = float(np.sqrt(np.mean(T2**2)))
    if norm_val < 1e-10:
        return T1, T2
    return T1, T2 / norm_val


def construct_worst_case_sample(
    sample: ModelSample,
    T1: np.ndarray,
    T2: np.ndarray,
    r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Displaced transport: X_r = X + r * T(X).

    Parameters
    ----------
    sample : ModelSample
    T1, T2 : np.ndarray  transport directions (already normalized)
    r : float  radius

    Returns
    -------
    (X1_r, X2_r) : displaced sample paths
    """
    X1_r = sample.X1 + r * T1
    X2_r = sample.X2 + r * T2
    return X1_r, X2_r


# ---------------------------------------------------------------------------
# Transport directions for American put
# ---------------------------------------------------------------------------

def transport_direction_ap_adapted(
    sample: ModelSample,
    a1: np.ndarray,
    a2: np.ndarray,
    dX2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adapted Wasserstein worst-case transport direction for the American put.

    Adapted gradient: [a1(X1), dX2(X)]
    Normalized under adapted L2 norm: sqrt(E[a1^2 + dX2^2]).

    Parameters
    ----------
    sample : ModelSample
    a1 : np.ndarray  E[partial_x1 | X1]
    a2 : np.ndarray  E[partial_x2 | X1]
    dX2 : np.ndarray  pathwise partial_x2

    Returns
    -------
    (T1, T2) : normalized directions, shape (N,)
    """
    T1 = a1.copy()
    T2 = dX2.copy()
    norm_val = float(np.sqrt(np.mean(T1**2 + T2**2)))
    if norm_val < 1e-10:
        return T1, T2
    return T1 / norm_val, T2 / norm_val


def transport_direction_ap_martingale(
    sample: ModelSample,
    h_ad_M: np.ndarray,
    a1: np.ndarray,
    dX2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adapted martingale worst-case transport direction for the American put.

    After optimal hedge h_ad_M(X1) applied with J=(-1,1):
    T1 = a1 - h_ad_M, T2 = dX2 + h_ad_M

    Parameters
    ----------
    sample : ModelSample
    h_ad_M, a1, dX2 : np.ndarray  hedge and partial derivatives

    Returns
    -------
    (T1, T2) : normalized directions
    """
    T1 = a1 - h_ad_M
    T2 = dX2 + h_ad_M
    norm_val = float(np.sqrt(np.mean(T1**2 + T2**2)))
    if norm_val < 1e-10:
        return T1, T2
    return T1 / norm_val, T2 / norm_val
