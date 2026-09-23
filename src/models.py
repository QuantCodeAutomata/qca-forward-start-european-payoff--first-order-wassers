"""
Sample generation for two-date, one-dimensional martingale model families.

Reference: "First-order Martingale model risk and semi-static hedging"
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelSample:
    """Container for generated sample paths."""
    X1: np.ndarray  # asset value at date 1, shape (N,)
    X2: np.ndarray  # asset value at date 2, shape (N,)
    Z1: np.ndarray  # base Gaussian driver 1
    Z2: np.ndarray  # base Gaussian driver 2
    sigma: float
    model: str       # 'BS' or 'Bachelier'


def generate_gaussian_base(N: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Draw N i.i.d. pairs (Z1, Z2) of independent standard normals.

    Parameters
    ----------
    N : int
        Sample size.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    Z1, Z2 : np.ndarray of shape (N,)
    """
    rng = np.random.default_rng(seed)
    Z1 = rng.standard_normal(N)
    Z2 = rng.standard_normal(N)
    return Z1, Z2


def black_scholes_sample(
    Z1: np.ndarray,
    Z2: np.ndarray,
    sigma: float,
) -> ModelSample:
    """
    Black-Scholes two-date martingale model.

    X1 = exp(-sigma^2/2 + sigma*Z1)
    X2 = exp(-sigma^2   + sigma*(Z1+Z2))

    This ensures E[X2|X1] = X1 (martingale property).

    Parameters
    ----------
    Z1, Z2 : np.ndarray
        i.i.d. standard normal base sample.
    sigma : float
        Volatility parameter (> 0).

    Returns
    -------
    ModelSample
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    X1 = np.exp(-0.5 * sigma**2 + sigma * Z1)
    X2 = np.exp(-sigma**2 + sigma * (Z1 + Z2))
    return ModelSample(X1=X1, X2=X2, Z1=Z1, Z2=Z2, sigma=sigma, model="BS")


def bachelier_sample(
    Z1: np.ndarray,
    Z2: np.ndarray,
    sigma: float,
) -> ModelSample:
    """
    Bachelier (normal) two-date martingale model.

    X1 = sigma * Z1
    X2 = sigma * (Z1 + Z2)

    This ensures E[X2|X1] = X1 (martingale property since E[Z2]=0).

    Parameters
    ----------
    Z1, Z2 : np.ndarray
        i.i.d. standard normal base sample.
    sigma : float
        Volatility parameter (> 0).

    Returns
    -------
    ModelSample
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    X1 = sigma * Z1
    X2 = sigma * (Z1 + Z2)
    return ModelSample(X1=X1, X2=X2, Z1=Z1, Z2=Z2, sigma=sigma, model="Bachelier")


def validate_martingale(sample: ModelSample, tol: float = 1e-2) -> dict:
    """
    Numerically validate the martingale property E[X2 - X1] ≈ 0.

    Parameters
    ----------
    sample : ModelSample
    tol : float
        Tolerance for the mean check.

    Returns
    -------
    dict with keys 'mean_diff', 'passed'
    """
    diff = sample.X2 - sample.X1
    mean_diff = float(np.mean(diff))
    passed = abs(mean_diff) < tol
    return {"mean_diff": mean_diff, "passed": passed, "tol": tol}
