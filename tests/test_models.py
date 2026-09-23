"""
Tests for src/models.py — model generation and martingale validation.
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import (
    generate_gaussian_base,
    black_scholes_sample,
    bachelier_sample,
    validate_martingale,
    ModelSample,
)


@pytest.fixture(scope="module")
def base_sample():
    return generate_gaussian_base(50_000, seed=0)


def test_gaussian_base_shapes(base_sample):
    Z1, Z2 = base_sample
    assert Z1.shape == (50_000,)
    assert Z2.shape == (50_000,)


def test_gaussian_base_independence(base_sample):
    Z1, Z2 = base_sample
    # Correlation should be close to 0
    corr = float(np.corrcoef(Z1, Z2)[0, 1])
    assert abs(corr) < 0.05, f"Z1, Z2 are correlated: {corr}"


def test_gaussian_base_std(base_sample):
    Z1, Z2 = base_sample
    assert abs(np.std(Z1) - 1.0) < 0.05
    assert abs(np.std(Z2) - 1.0) < 0.05


def test_bs_sample_shapes(base_sample):
    Z1, Z2 = base_sample
    s = black_scholes_sample(Z1, Z2, 0.3)
    assert s.X1.shape == (50_000,)
    assert s.X2.shape == (50_000,)
    assert s.model == "BS"


def test_bs_sample_positivity(base_sample):
    Z1, Z2 = base_sample
    s = black_scholes_sample(Z1, Z2, 0.5)
    assert np.all(s.X1 > 0), "BS X1 should be positive"
    assert np.all(s.X2 > 0), "BS X2 should be positive"


def test_bs_martingale_property(base_sample):
    Z1, Z2 = base_sample
    s = black_scholes_sample(Z1, Z2, 0.3)
    # E[X1] should equal E[X2] = 1.0 for log-normal with mu=-sigma^2/2
    assert abs(np.mean(s.X1) - 1.0) < 0.05, f"E[X1] != 1: {np.mean(s.X1)}"
    # E[X2|X1] = X1, so E[X2] = E[X1]
    chk = validate_martingale(s)
    assert chk["passed"], f"Martingale property failed: {chk}"


def test_bachelier_sample_shapes(base_sample):
    Z1, Z2 = base_sample
    s = bachelier_sample(Z1, Z2, 0.3)
    assert s.X1.shape == (50_000,)
    assert s.model == "Bachelier"


def test_bachelier_martingale_property(base_sample):
    Z1, Z2 = base_sample
    s = bachelier_sample(Z1, Z2, 0.3)
    chk = validate_martingale(s)
    assert chk["passed"], f"Martingale property failed: {chk}"


def test_bachelier_zero_mean(base_sample):
    Z1, Z2 = base_sample
    s = bachelier_sample(Z1, Z2, 0.3)
    assert abs(np.mean(s.X1)) < 0.05
    assert abs(np.mean(s.X2)) < 0.05


def test_bs_invalid_sigma():
    Z1, Z2 = generate_gaussian_base(100)
    with pytest.raises(ValueError):
        black_scholes_sample(Z1, Z2, -0.1)


def test_bachelier_invalid_sigma():
    Z1, Z2 = generate_gaussian_base(100)
    with pytest.raises(ValueError):
        bachelier_sample(Z1, Z2, 0.0)


def test_bs_sigma_scaling(base_sample):
    """Higher sigma should lead to higher variance of X1 in BS."""
    Z1, Z2 = base_sample
    s1 = black_scholes_sample(Z1, Z2, 0.1)
    s2 = black_scholes_sample(Z1, Z2, 0.8)
    assert np.std(s2.X1) > np.std(s1.X1)


def test_bachelier_sigma_scaling(base_sample):
    """Higher sigma should lead to higher variance of X1 in Bachelier."""
    Z1, Z2 = base_sample
    s1 = bachelier_sample(Z1, Z2, 0.1)
    s2 = bachelier_sample(Z1, Z2, 0.8)
    assert np.std(s2.X1) > np.std(s1.X1)
