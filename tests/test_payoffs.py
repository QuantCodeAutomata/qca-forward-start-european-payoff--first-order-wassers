"""
Tests for src/payoffs.py — forward-start and American put payoffs.
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import generate_gaussian_base, black_scholes_sample, bachelier_sample
from src.payoffs import (
    forward_start_payoff,
    forward_start_indicator,
    forward_start_reference_value,
    exceedance_prob_analytical,
    american_put_payoffs,
    continuation_value_bs,
    continuation_value_bachelier,
)


@pytest.fixture(scope="module")
def bs_sample():
    Z1, Z2 = generate_gaussian_base(100_000, seed=1)
    return black_scholes_sample(Z1, Z2, 0.4)


@pytest.fixture(scope="module")
def bach_sample():
    Z1, Z2 = generate_gaussian_base(100_000, seed=1)
    return bachelier_sample(Z1, Z2, 0.4)


def test_forward_start_payoff_nonneg(bs_sample):
    payoff = forward_start_payoff(bs_sample)
    assert np.all(payoff >= 0), "Forward-start payoff must be non-negative"


def test_forward_start_payoff_correctness(bs_sample):
    payoff = forward_start_payoff(bs_sample)
    expected = np.maximum(bs_sample.X2 - bs_sample.X1, 0.0)
    np.testing.assert_allclose(payoff, expected)


def test_forward_start_indicator_binary(bs_sample):
    I = forward_start_indicator(bs_sample)
    assert set(np.unique(I)).issubset({0.0, 1.0})


def test_forward_start_indicator_consistent(bs_sample):
    I = forward_start_indicator(bs_sample)
    payoff = forward_start_payoff(bs_sample)
    # Where payoff > 0, indicator must be 1
    assert np.all(I[payoff > 0] == 1.0)


def test_reference_value_positive(bs_sample, bach_sample):
    for s in [bs_sample, bach_sample]:
        g = forward_start_reference_value(s)
        assert g >= 0.0


def test_bs_exceedance_prob_range():
    """q = P(Z > sigma/2) should be in (0, 0.5) for sigma > 0."""
    from scipy.stats import norm
    for sigma in [0.1, 0.3, 0.5, 0.8, 1.0]:
        q = exceedance_prob_analytical(sigma, "BS")
        assert 0.0 < q < 0.5, f"q out of range for sigma={sigma}: {q}"
        # Verify formula: 1 - Phi(sigma/2)
        expected = 1.0 - norm.cdf(sigma / 2.0)
        assert abs(q - expected) < 1e-10


def test_bachelier_exceedance_prob():
    """q = 1/2 for Bachelier regardless of sigma."""
    for sigma in [0.1, 0.4, 1.0]:
        q = exceedance_prob_analytical(sigma, "Bachelier")
        assert abs(q - 0.5) < 1e-10


def test_exceedance_prob_mc_agrees_bs():
    """Monte Carlo mean of I should agree with analytical q for BS."""
    Z1, Z2 = generate_gaussian_base(200_000, seed=42)
    sigma = 0.4
    s = black_scholes_sample(Z1, Z2, sigma)
    I = forward_start_indicator(s)
    mc_q = float(np.mean(I))
    cf_q = exceedance_prob_analytical(sigma, "BS")
    assert abs(mc_q - cf_q) < 0.01, f"MC q={mc_q:.4f} vs CF q={cf_q:.4f}"


def test_exceedance_prob_mc_agrees_bachelier():
    """Monte Carlo mean of I should agree with q=0.5 for Bachelier."""
    Z1, Z2 = generate_gaussian_base(200_000, seed=42)
    sigma = 0.4
    s = bachelier_sample(Z1, Z2, sigma)
    I = forward_start_indicator(s)
    mc_q = float(np.mean(I))
    assert abs(mc_q - 0.5) < 0.01, f"MC q={mc_q:.4f} should be ~0.5"


def test_american_put_payoffs_nonneg(bs_sample):
    l1, l2 = american_put_payoffs(bs_sample, K=1.3, rho=0.05)
    assert np.all(l1 >= 0)
    assert np.all(l2 >= 0)


def test_american_put_payoffs_kink(bs_sample):
    """l1 should be 0 when X1 >= K1."""
    l1, _ = american_put_payoffs(bs_sample, K=1.3, rho=0.05)
    K1 = np.exp(-0.05) * 1.3
    mask = bs_sample.X1 >= K1
    assert np.all(l1[mask] == 0.0)


def test_continuation_value_bs_nonneg():
    x1 = np.array([0.5, 1.0, 1.5, 2.0])
    c = continuation_value_bs(x1, sigma=0.3, K=1.3, rho=0.05)
    assert np.all(c >= 0)


def test_continuation_value_bs_decreasing():
    """Continuation value should decrease as x1 increases (put payoff)."""
    x1 = np.linspace(0.5, 2.0, 50)
    c = continuation_value_bs(x1, sigma=0.3, K=1.3, rho=0.05)
    # Should be generally decreasing
    assert c[0] > c[-1], f"c not decreasing: c[0]={c[0]:.4f}, c[-1]={c[-1]:.4f}"


def test_continuation_value_bachelier_nonneg():
    x1 = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    c = continuation_value_bachelier(x1, sigma=0.3, K=1.3, rho=0.05)
    assert np.all(c >= 0)


def test_continuation_value_bs_mc_validation():
    """
    Validate c(x1) against nested MC for a single x1 value.
    """
    from scipy.stats import norm
    sigma = 0.3
    K = 1.3
    rho = 0.05
    x1_val = 1.0

    # Analytical
    c_analytical = float(continuation_value_bs(np.array([x1_val]), sigma, K, rho)[0])

    # Nested MC: X2 = x1 * exp(-sigma^2/2 + sigma*Z), Z~N(0,1)
    rng = np.random.default_rng(999)
    Z = rng.standard_normal(500_000)
    K2 = np.exp(-2 * rho) * K
    X2 = x1_val * np.exp(-0.5 * sigma**2 + sigma * Z)
    c_mc = float(np.mean(np.maximum(K2 - X2, 0.0)))

    assert abs(c_analytical - c_mc) < 0.005, (
        f"BS continuation value mismatch: analytical={c_analytical:.4f}, MC={c_mc:.4f}"
    )
