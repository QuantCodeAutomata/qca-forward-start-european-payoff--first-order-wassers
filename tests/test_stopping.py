"""
Tests for src/stopping.py — American put optimal stopping.
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import generate_gaussian_base, black_scholes_sample, bachelier_sample
from src.payoffs import continuation_value_bs, continuation_value_bachelier
from src.stopping import (
    stopping_rule,
    stopped_payoff,
    reference_value_ap,
    partial_x1_conditional,
    partial_x2_conditional,
    ap_sensitivities,
)

K = 1.3
RHO = 0.05
SIGMA = 0.4
N = 100_000
SEED = 42


@pytest.fixture(scope="module")
def bs_sample():
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)
    return black_scholes_sample(Z1, Z2, SIGMA)


@pytest.fixture(scope="module")
def bach_sample():
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)
    return bachelier_sample(Z1, Z2, SIGMA)


def test_stopping_rule_binary_bs(bs_sample):
    """Stopping times should only be 1 or 2."""
    tau = stopping_rule(bs_sample.X1, SIGMA, "BS", K, RHO)
    assert set(np.unique(tau)).issubset({1, 2})


def test_stopping_rule_binary_bach(bach_sample):
    tau = stopping_rule(bach_sample.X1, SIGMA, "Bachelier", K, RHO)
    assert set(np.unique(tau)).issubset({1, 2})


def test_stopping_rule_stop_when_itm(bs_sample):
    """Deep ITM (very small x1) should stop early."""
    x1 = np.array([0.1, 0.2, 0.3])  # deeply ITM put with K1 ≈ 1.237
    tau = stopping_rule(x1, SIGMA, "BS", K, RHO)
    assert np.all(tau == 1), f"Deep ITM should stop at t=1: tau={tau}"


def test_stopping_rule_continue_when_otm(bs_sample):
    """Deep OTM (very large x1) should continue to t=2."""
    x1 = np.array([3.0, 5.0, 10.0])  # deeply OTM
    tau = stopping_rule(x1, SIGMA, "BS", K, RHO)
    assert np.all(tau == 2), f"Deep OTM should continue to t=2: tau={tau}"


def test_stopped_payoff_nonneg_bs(bs_sample):
    payoff = stopped_payoff(bs_sample, K, RHO)
    assert np.all(payoff >= 0), "Stopped payoff must be non-negative"


def test_reference_value_ap_positive_bs(bs_sample):
    g = reference_value_ap(bs_sample, K, RHO)
    assert g >= 0


def test_stopped_payoff_tau1_correctness(bs_sample):
    """When stopped at t=1, payoff should equal l1(X1)."""
    tau = stopping_rule(bs_sample.X1, SIGMA, "BS", K, RHO)
    K1 = np.exp(-RHO) * K
    l1 = np.maximum(K1 - bs_sample.X1, 0.0)
    payoff = stopped_payoff(bs_sample, K, RHO)
    mask = tau == 1
    np.testing.assert_allclose(payoff[mask], l1[mask])


def test_stopped_payoff_tau2_correctness(bs_sample):
    """When stopped at t=2, payoff should equal l2(X2)."""
    tau = stopping_rule(bs_sample.X1, SIGMA, "BS", K, RHO)
    K2 = np.exp(-2 * RHO) * K
    l2 = np.maximum(K2 - bs_sample.X2, 0.0)
    payoff = stopped_payoff(bs_sample, K, RHO)
    mask = tau == 2
    np.testing.assert_allclose(payoff[mask], l2[mask])


def test_partial_x1_nonneg_bs(bs_sample):
    """partial_x1 should be 0 or negative (put derivative)."""
    tau = stopping_rule(bs_sample.X1, SIGMA, "BS", K, RHO)
    dx1 = partial_x1_conditional(bs_sample.X1, tau, K, RHO)
    assert np.all(dx1 <= 0), "partial_x1 should be <= 0 for put"


def test_partial_x2_nonneg_bs(bs_sample):
    """partial_x2_conditional returns a conditional expectation E[-1_{X2<K2}|X1].
    It should be <= 0 for tau==2 paths and exactly 0 for tau==1 paths."""
    tau = stopping_rule(bs_sample.X1, SIGMA, "BS", K, RHO)
    dx2 = partial_x2_conditional(bs_sample.X1, SIGMA, tau, "BS", K, RHO)
    # tau==1 paths: the indicator 1_{tau==2}==0, so dx2 must be 0
    assert np.all(dx2[tau == 1] == 0.0), "dx2 must be 0 for tau=1 paths"
    # tau==2 paths: conditional expectation is -(probability), so <= 0
    assert np.all(dx2[tau == 2] <= 0.0), "dx2 must be <= 0 for tau=2 paths"


def test_ap_sensitivities_nonneg(bs_sample, bach_sample):
    """Sensitivity norms must be non-negative; h_ad_M_mean is a hedge and can be any sign."""
    sensitivity_keys = {"S_ad", "S_ad_m1", "S_ad_M", "S_ad_M_m1"}
    for s in [bs_sample, bach_sample]:
        sens = ap_sensitivities(s, K, RHO)
        for name in sensitivity_keys:
            assert sens[name] >= 0, f"{name} = {sens[name]} should be >= 0"


def test_ap_sensitivities_ordering(bs_sample):
    """S_ad >= S_ad_m1 and S_ad >= S_ad_M."""
    sens = ap_sensitivities(bs_sample, K, RHO)
    assert sens["S_ad"] >= sens["S_ad_m1"] - 0.01, (
        f"S_ad ({sens['S_ad']:.4f}) should be >= S_ad_m1 ({sens['S_ad_m1']:.4f})"
    )
    assert sens["S_ad"] >= sens["S_ad_M"] - 0.01, (
        f"S_ad ({sens['S_ad']:.4f}) should be >= S_ad_M ({sens['S_ad_M']:.4f})"
    )


def test_ap_martingale_reduces_sensitivity(bs_sample, bach_sample):
    """Martingale hedging should reduce sensitivity."""
    for s in [bs_sample, bach_sample]:
        sens = ap_sensitivities(s, K, RHO)
        assert sens["S_ad_M"] <= sens["S_ad"] + 0.01, (
            f"S_ad_M ({sens['S_ad_M']:.4f}) should be <= S_ad ({sens['S_ad']:.4f})"
        )


def test_ap_reference_value_monotone_in_sigma():
    """Higher sigma generally leads to higher American put value (more optionality)."""
    Z1, Z2 = generate_gaussian_base(100_000, seed=0)
    g_low = reference_value_ap(black_scholes_sample(Z1, Z2, 0.1), K, RHO)
    g_high = reference_value_ap(black_scholes_sample(Z1, Z2, 0.8), K, RHO)
    # American put value should increase with sigma (more volatility = more option value)
    assert g_high >= g_low, f"g(σ=0.8)={g_high:.4f} >= g(σ=0.1)={g_low:.4f}"
