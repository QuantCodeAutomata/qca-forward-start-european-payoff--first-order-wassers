"""
Tests for src/sensitivities.py — all first-order Wasserstein sensitivity formulas.

Key mathematical properties validated:
  - Closed-form vs Monte Carlo agreement
  - Ordering: S_std >= S_ad >= S_ad_m1 >= 0
  - S_ad_M = S_ad_M_m1 for this payoff
  - Bachelier sensitivities are constant in sigma
  - BS sensitivities decrease in sigma
  - Adapted martingale < classical martingale
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import generate_gaussian_base, black_scholes_sample, bachelier_sample
from src.payoffs import exceedance_prob_analytical
from src.sensitivities import (
    closed_form_sensitivities,
    mc_sensitivity_std,
    mc_sensitivity_adapted,
    mc_sensitivity_adapted_m1,
    mc_sensitivity_adapted_martingale,
    mc_sensitivity_adapted_martingale_m1,
    mc_sensitivity_classical_martingale_numerical,
)

N = 200_000
SEED = 42
SIGMA = 0.4
TOL_MC = 0.02  # Monte Carlo tolerance


@pytest.fixture(scope="module")
def bs_sample_04():
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)
    return black_scholes_sample(Z1, Z2, SIGMA)


@pytest.fixture(scope="module")
def bach_sample_04():
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)
    return bachelier_sample(Z1, Z2, SIGMA)


# ---------------------------------------------------------------------------
# Closed-form tests
# ---------------------------------------------------------------------------

def test_cf_sensitivities_bs():
    """Verify closed-form sensitivities satisfy p-based formulas for BS."""
    cf = closed_form_sensitivities(SIGMA, "BS")
    p = cf["p"]
    assert abs(cf["S_std"] - np.sqrt(2 * p)) < 1e-10
    assert abs(cf["S_ad"] - np.sqrt(p + p**2)) < 1e-10
    assert abs(cf["S_ad_m1"] - np.sqrt(p)) < 1e-10
    assert abs(cf["S_ad_M"] - np.sqrt(p - p**2)) < 1e-10
    assert abs(cf["S_ad_M_m1"] - np.sqrt(p - p**2)) < 1e-10


def test_cf_sensitivities_bachelier():
    """Bachelier: q=0.5, so closed-form values are exact constants."""
    cf = closed_form_sensitivities(SIGMA, "Bachelier")
    assert abs(cf["p"] - 0.5) < 1e-10
    assert abs(cf["S_std"] - np.sqrt(1.0)) < 1e-10  # sqrt(2*0.5)=1
    assert abs(cf["S_ad"] - np.sqrt(0.75)) < 1e-10  # sqrt(0.5+0.25)
    assert abs(cf["S_ad_m1"] - np.sqrt(0.5)) < 1e-10
    assert abs(cf["S_ad_M"] - np.sqrt(0.25)) < 1e-10  # sqrt(0.5*0.5)=0.5


def test_cf_ordering_bs():
    """S_std >= S_ad >= S_ad_m1 >= S_ad_M > 0 for BS."""
    cf = closed_form_sensitivities(SIGMA, "BS")
    assert cf["S_std"] >= cf["S_ad"] - 1e-10
    assert cf["S_ad"] >= cf["S_ad_m1"] - 1e-10
    assert cf["S_ad_m1"] >= cf["S_ad_M"] - 1e-10
    assert cf["S_ad_M"] > 0


def test_cf_ordering_bachelier():
    """Same ordering holds for Bachelier."""
    cf = closed_form_sensitivities(SIGMA, "Bachelier")
    assert cf["S_std"] >= cf["S_ad"] - 1e-10
    assert cf["S_ad"] >= cf["S_ad_m1"] - 1e-10
    assert cf["S_ad_m1"] >= cf["S_ad_M"] - 1e-10
    assert cf["S_ad_M"] > 0


# ---------------------------------------------------------------------------
# MC vs CF agreement tests
# ---------------------------------------------------------------------------

def test_mc_std_vs_cf_bs(bs_sample_04):
    """MC standard sensitivity agrees with closed-form for BS."""
    cf = closed_form_sensitivities(SIGMA, "BS")
    mc = mc_sensitivity_std(bs_sample_04)
    assert abs(mc - cf["S_std"]) < TOL_MC, (
        f"S_std: MC={mc:.4f}, CF={cf['S_std']:.4f}"
    )


def test_mc_adapted_vs_cf_bs(bs_sample_04):
    """MC adapted sensitivity agrees with closed-form for BS."""
    q = exceedance_prob_analytical(SIGMA, "BS")
    cf = closed_form_sensitivities(SIGMA, "BS")
    mc = mc_sensitivity_adapted(bs_sample_04, q=q)
    assert abs(mc - cf["S_ad"]) < TOL_MC


def test_mc_adapted_m1_vs_cf_bs(bs_sample_04):
    """MC adapted m1 sensitivity agrees with closed-form for BS."""
    cf = closed_form_sensitivities(SIGMA, "BS")
    mc = mc_sensitivity_adapted_m1(bs_sample_04)
    assert abs(mc - cf["S_ad_m1"]) < TOL_MC


def test_mc_adapted_M_vs_cf_bs(bs_sample_04):
    """MC adapted martingale sensitivity agrees with closed-form for BS."""
    q = exceedance_prob_analytical(SIGMA, "BS")
    cf = closed_form_sensitivities(SIGMA, "BS")
    mc = mc_sensitivity_adapted_martingale(bs_sample_04, q=q)
    assert abs(mc - cf["S_ad_M"]) < TOL_MC


def test_mc_adapted_M_m1_equals_adapted_M(bs_sample_04):
    """S_ad_M_m1 == S_ad_M for the forward-start payoff."""
    q = exceedance_prob_analytical(SIGMA, "BS")
    s_M = mc_sensitivity_adapted_martingale(bs_sample_04, q=q)
    s_M_m1 = mc_sensitivity_adapted_martingale_m1(bs_sample_04, q=q)
    assert abs(s_M - s_M_m1) < 1e-10


def test_mc_std_vs_cf_bachelier(bach_sample_04):
    """MC standard sensitivity agrees with closed-form for Bachelier."""
    cf = closed_form_sensitivities(SIGMA, "Bachelier")
    mc = mc_sensitivity_std(bach_sample_04)
    assert abs(mc - cf["S_std"]) < TOL_MC


def test_mc_adapted_vs_cf_bachelier(bach_sample_04):
    cf = closed_form_sensitivities(SIGMA, "Bachelier")
    mc = mc_sensitivity_adapted(bach_sample_04, q=0.5)
    assert abs(mc - cf["S_ad"]) < TOL_MC


# ---------------------------------------------------------------------------
# Classical martingale sensitivity tests
# ---------------------------------------------------------------------------

def test_classical_martingale_positive_bs(bs_sample_04):
    """Classical martingale sensitivity should be positive."""
    s, _, _ = mc_sensitivity_classical_martingale_numerical(bs_sample_04, n_basis=8)
    assert s > 0, f"Classical S_std_M should be positive, got {s}"


def test_classical_martingale_positive_bachelier(bach_sample_04):
    s, _, _ = mc_sensitivity_classical_martingale_numerical(
        bach_sample_04, n_basis=8, x1_transform="identity"
    )
    assert s > 0


def test_adapted_martingale_smaller_than_classical(bs_sample_04):
    """Adapted martingale sensitivity < classical martingale sensitivity."""
    q = exceedance_prob_analytical(SIGMA, "BS")
    s_ad_M = mc_sensitivity_adapted_martingale(bs_sample_04, q=q)
    s_std_M, _, _ = mc_sensitivity_classical_martingale_numerical(bs_sample_04, n_basis=8)
    assert s_ad_M < s_std_M, (
        f"Adapted M ({s_ad_M:.4f}) should be < classical ({s_std_M:.4f})"
    )


# ---------------------------------------------------------------------------
# Volatility-dependence tests
# ---------------------------------------------------------------------------

def test_bachelier_sensitivities_constant_in_sigma():
    """Bachelier: all MC sensitivities should be approximately constant in sigma."""
    Z1, Z2 = generate_gaussian_base(100_000, seed=SEED)
    sigmas = [0.2, 0.4, 0.6, 0.8]
    s_std_vals, s_ad_vals = [], []
    for sigma in sigmas:
        s = bachelier_sample(Z1, Z2, sigma)
        s_std_vals.append(mc_sensitivity_std(s))
        s_ad_vals.append(mc_sensitivity_adapted(s, q=0.5))

    # CV (coefficient of variation) should be small
    cv_std = np.std(s_std_vals) / np.mean(np.abs(s_std_vals))
    cv_ad = np.std(s_ad_vals) / np.mean(np.abs(s_ad_vals))
    assert cv_std < 0.05, f"Bachelier S_std not flat in sigma: CV={cv_std:.4f}"
    assert cv_ad < 0.05, f"Bachelier S_ad not flat in sigma: CV={cv_ad:.4f}"


def test_bs_sensitivities_decreasing_in_sigma():
    """BS: sensitivities should decrease as sigma increases."""
    Z1, Z2 = generate_gaussian_base(100_000, seed=SEED)
    sigmas = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    s_std_vals = []
    for sigma in sigmas:
        s = black_scholes_sample(Z1, Z2, sigma)
        s_std_vals.append(mc_sensitivity_std(s))
    slope = np.polyfit(sigmas, s_std_vals, 1)[0]
    assert slope < 0, f"BS S_std should decrease with sigma, slope={slope:.4f}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_sensitivity_small_sigma():
    """At very small sigma, q ≈ 0.5 for BS too (Z2 > sigma/2 ≈ 0)."""
    sigma = 0.01
    q = exceedance_prob_analytical(sigma, "BS")
    assert abs(q - 0.5) < 0.01


def test_sensitivity_large_sigma():
    """At large sigma, q → 0 for BS (threshold Z2 > sigma/2 becomes large)."""
    sigma = 3.0
    q = exceedance_prob_analytical(sigma, "BS")
    assert q < 0.1, f"q should be small for large sigma, got {q}"


def test_all_sensitivities_nonneg():
    """All sensitivities should be non-negative."""
    Z1, Z2 = generate_gaussian_base(50_000, seed=0)
    for model, fn in [("BS", black_scholes_sample), ("Bachelier", bachelier_sample)]:
        for sigma in [0.2, 0.5, 0.8]:
            s = fn(Z1, Z2, sigma)
            q = exceedance_prob_analytical(sigma, model)
            assert mc_sensitivity_std(s) >= 0
            assert mc_sensitivity_adapted(s, q=q) >= 0
            assert mc_sensitivity_adapted_m1(s) >= 0
            assert mc_sensitivity_adapted_martingale(s, q=q) >= 0
