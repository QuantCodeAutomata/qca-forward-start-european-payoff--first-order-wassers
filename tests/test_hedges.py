"""
Tests for src/hedges.py — adapted martingale and semi-static hedge functions.
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import generate_gaussian_base, black_scholes_sample, bachelier_sample
from src.hedges import (
    adapted_martingale_hedge_fs,
    first_marginal_hedge_fs,
    verify_hedge_zero_cost,
    adapted_martingale_hedge_ap,
    martingale_plus_m1_hedge_ap,
)

SIGMA = 0.4
K = 1.3
RHO = 0.05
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


def test_fs_martingale_hedge_constant_bs():
    """For BS forward-start, h_ad_M should be a negative constant: -q."""
    from src.payoffs import exceedance_prob_analytical
    q = exceedance_prob_analytical(SIGMA, "BS")
    x1_grid = np.linspace(0.3, 3.0, 100)
    h = adapted_martingale_hedge_fs(x1_grid, SIGMA, "BS")
    # Should be constant = -q
    assert np.allclose(h, -q, atol=1e-10), (
        f"h_ad_M should be constant -q={-q:.4f}, got range [{h.min():.4f}, {h.max():.4f}]"
    )


def test_fs_martingale_hedge_constant_bachelier():
    """For Bachelier, h_ad_M = -0.5 (constant)."""
    x1_grid = np.linspace(-2.0, 2.0, 100)
    h = adapted_martingale_hedge_fs(x1_grid, SIGMA, "Bachelier")
    assert np.allclose(h, -0.5, atol=1e-10)


def test_fs_martingale_hedge_negative():
    """h_ad_M should be negative for the forward-start payoff (q > 0)."""
    x1_grid = np.linspace(0.5, 2.0, 50)
    for model in ["BS", "Bachelier"]:
        h = adapted_martingale_hedge_fs(x1_grid, SIGMA, model)
        assert np.all(h < 0), f"h_ad_M should be negative, got max={h.max():.4f}"


def test_fs_first_marginal_hedge_constant_bs():
    """For BS, f_m1 = q (positive constant)."""
    from src.payoffs import exceedance_prob_analytical
    q = exceedance_prob_analytical(SIGMA, "BS")
    x1_grid = np.linspace(0.3, 3.0, 100)
    f = first_marginal_hedge_fs(x1_grid, SIGMA, "BS")
    assert np.allclose(f, q, atol=1e-10)


def test_fs_first_marginal_hedge_constant_bachelier():
    """For Bachelier, f_m1 = 0.5 (constant)."""
    x1_grid = np.linspace(-2.0, 2.0, 100)
    f = first_marginal_hedge_fs(x1_grid, SIGMA, "Bachelier")
    assert np.allclose(f, 0.5, atol=1e-10)


def test_hedge_zero_cost_forward_start(bs_sample, bach_sample):
    """Dynamic hedge h(X1)(X2-X1) should have zero expected cost."""
    from src.payoffs import exceedance_prob_analytical
    for s, model in [(bs_sample, "BS"), (bach_sample, "Bachelier")]:
        q = exceedance_prob_analytical(SIGMA, model)
        h_values = adapted_martingale_hedge_fs(s.X1, SIGMA, model)
        result = verify_hedge_zero_cost(s, h_values)
        assert result["passed"], (
            f"{model} hedge zero-cost check failed: "
            f"hedge_cost={result['hedge_cost']:.6f}"
        )


def test_ap_martingale_hedge_shapes():
    """Adapted martingale hedge for American put should be computed on a grid."""
    x1_grid = np.linspace(0.5, 2.5, 200)
    h = adapted_martingale_hedge_ap(x1_grid, SIGMA, "BS", K, RHO)
    assert h.shape == x1_grid.shape
    assert not np.any(np.isnan(h))


def test_ap_martingale_plus_m1_hedge_shapes():
    """Martingale+m1 hedge for American put should return (h, f) on a grid."""
    x1_grid = np.linspace(0.5, 2.5, 200)
    h, f = martingale_plus_m1_hedge_ap(x1_grid, SIGMA, "BS", K, RHO)
    assert h.shape == x1_grid.shape
    assert f.shape == x1_grid.shape
    assert not np.any(np.isnan(h))
    assert not np.any(np.isnan(f))


def test_ap_hedge_bachelier_shapes():
    x1_grid = np.linspace(-2.0, 2.0, 200)
    h = adapted_martingale_hedge_ap(x1_grid, SIGMA, "Bachelier", K, RHO)
    assert h.shape == x1_grid.shape
    assert not np.any(np.isnan(h))


def test_hedge_finite_values():
    """All hedge values should be finite for a reasonable x1 range."""
    x1_grid = np.linspace(0.1, 5.0, 300)
    for model in ["BS", "Bachelier"]:
        if model == "Bachelier":
            x1_grid_use = np.linspace(-3.0, 3.0, 300)
        else:
            x1_grid_use = x1_grid
        h = adapted_martingale_hedge_fs(x1_grid_use, SIGMA, model)
        assert np.all(np.isfinite(h)), f"{model} hedge has non-finite values"
