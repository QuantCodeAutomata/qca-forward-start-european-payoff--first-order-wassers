"""
Experiment 2: American put optimal stopping
  g(mu) = E[l_{tau_hat}(X)], K=1.3, rho=0.05

Computes and validates adapted Wasserstein first-order sensitivities
for the two-date American put under Black-Scholes and Bachelier models.

Reference: "First-order Martingale model risk and semi-static hedging" §4.
"""

from __future__ import annotations

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import (
    generate_gaussian_base,
    black_scholes_sample,
    bachelier_sample,
    validate_martingale,
)
from src.payoffs import (
    american_put_payoffs,
    continuation_value_bs,
    continuation_value_bachelier,
)
from src.stopping import (
    stopping_rule,
    stopped_payoff,
    reference_value_ap,
    partial_x1_conditional,
    partial_x2_conditional,
    ap_sensitivities,
)
from src.hedges import (
    adapted_martingale_hedge_ap,
    martingale_plus_m1_hedge_ap,
    verify_hedge_zero_cost,
)
from src.transport import (
    transport_direction_ap_adapted,
    transport_direction_ap_martingale,
    construct_worst_case_sample,
)
from src.validation import (
    check_bachelier_constant,
    check_bs_decreasing,
)
from src.figures import (
    plot_sensitivity_curves,
    plot_relative_sensitivity_curves,
    plot_hedge_profiles,
    plot_worst_case_heatmap,
    plot_summary_table,
    plot_stopping_boundary,
    plot_slope_validation,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================
SEED = 42
N = 400_000
K = 1.3
RHO = 0.05
SIGMA_GRID = np.linspace(0.05, 1.0, 40)
SIGMA_ILLUS = 0.5      # illustration sigma (as in paper)
R_ILLUS = 0.1          # illustration radius (as in paper)
RADII_SLOPE = [0.005, 0.01, 0.02, 0.05]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = ["BS", "Bachelier"]


def vega_ap(
    Z1: np.ndarray,
    Z2: np.ndarray,
    sigma: float,
    model: str,
    eps: float | None = None,
) -> float:
    """
    Central finite-difference Vega for the American put reference value.
    """
    if eps is None:
        eps = max(1e-4, 1e-3 * sigma)

    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    g_up = reference_value_ap(sample_fn(Z1, Z2, sigma + eps), K, RHO)
    g_dn = reference_value_ap(sample_fn(Z1, Z2, sigma - eps), K, RHO)
    return float((g_up - g_dn) / (2.0 * eps))


def run_sigma_loop(
    Z1: np.ndarray,
    Z2: np.ndarray,
    model: str,
) -> dict:
    """
    Compute all sensitivities over the sigma grid for the American put.
    """
    results = {
        "sigma": [],
        "g_hat": [],
        "stop_at_1_frac": [],
        "S_ad": [],
        "S_ad_m1": [],
        "S_ad_M": [],
        "S_ad_M_m1": [],
        "Vega": [],
        "rel_S_ad": [],
        "rel_S_ad_m1": [],
        "rel_S_ad_M": [],
        "rel_S_ad_M_m1": [],
        "rel_Vega": [],
    }

    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample

    for sigma in SIGMA_GRID:
        sample = sample_fn(Z1, Z2, sigma)
        g_hat = reference_value_ap(sample, K, RHO)
        tau = stopping_rule(sample.X1, sigma, model, K, RHO)
        stop_frac = float(np.mean(tau == 1))

        sens = ap_sensitivities(sample, K, RHO)
        vega = vega_ap(Z1, Z2, sigma, model)

        results["sigma"].append(sigma)
        results["g_hat"].append(g_hat)
        results["stop_at_1_frac"].append(stop_frac)
        results["S_ad"].append(sens["S_ad"])
        results["S_ad_m1"].append(sens["S_ad_m1"])
        results["S_ad_M"].append(sens["S_ad_M"])
        results["S_ad_M_m1"].append(sens["S_ad_M_m1"])
        results["Vega"].append(vega)

        for key, val in [
            ("rel_S_ad", sens["S_ad"]),
            ("rel_S_ad_m1", sens["S_ad_m1"]),
            ("rel_S_ad_M", sens["S_ad_M"]),
            ("rel_S_ad_M_m1", sens["S_ad_M_m1"]),
            ("rel_Vega", abs(vega)),
        ]:
            results[key].append(val / g_hat if g_hat > 0 else float("nan"))

        log.info(
            f"{model} sigma={sigma:.3f}: g={g_hat:.4f} stop@1={stop_frac:.3f} "
            f"S_ad={sens['S_ad']:.4f} S_ad_m1={sens['S_ad_m1']:.4f} "
            f"S_ad_M={sens['S_ad_M']:.4f} S_ad_M_m1={sens['S_ad_M_m1']:.4f}"
        )

    return {k: np.array(v) for k, v in results.items()}


def run_illustration(
    Z1: np.ndarray,
    Z2: np.ndarray,
    model: str,
    sigma: float,
    r: float,
) -> None:
    """
    Produce stopping boundary, hedge profiles, and worst-case heatmaps.
    """
    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    sample = sample_fn(Z1, Z2, sigma)

    # Stopping boundary on x1-grid
    X1_min = float(np.percentile(sample.X1, 1))
    X1_max = float(np.percentile(sample.X1, 99))
    x1_grid = np.linspace(X1_min, X1_max, 300)

    K1 = np.exp(-RHO) * K
    l1_grid = np.maximum(K1 - x1_grid, 0.0)

    if model == "BS":
        c_grid = continuation_value_bs(x1_grid, sigma, K, RHO)
    else:
        c_grid = continuation_value_bachelier(x1_grid, sigma, K, RHO)

    tau_grid = stopping_rule(x1_grid, sigma, model, K, RHO)
    plot_stopping_boundary(
        x1_grid, l1_grid, c_grid, tau_grid,
        sigma=sigma, model=model,
        fname=f"exp2_{model}_stopping_boundary_sigma{sigma:.2f}.png",
    )

    # Hedge profiles
    h_ad_M_grid = adapted_martingale_hedge_ap(x1_grid, sigma, model, K, RHO)
    h_M_m1_grid, f_M_m1_grid = martingale_plus_m1_hedge_ap(x1_grid, sigma, model, K, RHO)

    plot_hedge_profiles(
        x1_grid,
        {
            "h_ad_M (adapted martingale)": h_ad_M_grid,
            "h_M_m1 (martingale+m1)": h_M_m1_grid,
            "f_M_m1 (first-marginal)": f_M_m1_grid,
        },
        model=model, sigma=sigma,
        fname=f"exp2_{model}_hedge_profiles_sigma{sigma:.2f}.png",
    )

    # Worst-case heatmaps
    tau_sample = stopping_rule(sample.X1, sigma, model, K, RHO)
    a1 = partial_x1_conditional(sample.X1, tau_sample, K, RHO)
    a2 = partial_x2_conditional(sample.X1, sigma, tau_sample, model, K, RHO)
    K2 = np.exp(-2.0 * RHO) * K
    dX2 = -(tau_sample == 2).astype(float) * (sample.X2 < K2).astype(float)
    h_ad_M_sample = 0.5 * (a1 - a2)

    T1_ad, T2_ad = transport_direction_ap_adapted(sample, a1, a2, dX2)
    X1_wc_ad, X2_wc_ad = construct_worst_case_sample(sample, T1_ad, T2_ad, r)
    plot_worst_case_heatmap(
        sample.X1, sample.X2, X1_wc_ad, X2_wc_ad,
        title=f"Adapted WC — {model}, σ={sigma:.2f}, r={r:.2f}",
        fname=f"exp2_{model}_wc_adapted_sigma{sigma:.2f}_r{r:.2f}.png",
    )

    T1_am, T2_am = transport_direction_ap_martingale(sample, h_ad_M_sample, a1, dX2)
    X1_wc_am, X2_wc_am = construct_worst_case_sample(sample, T1_am, T2_am, r)
    plot_worst_case_heatmap(
        sample.X1, sample.X2, X1_wc_am, X2_wc_am,
        title=f"Adapted Martingale WC — {model}, σ={sigma:.2f}, r={r:.2f}",
        fname=f"exp2_{model}_wc_adapted_M_sigma{sigma:.2f}_r{r:.2f}.png",
    )


def run_slope_checks(
    Z1: np.ndarray,
    Z2: np.ndarray,
    model: str,
    sigma: float,
) -> dict:
    """
    Direct small-r slope validation for the American put.
    """
    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    sample = sample_fn(Z1, Z2, sigma)
    tau_sample = stopping_rule(sample.X1, sigma, model, K, RHO)
    a1 = partial_x1_conditional(sample.X1, tau_sample, K, RHO)
    a2 = partial_x2_conditional(sample.X1, sigma, tau_sample, model, K, RHO)
    K2 = np.exp(-2.0 * RHO) * K
    dX2 = -(tau_sample == 2).astype(float) * (sample.X2 < K2).astype(float)
    h_ad_M_sample = 0.5 * (a1 - a2)

    sens_ap = ap_sensitivities(sample, K, RHO)
    g0 = reference_value_ap(sample, K, RHO)

    def payoff(s):
        return reference_value_ap(s, K, RHO)

    from src.models import ModelSample

    results = {}

    # Adapted sensitivity slope
    T1_ad, T2_ad = transport_direction_ap_adapted(sample, a1, a2, dX2)
    slopes = []
    for rad in RADII_SLOPE:
        X1_r = sample.X1 + rad * T1_ad
        X2_r = sample.X2 + rad * T2_ad
        s_r = ModelSample(X1=X1_r, X2=X2_r, Z1=Z1, Z2=Z2, sigma=sigma, model=model)
        g_r = payoff(s_r)
        slopes.append((g_r - g0) / rad)

    results["adapted"] = {
        "radii": RADII_SLOPE,
        "slopes": slopes,
        "sensitivity": sens_ap["S_ad"],
        "errors": [abs(sl - sens_ap["S_ad"]) for sl in slopes],
    }
    plot_slope_validation(
        RADII_SLOPE, slopes, sens_ap["S_ad"],
        label=f"{model} σ={sigma:.2f} Adapted",
        fname=f"exp2_{model}_slope_adapted_sigma{sigma:.2f}.png",
    )

    # Adapted Martingale slope
    T1_am, T2_am = transport_direction_ap_martingale(sample, h_ad_M_sample, a1, dX2)
    slopes_M = []
    for rad in RADII_SLOPE:
        X1_r = sample.X1 + rad * T1_am
        X2_r = sample.X2 + rad * T2_am
        s_r = ModelSample(X1=X1_r, X2=X2_r, Z1=Z1, Z2=Z2, sigma=sigma, model=model)
        g_r = payoff(s_r)
        slopes_M.append((g_r - g0) / rad)

    results["adapted_M"] = {
        "radii": RADII_SLOPE,
        "slopes": slopes_M,
        "sensitivity": sens_ap["S_ad_M"],
        "errors": [abs(sl - sens_ap["S_ad_M"]) for sl in slopes_M],
    }
    plot_slope_validation(
        RADII_SLOPE, slopes_M, sens_ap["S_ad_M"],
        label=f"{model} σ={sigma:.2f} Adapted-Martingale",
        fname=f"exp2_{model}_slope_adapted_M_sigma{sigma:.2f}.png",
    )

    return results


def validate_claims_ap(all_results: dict, model: str) -> dict:
    """
    Validate paper claims for American put experiment.
    """
    r = all_results
    sigmas = r["sigma"]
    checks = {}

    # Marginal-constrained and martingale+marginal sensitivities should be flat
    if model == "Bachelier":
        checks["ad_m1_flat"] = check_bachelier_constant(sigmas, r["S_ad_m1"])
        checks["ad_M_m1_flat"] = check_bachelier_constant(sigmas, r["S_ad_M_m1"])

    # Martingale reduces sensitivity vs unconstrained
    checks["martingale_reduces_sensitivity"] = bool(
        np.mean(r["S_ad_M"]) < np.mean(r["S_ad"])
    )
    checks["m1_reduces_sensitivity"] = bool(
        np.mean(r["S_ad_m1"]) < np.mean(r["S_ad"])
    )

    # Vega close to first-marginal sensitivity
    vega_arr = np.abs(r["Vega"])
    ad_m1_arr = r["S_ad_m1"]
    valid = (r["g_hat"] > 1e-6)
    if valid.sum() > 0:
        ratio = np.mean(np.abs(vega_arr[valid] - ad_m1_arr[valid]) / (ad_m1_arr[valid] + 1e-8))
        checks["vega_close_to_m1"] = bool(ratio < 1.0)  # within 100% relative error
    else:
        checks["vega_close_to_m1"] = False

    return checks


def save_results(
    results_bs: dict,
    results_bach: dict,
    checks_bs: dict,
    checks_bach: dict,
    slope_bs: dict,
    slope_bach: dict,
) -> None:
    """Save results."""
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        df = pd.DataFrame({k: v for k, v in r.items()})
        df.to_csv(
            os.path.join(RESULTS_DIR, f"exp2_{model}_sensitivities.csv"),
            index=False,
        )

    checks = {"BS": {k: bool(v) for k, v in checks_bs.items()},
               "Bachelier": {k: bool(v) for k, v in checks_bach.items()}}
    with open(os.path.join(RESULTS_DIR, "exp2_validation_checks.json"), "w") as f:
        json.dump(checks, f, indent=2)

    # Serialize slope results (convert any numpy floats)
    def to_serializable(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(x) for x in obj]
        return obj

    slope_summary = {
        "BS": to_serializable(slope_bs),
        "Bachelier": to_serializable(slope_bach),
    }
    with open(os.path.join(RESULTS_DIR, "exp2_slope_checks.json"), "w") as f:
        json.dump(slope_summary, f, indent=2)

    log.info("Exp 2 results saved to %s", RESULTS_DIR)


def main() -> None:
    log.info("=" * 60)
    log.info("Experiment 2: American Put Optimal Stopping")
    log.info("=" * 60)
    log.info("Config: N=%d, K=%.2f, rho=%.3f, sigma_grid=[%.2f,%.2f] #%d pts",
             N, K, RHO, SIGMA_GRID[0], SIGMA_GRID[-1], len(SIGMA_GRID))

    # 1. Generate base sample
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)

    # 2. Validate martingale property
    for model, fn in [("BS", black_scholes_sample), ("Bachelier", bachelier_sample)]:
        s = fn(Z1, Z2, 0.3)
        chk = validate_martingale(s)
        log.info("Martingale check %s sigma=0.3: mean_diff=%.6f passed=%s",
                 model, chk["mean_diff"], chk["passed"])

    # 3. Run sigma loop
    log.info("Running Black-Scholes sigma loop (American put) ...")
    results_bs = run_sigma_loop(Z1, Z2, "BS")

    log.info("Running Bachelier sigma loop (American put) ...")
    results_bach = run_sigma_loop(Z1, Z2, "Bachelier")

    # 4. Generate sensitivity plots
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        plot_sensitivity_curves(
            r["sigma"],
            {
                "S_ad (adapted unconstrained)": r["S_ad"],
                "S_ad_m1 (adapted+m1)": r["S_ad_m1"],
                "S_ad_M (adapted+martingale)": r["S_ad_M"],
                "S_ad_M_m1 (adapted+M+m1)": r["S_ad_M_m1"],
                "|Vega|": np.abs(r["Vega"]),
            },
            model=model,
            title=f"American Put Adapted Sensitivities — {model}",
            fname=f"exp2_{model}_sensitivity_curves.png",
        )
        plot_relative_sensitivity_curves(
            r["sigma"],
            {
                "S_ad/g": r["rel_S_ad"],
                "S_ad_m1/g": r["rel_S_ad_m1"],
                "S_ad_M/g": r["rel_S_ad_M"],
                "S_ad_M_m1/g": r["rel_S_ad_M_m1"],
                "|Vega|/g": r["rel_Vega"],
            },
            model=model,
            fname=f"exp2_{model}_relative_sensitivity_curves.png",
        )

    # 5. Illustration at sigma=0.5, r=0.1
    log.info("Generating illustration plots at sigma=%.2f, r=%.2f", SIGMA_ILLUS, R_ILLUS)
    for model in MODELS:
        run_illustration(Z1, Z2, model, SIGMA_ILLUS, R_ILLUS)

    # 6. Slope checks
    log.info("Running slope checks at sigma=%.2f", SIGMA_ILLUS)
    slope_bs = run_slope_checks(Z1, Z2, "BS", SIGMA_ILLUS)
    slope_bach = run_slope_checks(Z1, Z2, "Bachelier", SIGMA_ILLUS)

    # 7. Validate claims
    checks_bs = validate_claims_ap(results_bs, "BS")
    checks_bach = validate_claims_ap(results_bach, "Bachelier")
    log.info("BS checks: %s", checks_bs)
    log.info("Bachelier checks: %s", checks_bach)

    # 8. Summary tables
    sel_sigmas = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        rows = []
        row_labels = []
        for s in sel_sigmas:
            idx = int(np.argmin(np.abs(r["sigma"] - s)))
            rows.append([
                f"{r['sigma'][idx]:.2f}",
                f"{r['g_hat'][idx]:.4f}",
                f"{r['stop_at_1_frac'][idx]:.3f}",
                f"{r['S_ad'][idx]:.4f}",
                f"{r['S_ad_m1'][idx]:.4f}",
                f"{r['S_ad_M'][idx]:.4f}",
                f"{r['S_ad_M_m1'][idx]:.4f}",
                f"{abs(r['Vega'][idx]):.4f}",
            ])
            row_labels.append(f"σ≈{s:.1f}")
        plot_summary_table(
            rows=rows,
            col_labels=["σ", "g_hat", "P(τ=1)", "S_ad", "S_ad_m1", "S_ad_M", "S_ad_M_m1", "|Vega|"],
            row_labels=row_labels,
            title=f"Exp 2 Summary Table — {model}",
            fname=f"exp2_{model}_summary_table.png",
        )

    # 9. Save results
    save_results(results_bs, results_bach, checks_bs, checks_bach, slope_bs, slope_bach)

    log.info("\n" + "=" * 60)
    log.info("KEY FINDINGS — Exp 2")
    log.info("=" * 60)
    mid = len(SIGMA_GRID) // 2
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        log.info(
            f"{model} at sigma={r['sigma'][mid]:.2f}: "
            f"S_ad={r['S_ad'][mid]:.4f} "
            f"S_ad_m1={r['S_ad_m1'][mid]:.4f} "
            f"S_ad_M={r['S_ad_M'][mid]:.4f} "
            f"S_ad_M_m1={r['S_ad_M_m1'][mid]:.4f}"
        )


if __name__ == "__main__":
    main()
