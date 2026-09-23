"""
Experiment 1: Forward-start European payoff
  g(mu) = E[(X2 - X1)^+]

Computes and validates first-order Wasserstein sensitivities under
Black-Scholes and Bachelier model families.

Reference: "First-order Martingale model risk and semi-static hedging"
"""

from __future__ import annotations

import os
import sys
import json
import logging
import numpy as np
import pandas as pd

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import (
    generate_gaussian_base,
    black_scholes_sample,
    bachelier_sample,
    validate_martingale,
)
from src.payoffs import (
    forward_start_reference_value,
    exceedance_prob_analytical,
)
from src.sensitivities import (
    closed_form_sensitivities,
    mc_sensitivity_std,
    mc_sensitivity_adapted,
    mc_sensitivity_adapted_m1,
    mc_sensitivity_adapted_martingale,
    mc_sensitivity_adapted_martingale_m1,
    mc_sensitivity_classical_martingale_numerical,
    mc_vega,
)
from src.hedges import (
    adapted_martingale_hedge_fs,
    first_marginal_hedge_fs,
    verify_hedge_zero_cost,
)
from src.transport import (
    transport_direction_std,
    transport_direction_adapted,
    transport_direction_adapted_martingale,
    construct_worst_case_sample,
)
from src.validation import (
    slope_check,
    check_sensitivities_ordering,
    check_bachelier_constant,
    check_bs_decreasing,
    check_adapted_martingale_smaller_than_classical,
)
from src.figures import (
    plot_sensitivity_curves,
    plot_relative_sensitivity_curves,
    plot_hedge_profiles,
    plot_worst_case_heatmap,
    plot_summary_table,
    plot_slope_validation,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================
SEED = 42
N = 400_000
SIGMA_GRID = np.linspace(0.05, 1.0, 40)
SIGMA_ILLUS = 0.4       # illustration sigma for worst-case plots
R_ILLUS = 0.5           # illustration radius for worst-case plots
RADII_SLOPE = [0.005, 0.01, 0.02, 0.05]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = ["BS", "Bachelier"]


def run_sigma_loop(
    Z1: np.ndarray,
    Z2: np.ndarray,
    model: str,
) -> dict:
    """
    Compute all sensitivities over the sigma grid for a given model.

    Returns dict of lists indexed by sigma.
    """
    results = {
        "sigma": [],
        "g_hat": [],
        "p_mc": [],
        "p_cf": [],
        "S_std_mc": [],
        "S_std_cf": [],
        "S_ad_mc": [],
        "S_ad_cf": [],
        "S_ad_m1_mc": [],
        "S_ad_m1_cf": [],
        "S_ad_M_mc": [],
        "S_ad_M_cf": [],
        "S_ad_M_m1_mc": [],
        "S_ad_M_m1_cf": [],
        "S_std_M_mc": [],
        "Vega": [],
        # Relative
        "rel_S_std_mc": [],
        "rel_S_ad_mc": [],
        "rel_S_ad_m1_mc": [],
        "rel_S_ad_M_mc": [],
        "rel_S_std_M_mc": [],
        "rel_Vega": [],
    }

    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    x1_transform = "log" if model == "BS" else "identity"

    for sigma in SIGMA_GRID:
        sample = sample_fn(Z1, Z2, sigma)
        q_cf = exceedance_prob_analytical(sigma, model)
        cf = closed_form_sensitivities(sigma, model)
        g_hat = forward_start_reference_value(sample)
        p_mc = float(np.mean((sample.X2 > sample.X1).astype(float)))

        S_std_mc = mc_sensitivity_std(sample)
        S_ad_mc = mc_sensitivity_adapted(sample, q=q_cf)
        S_ad_m1_mc = mc_sensitivity_adapted_m1(sample)
        S_ad_M_mc = mc_sensitivity_adapted_martingale(sample, q=q_cf)
        S_ad_M_m1_mc = mc_sensitivity_adapted_martingale_m1(sample, q=q_cf)

        # Classical martingale (numerical)
        S_std_M_mc, _, _ = mc_sensitivity_classical_martingale_numerical(
            sample, n_basis=10, x1_transform=x1_transform
        )

        # Vega (central FD)
        vega = mc_vega(Z1, Z2, sigma, model, forward_start_reference_value)

        results["sigma"].append(sigma)
        results["g_hat"].append(g_hat)
        results["p_mc"].append(p_mc)
        results["p_cf"].append(q_cf)
        results["S_std_mc"].append(S_std_mc)
        results["S_std_cf"].append(cf["S_std"])
        results["S_ad_mc"].append(S_ad_mc)
        results["S_ad_cf"].append(cf["S_ad"])
        results["S_ad_m1_mc"].append(S_ad_m1_mc)
        results["S_ad_m1_cf"].append(cf["S_ad_m1"])
        results["S_ad_M_mc"].append(S_ad_M_mc)
        results["S_ad_M_cf"].append(cf["S_ad_M"])
        results["S_ad_M_m1_mc"].append(S_ad_M_m1_mc)
        results["S_ad_M_m1_cf"].append(cf["S_ad_M_m1"])
        results["S_std_M_mc"].append(S_std_M_mc)
        results["Vega"].append(vega)

        # Relative sensitivities
        for key, val in [
            ("rel_S_std_mc", S_std_mc),
            ("rel_S_ad_mc", S_ad_mc),
            ("rel_S_ad_m1_mc", S_ad_m1_mc),
            ("rel_S_ad_M_mc", S_ad_M_mc),
            ("rel_S_std_M_mc", S_std_M_mc),
            ("rel_Vega", abs(vega)),
        ]:
            results[key].append(val / g_hat if g_hat > 0 else float("nan"))

        log.info(
            f"{model} sigma={sigma:.3f}: g={g_hat:.4f} p={p_mc:.4f} "
            f"S_std={S_std_mc:.4f} S_ad={S_ad_mc:.4f} "
            f"S_ad_M={S_ad_M_mc:.4f} S_std_M={S_std_M_mc:.4f}"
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
    Produce worst-case heatmaps and hedge profiles at a selected sigma/r.
    """
    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    x1_transform = "log" if model == "BS" else "identity"
    sample = sample_fn(Z1, Z2, sigma)

    q_cf = exceedance_prob_analytical(sigma, model)

    # Hedge profiles
    x1_vals = sample.X1
    x1_grid = np.linspace(np.percentile(x1_vals, 1), np.percentile(x1_vals, 99), 200)
    h_martingale = adapted_martingale_hedge_fs(x1_grid, sigma, model)
    f_m1 = first_marginal_hedge_fs(x1_grid, sigma, model)
    _, h_classical, x1_g_classical = mc_sensitivity_classical_martingale_numerical(
        sample, n_basis=10, x1_transform=x1_transform
    )

    plot_hedge_profiles(
        x1_grid,
        {
            "h_ad_M (adapted martingale)": h_martingale,
            "f_m1 (first-marginal)": f_m1,
        },
        model=model, sigma=sigma,
        fname=f"exp1_{model}_hedge_profiles_sigma{sigma:.2f}.png",
    )
    plot_hedge_profiles(
        x1_g_classical,
        {"h_M_classical (standard-W martingale)": h_classical},
        model=model, sigma=sigma,
        fname=f"exp1_{model}_classical_hedge_sigma{sigma:.2f}.png",
    )

    # Worst-case heatmaps
    # Standard Wasserstein
    T1_std, T2_std = transport_direction_std(sample)
    X1_wc_std, X2_wc_std = construct_worst_case_sample(sample, T1_std, T2_std, r)
    plot_worst_case_heatmap(
        sample.X1, sample.X2, X1_wc_std, X2_wc_std,
        title=f"Standard Wasserstein WC — {model}, σ={sigma:.2f}, r={r:.2f}",
        fname=f"exp1_{model}_wc_std_sigma{sigma:.2f}_r{r:.2f}.png",
    )

    # Adapted Wasserstein
    T1_ad, T2_ad = transport_direction_adapted(sample, q=q_cf)
    X1_wc_ad, X2_wc_ad = construct_worst_case_sample(sample, T1_ad, T2_ad, r)
    plot_worst_case_heatmap(
        sample.X1, sample.X2, X1_wc_ad, X2_wc_ad,
        title=f"Adapted Wasserstein WC — {model}, σ={sigma:.2f}, r={r:.2f}",
        fname=f"exp1_{model}_wc_adapted_sigma{sigma:.2f}_r{r:.2f}.png",
    )

    # Adapted Martingale
    T1_am, T2_am = transport_direction_adapted_martingale(sample, q=q_cf)
    X1_wc_am, X2_wc_am = construct_worst_case_sample(sample, T1_am, T2_am, r)
    plot_worst_case_heatmap(
        sample.X1, sample.X2, X1_wc_am, X2_wc_am,
        title=f"Adapted Martingale WC — {model}, σ={sigma:.2f}, r={r:.2f}",
        fname=f"exp1_{model}_wc_adapted_M_sigma{sigma:.2f}_r{r:.2f}.png",
    )


def run_slope_checks(
    Z1: np.ndarray,
    Z2: np.ndarray,
    model: str,
    sigma: float,
) -> dict:
    """
    Direct small-r slope validation at a selected sigma.
    """
    sample_fn = black_scholes_sample if model == "BS" else bachelier_sample
    sample = sample_fn(Z1, Z2, sigma)
    q_cf = exceedance_prob_analytical(sigma, model)

    sens_std = mc_sensitivity_std(sample)
    sens_ad = mc_sensitivity_adapted(sample, q=q_cf)
    sens_ad_M = mc_sensitivity_adapted_martingale(sample, q=q_cf)

    def payoff(s):
        return forward_start_reference_value(s)

    results = {}

    # Standard Wasserstein slope
    T1_fn = transport_direction_std
    T2_fn = lambda s: transport_direction_std(s)[1]  # noqa: E731
    res_std = slope_check(
        Z1, Z2, sigma, model, sens_std, payoff,
        lambda s: transport_direction_std(s)[0],
        lambda s: transport_direction_std(s)[1],
        radii=RADII_SLOPE,
    )
    results["std"] = res_std
    plot_slope_validation(
        res_std["radii"], res_std["slopes"], res_std["sensitivity"],
        label=f"{model} σ={sigma:.2f} Standard-W",
        fname=f"exp1_{model}_slope_std_sigma{sigma:.2f}.png",
    )

    # Adapted slope
    res_ad = slope_check(
        Z1, Z2, sigma, model, sens_ad, payoff,
        lambda s: transport_direction_adapted(s, q=q_cf)[0],
        lambda s: transport_direction_adapted(s, q=q_cf)[1],
        radii=RADII_SLOPE,
    )
    results["adapted"] = res_ad
    plot_slope_validation(
        res_ad["radii"], res_ad["slopes"], res_ad["sensitivity"],
        label=f"{model} σ={sigma:.2f} Adapted-W",
        fname=f"exp1_{model}_slope_adapted_sigma{sigma:.2f}.png",
    )

    # Adapted Martingale slope
    res_am = slope_check(
        Z1, Z2, sigma, model, sens_ad_M, payoff,
        lambda s: transport_direction_adapted_martingale(s, q=q_cf)[0],
        lambda s: transport_direction_adapted_martingale(s, q=q_cf)[1],
        radii=RADII_SLOPE,
    )
    results["adapted_M"] = res_am
    plot_slope_validation(
        res_am["radii"], res_am["slopes"], res_am["sensitivity"],
        label=f"{model} σ={sigma:.2f} Adapted-Martingale",
        fname=f"exp1_{model}_slope_adapted_M_sigma{sigma:.2f}.png",
    )

    return results


def validate_claims(all_results: dict, model: str) -> dict:
    """
    Validate paper claims for a given model family.
    """
    r = all_results
    sigmas = r["sigma"]

    checks = {}

    # Bachelier: flat sensitivities
    if model == "Bachelier":
        checks["bachelier_std_flat"] = check_bachelier_constant(
            sigmas, r["S_std_mc"]
        )
        checks["bachelier_ad_flat"] = check_bachelier_constant(
            sigmas, r["S_ad_mc"]
        )
        checks["bachelier_ad_M_flat"] = check_bachelier_constant(
            sigmas, r["S_ad_M_mc"]
        )
    # BS: decreasing sensitivities
    elif model == "BS":
        checks["bs_std_decreasing"] = check_bs_decreasing(sigmas, r["S_std_mc"])
        checks["bs_ad_decreasing"] = check_bs_decreasing(sigmas, r["S_ad_mc"])
        checks["bs_ad_M_decreasing"] = check_bs_decreasing(sigmas, r["S_ad_M_mc"])

    # Adapted martingale < classical martingale at mid-sigma
    mid = len(sigmas) // 2
    checks["ad_M_smaller_than_classical"] = check_adapted_martingale_smaller_than_classical(
        float(r["S_ad_M_mc"][mid]), float(r["S_std_M_mc"][mid])
    )

    # Hedging reduces sensitivity: S_ad_M < S_std
    checks["hedging_reduces_sensitivity"] = bool(
        np.mean(r["S_ad_M_mc"]) < np.mean(r["S_std_mc"])
    )

    # Ordering checks at mid-sigma
    sens_mid = {
        "S_std": float(r["S_std_mc"][mid]),
        "S_ad": float(r["S_ad_mc"][mid]),
        "S_ad_m1": float(r["S_ad_m1_mc"][mid]),
        "S_ad_M": float(r["S_ad_M_mc"][mid]),
    }
    ord_checks = check_sensitivities_ordering(sens_mid)
    checks.update(ord_checks)

    # MC vs closed-form agreement
    checks["p_mc_cf_close"] = bool(
        np.mean(np.abs(r["p_mc"] - r["p_cf"])) < 0.01
    )
    checks["S_std_mc_cf_close"] = bool(
        np.mean(np.abs(r["S_std_mc"] - r["S_std_cf"])) < 0.02
    )

    return checks


def save_results(
    all_results_bs: dict,
    all_results_bach: dict,
    checks_bs: dict,
    checks_bach: dict,
    slope_bs: dict,
    slope_bach: dict,
) -> None:
    """Save summary CSV and JSON."""
    for model, res in [("BS", all_results_bs), ("Bachelier", all_results_bach)]:
        df = pd.DataFrame({k: v for k, v in res.items()})
        df.to_csv(
            os.path.join(RESULTS_DIR, f"exp1_{model}_sensitivities.csv"),
            index=False,
        )

    checks = {"BS": {k: bool(v) for k, v in checks_bs.items()},
               "Bachelier": {k: bool(v) for k, v in checks_bach.items()}}
    with open(os.path.join(RESULTS_DIR, "exp1_validation_checks.json"), "w") as f:
        json.dump(checks, f, indent=2)

    slope_summary = {
        "BS": {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                   for kk, vv in v.items()}
               for k, v in slope_bs.items()},
        "Bachelier": {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv)
                          for kk, vv in v.items()}
                      for k, v in slope_bach.items()},
    }
    with open(os.path.join(RESULTS_DIR, "exp1_slope_checks.json"), "w") as f:
        json.dump(slope_summary, f, indent=2)

    log.info("Exp 1 results saved to %s", RESULTS_DIR)


def main() -> None:
    log.info("=" * 60)
    log.info("Experiment 1: Forward-start European Payoff")
    log.info("=" * 60)
    log.info("Config: N=%d, seed=%d, sigma_grid=[%.2f,%.2f] #%d pts",
             N, SEED, SIGMA_GRID[0], SIGMA_GRID[-1], len(SIGMA_GRID))

    # 1. Generate base sample
    Z1, Z2 = generate_gaussian_base(N, seed=SEED)

    # 2. Validate martingale property at mid-sigma for both models
    for model, fn in [("BS", black_scholes_sample), ("Bachelier", bachelier_sample)]:
        s = fn(Z1, Z2, 0.3)
        chk = validate_martingale(s)
        log.info("Martingale check %s sigma=0.3: mean_diff=%.6f passed=%s",
                 model, chk["mean_diff"], chk["passed"])

    # 3. Run sigma loop for both models
    log.info("Running Black-Scholes sigma loop ...")
    results_bs = run_sigma_loop(Z1, Z2, "BS")

    log.info("Running Bachelier sigma loop ...")
    results_bach = run_sigma_loop(Z1, Z2, "Bachelier")

    # 4. Generate sensitivity plots for both models
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        plot_sensitivity_curves(
            r["sigma"],
            {
                "S_std (unconstrained)": r["S_std_mc"],
                "S_ad (adapted)": r["S_ad_mc"],
                "S_ad_m1 (adapted+m1)": r["S_ad_m1_mc"],
                "S_ad_M (adapted+martingale)": r["S_ad_M_mc"],
                "S_std_M (classical martingale)": r["S_std_M_mc"],
                "|Vega|": np.abs(r["Vega"]),
            },
            model=model,
            fname=f"exp1_{model}_sensitivity_curves.png",
        )
        plot_relative_sensitivity_curves(
            r["sigma"],
            {
                "S_std/g": r["rel_S_std_mc"],
                "S_ad/g": r["rel_S_ad_mc"],
                "S_ad_m1/g": r["rel_S_ad_m1_mc"],
                "S_ad_M/g": r["rel_S_ad_M_mc"],
                "S_std_M/g": r["rel_S_std_M_mc"],
                "|Vega|/g": r["rel_Vega"],
            },
            model=model,
            fname=f"exp1_{model}_relative_sensitivity_curves.png",
        )

    # 5. Illustration plots at sigma=0.4, r=0.5
    log.info("Generating illustration plots at sigma=%.2f, r=%.2f", SIGMA_ILLUS, R_ILLUS)
    for model in MODELS:
        run_illustration(Z1, Z2, model, SIGMA_ILLUS, R_ILLUS)

    # 6. Slope checks
    log.info("Running slope checks at sigma=%.2f", SIGMA_ILLUS)
    slope_bs = run_slope_checks(Z1, Z2, "BS", SIGMA_ILLUS)
    slope_bach = run_slope_checks(Z1, Z2, "Bachelier", SIGMA_ILLUS)

    # 7. Validate claims
    checks_bs = validate_claims(results_bs, "BS")
    checks_bach = validate_claims(results_bach, "Bachelier")

    log.info("BS checks: %s", checks_bs)
    log.info("Bachelier checks: %s", checks_bach)

    # 8. Summary tables at selected sigma values
    sel_sigmas = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        rows = []
        row_labels = []
        for s in sel_sigmas:
            idx = int(np.argmin(np.abs(r["sigma"] - s)))
            rows.append([
                f"{r['sigma'][idx]:.2f}",
                f"{r['g_hat'][idx]:.4f}",
                f"{r['S_std_mc'][idx]:.4f}",
                f"{r['S_ad_mc'][idx]:.4f}",
                f"{r['S_ad_m1_mc'][idx]:.4f}",
                f"{r['S_ad_M_mc'][idx]:.4f}",
                f"{r['S_std_M_mc'][idx]:.4f}",
                f"{abs(r['Vega'][idx]):.4f}",
            ])
            row_labels.append(f"σ≈{s:.1f}")
        plot_summary_table(
            rows=rows,
            col_labels=["σ", "g_hat", "S_std", "S_ad", "S_ad_m1", "S_ad_M", "S_std_M", "|Vega|"],
            row_labels=row_labels,
            title=f"Exp 1 Summary Table — {model}",
            fname=f"exp1_{model}_summary_table.png",
        )

    # 9. Save results
    save_results(results_bs, results_bach, checks_bs, checks_bach, slope_bs, slope_bach)

    # 10. Print key findings
    log.info("\n" + "=" * 60)
    log.info("KEY FINDINGS — Exp 1")
    log.info("=" * 60)
    mid = len(SIGMA_GRID) // 2
    for model, r in [("BS", results_bs), ("Bachelier", results_bach)]:
        log.info(
            f"{model} at sigma={r['sigma'][mid]:.2f}: "
            f"S_std={r['S_std_mc'][mid]:.4f} "
            f"S_ad={r['S_ad_mc'][mid]:.4f} "
            f"S_ad_M={r['S_ad_M_mc'][mid]:.4f} "
            f"S_std_M={r['S_std_M_mc'][mid]:.4f}"
        )


if __name__ == "__main__":
    main()
