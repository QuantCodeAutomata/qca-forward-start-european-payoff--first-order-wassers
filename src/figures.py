"""
Visualization routines for sensitivity curves, hedge profiles, and worst-case
target distributions.

Reference: "First-order Martingale model risk and semi-static hedging"
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from typing import Optional

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _ensure_results_dir() -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR


# ---------------------------------------------------------------------------
# Sensitivity curves vs sigma
# ---------------------------------------------------------------------------

def plot_sensitivity_curves(
    sigmas: np.ndarray,
    sensitivity_dict: dict[str, np.ndarray],
    model: str,
    title: str = "",
    fname: str = "sensitivity_curves.png",
) -> str:
    """
    Plot multiple sensitivity curves vs sigma.

    Parameters
    ----------
    sigmas : np.ndarray  x-axis values
    sensitivity_dict : dict  {label: values_array}
    model : str  'BS' or 'Bachelier'
    title : str  plot title
    fname : str  filename to save

    Returns
    -------
    str  full path to saved figure
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10.colors
    for idx, (label, vals) in enumerate(sensitivity_dict.items()):
        ax.plot(sigmas, vals, label=label, color=colors[idx % 10], lw=2)
    ax.set_xlabel("Volatility σ", fontsize=13)
    ax.set_ylabel("Sensitivity", fontsize=13)
    ax.set_title(
        title or f"First-order Wasserstein Sensitivities — {model}", fontsize=14
    )
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_relative_sensitivity_curves(
    sigmas: np.ndarray,
    rel_sensitivity_dict: dict[str, np.ndarray],
    model: str,
    fname: str = "relative_sensitivity_curves.png",
) -> str:
    """
    Plot relative sensitivity curves (S / g_hat) vs sigma.

    Parameters
    ----------
    sigmas, rel_sensitivity_dict, model, fname : as above

    Returns
    -------
    str  full path
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10.colors
    for idx, (label, vals) in enumerate(rel_sensitivity_dict.items()):
        ax.plot(sigmas, vals, label=label, color=colors[idx % 10], lw=2)
    ax.set_xlabel("Volatility σ", fontsize=13)
    ax.set_ylabel("Relative Sensitivity S/g", fontsize=13)
    ax.set_title(
        f"Relative First-order Sensitivities — {model}", fontsize=14
    )
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Hedge profiles
# ---------------------------------------------------------------------------

def plot_hedge_profiles(
    x1_grid: np.ndarray,
    hedge_dict: dict[str, np.ndarray],
    model: str,
    sigma: float,
    title: str = "",
    fname: str = "hedge_profiles.png",
) -> str:
    """
    Plot hedge functions h(x1) and f(x1) vs x1.

    Parameters
    ----------
    x1_grid : np.ndarray
    hedge_dict : dict {label: values}
    model, sigma : str, float
    title, fname : str

    Returns
    -------
    str full path
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10.colors
    for idx, (label, vals) in enumerate(hedge_dict.items()):
        ax.plot(x1_grid, vals, label=label, color=colors[idx % 10], lw=2)
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.set_xlabel("X₁", fontsize=13)
    ax.set_ylabel("Hedge value", fontsize=13)
    ax.set_title(
        title or f"Optimal Hedges — {model}, σ={sigma:.2f}", fontsize=14
    )
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Worst-case heatmaps
# ---------------------------------------------------------------------------

def plot_worst_case_heatmap(
    X1_ref: np.ndarray,
    X2_ref: np.ndarray,
    X1_wc: np.ndarray,
    X2_wc: np.ndarray,
    title: str = "",
    fname: str = "worst_case_heatmap.png",
    xlim: Optional[tuple] = None,
    ylim: Optional[tuple] = None,
) -> str:
    """
    2D density comparison: reference vs worst-case distribution.

    Parameters
    ----------
    X1_ref, X2_ref : reference sample
    X1_wc, X2_wc  : worst-case sample
    title, fname   : str
    xlim, ylim     : optional axis limits

    Returns
    -------
    str full path
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    lims = {
        "x": xlim or (
            float(min(X1_ref.min(), X1_wc.min())),
            float(max(X1_ref.max(), X1_wc.max())),
        ),
        "y": ylim or (
            float(min(X2_ref.min(), X2_wc.min())),
            float(max(X2_ref.max(), X2_wc.max())),
        ),
    }

    def _plot_density(ax, X1, X2, label):
        # Clip to lims for plotting
        mask = (
            (X1 >= lims["x"][0]) & (X1 <= lims["x"][1]) &
            (X2 >= lims["y"][0]) & (X2 <= lims["y"][1])
        )
        h = ax.hexbin(
            X1[mask], X2[mask],
            gridsize=60, cmap="Blues", bins="log", mincnt=1,
        )
        # Diagonal line x2 = x1
        diag = np.linspace(*lims["x"], 100)
        ax.plot(diag, diag, "r--", lw=1.5, label="x₂=x₁")
        ax.set_xlim(lims["x"])
        ax.set_ylim(lims["y"])
        ax.set_xlabel("X₁", fontsize=11)
        ax.set_ylabel("X₂", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.legend(fontsize=9)
        fig.colorbar(h, ax=ax, label="log(count)")

    _plot_density(axes[0], X1_ref, X2_ref, "Reference distribution")
    _plot_density(axes[1], X1_wc, X2_wc, "Worst-case target")

    fig.suptitle(title or "Reference vs Worst-case Target Distribution", fontsize=13)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def plot_summary_table(
    rows: list[list],
    col_labels: list[str],
    row_labels: list[str],
    title: str = "",
    fname: str = "summary_table.png",
) -> str:
    """
    Save a summary table as a figure.

    Parameters
    ----------
    rows : list of lists  cell values
    col_labels : list of str
    row_labels : list of str
    title, fname : str

    Returns
    -------
    str  full path
    """
    fig, ax = plt.subplots(figsize=(max(8, len(col_labels) * 1.5), max(4, len(rows) * 0.5 + 2)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        rowLabels=row_labels,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax.set_title(title, fontsize=13, pad=20)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Stopping boundary (Exp 2)
# ---------------------------------------------------------------------------

def plot_stopping_boundary(
    x1_grid: np.ndarray,
    l1_vals: np.ndarray,
    c_vals: np.ndarray,
    tau_vals: np.ndarray,
    sigma: float,
    model: str,
    fname: str = "stopping_boundary.png",
) -> str:
    """
    Plot the stopping boundary: l1(x1) vs c(x1) and the stopping region.

    Parameters
    ----------
    x1_grid, l1_vals, c_vals, tau_vals : np.ndarray
    sigma : float
    model : str
    fname : str

    Returns
    -------
    str full path
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: l1 vs c
    ax = axes[0]
    ax.plot(x1_grid, l1_vals, label="l₁(x₁) immediate", lw=2, color="tab:blue")
    ax.plot(x1_grid, c_vals, label="c(x₁) continuation", lw=2, color="tab:orange")
    ax.set_xlabel("X₁", fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    ax.set_title(f"Stopping Comparison — {model}, σ={sigma:.2f}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Right: stopping rule
    ax = axes[1]
    ax.plot(x1_grid, (tau_vals == 1).astype(float), lw=2, color="tab:green",
            label="τ=1 (stop early)")
    ax.set_xlabel("X₁", fontsize=12)
    ax.set_ylabel("1{τ=1}", fontsize=12)
    ax.set_title(f"Optimal Stopping Region — {model}, σ={sigma:.2f}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_slope_validation(
    radii: list[float],
    slopes: list[float],
    sensitivity: float,
    label: str = "",
    fname: str = "slope_validation.png",
) -> str:
    """
    Plot slope [G(r)-G(0)]/r vs r alongside the theoretical sensitivity.

    Parameters
    ----------
    radii, slopes : list of float
    sensitivity : float  theoretical value
    label, fname : str

    Returns
    -------
    str full path
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(radii, slopes, "o-", lw=2, color="tab:blue", label="Finite-r slope")
    ax.axhline(sensitivity, ls="--", color="tab:red", lw=2,
               label=f"Theory: {sensitivity:.4f}")
    ax.set_xlabel("Radius r", fontsize=12)
    ax.set_ylabel("[G(r)−G(0)]/r", fontsize=12)
    ax.set_title(f"Small-r Slope Validation{' — ' + label if label else ''}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    rdir = _ensure_results_dir()
    path = os.path.join(rdir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
