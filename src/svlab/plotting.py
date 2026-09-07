"""Deterministic, publication-exportable vector figures for the numerical study."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, output: Path, name: str):
    fig.savefig(output / (name + ".svg"), bbox_inches="tight", pad_inches=.35,
                metadata={"Date": None})
    plt.close(fig)


def make_figures(output: Path, results: dict, spot_paths: np.ndarray,
                 variance_paths: np.ndarray, hedge_pnls: dict) -> None:
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "svlab-v2", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "axes.prop_cycle": matplotlib.cycler(
                             color=["#126a82", "#ca652d", "#497c45", "#91669e"])})
    config = results["configuration"]
    times = np.linspace(0, config["maturity"], spot_paths.shape[1])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(times, spot_paths[:16].T, lw=.7, alpha=.65)
    axes[1].plot(times, variance_paths[:16].T, lw=.7, alpha=.65)
    axes[0].set(ylabel="Underlying price", title="Heston paths under the pricing measure")
    axes[1].set(ylabel="Variance (per year)", xlabel="Time (years)")
    fig.tight_layout()
    _save(fig, output, "heston_paths")

    rows = results["surface"]
    strikes = sorted({r["strike"] for r in rows})
    maturities = sorted({r["maturity"] for r in rows})
    x, y = np.meshgrid(strikes, maturities)
    z = np.array([r["implied_volatility"] for r in rows]).reshape(len(maturities), len(strikes))
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x, y, 100*z, cmap="viridis", edgecolor="white", linewidth=.35, alpha=.95)
    ax.set(xlabel="Strike", ylabel="Maturity (years)", zlabel="Implied volatility (%)",
           title="Synthetic Heston volatility surface")
    ax.view_init(elev=25, azim=-125)
    ax.set_box_aspect(None, zoom=.85)
    _save(fig, output, "volatility_surface")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    estimators = results["estimators"]
    labels = {"plain_mc": "Plain MC", "antithetic": "Antithetic",
              "independent_pilot_control_variate": "Pilot stock control",
              "randomized_sobol": "Scrambled Sobol"}
    names = [labels.get(r["method"], r["method"]) for r in estimators]
    ax.errorbar(np.arange(len(names)), [r["estimate"] for r in estimators],
                yerr=np.array([[r["estimate"]-r["ci_low"] for r in estimators],
                               [r["ci_high"]-r["estimate"] for r in estimators]]),
                fmt="o", capsize=6)
    ax.axhline(results["benchmark"]["fourier_price"], color="#ca652d", linestyle="--", label="Fourier reference")
    ax.set(xticks=np.arange(len(names)), xticklabels=names, ylabel="European call price",
           title="Sampling uncertainty at a fixed time grid")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend()
    fig.tight_layout()
    _save(fig, output, "estimator_comparison")

    conv = results["convergence"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar([r["steps"] for r in conv], [r["estimate"] for r in conv],
                yerr=[1.96*r["standard_error"] for r in conv], fmt="o-", capsize=4)
    ax.axhline(results["benchmark"]["fourier_price"], color="#ca652d", linestyle="--", label="Fourier reference")
    ax.set(xlabel="Time steps", ylabel="Price with normal 95% sampling interval",
           title="Time-discretization sensitivity; intervals exclude bias", xscale="log")
    ax.legend()
    _save(fig, output, "time_convergence")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for cost in config["cost_rates"]:
        for strategy, style in (("bs", "-"), ("instantaneous_vol", "--")):
            rows = [r for r in results["hedging"] if r["cost_rate"] == cost and r["strategy"] == strategy]
            label = f"{strategy}, {cost*10000:g} bps"
            axes[0].plot([r["hedge_every"] for r in rows], [r["rmse"] for r in rows], style+"o", label=label)
    axes[0].set(xlabel="Steps between hedge trades", ylabel="Terminal P&L RMSE", xscale="log",
                title="Cost–rebalancing trade-off")
    axes[0].legend(fontsize=7)
    for label, pnl in hedge_pnls.items():
        axes[1].hist(pnl, bins=60, density=True, histtype="step", label=label)
    axes[1].set(xlabel="Terminal hedging P&L", ylabel="Density", title="Shared simulated market paths")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, output, "hedging_risk")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cal = results["calibration"]
    axes[0].scatter(cal["training_prices"], cal["fitted_prices"], color="#126a82")
    limits = [0, max(cal["training_prices"]) * 1.05]
    axes[0].plot(limits, limits, "--", color="#ca652d")
    axes[0].set(xlabel="Synthetic quote", ylabel="Calibrated price", title="Training fit")
    singular = cal["jacobian_singular_values"]
    axes[1].semilogy(np.arange(1,len(singular)+1), singular, "o-")
    axes[1].set(xlabel="Singular value index", ylabel="Weighted Jacobian singular value",
                title="Local calibration identifiability")
    fig.tight_layout()
    _save(fig, output, "calibration_diagnostics")
