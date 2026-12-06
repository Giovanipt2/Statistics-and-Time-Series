"""Part 1: Gibbs Sampler for Bayesian Linear Regression.

Solves Questions 1, 2, and 3 from tp_medium.pdf:
- Runs Gibbs sampling for T = 10000 iterations with initial state (beta=0.0, tau=1.0).
- Applies burn-in B = 1000 to obtain 9000 posterior samples.
- Calculates point estimates (beta_hat, tau_hat, sigma2_hat) and compares with OLS.
- Computes 95% credible intervals and P(beta > 0.5 | y).
- Draws posterior predictive samples y* at x* = 8 and computes 95% prediction interval and P(y* > 5 | y).
- Saves raw samples (npz), summary JSON, and diagnostic plots in results/part1_gibbs/.
"""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

# Adjust sys.path to ensure local imports work regardless of execution context
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from advanced_statistics_probability import gibbs
from data import generate_data


def run_part1() -> None:
    """Executes Part 1 MCMC analysis, computes statistics, and exports results."""
    # 1. Setup output directory
    results_dir = current_dir / "results" / "part1_gibbs"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate synthetic dataset
    dataset = generate_data(seed=2026, n=30)

    # 3. Question 1: Run Gibbs Sampler
    T = 10000
    burn_in = 1000
    init_params = (0.0, 1.0)
    mcmc_rng = np.random.default_rng(0)

    B_raw, TAU_raw = gibbs(
        T=T,
        init=init_params,
        x=dataset.x,
        y=dataset.y,
        V=100.0,
        alpha=1.0,
        beta0=1.0,
        rng=mcmc_rng,
    )

    # 4. Question 2: Apply burn-in and compute posterior point estimates
    B_kept = B_raw[burn_in:]
    TAU_kept = TAU_raw[burn_in:]

    beta_hat = float(np.mean(B_kept))
    tau_hat = float(np.mean(TAU_kept))
    sigma2_hat = float(np.mean(1.0 / TAU_kept))

    # 5. Question 3: Posterior inferences for beta
    beta_ci_95 = (
        float(np.percentile(B_kept, 2.5)),
        float(np.percentile(B_kept, 97.5)),
    )
    p_beta_gt_05 = float(np.mean(B_kept > 0.5))

    # Posterior predictive sampling for y* at x* = 8
    # y* ~ N(8 * beta^(t), 1 / tau^(t)), where scale in np.random.normal is std = 1 / sqrt(tau)
    y_pred_samples = mcmc_rng.normal(
        loc=8.0 * B_kept, scale=1.0 / np.sqrt(TAU_kept)
    )

    y_pred_ci_95 = (
        float(np.percentile(y_pred_samples, 2.5)),
        float(np.percentile(y_pred_samples, 97.5)),
    )
    p_ypred_gt_5 = float(np.mean(y_pred_samples > 5.0))

    # 6. Display Summary in Console
    print("=" * 65)
    print("TP MEDIUM - PART 1: GIBBS SAMPLING INFERENCE RESULTS")
    print("=" * 65)
    print(
        f"Total Iterations (T): {T} | Burn-in (B): {burn_in} | Kept Samples: {len(B_kept)}"
    )
    print("-" * 65)
    print(f"Least-Squares Slope (beta_ols): {dataset.beta_ols:.4f}")
    print(f"Posterior Mean (beta_hat):      {beta_hat:.4f}")
    print(f"Posterior Mean (tau_hat):       {tau_hat:.4f}")
    print(f"Posterior Mean (sigma2_hat):    {sigma2_hat:.4f}")
    print("-" * 65)
    print(
        f"95% Credible Interval (beta):    [{beta_ci_95[0]:.4f}, {beta_ci_95[1]:.4f}]"
    )
    print(f"P(beta > 0.5 | y):               {p_beta_gt_05:.4f}")
    print("-" * 65)
    print(
        f"95% Predictive Interval (y*|x*=8): [{y_pred_ci_95[0]:.4f}, {y_pred_ci_95[1]:.4f}]"
    )
    print(f"P(y* > 5.0 | y):                 {p_ypred_gt_5:.4f}")
    print("=" * 65)

    # 7. Save raw chains and predictive samples (.npz)
    np.savez_compressed(
        results_dir / "samples.npz",
        B_raw=B_raw,
        TAU_raw=TAU_raw,
        B_kept=B_kept,
        TAU_kept=TAU_kept,
        y_pred_samples=y_pred_samples,
    )

    # 8. Export structured metrics summary (.json)
    summary_data = {
        "mcmc_config": {
            "total_iterations": T,
            "burn_in": burn_in,
            "kept_samples": len(B_kept),
            "initial_values": {"beta": init_params[0], "tau": init_params[1]},
        },
        "point_estimates": {
            "beta_ols": dataset.beta_ols,
            "beta_hat": beta_hat,
            "tau_hat": tau_hat,
            "sigma2_hat": sigma2_hat,
        },
        "posterior_beta": {
            "credible_interval_95": list(beta_ci_95),
            "p_beta_gt_05": p_beta_gt_05,
        },
        "posterior_predictive_y_star": {
            "x_star": 8.0,
            "prediction_interval_95": list(y_pred_ci_95),
            "p_y_star_gt_5": p_ypred_gt_5,
        },
    }

    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)

    # 9. Plot 1: MCMC Trace Plots (Convergence Diagnostic)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(
        B_raw, color="navy", alpha=0.7, linewidth=0.5, label=r"$\beta^{(t)}$"
    )
    axes[0].axvline(
        burn_in, color="red", linestyle="--", label=f"Burn-in ({burn_in})"
    )
    axes[0].axhline(
        beta_hat,
        color="green",
        linestyle=":",
        label=f"Mean = {beta_hat:.3f}",
    )
    axes[0].set_ylabel(r"$\beta$")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Gibbs Sampler Trace Plots - Convergence Diagnostic")

    axes[1].plot(
        TAU_raw,
        color="darkorange",
        alpha=0.7,
        linewidth=0.5,
        label=r"$\tau^{(t)}$",
    )
    axes[1].axvline(
        burn_in, color="red", linestyle="--", label=f"Burn-in ({burn_in})"
    )
    axes[1].axhline(
        tau_hat,
        color="green",
        linestyle=":",
        label=f"Mean = {tau_hat:.3f}",
    )
    axes[1].set_ylabel(r"$\tau$")
    axes[1].set_xlabel("Iteration (t)")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(results_dir / "traceplot.png", dpi=300)
    plt.close()

    # 10. Plot 2: Posterior and Predictive Distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Posterior of Beta
    axes[0].hist(
        B_kept,
        bins=40,
        density=True,
        color="skyblue",
        edgecolor="black",
        alpha=0.7,
    )
    axes[0].axvline(
        0.5,
        color="red",
        linestyle="--",
        linewidth=2,
        label=r"Threshold $\beta = 0.5$",
    )
    axes[0].axvline(
        beta_hat,
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean = {beta_hat:.3f}",
    )
    axes[0].axvline(
        beta_ci_95[0], color="gray", linestyle=":", label="95% CI"
    )
    axes[0].axvline(beta_ci_95[1], color="gray", linestyle=":")
    axes[0].set_title(r"Posterior Distribution of $\beta$")
    axes[0].set_xlabel(r"$\beta$")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # Posterior Predictive of y*
    axes[1].hist(
        y_pred_samples,
        bins=40,
        density=True,
        color="lightgreen",
        edgecolor="black",
        alpha=0.7,
    )
    axes[1].axvline(
        5.0,
        color="red",
        linestyle="--",
        linewidth=2,
        label=r"Threshold $y^* = 5.0$",
    )
    axes[1].axvline(
        y_pred_ci_95[0],
        color="gray",
        linestyle=":",
        label="95% Pred Interval",
    )
    axes[1].axvline(y_pred_ci_95[1], color="gray", linestyle=":")
    axes[1].set_title(r"Posterior Predictive Distribution of $y^*$ at $x^* = 8$")
    axes[1].set_xlabel(r"$y^*$")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(results_dir / "posterior.png", dpi=300)
    plt.close()

    print(f"\nPart 1 artifacts successfully saved in: {results_dir}")


if __name__ == "__main__":
    run_part1()
