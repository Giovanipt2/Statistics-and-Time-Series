"""Part 2: Random Walk Metropolis Algorithm with Laplace Prior for Beta.

Solves Questions 4 and 5 from tp_medium.pdf:
- Evaluates proposal standard deviations sq in {0.02, 0.15, 1.0} to analyze acceptance rates.
- Runs full chain with chosen sq = 0.15 (N = 40000, burn-in B = 4000).
- Computes posterior mean of beta, 95% credible interval, and P(beta > 0.5 | y).
- Compares Laplace prior results against Gibbs Sampler (Normal prior) to test prior sensitivity.
- Saves raw samples (npz), summary JSON, and diagnostic plots in results/part2_metropolis/.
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

from advanced_statistics_probability import metropolis
from data import generate_data


def load_tau_hat(results_part1_path: Path) -> float:
    """Loads tau_hat estimated from Part 1 Gibbs results, falling back to reference value if missing."""
    summary_json = results_part1_path / "summary.json"
    if summary_json.exists():
        with open(summary_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            return float(data["point_estimates"]["tau_hat"])
    print("[Warning] Part 1 summary.json not found. Using reference tau_hat = 0.365")
    return 0.365


def make_logtarget(x: np.ndarray, y: np.ndarray, tau_hat: float, b_laplace: float = 0.05):
    """Constructs the log-target posterior density function for beta with Laplace prior.

    Target density: pi(beta | y, tau_hat) proportional to likelihood * prior
    logtarget(b) = -0.5 * tau_hat * sum((y_i - b * x_i)^2) - |b| / b_laplace
    """
    def logtarget(b: float) -> float:
        log_likelihood = -0.5 * tau_hat * float(np.sum((y - b * x) ** 2))
        log_prior = -abs(b) / b_laplace
        return log_likelihood + log_prior

    return logtarget


def run_part2() -> None:
    """Executes Part 2 Metropolis analysis, compares priors, and exports results."""
    # 1. Setup output directory
    part1_dir = current_dir / "results" / "part1_gibbs"
    results_dir = current_dir / "results" / "part2_metropolis"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load dataset and tau_hat from Part 1
    dataset = generate_data(seed=2026, n=30)
    tau_hat = load_tau_hat(part1_dir)
    b_laplace = 0.05
    logtarget_fn = make_logtarget(dataset.x, dataset.y, tau_hat, b_laplace=b_laplace)

    # 3. Question 4: Experiment with proposal standard deviations sq
    sq_candidates = [0.02, 0.15, 1.0]
    sq_experiments = {}
    mcmc_rng = np.random.default_rng(2026)

    print("=" * 65)
    print("TP MEDIUM - PART 2: METROPOLIS ALGORITHM EXPERIMENTS")
    print("=" * 65)
    print(f"Fixed tau_hat (from Part 1): {tau_hat:.4f}")
    print(f"Laplace Prior Scale parameter (b): {b_laplace}")
    print("-" * 65)
    print("Evaluating Proposal Variances (sq) for Question 4:")

    for sq in sq_candidates:
        chain, acc_rate = metropolis(
            sq=sq,
            N=10000,
            logtarget=logtarget_fn,
            rng=np.random.default_rng(2026),
            init_b=0.0,
        )
        sq_experiments[sq] = {"chain": chain, "acceptance_rate": acc_rate}
        print(f"  - sq = {sq:<4}: Acceptance Rate = {acc_rate * 100:.2f}%")

    optimal_sq = 0.15
    print(f"\nSelected sq = {optimal_sq} (Best compromise between exploration and acceptance).")

    # 4. Question 5: Run main chain with optimal sq
    N_total = 40000
    burn_in = 4000

    main_chain_raw, main_acc_rate = metropolis(
        sq=optimal_sq,
        N=N_total,
        logtarget=logtarget_fn,
        rng=mcmc_rng,
        init_b=0.0,
    )

    B_kept = main_chain_raw[burn_in:]

    # Compute posterior point estimates and intervals
    beta_hat_laplace = float(np.mean(B_kept))
    beta_ci_95_laplace = (
        float(np.percentile(B_kept, 2.5)),
        float(np.percentile(B_kept, 97.5)),
    )
    p_beta_gt_05_laplace = float(np.mean(B_kept > 0.5))

    # Load Part 1 metrics for comparison
    gibbs_beta_hat = None
    gibbs_p_beta_gt_05 = None
    summary_part1_file = part1_dir / "summary.json"
    if summary_part1_file.exists():
        with open(summary_part1_file, "r", encoding="utf-8") as f:
            p1_summary = json.load(f)
            gibbs_beta_hat = p1_summary["point_estimates"]["beta_hat"]
            gibbs_p_beta_gt_05 = p1_summary["posterior_beta"]["p_beta_gt_05"]

    print("-" * 65)
    print("Question 5 Results (Laplace Prior vs Normal Prior):")
    print(f"Total Iterations: {N_total} | Burn-in: {burn_in} | Kept: {len(B_kept)}")
    print(f"Acceptance Rate (sq = {optimal_sq}): {main_acc_rate * 100:.2f}%")
    print("-" * 65)
    print(f"Laplace Prior beta_hat:       {beta_hat_laplace:.4f}")
    if gibbs_beta_hat is not None:
        print(f"Normal Prior beta_hat (Gibbs): {gibbs_beta_hat:.4f}")
    print(f"Laplace 95% Credible Interval: [{beta_ci_95_laplace[0]:.4f}, {beta_ci_95_laplace[1]:.4f}]")
    print(f"Laplace P(beta > 0.5 | y):     {p_beta_gt_05_laplace:.4f}")
    if gibbs_p_beta_gt_05 is not None:
        print(f"Normal P(beta > 0.5 | y):       {gibbs_p_beta_gt_05:.4f}")
    print("=" * 65)

    # 5. Save raw chains (.npz)
    np.savez_compressed(
        results_dir / "samples.npz",
        main_chain_raw=main_chain_raw,
        B_kept=B_kept,
        acceptance_rate=main_acc_rate,
        sq_experiments={str(k): v["chain"] for k, v in sq_experiments.items()},
    )

    # 6. Export structured metrics summary (.json)
    summary_data = {
        "question_4_sq_experiments": {
            str(sq): float(sq_experiments[sq]["acceptance_rate"]) for sq in sq_candidates
        },
        "question_5_main_mcmc": {
            "sq_chosen": optimal_sq,
            "total_iterations": N_total,
            "burn_in": burn_in,
            "kept_samples": len(B_kept),
            "acceptance_rate": main_acc_rate,
            "tau_hat_fixed": tau_hat,
            "laplace_prior_scale_b": b_laplace,
        },
        "posterior_beta_laplace": {
            "beta_hat": beta_hat_laplace,
            "credible_interval_95": list(beta_ci_95_laplace),
            "p_beta_gt_05": p_beta_gt_05_laplace,
        },
        "comparison_with_gibbs_normal_prior": {
            "gibbs_beta_hat": gibbs_beta_hat,
            "gibbs_p_beta_gt_05": gibbs_p_beta_gt_05,
            "prior_matters_conclusion": (
                "Yes, the prior matters significantly. The highly informative Laplace prior (b=0.05) "
                "imposes strong regularization towards 0, shrinking beta_hat and reducing P(beta > 0.5 | y)."
            ),
        },
    }

    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)

    # 7. Plot 1: Proposal Variance Diagnostic (Trace plots for sq = 0.02, 0.15, 1.0)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    for i, sq in enumerate(sq_candidates):
        chain = sq_experiments[sq]["chain"]
        acc = sq_experiments[sq]["acceptance_rate"]
        axes[i].plot(chain, color="teal", alpha=0.7, linewidth=0.5)
        axes[i].set_ylabel(r"$\beta$")
        axes[i].set_title(f"Proposal $s_q = {sq}$ — Acceptance Rate: {acc * 100:.1f}%")

    axes[-1].set_xlabel("Iteration (t)")
    plt.tight_layout()
    plt.savefig(results_dir / "traceplot.png", dpi=300)
    plt.close()

    # 8. Plot 2: Posterior Comparison (Laplace Prior vs Normal Prior)
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        B_kept,
        bins=40,
        density=True,
        color="salmon",
        edgecolor="black",
        alpha=0.6,
        label=r"Metropolis (Laplace Prior, $b=0.05$)",
    )

    if part1_dir.exists() and (part1_dir / "samples.npz").exists():
        part1_samples = np.load(part1_dir / "samples.npz")
        if "B_kept" in part1_samples:
            ax.hist(
                part1_samples["B_kept"],
                bins=40,
                density=True,
                color="skyblue",
                edgecolor="black",
                alpha=0.5,
                label=r"Gibbs (Normal Prior, $V=100$)",
            )

    ax.axvline(
        0.5,
        color="red",
        linestyle="--",
        linewidth=2,
        label=r"Threshold $\beta = 0.5$",
    )
    ax.axvline(
        beta_hat_laplace,
        color="darkred",
        linestyle="-",
        linewidth=2,
        label=f"Laplace Mean = {beta_hat_laplace:.3f}",
    )
    ax.set_title(r"Posterior Distribution Comparison of $\beta$: Laplace vs Normal Prior")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    plt.savefig(results_dir / "posterior.png", dpi=300)
    plt.close()

    print(f"\nPart 2 artifacts successfully saved in: {results_dir}")


if __name__ == "__main__":
    run_part2()
