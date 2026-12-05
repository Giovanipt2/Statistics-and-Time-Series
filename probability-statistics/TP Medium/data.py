"""Data generation module for TP Medium (Bayesian Regression).

Generates synthetic data for n = 30 pairs (x_i, y_i) using a fixed random seed,
computes sufficient statistics (Sxx, Sxy), and calculates the Least-Squares estimate.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Dataset:
    """Container for synthetic dataset and sufficient statistics."""

    n: int
    x: np.ndarray
    y: np.ndarray
    Sxx: float
    Sxy: float
    beta_ols: float


def generate_data(seed: int = 2026, n: int = 30) -> Dataset:
    """Generates synthetic dataset matching the exact specification from tp_medium.pdf.

    Parameters:
        seed: Random seed for reproducibility (default = 2026).
        n: Sample size (default = 30).

    Returns:
        Dataset dataclass instance.
    """
    rng0 = np.random.default_rng(seed)
    x = rng0.uniform(0.0, 10.0, n)
    y = 0.5 * x + 1.5 * rng0.normal(size=n)

    Sxx = float(x @ x)
    Sxy = float(x @ y)
    beta_ols = Sxy / Sxx

    return Dataset(n=n, x=x, y=y, Sxx=Sxx, Sxy=Sxy, beta_ols=beta_ols)


if __name__ == "__main__":
    dataset = generate_data()
    print("=== Synthetic Dataset Summary ===")
    print(f"Sample size (n): {dataset.n}")
    print(f"Sxx = sum(x_i^2): {dataset.Sxx:.4f}")
    print(f"Sxy = sum(x_i * y_i): {dataset.Sxy:.4f}")
    print(f"Least-Squares Slope (beta_ols = Sxy / Sxx): {dataset.beta_ols:.4f}")
