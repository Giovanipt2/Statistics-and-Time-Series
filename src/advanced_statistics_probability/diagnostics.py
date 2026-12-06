"""Convergence diagnostics for Markov chain Monte Carlo (MCMC) output."""

import numpy as np


def autocorrelation(chain: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute the empirical autocorrelation function of a one-dimensional chain.

    Args:
        chain: MCMC draws, shape ``(n,)``.
        max_lag: Largest lag to compute (must be smaller than ``n``).

    Returns:
        Array of shape ``(max_lag + 1,)`` with the autocorrelations at lags ``0, ..., max_lag``
        (the value at lag 0 is 1).

    Raises:
        ValueError: If the chain is constant or ``max_lag`` is not smaller than its length.
    """
    chain = np.asarray(chain, dtype=float)
    n = chain.size
    if max_lag >= n:
        raise ValueError(f"max_lag must be smaller than the chain length ({n}), got {max_lag}")
    centred = chain - chain.mean()
    variance = centred @ centred / n
    if variance == 0:
        raise ValueError("the chain is constant: its autocorrelation is undefined")
    return np.array([centred[: n - k] @ centred[k:] / (n * variance) for k in range(max_lag + 1)])


def effective_sample_size(chain: np.ndarray, max_lag: int = 2000) -> float:
    """Estimate the effective sample size (ESS) of a one-dimensional MCMC chain.

    Uses ``ESS = n / (1 + 2 * sum_k rho_k)``. The sum of autocorrelations is truncated with Geyer's
    initial positive sequence: autocorrelations are summed by adjacent pairs
    ``rho_(2m) + rho_(2m+1)`` until the first non-positive pair.

    Args:
        chain: MCMC draws after burn-in, shape ``(n,)``.
        max_lag: Largest lag considered in the sum (capped at ``n - 1``). Defaults to 2000.

    Returns:
        The estimated number of independent draws carrying the same information as the chain.
    """
    chain = np.asarray(chain, dtype=float)
    rho = autocorrelation(chain, min(max_lag, chain.size - 1))
    n_pairs = rho.size // 2
    pairs = rho[: 2 * n_pairs].reshape(n_pairs, 2).sum(axis=1)
    non_positive = np.flatnonzero(pairs <= 0)
    if non_positive.size:
        pairs = pairs[: non_positive[0]]
    # sum_{k>=0} pairs = 1 + sum_{k>=1} rho_k, hence 1 + 2 * sum_{k>=1} rho_k = 2 * sum(pairs) - 1
    return float(chain.size / (2.0 * pairs.sum() - 1.0))
