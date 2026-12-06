"""Gibbs sampler for a Bayesian linear regression through the origin.

Model: ``y_i | beta, tau ~ N(beta * x_i, 1 / tau)`` with independent priors
``beta ~ N(0, V)`` and ``tau ~ Gamma(alpha, rate=beta0)``. Both full conditionals are
available in closed form (normal and gamma), so each iteration draws them exactly.
"""

import numpy as np


def gibbs(
    T: int,
    init: tuple[float, float],
    x: np.ndarray,
    y: np.ndarray,
    V: float = 100.0,
    alpha: float = 1.0,
    beta0: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a Gibbs sampler for the slope and precision of a Bayesian regression.

    At each iteration, ``beta`` is drawn from ``N(tau * Sxy / (h + tau * Sxx), 1 / (h + tau * Sxx))``
    (with ``h = 1 / V``), then ``tau`` from ``Gamma(alpha + n / 2, rate = beta0 + 0.5 * sum((y - beta * x) ** 2))``.

    Args:
        T: Total number of MCMC iterations (burn-in included).
        init: Initial state ``(beta_0, tau_0)``.
        x: Covariate values, shape ``(n,)``.
        y: Responses, shape ``(n,)``.
        V: Prior variance of ``beta``. Defaults to 100.
        alpha: Shape of the gamma prior on ``tau``. Defaults to 1.
        beta0: Rate of the gamma prior on ``tau``. Defaults to 1.
        rng: NumPy random generator; a fresh unseeded one is created if ``None``.

    Returns:
        Tuple ``(B, TAU)`` of arrays of shape ``(T,)`` with the sampled ``beta`` and ``tau`` chains.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(x)
    Sxx = float(x @ x)
    Sxy = float(x @ y)
    h = 1.0 / V  # Prior precision of beta

    beta, tau = init
    B = np.zeros(T)
    TAU = np.zeros(T)

    for t in range(T):
        # 1. Full conditional update of beta | tau, y ~ N(mean, 1/prec)
        prec = h + tau * Sxx
        mean = (tau * Sxy) / prec
        beta = rng.normal(mean, 1.0 / np.sqrt(prec))

        # 2. Full conditional update of tau | beta, y ~ Gamma(alpha + n/2, rate)
        rate = beta0 + 0.5 * np.sum((y - beta * x) ** 2)
        # Note: np.random.gamma uses (shape, scale) parameterization, scale = 1/rate
        tau = rng.gamma(alpha + n / 2.0, 1.0 / rate)

        B[t] = beta
        TAU[t] = tau

    return B, TAU
