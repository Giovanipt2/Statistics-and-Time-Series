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
    """Gibbs sampler for Bayesian regression with Normal-Gamma prior.

    Parameters:
        T: Total number of MCMC iterations.
        init: Initial parameter tuple (beta_0, tau_0).
        x: Input feature vector.
        y: Target response vector.
        V: Prior variance for beta (default = 100.0).
        alpha: Shape parameter for Gamma prior on tau (default = 1.0).
        beta0: Rate parameter for Gamma prior on tau (default = 1.0).
        rng: NumPy random number generator instance.

    Returns:
        Tuple (B, TAU) containing sampled arrays of beta and tau.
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
