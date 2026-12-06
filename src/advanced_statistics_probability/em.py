"""Expectation-Maximisation (EM) algorithms for univariate mixture models.

Two models are covered:

* a normal distribution contaminated by uniform outliers,
  ``g(y) = pi * N(y; mu, sigma) + (1 - pi) / (2a)`` on ``[-a, a]`` (``a`` known);
* a ``K``-component Gaussian mixture, ``g(y) = sum_k w_k * N(y; mu_k, sigma_k)``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm


@dataclass
class NormalUniformFit:
    """Result of :func:`em_normal_uniform`.

    Attributes:
        mu: Estimated mean of the normal component.
        sigma: Estimated standard deviation of the normal component.
        pi: Estimated proportion of the normal component (``1 - pi`` is the outlier rate).
        responsibilities: Posterior probabilities ``z_i = P(y_i comes from the normal | y_i)``.
        log_likelihoods: Observed-data log-likelihood after each iteration.
        n_iter: Number of EM iterations performed.
        converged: Whether the log-likelihood increase fell below the tolerance.
        degenerate: Whether the run stopped because the normal component collapsed: it lost every
            observation (``pi`` driven to 0) or shrank onto a single point (``sigma`` driven to 0).
    """

    mu: float
    sigma: float
    pi: float
    responsibilities: np.ndarray
    log_likelihoods: np.ndarray
    n_iter: int
    converged: bool
    degenerate: bool = False


@dataclass
class GaussianMixtureFit:
    """Result of :func:`em_gaussian_mixture`.

    Attributes:
        weights: Mixing proportions, shape ``(K,)``.
        means: Component means, shape ``(K,)``.
        sigmas: Component standard deviations, shape ``(K,)``.
        responsibilities: Posterior membership probabilities, shape ``(n, K)``.
        log_likelihoods: Observed-data log-likelihood after each iteration.
        n_iter: Number of EM iterations performed.
        converged: Whether the log-likelihood increase fell below the tolerance.
    """

    weights: np.ndarray
    means: np.ndarray
    sigmas: np.ndarray
    responsibilities: np.ndarray
    log_likelihoods: np.ndarray
    n_iter: int
    converged: bool

    @property
    def log_likelihood(self) -> float:
        """Final observed-data log-likelihood."""
        return float(self.log_likelihoods[-1])


def normal_uniform_log_likelihood(y: np.ndarray, mu: float, sigma: float, pi: float, a: float) -> float:
    """Observed-data log-likelihood of the normal + uniform(-a, a) mixture.

    Args:
        y: Observations, shape ``(n,)``.
        mu: Mean of the normal component.
        sigma: Standard deviation of the normal component (positive).
        pi: Proportion of the normal component, in ``[0, 1]``.
        a: Half-width of the uniform support ``[-a, a]``.

    Returns:
        ``sum_i log(pi * phi(y_i; mu, sigma) + (1 - pi) * 1{|y_i| <= a} / (2a))``.
    """
    y = np.asarray(y, dtype=float)
    uniform_density = (np.abs(y) <= a) / (2.0 * a)
    return float(np.sum(np.log(pi * norm.pdf(y, mu, sigma) + (1.0 - pi) * uniform_density)))


def em_normal_uniform(
    y: np.ndarray,
    a: float,
    mu0: float,
    sigma0: float,
    pi0: float,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> NormalUniformFit:
    """Estimate ``(mu, sigma, pi)`` of a normal + uniform(-a, a) mixture with the EM algorithm.

    E-step: ``z_i = pi * phi(y_i) / (pi * phi(y_i) + (1 - pi) * c)`` with ``c = 1 / (2a)``.
    M-step: ``pi = mean(z)``, ``mu = sum(z * y) / sum(z)``, ``sigma^2 = sum(z * (y - mu)^2) / sum(z)``.

    Args:
        y: Observations, shape ``(n,)``.
        a: Known half-width of the uniform (outlier) component.
        mu0: Initial mean.
        sigma0: Initial standard deviation (positive).
        pi0: Initial proportion of the normal component, in ``(0, 1)``.
        tol: Stop when the log-likelihood increases by less than this value. Defaults to ``1e-10``.
        max_iter: Maximum number of iterations. Defaults to 10,000.

    Returns:
        A :class:`NormalUniformFit` with the estimates, responsibilities and log-likelihood path. If the
        normal component collapses (total responsibility below ``1e-10`` or standard deviation below
        ``1e-10``), the run stops with ``degenerate=True`` and the last valid parameters.

    Raises:
        ValueError: If ``sigma0`` is not positive or ``pi0`` is not in ``(0, 1)``.
    """
    if sigma0 <= 0:
        raise ValueError(f"sigma0 must be positive, got {sigma0}")
    if not 0 < pi0 < 1:
        raise ValueError(f"pi0 must be in (0, 1), got {pi0}")
    y = np.asarray(y, dtype=float)
    uniform_density = (np.abs(y) <= a) / (2.0 * a)
    mu, sigma, pi = float(mu0), float(sigma0), float(pi0)

    log_likelihoods = [normal_uniform_log_likelihood(y, mu, sigma, pi, a)]
    converged, degenerate = False, False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        # E-step: posterior probability that each point comes from the normal component
        normal_part = pi * norm.pdf(y, mu, sigma)
        z = normal_part / (normal_part + (1.0 - pi) * uniform_density)
        if z.sum() < 1e-10:  # the normal component has lost every observation: pi -> 0
            degenerate = True
            break

        # M-step: weighted proportion, mean and standard deviation
        new_sigma = float(np.sqrt(np.sum(z * (y - np.sum(z * y) / z.sum()) ** 2) / z.sum()))
        if not new_sigma > 1e-10:  # collapse onto a single point (or NaN): keep the last valid parameters
            degenerate = True
            break
        pi = float(z.mean())
        mu = float(np.sum(z * y) / z.sum())
        sigma = new_sigma

        log_likelihoods.append(normal_uniform_log_likelihood(y, mu, sigma, pi, a))
        if abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
            converged = True
            break

    normal_part = pi * norm.pdf(y, mu, sigma)
    z = normal_part / (normal_part + (1.0 - pi) * uniform_density)
    return NormalUniformFit(mu, sigma, pi, z, np.array(log_likelihoods), n_iter, converged, degenerate)


def em_gaussian_mixture(
    y: np.ndarray,
    n_components: int,
    means0: np.ndarray | None = None,
    sigmas0: np.ndarray | None = None,
    weights0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> GaussianMixtureFit:
    """Fit a univariate Gaussian mixture with the EM algorithm.

    E-step: ``t_ik = w_k * phi(y_i; mu_k, sigma_k) / sum_l w_l * phi(y_i; mu_l, sigma_l)`` (computed in
    log-space). M-step: ``w_k = mean_i(t_ik)``, ``mu_k`` and ``sigma_k`` are the ``t_k``-weighted mean and
    standard deviation of the data.

    Args:
        y: Observations, shape ``(n,)``.
        n_components: Number of components ``K``.
        means0: Initial means; ``K`` distinct data points drawn at random if ``None``.
        sigmas0: Initial standard deviations; all equal to the sample standard deviation if ``None``.
        weights0: Initial proportions; uniform if ``None``.
        rng: Random generator used for the default initial means.
        tol: Stop when the log-likelihood increases by less than this value. Defaults to ``1e-10``.
        max_iter: Maximum number of iterations. Defaults to 10,000.

    Returns:
        A :class:`GaussianMixtureFit` with the estimates, responsibilities and log-likelihood path.
    """
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng() if rng is None else rng
    k = n_components
    means = rng.choice(y, size=k, replace=False) if means0 is None else np.asarray(means0, dtype=float)
    sigmas = np.full(k, y.std()) if sigmas0 is None else np.asarray(sigmas0, dtype=float)
    weights = np.full(k, 1.0 / k) if weights0 is None else np.asarray(weights0, dtype=float)

    def log_joint(w: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Return ``log(w_k) + log phi(y_i; m_k, s_k)``, shape ``(n, K)``."""
        return np.log(w) + norm.logpdf(y[:, None], m, s)

    log_likelihoods = [float(logsumexp(log_joint(weights, means, sigmas), axis=1).sum())]
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        joint = log_joint(weights, means, sigmas)
        resp = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

        nk = resp.sum(axis=0)
        weights = nk / y.size
        means = resp.T @ y / nk
        sigmas = np.sqrt(np.sum(resp * (y[:, None] - means) ** 2, axis=0) / nk)

        log_likelihoods.append(float(logsumexp(log_joint(weights, means, sigmas), axis=1).sum()))
        if abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
            converged = True
            break

    joint = log_joint(weights, means, sigmas)
    resp = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
    order = np.argsort(means)  # report components sorted by mean for readability
    return GaussianMixtureFit(
        weights[order], means[order], sigmas[order], resp[:, order], np.array(log_likelihoods), n_iter, converged
    )
