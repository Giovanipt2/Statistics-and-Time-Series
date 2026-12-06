"""EM algorithms for mixtures of linear regressions and mixtures of experts.

Both models explain a response ``y`` by ``K`` simple linear regressions ("experts")
``y | x, k ~ N(b_k0 + b_k1 * x, sigma_k^2)``. They differ in the mixing proportions:

* mixture of regressions (R: ``mixtools::regmixEM``): constant proportions ``lambda_k``;
* mixture of experts (R: ``flexmix`` with a ``FLXPmultinom(~ x)`` concomitant model): proportions
  given by a multinomial logistic *gating* function of ``x``, so each expert can specialise on a region.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax
from scipy.stats import norm


def _design(x: np.ndarray) -> np.ndarray:
    """Return the design matrix ``[1, x]`` of a simple linear regression, shape ``(n, 2)``."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.ones_like(x), x])


def _weighted_least_squares(design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Solve ``argmin_b sum_i weights_i * (y_i - design_i @ b)^2`` (with a tiny ridge for stability)."""
    gram = design.T @ (weights[:, None] * design) + 1e-10 * np.eye(design.shape[1])
    return np.linalg.solve(gram, design.T @ (weights * y))


def _experts_m_step(
    design: np.ndarray, y: np.ndarray, resp: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """M-step of the regression experts: weighted least squares and weighted residual variance.

    Args:
        design: Design matrix ``[1, x]``, shape ``(n, 2)``.
        y: Responses, shape ``(n,)``.
        resp: Responsibilities, shape ``(n, K)``.

    Returns:
        Tuple ``(coefficients, sigmas)`` of shapes ``(K, 2)`` and ``(K,)``.
    """
    n_components = resp.shape[1]
    coefficients = np.empty((n_components, design.shape[1]))
    sigmas = np.empty(n_components)
    for k in range(n_components):
        w = resp[:, k]
        coefficients[k] = _weighted_least_squares(design, y, w)
        residuals = y - design @ coefficients[k]
        sigmas[k] = np.sqrt(np.sum(w * residuals**2) / w.sum())
    return coefficients, sigmas


@dataclass
class RegressionMixtureFit:
    """Result of :func:`fit_regression_mixture`.

    Attributes:
        weights: Mixing proportions ``lambda_k``, shape ``(K,)``.
        coefficients: Intercept and slope of each regression line, shape ``(K, 2)``.
        sigmas: Residual standard deviation of each component, shape ``(K,)``.
        responsibilities: Posterior membership probabilities of the observations, shape ``(n, K)``.
        log_likelihoods: Observed-data log-likelihood after each iteration of the best run.
        n_iter: Number of EM iterations of the best run.
        converged: Whether the best run reached the tolerance.
        n_restarts: Number of random starts that were tried.
        n_degenerate: Number of starts discarded because a component collapsed.
    """

    weights: np.ndarray
    coefficients: np.ndarray
    sigmas: np.ndarray
    responsibilities: np.ndarray
    log_likelihoods: np.ndarray
    n_iter: int
    converged: bool
    n_restarts: int = 0
    n_degenerate: int = 0

    @property
    def n_components(self) -> int:
        """Number of components ``K``."""
        return self.weights.size

    @property
    def log_likelihood(self) -> float:
        """Final observed-data log-likelihood."""
        return float(self.log_likelihoods[-1])

    @property
    def n_parameters(self) -> int:
        """Number of free parameters: 2 coefficients and 1 variance per component, plus ``K - 1`` weights."""
        return 4 * self.n_components - 1

    def bic(self, n_obs: int) -> float:
        """Bayesian information criterion ``-2 log L + p log n`` (lower is better).

        Args:
            n_obs: Number of observations the model was fitted on.

        Returns:
            The BIC value.
        """
        return -2.0 * self.log_likelihood + self.n_parameters * np.log(n_obs)

    def predict_components(self, x: np.ndarray) -> np.ndarray:
        """Return the regression line of every component at ``x``, shape ``(m, K)``."""
        return _design(x) @ self.coefficients.T


def fit_regression_mixture(
    x: np.ndarray,
    y: np.ndarray,
    n_components: int,
    n_init: int = 20,
    rng: np.random.Generator | None = None,
    tol: float = 1e-8,
    max_iter: int = 2_000,
    min_sigma_ratio: float = 1e-3,
) -> RegressionMixtureFit:
    """Fit a mixture of simple linear regressions with the EM algorithm (like ``mixtools::regmixEM``).

    Each start draws random soft responsibilities from a flat Dirichlet distribution. As in ``regmixEM``,
    a start is discarded and replaced when a component collapses onto a few points (its standard
    deviation falls below ``min_sigma_ratio * std(y)``), which would make the likelihood unbounded.
    The start with the highest final log-likelihood is returned.

    Args:
        x: Covariate, shape ``(n,)``.
        y: Response, shape ``(n,)``.
        n_components: Number of regression lines ``K``.
        n_init: Number of non-degenerate random starts to run. Defaults to 20.
        rng: Random generator for the starting values.
        tol: Stop a run when the log-likelihood increases by less than this value.
        max_iter: Maximum number of iterations per run.
        min_sigma_ratio: Collapse threshold, relative to the standard deviation of ``y``.

    Returns:
        The best :class:`RegressionMixtureFit` found.

    Raises:
        RuntimeError: If every start degenerated (too many components for the data).
    """
    rng = np.random.default_rng() if rng is None else rng
    y = np.asarray(y, dtype=float)
    design = _design(x)
    min_sigma = min_sigma_ratio * y.std()

    best: RegressionMixtureFit | None = None
    n_degenerate, n_good, n_tries = 0, 0, 0
    while n_good < n_init and n_tries < 20 * n_init:
        n_tries += 1
        resp = rng.dirichlet(np.ones(n_components), size=y.size)
        log_likelihoods: list[float] = []
        degenerate, converged = False, False
        for _ in range(max_iter):
            coefficients, sigmas = _experts_m_step(design, y, resp)
            weights = resp.mean(axis=0)
            if np.any(sigmas < min_sigma) or np.any(weights < 1e-8):
                degenerate = True
                break
            joint = np.log(weights) + norm.logpdf(y[:, None], design @ coefficients.T, sigmas)
            log_norm = logsumexp(joint, axis=1, keepdims=True)
            resp = np.exp(joint - log_norm)
            log_likelihoods.append(float(log_norm.sum()))
            if len(log_likelihoods) > 1 and abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
                converged = True
                break
        if degenerate:
            n_degenerate += 1
            continue
        n_good += 1
        if best is None or log_likelihoods[-1] > best.log_likelihood:
            best = RegressionMixtureFit(
                weights, coefficients, sigmas, resp, np.array(log_likelihoods), len(log_likelihoods), converged
            )
    if best is None:
        raise RuntimeError(f"all {n_tries} starts degenerated: too many components for {y.size} points")
    best.n_restarts, best.n_degenerate = n_tries, n_degenerate
    return best


@dataclass
class MixtureOfExpertsFit:
    """Result of :func:`fit_mixture_of_experts`.

    Attributes:
        gating_coefficients: Multinomial-logit coefficients (intercept, slope) of the gating function on the
            standardised covariate, shape ``(K, 2)``; the first row is fixed to 0 (reference expert).
        x_mean: Mean used to standardise ``x`` in the gating function.
        x_std: Standard deviation used to standardise ``x`` in the gating function.
        coefficients: Intercept and slope of each expert, on the original scale of ``x``, shape ``(K, 2)``.
        sigmas: Residual standard deviation of each expert, shape ``(K,)``.
        responsibilities: Posterior membership probabilities of the observations, shape ``(n, K)``.
        log_likelihoods: Observed-data log-likelihood after each iteration of the best run.
        n_iter: Number of EM iterations of the best run.
        converged: Whether the best run reached the tolerance.
    """

    gating_coefficients: np.ndarray
    x_mean: float
    x_std: float
    coefficients: np.ndarray
    sigmas: np.ndarray
    responsibilities: np.ndarray
    log_likelihoods: np.ndarray
    n_iter: int
    converged: bool
    n_degenerate: int = field(default=0)

    @property
    def n_components(self) -> int:
        """Number of experts ``K``."""
        return self.sigmas.size

    @property
    def log_likelihood(self) -> float:
        """Final observed-data log-likelihood."""
        return float(self.log_likelihoods[-1])

    @property
    def n_parameters(self) -> int:
        """Number of free parameters: 3 per expert plus 2 per non-reference gating row."""
        return 3 * self.n_components + 2 * (self.n_components - 1)

    def bic(self, n_obs: int) -> float:
        """Bayesian information criterion ``-2 log L + p log n`` (lower is better).

        Args:
            n_obs: Number of observations the model was fitted on.

        Returns:
            The BIC value.
        """
        return -2.0 * self.log_likelihood + self.n_parameters * np.log(n_obs)

    def gate(self, x: np.ndarray) -> np.ndarray:
        """Return the gating probabilities ``pi_k(x)`` of every expert, shape ``(m, K)``."""
        z = _design((np.asarray(x, dtype=float) - self.x_mean) / self.x_std)
        return softmax(z @ self.gating_coefficients.T, axis=1)

    def predict_components(self, x: np.ndarray) -> np.ndarray:
        """Return the regression line of every expert at ``x``, shape ``(m, K)``."""
        return _design(x) @ self.coefficients.T

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the mixture mean ``E[y | x] = sum_k pi_k(x) * (b_k0 + b_k1 * x)``, shape ``(m,)``."""
        return np.sum(self.gate(x) * self.predict_components(x), axis=1)


def _fit_gating(
    z: np.ndarray, resp: np.ndarray, start: np.ndarray, l2: float
) -> np.ndarray:
    """M-step of the gating network: multinomial logistic regression on soft labels.

    Maximises ``sum_ik resp_ik * log softmax(z_i @ G.T)_k - l2 * ||G||^2`` over the gating matrix ``G``
    whose first row is fixed to 0.

    Args:
        z: Gating design matrix ``[1, x_standardised]``, shape ``(n, 2)``.
        resp: Responsibilities used as soft labels, shape ``(n, K)``.
        start: Current gating matrix (warm start), shape ``(K, 2)``.
        l2: Ridge penalty that keeps the coefficients finite when the experts are perfectly separated.

    Returns:
        The updated gating matrix, shape ``(K, 2)``.
    """
    n_components, n_features = start.shape

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Negative penalised soft-label log-likelihood and its gradient."""
        gating = np.vstack([np.zeros(n_features), theta.reshape(n_components - 1, n_features)])
        log_p = log_softmax(z @ gating.T, axis=1)
        value = -np.sum(resp * log_p) + l2 * np.sum(theta**2)
        grad = -((resp - np.exp(log_p)).T @ z)[1:].ravel() + 2.0 * l2 * theta
        return value, grad

    result = minimize(objective, start[1:].ravel(), jac=True, method="L-BFGS-B")
    return np.vstack([np.zeros(n_features), result.x.reshape(n_components - 1, n_features)])


def fit_mixture_of_experts(
    x: np.ndarray,
    y: np.ndarray,
    n_components: int,
    n_init: int = 20,
    rng: np.random.Generator | None = None,
    tol: float = 1e-8,
    max_iter: int = 2_000,
    min_sigma_ratio: float = 1e-3,
    l2: float = 1e-4,
) -> MixtureOfExpertsFit:
    """Fit a mixture of linear experts with a multinomial-logit gating function of ``x``.

    Model: ``p(y | x) = sum_k pi_k(x) * N(y; b_k0 + b_k1 * x, sigma_k^2)`` with
    ``pi_k(x) = softmax_k(g_k0 + g_k1 * (x - mean) / std)``. EM alternates the posterior
    responsibilities (E-step), weighted least squares for the experts and a soft-label multinomial
    logistic regression for the gating function (M-step).

    The first start splits the range of ``x`` into ``K`` contiguous segments (experts are local in ``x``);
    the others use random Dirichlet responsibilities. Starts where an expert collapses are discarded.

    Args:
        x: Covariate, shape ``(n,)``.
        y: Response, shape ``(n,)``.
        n_components: Number of experts ``K``.
        n_init: Number of non-degenerate starts to run. Defaults to 20.
        rng: Random generator for the starting values.
        tol: Stop a run when the log-likelihood increases by less than this value.
        max_iter: Maximum number of iterations per run.
        min_sigma_ratio: Collapse threshold, relative to the standard deviation of ``y``.
        l2: Ridge penalty of the gating coefficients. Defaults to ``1e-4``.

    Returns:
        The best :class:`MixtureOfExpertsFit` found.

    Raises:
        RuntimeError: If every start degenerated.
    """
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    design = _design(x)
    x_mean, x_std = float(x.mean()), float(x.std())
    z = _design((x - x_mean) / x_std)
    min_sigma = min_sigma_ratio * y.std()

    segments = np.minimum((np.argsort(np.argsort(x)) * n_components) // x.size, n_components - 1)
    segment_resp = np.full((x.size, n_components), 0.05 / max(n_components - 1, 1))
    segment_resp[np.arange(x.size), segments] = 0.95

    best: MixtureOfExpertsFit | None = None
    n_degenerate, n_good, n_tries = 0, 0, 0
    while n_good < n_init and n_tries < 20 * n_init:
        n_tries += 1
        resp = segment_resp.copy() if n_tries == 1 else rng.dirichlet(np.ones(n_components), size=x.size)
        gating = np.zeros((n_components, 2))
        log_likelihoods: list[float] = []
        degenerate, converged = False, False
        for _ in range(max_iter):
            coefficients, sigmas = _experts_m_step(design, y, resp)
            if np.any(sigmas < min_sigma) or np.any(resp.sum(axis=0) < 1e-6):
                degenerate = True
                break
            gating = _fit_gating(z, resp, gating, l2)
            joint = log_softmax(z @ gating.T, axis=1) + norm.logpdf(y[:, None], design @ coefficients.T, sigmas)
            log_norm = logsumexp(joint, axis=1, keepdims=True)
            resp = np.exp(joint - log_norm)
            log_likelihoods.append(float(log_norm.sum()))
            if len(log_likelihoods) > 1 and abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
                converged = True
                break
        if degenerate:
            n_degenerate += 1
            continue
        n_good += 1
        if best is None or log_likelihoods[-1] > best.log_likelihood:
            best = MixtureOfExpertsFit(
                gating, x_mean, x_std, coefficients, sigmas, resp,
                np.array(log_likelihoods), len(log_likelihoods), converged,
            )
    if best is None:
        raise RuntimeError(f"all {n_tries} starts degenerated: too many experts for {y.size} points")
    best.n_degenerate = n_degenerate
    return best
