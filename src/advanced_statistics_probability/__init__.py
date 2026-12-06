"""Statistical algorithms implemented for the Advanced Statistics & Probability labs.

Modules:
    gibbs: Gibbs sampler for a Bayesian linear regression (lab 02).
    metropolis: Random-walk Metropolis sampler (lab 02).
    diagnostics: Autocorrelation and effective sample size of MCMC chains (lab 02).
    clustering: Gap statistic, cluster plots on principal components and tanglegrams (lab 03).
    mixtures: EM for mixtures of linear regressions and mixtures of experts (lab 04).
    em: EM for a normal + uniform outlier model and for univariate Gaussian mixtures (lab 05).
"""

from .clustering import entanglement, gap_statistic, plot_cluster_projection, tanglegram
from .diagnostics import autocorrelation, effective_sample_size
from .em import em_gaussian_mixture, em_normal_uniform, normal_uniform_log_likelihood
from .gibbs import gibbs
from .metropolis import metropolis
from .mixtures import fit_mixture_of_experts, fit_regression_mixture

__all__ = [
    "autocorrelation",
    "effective_sample_size",
    "em_gaussian_mixture",
    "em_normal_uniform",
    "entanglement",
    "fit_mixture_of_experts",
    "fit_regression_mixture",
    "gap_statistic",
    "gibbs",
    "metropolis",
    "normal_uniform_log_likelihood",
    "plot_cluster_projection",
    "tanglegram",
]
