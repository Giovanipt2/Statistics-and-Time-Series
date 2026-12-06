"""Random-walk Metropolis sampler for a one-dimensional target density."""

from collections.abc import Callable
import numpy as np


def metropolis(
    sq: float,
    N: int,
    logtarget: Callable[[float], float],
    rng: np.random.Generator | None = None,
    init_b: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Sample a one-dimensional target with a Gaussian random-walk Metropolis algorithm.

    The proposal is ``b + sq * N(0, 1)``; it is accepted with probability
    ``min(1, exp(logtarget(prop) - logtarget(b)))``, so the target only needs to be known up to a
    normalising constant.

    Args:
        sq: Standard deviation of the random-walk proposal (``sigma_q``).
        N: Total number of iterations (burn-in included).
        logtarget: Function returning the unnormalised log density of the target at a point.
        rng: NumPy random generator; a fresh unseeded one is created if ``None``.
        init_b: Starting point of the chain. Defaults to 0.

    Returns:
        Tuple ``(out, acceptance_rate)``: the chain, shape ``(N,)``, and the fraction of accepted proposals.
    """
    if rng is None:
        rng = np.random.default_rng()

    b = init_b
    out = np.zeros(N)
    acc = 0

    for i in range(N):
        # Random walk proposal: prop = b + sq * N(0, 1)
        prop = b + sq * rng.normal()

        # Acceptance condition in log scale
        log_alpha = logtarget(prop) - logtarget(b)
        if np.log(rng.uniform()) < log_alpha:
            b = prop
            acc += 1

        out[i] = b

    return out, acc / N
