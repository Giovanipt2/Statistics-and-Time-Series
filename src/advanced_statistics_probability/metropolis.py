from collections.abc import Callable
import numpy as np


def metropolis(
    sq: float,
    N: int,
    logtarget: Callable[[float], float],
    rng: np.random.Generator | None = None,
    init_b: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Metropolis algorithm with Gaussian random walk proposal.

    Parameters:
        sq: Standard deviation of proposal distribution (sigma_q).
        N: Total number of iterations.
        logtarget: Callable returning log density of target posterior.
        rng: NumPy random number generator instance.
        init_b: Initial value for beta (default = 0.0).

    Returns:
        Tuple (out, acceptance_rate) with sampled chain and acceptance rate.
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
