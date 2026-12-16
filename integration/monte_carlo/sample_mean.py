from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.monte_carlo import MonteCarlo


class SampleMean(MonteCarlo):
    """
    Sample Mean Monte Carlo's integration rule.
    """

    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        seed: int | None = None,
        tol: float = 1e-6,
        max_iter: int = 20,
    ):
        super().__init__(mode, error_criterion, seed, tol, max_iter)

    def __str__(self):
        return "Sample mean"

    def _compute_simple(
        self, f: Callable, a: float, b: float, n_samples: int
    ) -> tuple[float, dict]:
        x_points = self._generate_samples(a, b, n_samples)
        fx = self._evaluate(f, x_points)

        context = {"a": a, "b": b, "n": n_samples, "s": np.std(fx)}

        return (b - a) * np.mean(fx), context

    def _compute_composite(
        self, f: Callable[[float], float], a: float, b: float, n_samples: int, n: int
    ) -> tuple[float, dict]:
        x = self._partition(a, b, n)[1]
        total_value = 0
        variances = []

        for i in range(n):
            val, context = self._compute_simple(f, x[i], x[i + 1], n_samples)
            total_value += val
            variances.append(context["s"] ** 2)

        global_s = np.sqrt(np.mean(variances))

        context = {"a": a, "b": b, "n": n * n_samples, "s": global_s}

        return total_value, context
