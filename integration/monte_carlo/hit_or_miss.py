from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode, IntegrationResult
from integration.monte_carlo import MonteCarlo


class HitOrMiss(MonteCarlo):
    """
    Hit-or-Miss Monte Carlo's integration rule.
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
        self.M = None
        self.m = None

    def __str__(self):
        return "Hit-or-Miss"

    def integrate(
        self,
        f: Callable,
        a: float,
        b: float,
        M: float,
        m: float = 0,
        n: int | None = None,
        samples: int | None = None,
    ) -> list[IntegrationResult]:
        """
        Main integration entry point.

        Computes an approximation of the definite integral of `f` over the
        interval [a, b] according to the selected integration mode.

        Parameters
        ----------
        f : Callable
            Function whose integral is approximated.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        M : float
            Upper bound of the function `f`.
        m : float, default = 0
            Lower bound of the function `f`.
        n : int, optional
            Number of subintervals used in `FIXED_N` mode.
        samples : int, optional
            Number of samples per subinterval. Default is 10000.

        Returns
        -------
        IntegrationResult
            The integration result.
        """
        self.M = M
        self.m = m
        return super().integrate(f, a, b, n, samples)

    def _compute_simple(
        self, f: Callable, a: float, b: float, n_samples: int
    ) -> tuple[float, float]:
        x_points = self._generate_samples(a, b, n_samples)
        y_points = self._generate_samples(self.m, self.M, n_samples)
        fx = self._evaluate(f, x_points)
        positive_hits = np.logical_and(y_points > 0, y_points <= fx)
        negative_hits = np.logical_and(y_points < 0, y_points >= fx)

        # +1 for a hit under a positive f, -1 under a negative f, 0 for a miss
        outcomes = positive_hits.astype(float) - negative_hits.astype(float)
        hit_miss_ratio = outcomes.mean()
        height = self.M - self.m

        context = {
            "a": a,
            "b": b,
            "n": n_samples,
            "hits": hit_miss_ratio,
            "var": outcomes.var(),
            "height": height,
        }

        return (b - a) * height * hit_miss_ratio, context

    def _compute_composite(
        self, f: Callable[[float], float], a: float, b: float, n_samples: int, n: int
    ) -> tuple[float, dict]:
        x = self._partition(a, b, n)[1]
        total_hits_ratio = 0
        total_value = 0
        variances = []

        for i in range(n):
            val, context = self._compute_simple(f, x[i], x[i + 1], n_samples)
            total_value += val
            total_hits_ratio += context["hits"]
            variances.append(context["var"])

        total_hits_ratio /= n

        context = {
            "a": a,
            "b": b,
            "n": n * n_samples,
            "hits": total_hits_ratio,
            "var": np.mean(variances),
            "height": self.M - self.m,
        }

        return total_value, context
