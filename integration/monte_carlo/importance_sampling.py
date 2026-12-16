from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode, IntegrationResult
from integration.monte_carlo import MonteCarlo


class ImportanceSampling(MonteCarlo):
    """
    Importance Sampling Monte Carlo's integration rule.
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
        self.g_pdf = None
        self.g_sampler = None

    def __str__(self):
        return "Importance Sampling"

    def integrate(
        self,
        f: Callable,
        a: float,
        b: float,
        g_pdf: Callable,
        g_sampler: Callable,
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
        g_pdf : Callable
            Probability density function of a chosen distribution.
        g_sampler : Callable
            Function `g_sampler(a, b, n)` that returns `n` random samples in
            [a, b] distributed according to `g_pdf`.
        n : int, optional
            Number of subintervals used in `FIXED_N` mode.
        samples : int, optional
            Number of samples per subinterval. Default is 10000.

        Returns
        -------
        IntegrationResult
            The integration result.
        """
        self.g_pdf = g_pdf
        self.g_sampler = g_sampler
        return super().integrate(f, a, b, n, samples)

    def _compute_simple(
        self, f: Callable, a: float, b: float, n_samples: int
    ) -> tuple[float, float]:
        x_samples = self.g_sampler(a, b, n_samples)
        fx = self._evaluate(f, x_samples)
        gx = self._evaluate(self.g_pdf, x_samples)
        weights = fx / gx

        context = {"n": n_samples, "s": np.std(weights)}

        return np.mean(weights), context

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

        context = {"n": n * n_samples, "s": global_s}

        return total_value, context
