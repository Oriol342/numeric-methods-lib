from abc import abstractmethod
from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMethod, IntegrationMode, IntegrationResult


class MonteCarlo(IntegrationMethod):
    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        seed: int | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 10000,
    ):
        super().__init__(mode, error_criterion, tol, max_iter)

        self.rng = np.random.default_rng(seed)
        self._default_samples = 10000

    def __str__(self):
        return "Monte Carlo base class"

    def _generate_samples(self, a: float, b: float, n_samples: int) -> np.ndarray:
        """
        Generates `n_samples` random points uniformly distributed in [`a`, `b`].

        Parameters
        ----------
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n_samples : int
            Number of points to generate.

        Returns
        -------
        np.ndarray
            Array with the generated points.
        """
        return self.rng.uniform(a, b, n_samples)

    def _validate_samples(self, samples: int) -> None:
        """
        Validates the number of samples.

        Parameters
        ----------
        samples : int
            Number of samples.
        """
        if samples < 10:
            raise ValueError("Number of samples too low or invalid, must be >= 10.")

    def _validate_n(self, n: int) -> None:
        """
        Validates the number of subintervals.

        Default implementation assumes no restriction other than positive integer.
        Subclasses should override if needed.

        Parameters
        ----------
        n : int
            Number of subintervals.
        """
        if n < 1:
            raise ValueError("n must be >= 1.")

    def _partition(self, a: float, b: float, n: int) -> tuple[float, list[float]]:
        """
        Partition the integration interval into n equal subintervals.

        Parameters
        ----------
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n : int
            Number of subintervals. Must be >= 1.

        Returns
        -------
        h : float
            Width of each subinterval.
        points : list[float]
            List of n + 1 equally spaced points spanning [a, b].
        """
        h = (b - a) / n
        points = [a + i * h for i in range(n + 1)]
        return h, points

    def integrate(
        self, f: Callable, a: float, b: float, n: int | None = None, samples: int | None = None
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
        n : int, optional
            Number of subintervals used in `FIXED_N` mode.

        Returns
        -------
        list[IntegrationResult]
            The integration result.
        """
        n_samples = samples if samples is not None else self._default_samples
        self._validate_samples(n_samples)

        if self.mode == IntegrationMode.SIMPLE:
            value, context = self._compute_simple(f, a, b, n_samples)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(prev=None, current=value, context=context)
            else:
                error = None

            return [IntegrationResult(n, value, error)]

        elif self.mode == IntegrationMode.FIXED_N:
            self._validate_n(n)
            value, context = self._compute_composite(f, a, b, n_samples, n)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(prev=None, current=value, context=context)
            else:
                error = None

            return [IntegrationResult(n, value, error)]

        elif self.mode == IntegrationMode.ADAPTIVE:
            return self._adaptive_integrate(f, a, b, n_samples)

    @abstractmethod
    def _compute_simple(
        self, f: Callable, a: float, b: float, n_samples: int
    ) -> tuple[float, dict]:
        """
        Compute the integral using the simple method.

        Parameters
        ----------
        f : Callable
            Function to integrate.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n_samples : int
            Number of samples.

        Returns
        -------
        tuple[float, dict]
            Approximation of the integral and a context dictionary with relevant
            data to compute the theorical error.
        """

    @abstractmethod
    def _compute_composite(
        self, f: Callable[[float], float], a: float, b: float, n_samples: int, n: int
    ) -> tuple[float, dict]:
        """
        Compute the integral using the composite method with n subintervals.

        Parameters
        ----------
        f : Callable
            Function to integrate.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n_samples : int
            Number of samples.
        n : int
            Number of subintervals.

        Returns
        -------
        float
            Approximation of the integral.
        """

    def _adaptive_integrate(
        self, f: Callable[[float], float], a: float, b: float, n_samples: int
    ) -> list[IntegrationResult]:
        """
        Iteratively compute composite approximations until convergence or the
        maximum number of iterations is reached.

        Parameters
        ----------
        f : Callable
            Function to integrate.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n_samples : int
            Number of samples.

        Returns
        -------
        List[IntegrationResult]
            Sequence of approximations generated during the adaptive refinement
            process.
        """
        results = []

        n = 1

        prev_value = None

        for _ in range(self.max_iter + 1):
            value, context = self._compute_composite(f, a, b, n_samples, n)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(
                    prev=prev_value, current=value, context=context
                )
            else:
                error = None

            results.append(IntegrationResult(n, value, error))

            if error is not None and error < self.tol:
                break

            prev_value = value
            n += 1

        return results
