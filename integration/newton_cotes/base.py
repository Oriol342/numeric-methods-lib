from abc import abstractmethod
from collections.abc import Callable

from error import IterativeErrorCriterion
from integration import IntegrationMethod, IntegrationMode, IntegrationResult


class NewtonCotes(IntegrationMethod):
    """
    Base class for Newton-Cotes integration methods.

    Provides shared functionality for Newton-Cotes formulas, including interval
    partitioning and adaptive integration logic used by composite rules such as
    Trapezoidal, Simpson, and related methods.
    """

    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 10000,
    ):
        super().__init__(mode, error_criterion, tol, max_iter)

    def __str__(self):
        return "Newton Cotes base class"

    @property
    @abstractmethod
    def recommended_n(self) -> int:
        """
        Return the recommended initial number of subintervals for ADAPTIVE
        integration.

        Returns
        -------
        int
            Recommended starting value for the number of subintervals used by
            the adaptive refinement process.

        Notes
        -----
        Methods that do not specify a recommendation default to n = 1.
        """

    @property
    @abstractmethod
    def recommended_step(self) -> int:
        """
        Return the recommended increment in the number of subintervals for
        ADAPTIVE integration.

        Returns
        -------
        int
            Step used to increase the number of subintervals between successive
            adaptive iterations.

        Notes
        -----
        Methods that do not define a specific step default to 1.
        """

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
            raise ValueError("n must be >= 1")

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
        points : List[float]
            List of n + 1 equally spaced points spanning [a, b].
        """
        h = (b - a) / n
        points = [a + i * h for i in range(n + 1)]
        return h, points

    def integrate(
        self, f: Callable[[float], float], a: float, b: float, n: int | None = None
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
        List[IntegrationResult]
            A list of results.
        """
        if self.mode == IntegrationMode.SIMPLE:
            value = self._compute_simple(f, a, b)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(
                    prev=None, current=value, context={"a": a, "b": b, "n": 1}
                )
            else:
                error = None

            return [IntegrationResult(1, value, error)]

        elif self.mode == IntegrationMode.FIXED_N:
            self._validate_n(n)
            value = self._compute_composite(f, a, b, n)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(
                    prev=None, current=value, context={"a": a, "b": b, "n": n}
                )
            else:
                error = None

            return [IntegrationResult(n, value, error)]

        elif self.mode == IntegrationMode.ADAPTIVE:
            return self._adaptive_integrate(f, a, b)

    @abstractmethod
    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:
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

        Returns
        -------
        float
            Approximation of the integral.
        """

    @abstractmethod
    def _compute_composite(self, f: Callable[[float], float], a: float, b: float, n: int) -> float:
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
        n : int
            Number of subintervals.

        Returns
        -------
        float
            Approximation of the integral.
        """

    def _adaptive_integrate(
        self, f: Callable[[float], float], a: float, b: float
    ) -> list[IntegrationResult]:
        """
        Iteratively compute composite approximations until convergence or the
        maximum number of iterations is reached.

        The number of subintervals `n` is increased at each iteration according
        to the method's recommended step size.

        Parameters
        ----------
        f : Callable
            Function to integrate.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.

        Returns
        -------
        List[IntegrationResult]
            Sequence of approximations generated during the adaptive refinement
            process.
        """
        results = []

        n = self.recommended_n
        step = self.recommended_step

        prev_value = None

        for _ in range(self.max_iter + 1):
            value = self._compute_composite(f, a, b, n)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(
                    prev=prev_value, current=value, context={"a": a, "b": b, "n": n}
                )
            else:
                error = None

            results.append(IntegrationResult(n=n, value=value, error=error))

            if error is not None and error < self.tol:
                break

            prev_value = value
            n += step

        return results
