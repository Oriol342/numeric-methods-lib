from abc import abstractmethod
from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMethod, IntegrationMode, IntegrationResult


class GaussianMethod(IntegrationMethod):
    """
    Base class for Gaussian integration methods.

    Provides shared functionality for Gaussian formulas, including interval
    partitioning and polinomial calculation.
    """

    def __init__(
        self,
        degree: int,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 10000,
    ):
        super().__init__(mode, error_criterion, tol, max_iter)

        self.degree = degree
        self.nodes, self.weights = self._compute_weights_and_nodes()

    def __str__(self):
        return "Gaussian base class"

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

            return [IntegrationResult(n=n, value=value, error=error)]

        elif self.mode == IntegrationMode.ADAPTIVE:
            return self._adaptive_integrate(f, a, b)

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

        nodes = ((b - a) / 2) * self.nodes + ((a + b) / 2)
        weights = ((b - a) / 2) * self.weights

        return np.sum([w * f(x_i) for w, x_i in zip(weights, nodes, strict=True)])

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
        x = self._partition(a, b, n)[1]

        return np.sum([self._compute_simple(f, x[i], x[i + 1]) for i in range(n)])

    def _adaptive_integrate(
        self, f: Callable[[float], float], a: float, b: float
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

        Returns
        -------
        List[IntegrationResult]
            Sequence of approximations generated during the adaptive refinement
            process.
        """
        n = 1
        prev_value = None
        results = []

        for _ in range(self.max_iter + 1):
            value = self._compute_composite(f, a, b, n)

            if self.error_criterion is not None:
                error = self.error_criterion.compute(
                    prev=prev_value, current=value, context={"a": a, "b": b, "n": n}
                )
            else:
                error = None

            results.append(IntegrationResult(n, value, error))

            if error is not None and error < self.tol:
                break

            prev_value = value
            n += 1

        return results

    def _compute_weights_and_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates the weights and nodes for the gaussian integration method.
        It uses the Golub-Welsch algorithm to generate the weigths and nodes.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The nodes and the weights needed for the integration method.
        """

        alpha, beta, mu_0 = self._get_diagonal_coeficients()

        J = np.diag(alpha) + np.diag(beta, k=1) + np.diag(beta, k=-1)
        nodes, vectors = np.linalg.eigh(J)

        weights = np.array(mu_0 * (vectors[0, :] ** 2))

        return nodes, weights

    @abstractmethod
    def _get_diagonal_coeficients(self) -> tuple:
        """


        This method must be implemented by subclasses to provide the specific
        coefficients alpha_i, beta_i of the three-term recurrence relation
        for the orthogonal polynomial family associated with the quadrature.
        These coefficients define the tridiagonal Jacobi matrix whose eigenvalues
        are the quadrature nodes.

        Returns
        -------
        alpha : np.ndarray
            Diagonal elements of the Jacobi matrix (size `degree`).
        beta : np.ndarray
            Sub-diagonal and super-diagonal elements (size `degree - 1`).
        mu_0 : float
            The integral of the weight function over the canonical interval,
            used to normalize the weights.
        """
