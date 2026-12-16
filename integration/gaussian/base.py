from abc import abstractmethod
from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMethod, IntegrationMode, IntegrationResult


class GaussianMethod(IntegrationMethod):
    """
    Base class for Gaussian integration methods.

    Provides shared functionality for Gaussian formulas, including interval
    partitioning and the computation of nodes and weights.

    Attributes
    ----------
    supports_composite : bool
        Whether the rule can be applied on subintervals (FIXED_N and ADAPTIVE
        modes). Rules with a non-constant weight function cannot: the weight of
        each subinterval differs from the weight of the whole interval.
    """

    supports_composite: bool = True

    def __init__(
        self,
        degree: int,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 20,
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
        if self.mode != IntegrationMode.SIMPLE and not self.supports_composite:
            raise ValueError(
                f"{self} only supports IntegrationMode.SIMPLE: its weight function "
                "does not split into subintervals. Increase `degree` for more accuracy."
            )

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

        return float(weights @ self._evaluate(f, nodes))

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
        # All the nodes of the n subintervals at once: row i holds the nodes of
        # [x_i, x_{i+1}], mapped from [-1, 1].
        x = np.linspace(a, b, n + 1)
        half = (x[1:] - x[:-1])[:, np.newaxis] / 2
        mid = (x[1:] + x[:-1])[:, np.newaxis] / 2
        nodes = mid + half * self.nodes

        return float(np.sum(half * self.weights * self._evaluate(f, nodes)))

    def _adaptive_integrate(
        self, f: Callable[[float], float], a: float, b: float
    ) -> list[IntegrationResult]:
        """
        Doubles the number of subintervals, starting at 1, until the error
        criterion is met. See `IntegrationMethod._refine`.
        """
        return self._refine(
            lambda n: (self._compute_composite(f, a, b, n), {"a": a, "b": b, "n": n}), 1
        )

    def _compute_weights_and_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates the weights and nodes for the gaussian integration method.
        It uses the Golub-Welsch algorithm to generate the weights and nodes.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The nodes and the weights needed for the integration method.
        """

        alpha, beta, mu_0 = self._get_diagonal_coefficients()

        J = np.diag(alpha) + np.diag(beta, k=1) + np.diag(beta, k=-1)
        nodes, vectors = np.linalg.eigh(J)

        weights = np.array(mu_0 * (vectors[0, :] ** 2))

        return nodes, weights

    @abstractmethod
    def _get_diagonal_coefficients(self) -> tuple:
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
