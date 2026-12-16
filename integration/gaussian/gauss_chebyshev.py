from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.gaussian import GaussianMethod


class GaussChebyshev(GaussianMethod):
    """
    Gauss-Chebyshev's Gaussian integration rule.

    Approximates the weighted integral

        integral over [a, b] of f(x) / sqrt((x - a) * (b - x)) dx,

    which on [-1, 1] is the classical integral of f(x) / sqrt(1 - x^2).
    Only IntegrationMode.SIMPLE is supported: the weight function does not
    split into subintervals.
    """

    supports_composite = False

    def __init__(
        self,
        degree,
        mode=IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol=0.000001,
        max_iter=20,
    ):
        super().__init__(degree, mode, error_criterion, tol, max_iter)

    def __str__(self):
        return "Gauss-Chebyshev"

    def _get_diagonal_coefficients(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Computes the recurrence coefficients for the Jacobi matrix for the
        Gauss-Chebyshev method.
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
        alpha = np.zeros(self.degree)

        beta = np.full(self.degree - 1, 0.5)

        if self.degree > 1:
            beta[0] = np.sqrt(0.5)

        mu_0 = np.pi

        return alpha, beta, mu_0

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:
        # With x = (b - a)/2 * u + (a + b)/2 the factor (b - a)/2 of dx cancels
        # with the one in sqrt((x - a)(b - x)), so the weights are not rescaled.
        nodes = ((b - a) / 2) * self.nodes + ((a + b) / 2)
        return float(self.weights @ self._evaluate(f, nodes))
