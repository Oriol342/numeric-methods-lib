from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode, IntegrationResult
from integration.gaussian import GaussianMethod


class GaussHermite(GaussianMethod):
    """
    Gauss-Hermite's Gaussian integration rule.

    Approximates the weighted integral over the whole real line

        integral over (-inf, inf) of f(x) * exp(-x^2) dx.

    Only IntegrationMode.SIMPLE is supported, and the integration bounds are
    always (-inf, inf).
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
        return "Gauss-Hermite"

    def _get_diagonal_coefficients(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Computes the recurrence coefficients for the Jacobi matrix for the
        Gauss-Hermite method.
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

        i = np.arange(1, self.degree)
        beta = np.sqrt(i / 2.0)

        mu_0 = np.sqrt(np.pi)

        return alpha, beta, mu_0

    def integrate(
        self,
        f: Callable[[float], float],
        a: float = -np.inf,
        b: float = np.inf,
        n: int | None = None,
    ) -> list[IntegrationResult]:
        """
        Approximates the integral of f(x) * exp(-x^2) over the real line.

        Parameters
        ----------
        f : Callable
            Function multiplied by the weight exp(-x^2).
        a, b : float, default = -inf, inf
            Kept for a uniform interface; they must be -inf and inf.
        n : int, optional
            Not used: only IntegrationMode.SIMPLE is supported.

        Returns
        -------
        list[IntegrationResult]
            A list with the single result.
        """
        if not (a == -np.inf and b == np.inf):
            raise ValueError(
                "Gauss-Hermite integrates f(x) * exp(-x^2) over the whole real line: "
                "`a` and `b` must be -inf and inf (the default)."
            )
        return super().integrate(f, a, b, n)

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:
        # The nodes and weights already refer to (-inf, inf): no change of variables.
        return float(self.weights @ self._evaluate(f, self.nodes))
