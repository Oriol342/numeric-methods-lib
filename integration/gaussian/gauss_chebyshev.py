import numpy as np

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.gaussian import GaussianMethod


class GaussChebyshev(GaussianMethod):
    """
    Gauss-Chebyshev's Gaussian integration rule.

    Implements both the simple and composite versions of the Gauss-Chebyshev's
    rule for numerical integration.
    """

    def __init__(
        self,
        degree,
        mode=IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol=0.000001,
        max_iter=10000,
    ):
        super().__init__(degree, mode, error_criterion, tol, max_iter)

    def __str__(self):
        return "Gauss-Chebyshev"

    def _get_diagonal_coeficients(self) -> tuple[np.ndarray, np.ndarray, float]:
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
