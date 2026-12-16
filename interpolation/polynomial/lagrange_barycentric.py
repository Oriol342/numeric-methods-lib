import numpy as np

from error import InterpolationErrorCriterion
from interpolation import InterpolationResult
from interpolation.polynomial import PolynomialInterpolation


class LagrangeBarycentricInterpolation(PolynomialInterpolation):
    """
    Lagrange interpolation using the Barycentric formula.
    """

    def __init__(self, error_criterion: InterpolationErrorCriterion | None = None):
        super().__init__(error_criterion)

    def __str__(self):
        return "Lagrange Barycentric"

    def fit(
        self, x_nodes: list[float] | np.ndarray, y_nodes: list[float] | np.ndarray
    ) -> InterpolationResult:
        """
        Barycentric Lagrange interpolation.

        Efficient and numerically stable version of Lagrange interpolation.
        Computes barycentric weights in O(n^2) during fit, allowing fast
        O(n) evaluations afterwards.

        Parameters
        ----------
        x_nodes : list | np.ndarray
            Independent variable nodes.
        y_nodes : list | np.ndarray
            Dependent variable nodes.

        Returns
        -------
        InterpolationResult
            The result of the interpolation.

        Note
        ----
        Due to the nature of the Barycentric formula, a string expression
        cannot be provided, nor the coefficients.
        In the coefficients slot there will be the computed weights of the
        Barycentric formula.
        """
        if len(x_nodes) != len(y_nodes):
            raise ValueError("X and Y vectors have to be of the same length.")

        n = len(x_nodes)

        weights = np.zeros(n)

        for i in range(n):
            wi = 1.0
            for j in range(n):
                if i != j:
                    wi /= x_nodes[i] - x_nodes[j]

            weights[i] = wi

        def evaluate(t: float) -> float:
            if t in x_nodes:
                return y_nodes[x_nodes.index(t)]

            numerator = 0.0
            denominator = 0.0

            for i in range(n):
                term = weights[i] / (t - x_nodes[i])
                numerator += term * y_nodes[i]
                denominator += term

            return numerator / denominator

        error = self._compute_error(x_nodes, evaluate)

        return InterpolationResult(
            evaluate=evaluate,
            expression="Cannot generate string expression using the Barycentric rational formula.",
            coefficients=weights.tolist(),
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            error=error,
        )
