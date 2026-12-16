import numpy as np

from error import InterpolationErrorCriterion
from interpolation import InterpolationResult
from interpolation.polynomial import PolynomialInterpolation


class NewtonInterpolation(PolynomialInterpolation):
    """
    Newton's Polynomial Interpolation using Divided Differences.
    """

    def __init__(self, error_criterion: InterpolationErrorCriterion | None = None):
        super().__init__(error_criterion)

    def __str__(self):
        return "Newton"

    def fit(
        self, x_nodes: list[float] | np.ndarray, y_nodes: list[float] | np.ndarray
    ) -> InterpolationResult:
        """
        Generates the Newton's interpolator of the x and y nodes using the Divided
        Differences.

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

        """
        x_nodes, y_nodes = self._prepare_nodes(x_nodes, y_nodes)
        n = len(x_nodes)

        coef = np.zeros([n, n])
        coef[:, 0] = y_nodes

        for j in range(1, n):
            for i in range(n - j):
                coef[i, j] = (coef[i + 1, j - 1] - coef[i, j - 1]) / (x_nodes[i + j] - x_nodes[i])

        newton_coefs = coef[0, :].tolist()

        terms = []
        for i in range(n):
            c = newton_coefs[i]
            if c == 0:
                continue

            factors = []
            for j in range(i):
                factors.append(f"(x - {x_nodes[j]})")

            product_str = " * ".join(factors)

            if i == 0:
                terms.append(f"{c}")
            else:
                terms.append(f"{c} * {product_str}")

        expr = " + ".join(terms).replace("+ -", "- ")

        def evaluate(t: float | np.ndarray) -> float | np.ndarray:
            t = np.asarray(t, dtype=float)
            res = np.full_like(t, newton_coefs[-1])
            for i in range(n - 2, -1, -1):
                res = newton_coefs[i] + (t - x_nodes[i]) * res
            return res[()]

        error = self._compute_error(x_nodes, evaluate)

        return InterpolationResult(
            evaluate=evaluate,
            expression=expr,
            coefficients=newton_coefs,
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            error=error,
        )
