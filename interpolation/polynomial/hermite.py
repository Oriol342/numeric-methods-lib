import numpy as np

from error import InterpolationErrorCriterion
from interpolation import InterpolationResult
from interpolation.polynomial import PolynomialInterpolation


class HermiteInterpolation(PolynomialInterpolation):
    """
    Hermite Polynomial Interpolation.
    Matches both the function values and its derivatives at the given nodes.
    """

    def __init__(self, error_criterion: InterpolationErrorCriterion | None = None):
        super().__init__(error_criterion)

    def __str__(self):
        return "Hermite"

    def fit(
        self,
        x_nodes: list[float] | np.ndarray,
        y_nodes: list[float] | np.ndarray,
        y_prime: list[float] | np.ndarray,
    ) -> InterpolationResult:
        """
        Generates the interpolator of the x and y nodes using the Hermite
        interpolation.

        Parameters
        ----------
        x_nodes : list | np.ndarray
            Independent variable nodes.
        y_nodes : list | np.ndarray
            Dependent variable nodes.
        y_prime : list | np.ndarray
            Dependent variable derivative on the given nodes.

        Returns
        -------
        InterpolationResult
            The result of the interpolation.
        """
        if len(x_nodes) != len(y_nodes):
            raise ValueError("X and Y vectors have to be of the same length.")

        if len(y_nodes) != len(y_prime):
            raise ValueError("Y vector of nodes and its derivative have to be of the same length.")
        n = len(x_nodes)

        z = np.zeros(2 * n)
        q = np.zeros((2 * n, 2 * n))

        for i in range(n):
            z[2 * i] = x_nodes[i]
            z[2 * i + 1] = x_nodes[i]
            q[2 * i, 0] = y_nodes[i]
            q[2 * i + 1, 0] = y_nodes[i]

        # q[i, j] holds the divided difference f[z_i, ..., z_{i+j}].
        # Repeated nodes (z_{2i} = z_{2i+1}) take the derivative instead.
        for i in range(n):
            q[2 * i, 1] = y_prime[i]
            if i < n - 1:
                q[2 * i + 1, 1] = (q[2 * i + 2, 0] - q[2 * i + 1, 0]) / (
                    z[2 * i + 2] - z[2 * i + 1]
                )

        for j in range(2, 2 * n):
            for i in range(2 * n - j):
                q[i, j] = (q[i + 1, j - 1] - q[i, j - 1]) / (z[i + j] - z[i])

        hermite_coefs = q[0, :].tolist()

        terms = []
        for i in range(2 * n):
            c = hermite_coefs[i]
            if c == 0:
                continue

            factors = []
            for j in range(i):
                factors.append(f"(x - {z[j]})")

            product_str = " * ".join(factors)

            if i == 0:
                terms.append(f"{c}")
            else:
                terms.append(f"{c} * {product_str}")

        expr = " + ".join(terms).replace("+ -", "- ")

        def evaluate(t: float) -> float:
            res = hermite_coefs[-1]
            for i in range(2 * n - 2, -1, -1):
                res = hermite_coefs[i] + (t - z[i]) * res
            return res

        error = self._compute_error(x_nodes, evaluate)

        return InterpolationResult(
            evaluate=evaluate,
            expression=expr,
            coefficients=hermite_coefs,
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            error=error,
        )
