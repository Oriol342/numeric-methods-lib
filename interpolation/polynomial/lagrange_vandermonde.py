import numpy as np

from error import InterpolationErrorCriterion
from interpolation import InterpolationResult
from interpolation.polynomial import PolynomialInterpolation


class LagrangeVandermondeInterpolation(PolynomialInterpolation):
    """
    Lagrange interpolation solving the Vandermonde system via Gaussian elimination.
    """

    def __init__(self, error_criterion: InterpolationErrorCriterion | None = None):
        super().__init__(error_criterion)

    def __str__(self):
        return "Lagrange (via Vandermonde)"

    def fit(
        self, x_nodes: list[float] | np.ndarray, y_nodes: list[float] | np.ndarray
    ) -> InterpolationResult:
        """
        Generates the interpolator of the x and y nodes using the Vandermonde
        system, solved via Gaussian elimination (LU decomposition), to get the
        Lagrange interpolation polynomial coefficients.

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

        V = np.vander(x_nodes, N=n)

        coefficients = np.linalg.solve(V, y_nodes).tolist()

        expr = self._build_polynomial_string(coefficients, high_to_low=True)

        def evaluate(t: float | np.ndarray) -> float | np.ndarray:  # Horner's scheme
            t = np.asarray(t, dtype=float)
            res = np.zeros_like(t)
            for c in coefficients:
                res = res * t + c
            return res[()]

        error = self._compute_error(x_nodes, evaluate)

        return InterpolationResult(
            evaluate=evaluate,
            expression=expr,
            coefficients=coefficients,
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            error=error,
        )
