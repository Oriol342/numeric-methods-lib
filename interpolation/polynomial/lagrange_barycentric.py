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
        x_nodes, y_nodes = self._prepare_nodes(x_nodes, y_nodes)
        n = len(x_nodes)

        weights = np.zeros(n)

        for i in range(n):
            wi = 1.0
            for j in range(n):
                if i != j:
                    wi /= x_nodes[i] - x_nodes[j]

            weights[i] = wi

        def evaluate(t: float | np.ndarray) -> float | np.ndarray:
            t = np.asarray(t, dtype=float)
            diff = t[..., np.newaxis] - x_nodes  # shape (*t.shape, n)
            on_node = diff == 0

            with np.errstate(divide="ignore", invalid="ignore"):
                terms = weights / diff
                result = (terms @ y_nodes) / terms.sum(axis=-1)

            # The formula is 0/0 exactly at a node: return the node value there.
            hit = on_node.any(axis=-1)
            result = np.where(hit, y_nodes[np.argmax(on_node, axis=-1)], result)
            return result[()]

        error = self._compute_error(x_nodes, evaluate)

        return InterpolationResult(
            evaluate=evaluate,
            expression="Cannot generate string expression using the Barycentric rational formula.",
            coefficients=weights.tolist(),
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            error=error,
        )
