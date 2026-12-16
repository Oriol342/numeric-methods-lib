from abc import abstractmethod
from collections.abc import Callable

import numpy as np

from error import (
    InterpolationErrorCriterion,
    MaxInterpolationError,
    MeanSquaredInterpolationError,
    TheoreticalInterpolationError,
)
from interpolation import InterpolationMethod, InterpolationResult


class PolynomialInterpolation(InterpolationMethod):
    """
    Base class for Polynomial interpolation.

    Provides shared functionality for polynomial interpolators.
    """

    def __init__(self, error_criterion: InterpolationErrorCriterion | None = None):
        self.error_criterion = error_criterion

    @staticmethod
    def _prepare_nodes(
        x_nodes: list[float] | np.ndarray, *values: list[float] | np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """
        Converts the nodes and their values to float arrays and validates them.

        Parameters
        ----------
        x_nodes : list | np.ndarray
            Independent variable nodes.
        *values : list | np.ndarray
            Arrays that must have one entry per node (values, derivatives...).

        Returns
        -------
        tuple[np.ndarray, ...]
            `x_nodes` followed by each of `values`, as 1-D float arrays.

        Raises
        ------
        ValueError
            If the arrays have different lengths, there are no nodes, or two
            nodes coincide.
        """
        x = np.asarray(x_nodes, dtype=float).ravel()
        arrays = [np.asarray(v, dtype=float).ravel() for v in values]

        if x.size == 0:
            raise ValueError("At least one node is needed.")
        if any(v.size != x.size for v in arrays):
            raise ValueError("All node vectors must have the same length.")
        if np.unique(x).size != x.size:
            raise ValueError("The interpolation nodes must be distinct.")

        return (x, *arrays)

    def _compute_error(
        self, x_points: float | np.ndarray, interpolator: Callable
    ) -> float | Callable | None:
        """
        Computes the error according to the established `error_criterion`.

        Parameters
        ----------
        x_points : float | np.ndarray
            Independent variable nodes.
        interpolator : Callable
            The interpolator function.

        Returns
        -------
        float | callable | None
            Returns float if the `error_criterion` is `MaxInterpolationError`
            or `MeanSquaredInterpolationError`. Returns the error function if
            `error_criterion` is `TheoreticalInterpolationError`.
            Returns `None` if there is no error criterion.
        """

        if self.error_criterion is None:
            return None

        else:
            if isinstance(self.error_criterion, TheoreticalInterpolationError):
                return self.error_criterion.compute(x_points=x_points)

            elif isinstance(
                self.error_criterion, (MaxInterpolationError, MeanSquaredInterpolationError)
            ):
                return self.error_criterion.compute(
                    interpolator=interpolator, a=np.min(x_points), b=np.max(x_points)
                )

            else:
                raise ValueError(
                    "The allowed error criterions for interpolation are only MaxInterpolationError, MeanSquaredInterpolationError and TheoreticalInterpolationError. If no error criterion is wanted, use None. "
                )

    def _build_polynomial_string(
        self, coefficients: list[float], var: str = "x", high_to_low: bool = True
    ) -> str:
        """
        Builds the polynomial's string.

        Parameters
        ----------
        coefficients : list[float]
            List containing the polynomial's coefficients.
        var : str, default = "x"
            String containing the variable wanted.
        high_to_low : bool, default = True
            Boolean that states if the coefficients are ordered from highest order
            to lowest. If `False` the coefficients are expected to be in lowest
            to highest order.

        Returns
        -------
        str
            The polynomial in string format.
        """
        n = len(coefficients)

        if n == 0:
            return "0"

        coeffs = coefficients if high_to_low else coefficients[::-1]
        terms = []

        for i in range(n):
            deg = n - 1 - i
            coeff = coeffs[i]

            if coeff == 0 and n > 1:
                continue

            if deg == 0:
                terms.append(f"{coeff}")
            elif deg == 1:
                terms.append(f"{coeff} * {var}")
            else:
                terms.append(f"{coeff} * {var}^{deg}")

        polynomial_str = " + ".join(terms).replace("+ -", "- ")

        return polynomial_str

    @abstractmethod
    def fit(
        self, x_nodes: list[float] | np.ndarray, y_nodes: list[float] | np.ndarray
    ) -> InterpolationResult:
        """
        Main interpolation entry point.

        Generates the interpolator of the x and y nodes.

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
