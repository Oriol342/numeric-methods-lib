import math
from abc import abstractmethod

import numpy as np

from .base import IterativeErrorCriterion


class TheoreticalErrorGauss(IterativeErrorCriterion):
    """
    Error criterion based on the theoretical error formula of the Gaussian
    methods and a user-defined theoretical error bound.

    Each Gaussian method implements its theoretical error.

    Parameters
    ----------
    degree : int
        Degree of the method.

    bound : float
        Upper error bound.

    Attributes
    ----------
    degree : int
        Degree of the method.

    bound : float
        Upper error bound.
    """

    def __init__(self, degree: int, bound: float):
        self.bound = bound
        self.degree = degree

    @abstractmethod
    def compute(
        self,
        *,
        prev: float | None = None,
        current: float | None = None,
        context: dict | None = None,
    ) -> float:
        """
        Computes the theoretical error estimate.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.

        Returns
        -------
        float
            Theoretical error estimate.
        """


class GaussLegendreTheoreticalError(TheoreticalErrorGauss):
    """
    Gauss-Legendre method's theoretical error.

    Parameters
    ----------
    degree : int
        Degree of the Gauss-Legendre method.

    bound : float
        Upper error bound.

    Attributes
    ----------
    degree : int
        Degree of the Gauss-Legendre method.

    bound : float
        Upper error bound.
    """

    def __init__(self, degree: int, bound: float):
        super().__init__(degree, bound)

    def compute(
        self,
        *,
        prev: float | None = None,
        current: float | None = None,
        context: dict | None = None,
    ):
        n = self.degree

        try:
            a = context["a"]
            b = context["b"]
            n_subintervals = context["n"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        error = (
            2 ** (2 * n + 1)
            * (math.factorial(n)) ** 4
            * self.bound
            / ((2 * n + 1) * (math.factorial(2 * n)) ** 3)
        )
        # Each of the m subintervals of width h = (b - a) / m contributes
        # (h / 2)^(2n + 1) * error, so the composite bound is m times that.
        h = (b - a) / n_subintervals
        return n_subintervals * (h / 2) ** (2 * n + 1) * error


class GaussHermiteTheoreticalError(TheoreticalErrorGauss):
    """
    Gauss-Hermite method's theoretical error.

    Parameters
    ----------
    degree : int
        Degree of the Gauss-Hermite method.

    bound : float
        Upper error bound.

    Attributes
    ----------
    degree : int
        Degree of the Gauss-Hermite method.

    bound : float
        Upper error bound.
    """

    def __init__(self, degree: int, bound: float):
        super().__init__(degree, bound)

    def compute(
        self,
        *,
        prev: float | None = None,
        current: float | None = None,
        context: dict | None = None,
    ):
        n = self.degree

        # Gauss-Hermite works on the whole real line: no interval to rescale.
        return math.factorial(n) * np.sqrt(np.pi) * self.bound / (2**n * math.factorial(2 * n))


class GaussChebyshevTheoreticalError(TheoreticalErrorGauss):
    """
    Gauss-Chebyshev method's theoretical error.

    Parameters
    ----------
    degree : int
        Degree of the Gauss-Chebyshev method.

    bound : float
        Upper error bound.

    Attributes
    ----------
    degree : int
        Degree of the Gauss-Chebyshev method.

    bound : float
        Upper error bound.
    """

    def __init__(self, degree: int, bound: float):
        super().__init__(degree, bound)

    def compute(
        self,
        *,
        prev: float | None = None,
        current: float | None = None,
        context: dict | None = None,
    ):
        n = self.degree

        try:
            a = context["a"]
            b = context["b"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        # On [-1, 1]: pi * M / (2^(2n - 1) (2n)!). Mapping [a, b] onto [-1, 1]
        # scales the 2n-th derivative by ((b - a) / 2)^(2n); the weight's
        # Jacobian cancels, so there is no extra factor.
        error = np.pi * self.bound / (2 ** (2 * n - 1) * math.factorial(2 * n))
        return ((b - a) / 2) ** (2 * n) * error
