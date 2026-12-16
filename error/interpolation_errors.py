import math
from collections.abc import Callable

import numpy as np

from .base import InterpolationErrorCriterion


class MaxInterpolationError(InterpolationErrorCriterion):
    """
    Error criterion based on the maximum difference between the real `y` value
    and the interpolator function `y` value in a given interval.

    Attributes
    ----------
    f : Callable
        The real function f(x).
    """

    def __init__(self, true_function: Callable):
        self.f = true_function

    def compute(self, *, interpolator: Callable, a: float, b: float, n_points: int = 1000) -> float:
        """
        Compute the error based on the maximum difference between the real `y`
        value and the interpolator function `y` value in a given interval.

        Parameters
        ----------
        interpolator : callable
            The interpolated function.
        a : float
            The lower bound of the interval where the error will be checked.
        b : float
            The upper bound of the interval where the error will be checked.
        n_points : int, default = 1000
            Number of points to check in the interval.

        Returns
        -------
        float
            Estimated error.
        """
        x_test = np.linspace(a, b, n_points)
        y_true = np.array([self.f(x) for x in x_test])
        y_pred = np.asarray(interpolator(x_test), dtype=float)

        return float(np.max(np.abs(y_true - y_pred)))


class MeanSquaredInterpolationError(InterpolationErrorCriterion):
    """
    Error criterion based on the mean squared error between the real `y` value
    and the interpolator function `y` value in a given interval.

    Attributes
    ----------
    f : Callable
        The real function f(x).
    """

    def __init__(self, true_function: Callable):
        self.f = true_function

    def compute(self, *, interpolator: Callable, a: float, b: float, n_points: int = 1000) -> float:
        """
        Compute the error based on the mean squared error between the real `y`
        value and the interpolator function `y` value in a given interval.

        Parameters
        ----------
        interpolator : callable
            The interpolated function.
        a : float
            The lower bound of the interval where the error will be checked.
        b : float
            The upper bound of the interval where the error will be checked.
        n_points : int, default = 1000
            Number of points to check in the interval.

        Returns
        -------
        float
            Estimated error.
        """
        x_test = np.linspace(a, b, n_points)
        y_true = np.array([self.f(x) for x in x_test])
        y_pred = np.asarray(interpolator(x_test), dtype=float)

        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class TheoreticalInterpolationError(InterpolationErrorCriterion):
    """
    Error criterion based on the theoretical error for interpolation.

    Attributes
    ----------
    bound : float
        Upper bound of the n-th derivative of the true function.
    """

    def __init__(self, bound: float):
        self.bound = bound

    def compute(self, *, x_points: list | np.ndarray) -> Callable:
        """
        Compute the theoretical error.

        Parameters
        ----------
        x_points : list | np.ndarray
            X vector of the interpolation.

        Returns
        -------
        callable
            Function that gives the error of a given `t` point.
        """

        def error(t: float) -> float:
            n = len(x_points)

            err = self.bound / math.factorial(n)
            for i in range(n):
                err *= t - x_points[i]

            return err

        return error
