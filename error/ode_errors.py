from collections.abc import Callable

import numpy as np

from .base import IterativeErrorCriterion


class GlobalErrorToKnownSolution(IterativeErrorCriterion):
    """
    Error criterion based on the absolute difference between the current
    approximation and the known solution.

    Parameters
    ----------
    exact_solution : Callable
        Known solution to compare the approximation against.

    Attributes
    ----------
    exact_solution : Callable
        Known solution to compare the approximation against.
    """

    def __init__(self, exact_solution: Callable[[float | np.ndarray], float | np.ndarray]):
        self.exact_solution = exact_solution

    def compute(
        self, *, prev: float | None = None, current: float | None = None, context: dict
    ) -> float:
        """
        Computes the norm between the known solution and the computed one.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects a time values array and a computed value array.

        Returns
        -------
        float
            The norm between the known solution and the computed one.
        """
        try:
            t_array = context["t_array"]
            y_computed = context["y_computed"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        y_exact = self.exact_solution(t_array[-1])
        return np.linalg.norm(y_computed[-1] - y_exact)


class EmbeddedError(IterativeErrorCriterion):
    """
    Error criterion based on comparison between two methods.
    """

    def compute(
        self,
        *,
        prev: float | np.ndarray | None = None,
        current: float | np.ndarray | None = None,
        context: dict | None = None,
    ) -> float | None:
        """
        Computes the norm between two `y` values of different methods.

        Parameters
        ----------
        prev : float, optional
            Previous approximation of the solution.
        current : float, optional
            Current approximation of the solution.
        context : dict, optional
            Not used in this criterion.

        Returns
        -------
        float | None
            The difference between the computed `y` value of different methods.
            Returns `None` if `prev` or `current` is unavailable.
        """
        if prev is None or current is None:
            return None
        return np.linalg.norm(prev - current)


class RichardsonExtrapolationError(IterativeErrorCriterion):
    """
    Richardson extrapolation: estimates the global error of a fixed-step
    solution by comparing it with the solution computed with half the step.

    For a method of order p, the error of the solution with step h is

        2^p * |y_h - y_(h/2)| / (2^p - 1).

    The solvers compute the solution with step h/2 automatically when this
    criterion is selected.
    """

    def compute(
        self,
        *,
        prev: float | np.ndarray | None = None,
        current: float | np.ndarray | None = None,
        context: dict | None = None,
    ) -> float | None:
        """
        Estimates the error of the solution with step `h`.

        Parameters
        ----------
        prev : float | np.ndarray, optional
            Solution with step `h` at some time t.
        current : float | np.ndarray, optional
            Solution with step `h/2` at the same time t.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects the order of convergence of the method.

        Returns
        -------
        float
            Estimated error of `prev`. Returns `None` if `prev` or `current`
            is unavailable.
        """
        if prev is None or current is None:
            return None

        try:
            p = context["p"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        if p < 1:
            raise ValueError("Richardson extrapolation needs the order `p` of the method (p >= 1).")

        return 2**p * np.linalg.norm(np.asarray(prev) - np.asarray(current)) / (2**p - 1)
