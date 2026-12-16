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
    Error criterion based on comparison between a step of length `h` and two
    steps of length `h/2`.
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
            Result of the step of length `h`.
        current : float, optimal
            Result of the two steps of length `h/2`.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects the order of convergence of the method.

        Returns
        -------
        float
            The difference between the results of the two types of steps.
            Returns `None` if `prev` or `current` is unavailable.
        """
        if prev is None or current is None:
            return None

        try:
            p = context["p"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        factor = 2**p - 1
        error_vector = (current - prev) / factor
        return np.linalg.norm(error_vector)
