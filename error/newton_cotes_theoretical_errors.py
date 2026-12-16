from abc import abstractmethod

from .base import IterativeErrorCriterion


class TheoreticalErrorNC(IterativeErrorCriterion):
    """
    Error criterion based on the theoretical error formula of the Newton Cotes
    method and a user-defined theoretical error bound.

    Each Newton Cotes method implements its theoretical error.

    Parameters
    ----------
    bound : float
        Upper error bound.

    Attributes
    ----------
    bound : float
        Upper error bound.
    """

    def __init__(self, bound: float):
        self.bound = bound

    @abstractmethod
    def compute(self, *, prev: float | None, current: float | None, context: dict) -> float:
        """
        Computes the theoretical error estimate using the provided
        error bound.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects integration bounds and n value.

        Returns
        -------
        float
            Theoretical error estimate.
        """


class TrapezoidalTheoreticalError(TheoreticalErrorNC):
    """
    Trapezoidal method's theoretical error.
    It needs an upper bound of the function's SECOND order derivative.

    Parameters
    ----------
    bound : float
        Upper error bound.

    Attributes
    ----------
    bound : float
        Upper error bound.
    """

    def __init__(self, bound: float):
        super().__init__(bound)

    def compute(self, *, prev: float | None, current: float | None, context: dict) -> float:
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return self.bound * (b - a) ** 3 / (12 * n**2)


class SimpsonTheoreticalError(TheoreticalErrorNC):
    """
    Simpson method's theoretical error.
    It needs an upper bound of the function's FOURTH order derivative.

    Parameters
    ----------
    bound : float
        Upper error bound.

    Attributes
    ----------
    bound : float
        Upper error bound.
    """

    def __init__(self, bound: float):
        super().__init__(bound)

    def compute(self, *, prev: float | None, current: float | None, context: dict) -> float:
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return self.bound * (b - a) ** 5 / (180 * n**4)


class ThreeEighthsTheoreticalError(TheoreticalErrorNC):
    """
    3/8 method's theoretical error.
    It needs an upper bound of the function's FOURTH order derivative.

    Parameters
    ----------
    bound : float
        Upper error bound.

    Attributes
    ----------
    bound : float
        Upper error bound.
    """

    def __init__(self, bound: float):
        super().__init__(bound)

    def compute(self, *, prev: float | None, current: float | None, context: dict) -> float:
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return self.bound * (b - a) ** 5 / (80 * n**4)


class BooleTheoreticalError(TheoreticalErrorNC):
    """
    Boole method's theoretical error.
    It needs an upper bound of the function's SIXTH order derivative.

    Parameters
    ----------
    bound : float
        Upper error bound.

    Attributes
    ----------
    bound : float
        Upper error bound.
    """

    def __init__(self, bound: float):
        super().__init__(bound)

    def compute(self, *, prev: float | None, current: float | None, context: dict) -> float:
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return self.bound * 8 * (b - a) ** 7 / (945 * n**6)
