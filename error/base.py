from abc import ABC, abstractmethod


class ErrorCriterion(ABC):  # noqa: B024 - marker base class shared by all criteria
    """
    Base class for all error criteria.
    """


class IterativeErrorCriterion(ErrorCriterion):
    """
    Abstract base class for error criteria used to assess the convergence or
    accuracy of iterative methods (integration or ODE solving).

    Subclasses implement specific strategies to compute an error estimate based
    on successive approximations or other available information.
    """

    @abstractmethod
    def compute(
        self, *, prev: float | None, current: float | None, context: dict | None = None
    ) -> float | None:
        """
        Compute the error according to the specific criterion.

        Parameters
        ----------
        prev : float, optional
            Previous approximation of the integral. May be unused in some
            criteria.
        current : float
            Current approximation of the integral.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Contains integration bounds, n value, method name and function.

        Returns
        -------
        float
            Estimated error according to the implemented criterion.
        """


class InterpolationErrorCriterion(ErrorCriterion):
    """
    Abstract base class for error criteria used to assess the accuracy of a
    interpolation.
    """

    def __init__(self):
        pass

    @abstractmethod
    def compute(self):
        pass
