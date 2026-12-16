from .base import IterativeErrorCriterion


class AbsoluteErrorToKnownValue(IterativeErrorCriterion):
    """
    Error criterion based on the absolute difference between the current
    approximation and a known reference value of the integral.

    Parameters
    ----------
    true_value : float
        Known value to compare the approximation against.

    Attributes
    ----------
    true_value : float
        Known value to compare the approximation against.
    """

    def __init__(self, true_value: float):
        self.true_value = true_value

    def compute(
        self, *, prev: float | None, current: float | None, context: dict | None = None
    ) -> float | None:
        """
        Compute the absolute error with respect to the known value of the
        integral.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float
            Current approximation of the integral.
        context : dict, optional
            Not used in this criterion.

        Returns
        -------
        float | None
            Absolute error with respect to the known value of the integral.
            Returns None if `current` is not available.
        """
        if current is None:
            return None
        return abs(current - self.true_value)


class AbsoluteDifferenceError(IterativeErrorCriterion):
    """
    Error criterion based on the absolute difference between two consecutive
    approximations of the integral.
    """

    def compute(
        self, *, prev: float | None, current: float | None, context: dict | None = None
    ) -> float | None:
        """
        Absolute difference between the previous and current approximation.

        Parameters
        ----------
        prev : float, optional
            Previous value of the approximation.
        current : float
            Current value of the approximation.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Contains integration bounds, n value, method name and function.

        Returns
        -------
        float or None
            Absolute difference between the previous and current
            approximation. Returns None if `prev` or `current` are not
            available.
        """
        if prev is None or current is None:
            return None
        return abs(current - prev)


class RelativeDifferenceError(IterativeErrorCriterion):
    """
    Error criterion based on the relative difference between two consecutive
    approximations of the integral.
    """

    def compute(
        self, *, prev: float | None, current: float | None, context: dict | None = None
    ) -> float | None:
        """
        Computes the relative error between the previous and current approximation.

        Parameters
        ----------
        prev : float
            Previous value of the approximation.
        current : float
            Current value of the approximation.
        context : dict, optional
            Dictionary that contains additional information that may be needed
            for some error methods.
            Contains integration bounds, n value, method name and function.

        Returns
        -------
        float or None
            Relative error defined as
            |current - prev| / |current|.
            Returns None if `prev` or `current` are not available.
        """
        if prev is None or current is None:
            return None

        return abs(current - prev) / max(abs(current), 1e-12)
