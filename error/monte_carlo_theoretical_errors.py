from abc import abstractmethod

import numpy as np

from .base import IterativeErrorCriterion


class TheoreticalErrorMC(IterativeErrorCriterion):
    """
    Error criterion based on the theoretical error formula of the Monte Carlo
    method.

    Each Monte Carlo method implements its theoretical error.
    """

    @abstractmethod
    def compute(
        self, *, prev: float | None = None, current: float | None = None, context: dict
    ) -> float:
        """
        Computes the theoretical error estimate.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects integration bounds, n value and generated points variance.

        Returns
        -------
        float
            Theoretical error estimate.
        """


class SampleMeanTheoreticalError(TheoreticalErrorMC):
    """
    Sample Mean method's theoretical error.
    """

    def compute(
        self, *, prev: float | None = None, current: float | None = None, context: dict
    ) -> float:
        """
        Computes the theoretical error estimate.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects integration bounds, n value and generated points variance.

        Returns
        -------
        float
            Theoretical error estimate.
        """
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
            s = context["s"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return (b - a) * (s / np.sqrt(n))


class HitOrMissTheoreticalError(TheoreticalErrorMC):
    """
    Hit-or-Miss method's theoretical error.
    """

    def compute(
        self, *, prev: float | None = None, current: float | None = None, context: dict
    ) -> float:
        """
        Computes the theoretical error estimate.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects integration bounds, n value, generated points variance, hits
            ratio and height of the method's rectangle.

        Returns
        -------
        float
            Theoretical error estimate.
        """
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            a = context["a"]
            b = context["b"]
            n = context["n"]
            var = context["var"]
            height = context["height"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        # Each sample is +1, -1 or 0, with sample variance `var`; the estimate
        # is (b - a) * height times their mean.
        return (b - a) * height * np.sqrt(var / n)


class ImportanceSamplingTheoreticalError(TheoreticalErrorMC):
    """
    Importance Sampling method's theoretical error.
    """

    def compute(
        self, *, prev: float | None = None, current: float | None = None, context: dict
    ) -> float:
        """
        Computes the theoretical error estimate.

        Parameters
        ----------
        prev : float, optional
            Not used in this criterion.
        current : float, optional
            Not used in this criterion.
        context : dict
            Dictionary that contains additional information that may be needed
            for some error methods.
            Expects n value and generated points variance.

        Returns
        -------
        float
            Theoretical error estimate.
        """
        if context is None:
            raise ValueError("context dictionary is required for theoretical error computation.")

        try:
            n = context["n"]
            s = context["s"]
        except KeyError as e:
            raise ValueError(f"Missing key in context: {e}") from e

        return s / np.sqrt(n)
