from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

from error import IterativeErrorCriterion


@dataclass(frozen=True)
class IntegrationResult:
    """
    Dataclass containing the results of an integration method.

    Parameters
    ----------
    n : int
        Number of partitions of the integration interval used.
    value : float
        Value of the approximation.
    error : float, optional
        Error of the approximation. Default is None.

    """

    n: int
    value: float
    error: float | None = None


class IntegrationMode(IntEnum):
    """
    IntEnum class defining integration modes.

    Attributes
    ----------
    SIMPLE : int
        Considers the interval as a whole.
    FIXED_N : int
        Divides the interval into N subintervals.
    ADAPTIVE : int
        Iterates with different N until convergence.
    """

    SIMPLE = 1
    FIXED_N = 2
    ADAPTIVE = 3


class IntegrationMethod(ABC):
    """
    Abstract base class for all integration methods.

    Attributes
    ----------
    mode : IntegrationMode, default = IntegrationMode.SIMPLE
        The mode used to calculate the integral.
    error_criterion : IterativeErrorCriterion, optional
        The error criterion method used to estimate the approximation error
        and convergence.
    tol : float, optional, default = 1e-6
        Tolerance threshold for convergence in adaptive modes.
    max_iter : int, default = 1000
        Maximum number of iterations allowed in adaptive loops to avoid infinite runs.
    """

    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 1000,
    ):
        self.mode = mode
        self.error_criterion = error_criterion
        self.tol = tol
        self.max_iter = max_iter

    @abstractmethod
    def integrate(
        self, f: Callable[[float], float], a: float, b: float, n: int | None = None
    ) -> list[IntegrationResult]:
        """
        Main integration entry point.

        Computes an approximation of the definite integral of `f` over the
        interval [a, b] according to the selected integration mode.

        Parameters
        ----------
        f : Callable
            Function whose integral is approximated.
        a : float
            Lower bound of the integration interval.
        b : float
            Upper bound of the integration interval.
        n : int, optional
            Number of subintervals used in `FIXED_N` mode.

        Returns
        -------
        list[IntegrationResult]
            A list of results.
        """
