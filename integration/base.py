import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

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
    max_iter : int, default = 20
        Maximum number of refinements in ADAPTIVE mode. Each refinement doubles
        the number of subintervals, so `n` grows as `n0 * 2**k`.
    """

    supports_composite: bool = True
    """Whether FIXED_N and ADAPTIVE modes make sense for this method."""

    simple_only_reason: str = ""
    """Why the method only supports SIMPLE mode, when `supports_composite` is False."""

    MAX_SUBINTERVALS = 2**22
    """Default hard limit on `n` in ADAPTIVE mode, whatever `max_iter` is."""

    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float | None = 1e-6,
        max_iter: int = 20,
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

    def _check_mode(self) -> None:
        """
        Raises `ValueError` if the selected mode is not supported.
        """
        if self.mode != IntegrationMode.SIMPLE and not self.supports_composite:
            raise ValueError(
                f"{self} only supports IntegrationMode.SIMPLE: {self.simple_only_reason}"
            )

    @staticmethod
    def _evaluate(f: Callable, x: np.ndarray) -> np.ndarray:
        """
        Evaluates `f` at every point of `x`.

        `f` is first called once with the whole array, which is much faster for
        NumPy-aware functions (`np.exp`, `lambda x: x**2`...). If `f` only
        accepts scalars (`math.exp`, an `if` on `x`...), it falls back to
        calling it point by point, so any function works.

        Parameters
        ----------
        f : Callable
            Function to evaluate.
        x : np.ndarray
            Points where `f` is evaluated.

        Returns
        -------
        np.ndarray
            Float array with the same shape as `x`.
        """
        x = np.asarray(x, dtype=float)
        try:
            y = np.asarray(f(x), dtype=float)
        except Exception:  # f does not accept arrays: evaluate point by point
            y = None

        if y is not None and y.shape == x.shape:
            return y
        if y is not None and y.ndim == 0:  # e.g. a constant function
            return np.full(x.shape, float(y))
        return np.array([f(x_i) for x_i in x.ravel()], dtype=float).reshape(x.shape)

    def _refine(
        self,
        compute: Callable[[int], tuple[float, dict]],
        n_start: int,
        n_max: int | None = None,
    ) -> list[IntegrationResult]:
        """
        Shared ADAPTIVE loop: doubles the number of subintervals until the
        error criterion falls below `tol`.

        Doubling (instead of adding one subinterval at a time) reaches a given
        `n` in `log2(n)` iterations, and the total work is at most twice the
        work of the last approximation.

        Parameters
        ----------
        compute : Callable
            Function that, given `n`, returns the composite approximation and
            the context dictionary expected by the error criterion.
        n_start : int
            Number of subintervals of the first approximation.
        n_max : int, optional
            Largest number of subintervals allowed. Default is
            `MAX_SUBINTERVALS`.

        Returns
        -------
        list[IntegrationResult]
            Sequence of approximations generated during the refinement.

        Raises
        ------
        ValueError
            If there is no error criterion to decide when to stop.

        Warns
        -----
        RuntimeWarning
            If `tol` is not reached within `max_iter` refinements or
            `n_max` subintervals.
        """
        if self.error_criterion is None:
            raise ValueError("ADAPTIVE mode needs an `error_criterion` to decide when to stop.")

        n_max = self.MAX_SUBINTERVALS if n_max is None else n_max
        results = []
        n = n_start
        prev_value = None

        for _ in range(self.max_iter + 1):
            value, context = compute(n)
            error = self.error_criterion.compute(prev=prev_value, current=value, context=context)
            results.append(IntegrationResult(n=n, value=value, error=error))

            if error is not None and error < self.tol:
                return results

            if 2 * n > n_max:
                break

            prev_value = value
            n *= 2

        warnings.warn(
            f"{self} did not reach tol={self.tol} in {len(results)} iterations "
            f"(n = {results[-1].n}, error = {results[-1].error}). "
            "Returning all approximations computed.",
            RuntimeWarning,
            stacklevel=3,
        )
        return results
