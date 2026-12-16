import copy
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from error import EmbeddedError, IterativeErrorCriterion, RichardsonExtrapolationError
from ode import ODEResult


class CauchyProblemSolver(ABC):
    """
    Base class for solving Initial Value Problems (IVP) or Cauchy Problems.

    This abstract class provides a framework for solving ordinary differential
    equations (ODEs) of the form y'(t) = f(y, t) with y(t_0) = y_0.
    It includes automated checks for existence and uniqueness of solutions
    based on Picard-Lindelöf theorem conditions.
    The checks can be disabled with the option `check_cond = False`.

    Attributes
    ----------
    f : Callable
        The right-hand side of the differential equation $f(y, t)$.
    y0 : float or np.ndarray
        Initial condition at time `t0`.
    t0 : float
        Initial time.
    """

    supports_embedded_error = False
    """Only methods with an embedded pair (RKF45) can use EmbeddedError."""

    CHECK_SEED = 0
    """Seed of the private generator used by the existence and uniqueness checks."""

    def __init__(
        self,
        f: Callable,
        y0: float,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        convergence_order: int = 0,
        check_cond: bool = True,
    ):

        if isinstance(error_criterion, EmbeddedError) and not self.supports_embedded_error:
            raise ValueError(
                f"{self} is a fixed-step method: EmbeddedError needs an embedded pair of "
                "methods (RungeKuttaFehlberg45). Use GlobalErrorToKnownSolution or "
                "RichardsonExtrapolationError instead."
            )

        self.f = f
        self.y0 = y0
        self.t0 = t0
        self.error_criterion = error_criterion

        if check_cond:
            self._check_function_conditions()

        self.p = convergence_order

    def _check_function_conditions(self):
        """
        Validates if the function `f` satisfies the Picard-Lindelöf conditions.

        Specifically, it checks for local continuity and the Lipschitz condition
        around the initial point $(y_0, t_0)$ to ensure a unique solution exists.

        Raises
        ------
        ValueError
            If the function is not continuous or not locally Lipschitz.
        """
        # A private, seeded generator: the checks are reproducible and never
        # alter the global NumPy random state of the user.
        rng = np.random.default_rng(self.CHECK_SEED)
        self._is_locally_continuous(rng)
        self._is_locally_lipschitz(rng)

    def _is_locally_continuous(
        self, rng: np.random.Generator, step: float = 1e-6, samples: int = 50
    ) -> None:
        """
        Heuristically checks if the function `f` is locally continuous near (y0, t0).

        Parameters
        ----------
        rng : np.random.Generator
            Random generator used to sample the neighborhood.
        step : float, optional
            The radius of the neighborhood to sample around `y0`, by default 1e-6.
        samples : int, optional
            Number of random points to evaluate, by default 50.

        Raises
        ------
        ValueError
            If the function returns non-finite values or exhibits extreme growth.
        """
        y0_arr = np.array(self.y0, dtype=float)

        try:
            base_value = np.array(self.f(y0_arr, self.t0))
        except Exception as e:
            raise ValueError(
                f"Cannot evaluate f at the initial point (y0={self.y0}, t0={self.t0}): {e}"
            ) from e

        if not np.all(np.isfinite(base_value)):
            raise ValueError("f returns non-finite values (NaN or Inf) at the initial point.")

        for _ in range(samples):
            dy = rng.uniform(-step, step, size=y0_arr.shape)
            new_y = y0_arr + dy

            try:
                value = np.array(self.f(new_y, self.t0))

                if not np.all(np.isfinite(value)):
                    raise ValueError(f"Discontinuity detected near y0={self.y0}: non-finite value.")

                if np.linalg.norm(value - base_value) > 1e6:
                    raise ValueError(
                        f"Extreme variation detected near y0={self.y0}: possible jump or asymptote."
                    )

            except Exception as e:
                raise ValueError(f"f is not locally continuous near y0={self.y0}: {e}") from e

    def _is_locally_lipschitz(
        self, rng: np.random.Generator, step: float = 1e-4, samples: int = 100
    ) -> None:
        r"""
        Heuristically estimates the Lipschitz constant of `f` near `y0`.

        Checks if $\|f(y_1, t_0) - f(y_2, t_0)\| \leq L \|y_1 - y_2\|$ holds for a
        reasonable constant $L$.

        Parameters
        ----------
        rng : np.random.Generator
            Random generator used to sample the neighborhood.
        step : float, optional
            The radius for random sampling, by default 1e-4.
        samples : int, optional
            Number of pairs to compare, by default 100.

        Raises
        ------
        ValueError
            If the estimated Lipschitz constant is suspiciously high.
        """
        max_ratio = 0.0

        y0_arr = np.array(self.y0, dtype=float)

        for _ in range(samples):
            dy1 = rng.uniform(-step, step, size=y0_arr.shape)
            dy2 = rng.uniform(-step, step, size=y0_arr.shape)

            y1 = y0_arr + dy1
            y2 = y0_arr + dy2

            f1 = np.array(self.f(y1, self.t0))
            f2 = np.array(self.f(y2, self.t0))

            dist_f = np.linalg.norm(f1 - f2)
            dist_y = np.linalg.norm(y1 - y2)

            if dist_y > 1e-12:
                ratio = dist_f / dist_y
                max_ratio = max(max_ratio, ratio)

        if max_ratio > 1e8:
            raise ValueError(
                f"f may not be Lipschitz near y0={self.y0}: "
                f"the estimated constant is too large ({max_ratio:.3g})."
            )

    def _time_grid(self, tf: float, h: float) -> np.ndarray:
        """
        Builds the uniform time grid from `t0` to `tf` with step `h`.

        Parameters
        ----------
        tf : float
            Final time of the simulation.
        h : float
            Step size (time increment).

        Returns
        -------
        np.ndarray
            The `n + 1` grid points, starting at `t0` and ending exactly at `tf`.

        Raises
        ------
        ValueError
            If `h` is not positive, `tf` is not after `t0`, or `tf - t0` is not
            an integer multiple of `h` (fixed-step methods cannot end exactly
            at `tf` otherwise).
        """
        if h <= 0:
            raise ValueError("The step `h` must be positive.")
        if tf <= self.t0:
            raise ValueError("The final time `tf` must be greater than `t0`.")

        steps = (tf - self.t0) / h
        n = round(steps)
        if n == 0 or abs(steps - n) > 1e-9 * max(1.0, steps):
            raise ValueError(
                f"`tf - t0` ({tf - self.t0}) must be an integer multiple of `h` ({h}) "
                "for fixed-step methods."
            )

        return np.linspace(self.t0, tf, n + 1)

    def _half_step_solution(self, t: np.ndarray) -> np.ndarray:
        """
        Solves the same problem with half the step, for Richardson extrapolation.

        The result is cached, so it is computed once per call to `solve()`.

        Parameters
        ----------
        t : np.ndarray
            Time grid of the current solution (step h).

        Returns
        -------
        np.ndarray
            Values of `y` on the grid with step h/2, whose even positions
            coincide with the points of `t`.
        """
        key = (t[0], t[-1], len(t))
        if getattr(self, "_half_step_key", None) != key:
            fine = copy.copy(self)
            fine.error_criterion = None
            h = (t[-1] - t[0]) / (len(t) - 1)
            self._half_step_values = np.array([r.y for r in fine.solve(tf=t[-1], h=h / 2)])
            self._half_step_key = key
        return self._half_step_values

    def _compute_error(self, t: np.ndarray | list, Y: np.ndarray | list, i: int) -> float | None:
        """
        Computes the error of the current approximation.

        Parameters
        ----------
        t : np.ndarray | list
            Array or list containing time values.
        Y : np.ndarray | list
            Array or list containing approximation values.
        i : int
            Iteration number.

        Returns
        -------
        float | None
            The error if there is an available `error_criterion`. None if there
            isn't
        """
        if isinstance(self.error_criterion, RichardsonExtrapolationError):
            # Compare with the solution computed with step h/2 at the same time.
            y_half = self._half_step_solution(t)[2 * (i + 1)]
            return self.error_criterion.compute(
                prev=Y[i + 1], current=y_half, context={"p": self.p}
            )

        if self.error_criterion is not None:
            context = {"t_array": t[: i + 2], "y_computed": Y[: i + 2], "p": self.p}
            error = self.error_criterion.compute(prev=Y[i], current=Y[i + 1], context=context)
        else:
            error = None

        return error

    def solve(self, tf: float, h: float) -> list[ODEResult]:
        """
        Solves the IVP using the iterative method defined in `phi`.

        Parameters
        ----------
        tf : float
            Final time of the simulation.
        h : float
            Step size (time increment).

        Returns
        -------
        list[ODEResult]
            One result per grid point, starting with the initial condition
            (t0, y0), whose error is None.
        """
        t = self._time_grid(tf, h)
        n_steps = len(t)
        Y = np.zeros((n_steps, *np.shape(self.y0)))
        Y[0] = self.y0
        results = [ODEResult(t[0], Y[0], None)]

        for i in range(n_steps - 1):
            Y[i + 1] = Y[i] + h * self.phi(Y[i], t[i], h)

            error = self._compute_error(t, Y, i)

            results.append(ODEResult(t[i + 1], Y[i + 1], error))

        return results

    @abstractmethod
    def phi(self, y: float, t: float, h: float) -> float | np.ndarray:
        """
        Stepping function (increment function) for the numerical method.

        This method must be implemented by subclasses (e.g., Euler, Runge-Kutta).

        Parameters
        ----------
        y : float
            Current value of the dependent variable.
        t : float
            Current time.
        h : float
            Step size.

        Returns
        -------
        float | np.ndarray
            The computed increment value.
        """
