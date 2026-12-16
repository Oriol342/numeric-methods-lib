from collections.abc import Callable

import numpy as np

from error import EmbeddedError, IterativeErrorCriterion
from ode.base import ODEResult
from ode.cauchy_problem_solver import CauchyProblemSolver


class RungeKuttaFehlberg45(CauchyProblemSolver):
    """
    Runge-Kutta-Fehlberg's method for Initial Value Problem solving.

    Adaptive method.

    Solves ordinary differential equations (ODEs) of the form y'(t) = f(y, t)
    with y(t_0) = y_0.

    It includes automated checks for existence and uniqueness of solutions
    based on Picard-Lindelöf theorem conditions.
    The checks can be disabled with the option `check_cond = False`.

    Attributes
    ----------
    f : callable
        Function of the ODE.
    y0 : float | np.ndarray
        Initial `y` point.
    t0 : float
        Initial time value.
    error_criterion : ErrorCriterion | None, default = None
        Criteria for error computation.
    p : int = 4
        Convergence order of the method
    check_cond : bool
        Boolean that controls the checking of the initial conditions of the IVP.

    """

    supports_embedded_error = True

    def __init__(
        self,
        f: Callable,
        y0: float | np.ndarray,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        convergence_order: int = 0,
        check_cond: bool = True,
    ):
        if not (isinstance(error_criterion, EmbeddedError)):
            raise ValueError(
                "ODE method 'Runge-Kutta Fehlberg' can only be used with the error criterion 'EmbeddedError'."
            )

        super().__init__(f, y0, t0, error_criterion, 4, check_cond)

    def __str__(self):
        return "RKF45"

    def solve(self, tf: float, h: float, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """
        Solves the IVP using the iterative method defined in `phi`.

        Parameters
        ----------
        tf : float
            Final time of the simulation.
        h : float
            Step size (time increment).
        tol : float, default = 1e-6
            Tolerance for deciding if a step is valid.

        Returns
        -------
        list[ODEResult]
            A list containing the computed values of `y` for each time step and
            the error.
        """
        t = self.t0
        y = self.y0
        results = [ODEResult(t, y, None)]

        while t < tf:
            if t + h > tf:
                h = tf - t

            y4, y5 = self.phi(y, t, h)

            error = self.error_criterion.compute(prev=y4, current=y5, context={"p": self.p})

            if error is not None and error <= tol:
                t += h
                y = y5

                results.append(ODEResult(t, y5, error))

                if error <= 0.5 * tol:
                    h *= 2

            else:
                h /= 2

            if h < 1e-12:
                raise ValueError("The step `h` became too small.")

        return results

    def phi(
        self, y: float | np.ndarray, t: float, h: float
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """
        Stepping function for RKF45 method.

        Parameters
        ----------
        y : float | np.ndarray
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
        k1 = self.f(y, t)
        k2 = self.f(y + h * (1 / 4) * k1, t + (1 / 4) * h)
        k3 = self.f(y + h * (3 / 32 * k1 + 9 / 32 * k2), t + (3 / 8) * h)
        k4 = self.f(
            y + h * (1932 / 2197 * k1 - 7200 / 2197 * k2 + 7296 / 2197 * k3), t + (12 / 13) * h
        )
        k5 = self.f(y + h * (439 / 216 * k1 - 8 * k2 + 3680 / 513 * k3 - 845 / 4104 * k4), t + h)
        k6 = self.f(
            y + h * (-8 / 27 * k1 + 2 * k2 - 3544 / 2565 * k3 + 1859 / 4104 * k4 - 11 / 40 * k5),
            t + (1 / 2) * h,
        )

        y_order4 = y + h * (25 / 216 * k1 + 1408 / 2565 * k3 + 2197 / 4104 * k4 - 1 / 5 * k5)

        y_order5 = y + h * (
            16 / 135 * k1 + 6656 / 12825 * k3 + 28561 / 56430 * k4 - 9 / 50 * k5 + 2 / 55 * k6
        )

        return y_order4, y_order5
