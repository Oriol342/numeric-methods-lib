from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from ode import ODEResult
from ode.cauchy_problem_solver import CauchyProblemSolver
from ode.cauchy_problem_solver.one_step_methods import RungeKutta4


class AdamsBashforth4(CauchyProblemSolver):
    """
    Four-step fourth-order Adams-Bashforth's method for Initial Value Problem solving.

    Multi-step explicit method.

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
    check_cond : bool, default = True
        Boolean that controls the checking of the initial conditions of the IVP.
    f_history : list
        List containing the previous 4 `f` values for the method's multi-step
        process

    """

    def __init__(
        self,
        f: Callable,
        y0: float | np.ndarray,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        check_cond: bool = True,
    ):
        super().__init__(f, y0, t0, error_criterion, 4, check_cond)

        self.f_history = []

    def __str__(self):
        return "AB4"

    def solve(self, tf: float, h: float) -> list[ODEResult]:

        t = self._time_grid(tf, h)
        n_steps = len(t)
        Y = np.zeros((n_steps, *np.shape(self.y0)))
        Y[0] = self.y0

        results = [ODEResult(t[0], Y[0], None)]
        self.f_history = [self.f(Y[0], t[0])]

        startup_solver = RungeKutta4(
            self.f, self.y0, self.t0, error_criterion=None, check_cond=False
        )

        for i in range(3):
            Y[i + 1] = Y[i] + h * startup_solver.phi(Y[i], t[i], h)
            self.f_history.append(self.f(Y[i + 1], t[i + 1]))

            error = self._compute_error(t, Y, i)

            results.append(ODEResult(t[i + 1], Y[i + 1], error))

        for i in range(3, n_steps - 1):
            Y[i + 1] = Y[i] + h * self.phi(Y[i], t[i], h)
            self.f_history.append(self.f(Y[i + 1], t[i + 1]))

            if len(self.f_history) > 4:
                self.f_history.pop(0)

            error = self._compute_error(t, Y, i)

            results.append(ODEResult(t[i + 1], Y[i + 1], error))

        return results

    def phi(self, y: float, t: float, h: float) -> float | np.ndarray:
        """
        Stepping function for the AB4 method.

        Parameters
        ----------
        y : float
            Current value of the dependent variable. Not used in this class.
        t : float
            Current time. Not used in this class.
        h : float
            Step size. Not used in this class.

        Returns
        -------
        float | np.ndarray
            The computed increment value.
        """
        f_i = self.f_history[-1]
        f_i_1 = self.f_history[-2]
        f_i_2 = self.f_history[-3]
        f_i_3 = self.f_history[-4]
        return (55 * f_i - 59 * f_i_1 + 37 * f_i_2 - 9 * f_i_3) / 24
