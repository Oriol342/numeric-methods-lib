from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from ode import ODEResult
from ode.cauchy_problem_solver import CauchyProblemSolver
from ode.cauchy_problem_solver.one_step_methods import RungeKutta4


class AdamsMoulton5(CauchyProblemSolver):
    """
    Four-step Fifth-order Adams-Moulton's method for Initial Value Problem solving.

    Multi-step implicit method.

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
    p : int = 5
        Convergence order of the method
    check_cond : bool, default = True
        Boolean that controls the checking of the initial conditions of the IVP.
    f_history : list
        List containing the previous 4 `f` values for the method's multi-step
        process
    tol : float, default = 1e-6
        Tolerance for fix-point convergence.
    max_iter : int, default = 1000
        Maximum iterations for fix-point convergence.

    """

    def __init__(
        self,
        f: Callable,
        y0: float,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        check_cond: bool = True,
        tol: float = 1e-6,
        max_iter: int = 1000,
    ):
        super().__init__(f, y0, t0, error_criterion, 5, check_cond)

        self.f_history = []
        self.tol = tol
        self.max_iter = max_iter

    def __str__(self):
        return "AM5"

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
            Y[i + 1] = self.phi(Y[i], t[i], h)
            self.f_history.append(self.f(Y[i + 1], t[i + 1]))

            if len(self.f_history) > 4:
                self.f_history.pop(0)

            error = self._compute_error(t, Y, i)

            results.append(ODEResult(t[i + 1], Y[i + 1], error))

        return results

    def phi(self, y: float, t: float, h: float) -> float | np.ndarray:
        """
        Computing function for the AM4 method. Computes the next `y` value.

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
            The next `y` value.
        """
        f = self.f_history[-1]
        f_prev = self.f_history[-2]
        f_prev2 = self.f_history[-3]
        f_prev3 = self.f_history[-4]

        y_next_k = y + h * f

        for _ in range(self.max_iter):
            f_next_k = self.f(y_next_k, t + h)

            y_next_new = y + (h / 720) * (
                251 * f_next_k + 646 * f - 264 * f_prev + 106 * f_prev2 - 19 * f_prev3
            )

            if np.linalg.norm(y_next_new - y_next_k) < self.tol:
                return y_next_new

            y_next_k = y_next_new

        return y_next_k
