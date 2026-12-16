from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from ode.cauchy_problem_solver import CauchyProblemSolver


class Heun(CauchyProblemSolver):
    """
    Heun's method for Initial Value Problem solving. Also known as upgraded
    Euler's method.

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
    p : int = 2
        Convergence order of the method
    check_cond : bool
        Boolean that controls the checking of the initial conditions of the IVP.

    """

    def __init__(
        self,
        f: Callable,
        y0: float | np.ndarray,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        check_cond: bool = True,
    ):
        super().__init__(f, y0, t0, error_criterion, 2, check_cond)

    def __str__(self):
        return "Heun"

    def phi(self, y: float, t: float, h: float) -> float | np.ndarray:
        """
        Stepping function for Upgraded Euler's method.

        This method uses a linear approximation of the second order taylor
        component.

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
        return self.f(y + (h / 2) * self.f(y, t), t + (h / 2))
