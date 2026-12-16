from collections.abc import Callable

import numpy as np

from error import IterativeErrorCriterion
from ode.cauchy_problem_solver import CauchyProblemSolver


class Taylor4(CauchyProblemSolver):
    """
    Fourth-order Taylor's method for Initial Value Problem solving.

    Solves ordinary differential equations (ODEs) of the form y'(t) = f(y, t)
    with y(t_0) = y_0.

    It includes automated checks for existence and uniqueness of solutions
    based on Picard-Lindelöf theorem conditions.
    The checks can be disabled with the option `check_cond = False`.

    Attributes
    ----------
    f : callable
        Function of the ODE.
    df : callable
        First derivative of the `f` function.
    ddf : callable
        Second derivative of the `f` function.
    dddf : callable
        Third derivative of the `f` function.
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

    Note
    ----
    The derivatives have to be the TOTAL DERIVATIVE with respect of `t` of the
    `f` function.
    """

    def __init__(
        self,
        f: Callable,
        df: Callable,
        ddf: Callable,
        dddf: Callable,
        y0: float,
        t0: float,
        error_criterion: IterativeErrorCriterion | None = None,
        check_cond: bool = True,
    ):
        super().__init__(f, y0, t0, error_criterion, 4, check_cond)
        self.df = df
        self.ddf = ddf
        self.dddf = dddf

    def __str__(self):
        return "Taylor4"

    def phi(self, y: float, t: float, h: float) -> float | np.ndarray:
        """
        Stepping function for fourth order Taylor's method.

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
        return (
            self.f(y, t)
            + h * self.df(y, t) / 2
            + h**2 * self.ddf(y, t) / 6
            + h**3 * self.dddf(y, t) / 24
        )
