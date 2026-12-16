from collections.abc import Callable

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.newton_cotes import NewtonCotes


class ThreeEighths(NewtonCotes):
    """
    Three-eighths Newton-Cotes integration rule.

    Implements both the simple and composite versions of the 3/8 rule for
    numerical integration.
    """

    def __init__(
        self,
        mode: IntegrationMode = IntegrationMode.SIMPLE,
        error_criterion: IterativeErrorCriterion | None = None,
        tol: float = 1e-6,
        max_iter: int = 10000,
    ):
        super().__init__(mode=mode, error_criterion=error_criterion, tol=tol, max_iter=max_iter)

    def __str__(self):
        return "3/8"

    @property
    def recommended_n(self):
        return 3

    @property
    def recommended_step(self):
        return 3

    def _validate_n(self, n: int) -> None:
        """
        Validates the number of subintervals.

        Parameters
        ----------
        n : int
            Number of subintervals.
        """
        if n < 3 or n % 3 != 0:
            raise ValueError("n must be divisible by 3 and >= 3 for 3/8's rule")

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:
        h = (b - a) / 3
        return 3 * h * (f(a) + 3 * f(a + h) + 3 * f(a + 2 * h) + f(b)) / 8

    def _compute_composite(self, f: Callable[[float], float], a: float, b: float, n: int) -> float:

        h, x = self._partition(a, b, n)
        total = f(x[0]) + f(x[-1])

        for i in range(1, n):
            total += (2 if i % 3 == 0 else 3) * f(x[i])

        return 3 * h * total / 8
