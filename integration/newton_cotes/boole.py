from collections.abc import Callable

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.newton_cotes import NewtonCotes


class Boole(NewtonCotes):
    """
    Boole's Newton-Cotes integration rule.

    Implements both the simple and composite versions of the Boole's rule for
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
        return "Boole"

    @property
    def recommended_n(self):
        return 4

    @property
    def recommended_step(self):
        return 4

    def _validate_n(self, n: int) -> None:
        """
        Validates the number of subintervals.

        Parameters
        ----------
        n : int
            Number of subintervals.
        """
        if n < 4 or n % 4 != 0:
            raise ValueError("n must be divisible by 4 and >= 4 for Boole's rule")

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:

        h = (b - a) / 4
        return (
            2
            * h
            * (7 * f(a) + 32 * f(a + h) + 12 * f(a + 2 * h) + 32 * f(a + 3 * h) + 7 * f(b))
            / 45
        )

    def _compute_composite(self, f: Callable[[float], float], a: float, b: float, n: int) -> float:

        h, x = self._partition(a, b, n)
        total = 7 * (f(x[0]) + f(x[-1]))

        total += 32 * sum(f(x[i]) for i in range(1, n, 4))
        total += 12 * sum(f(x[i]) for i in range(2, n, 4))
        total += 32 * sum(f(x[i]) for i in range(3, n, 4))
        total += 14 * sum(f(x[i]) for i in range(4, n, 4))

        return 2 * h * total / 45
