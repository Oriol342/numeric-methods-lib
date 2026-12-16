from collections.abc import Callable

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.newton_cotes import NewtonCotes


class Simpson(NewtonCotes):
    """
    Simpson's Newton-Cotes integration rule.

    Implements both the simple and composite versions of the Simpson's rule for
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
        return "Simpson"

    @property
    def recommended_n(self):
        return 2

    @property
    def recommended_step(self):
        return 2

    def _validate_n(self, n: int) -> None:
        """
        Validates the number of subintervals.

        Parameters
        ----------
        n : int
            Number of subintervals.
        """
        if n < 2 or n % 2 != 0:
            raise ValueError("n must be even and >= 2 for Simpson's rule")

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:

        h = (b - a) / 2
        return h / 3 * (f(a) + 4 * f(a + h) + f(b))

    def _compute_composite(self, f: Callable[[float], float], a: float, b: float, n: int) -> float:

        h, x = self._partition(a, b, n)
        total = f(x[0]) + f(x[-1])

        total += 4 * sum(f(x[i]) for i in range(1, n, 2))
        total += 2 * sum(f(x[i]) for i in range(2, n, 2))

        return h * total / 3
