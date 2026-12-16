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
        max_iter: int = 20,
    ):
        super().__init__(mode=mode, error_criterion=error_criterion, tol=tol, max_iter=max_iter)

    def __str__(self):
        return "Boole"

    @property
    def recommended_n(self):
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
        fx = self._evaluate(f, x)
        # Weights: 7, 32, 12, 32, 14, 32, 12, 32, 14, ..., 32, 7
        total = 7 * (fx[0] + fx[-1])
        total += 32 * fx[1:-1:4].sum()
        total += 12 * fx[2:-1:4].sum()
        total += 32 * fx[3:-1:4].sum()
        total += 14 * fx[4:-1:4].sum()

        return 2 * h * total / 45
