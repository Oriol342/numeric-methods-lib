from collections.abc import Callable

from error import IterativeErrorCriterion
from integration import IntegrationMode
from integration.newton_cotes import NewtonCotes


class Trapezoidal(NewtonCotes):
    """
    Trapezoidal Newton-Cotes integration rule.

    Implements both the simple and composite versions of the Trapezoidal rule for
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
        return "Trapezoidal"

    @property
    def recommended_n(self):
        return 1

    def _compute_simple(self, f: Callable[[float], float], a: float, b: float) -> float:

        return (b - a) * (f(a) + f(b)) / 2

    def _compute_composite(self, f: Callable[[float], float], a: float, b: float, n: int) -> float:

        h, x = self._partition(a, b, n)
        fx = self._evaluate(f, x)
        # Weights: 1, 2, 2, ..., 2, 1
        total = fx[0] + fx[-1] + 2 * fx[1:-1].sum()

        return h * total / 2
