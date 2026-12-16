from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class InterpolationResult:
    evaluate: Callable[[float], float]

    expression: str

    coefficients: list[float]

    x_nodes: list[float]
    y_nodes: list[float]

    error: float | Callable | None

    def __call__(self, x: float | list[float] | np.ndarray) -> float | np.ndarray:
        """
        Evaluates the interpolant at a point or at an array of points.

        Returns a float for a scalar input and an array of the same shape for
        an array-like input.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(self.evaluate(x), dtype=float)
        return float(y) if x.ndim == 0 else y


class InterpolationMethod(ABC):
    """
    Abstract class for all interpolation methods.
    """

    @abstractmethod
    def fit(
        self, x_nodes: list[float] | np.ndarray, y_nodes: list[float] | np.ndarray
    ) -> InterpolationResult:
        """
        Main interpolation entry point.

        Generates the interpolator of the x and y nodes.

        Returns
        -------
        List[InterpolationResult]
            A list of results.
        """
