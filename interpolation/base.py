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

    def __call__(self, x: float) -> float:
        return self.evaluate(x)


class InterpolationMethod(ABC):
    """
    Abstract class for all interpolation methdos.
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
