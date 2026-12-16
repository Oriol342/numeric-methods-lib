from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ODEResult:
    """
    Dataclass containing the results of a ODE method.

    Parameters
    ----------
    """

    t: float
    y: float | np.ndarray
    error: float | None = None
