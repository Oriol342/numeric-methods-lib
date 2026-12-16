import math

import numpy as np
import pytest

from error import (
    AbsoluteDifferenceError,
    AbsoluteErrorToKnownValue,
    EmbeddedError,
    MaxInterpolationError,
    MeanSquaredInterpolationError,
    RelativeDifferenceError,
    RichardsonExtrapolationError,
    SimpsonTheoreticalError,
    TheoreticalInterpolationError,
    TrapezoidalTheoreticalError,
)


@pytest.mark.parametrize(
    "criterion",
    [AbsoluteDifferenceError(), RelativeDifferenceError(), EmbeddedError()],
)
def test_difference_criteria_need_two_values(criterion):
    assert criterion.compute(prev=None, current=1.0) is None
    assert criterion.compute(prev=1.0, current=None) is None


def test_absolute_difference():
    assert AbsoluteDifferenceError().compute(prev=1.0, current=1.25) == pytest.approx(0.25)


def test_relative_difference():
    assert RelativeDifferenceError().compute(prev=1.0, current=2.0) == pytest.approx(0.5)


def test_absolute_error_to_known_value():
    criterion = AbsoluteErrorToKnownValue(true_value=math.pi)
    assert criterion.compute(prev=None, current=3.0) == pytest.approx(math.pi - 3)
    assert criterion.compute(prev=None, current=None) is None


def test_embedded_error_is_the_norm_of_the_difference():
    error = EmbeddedError().compute(prev=np.array([1.0, 2.0]), current=np.array([4.0, 6.0]))
    assert error == pytest.approx(5.0)


def test_richardson_requires_the_order():
    with pytest.raises(ValueError):
        RichardsonExtrapolationError().compute(prev=1.0, current=2.0, context={})


@pytest.mark.parametrize(
    "criterion, factor, power",
    [
        (TrapezoidalTheoreticalError, 1 / 12, 2),
        (SimpsonTheoreticalError, 1 / 180, 4),
    ],
)
def test_newton_cotes_theoretical_error_formula(criterion, factor, power):
    # Composite error bound: (b - a) * h^p * M * factor, with h = (b - a) / n
    a, b, n, bound = 0.0, 2.0, 4, 3.0
    h = (b - a) / n
    error = criterion(bound=bound).compute(
        prev=None, current=None, context={"a": a, "b": b, "n": n}
    )
    assert error == pytest.approx((b - a) * h**power * bound * factor)


def test_max_interpolation_error():
    criterion = MaxInterpolationError(true_function=lambda x: x**2)
    assert criterion.compute(interpolator=lambda x: x, a=0, b=1) == pytest.approx(0.25, abs=1e-6)


def test_mean_squared_interpolation_error_is_zero_for_the_true_function():
    criterion = MeanSquaredInterpolationError(true_function=np.sin)
    assert criterion.compute(interpolator=np.sin, a=0, b=1) == pytest.approx(0)


def test_theoretical_interpolation_error_vanishes_at_the_nodes():
    error = TheoreticalInterpolationError(bound=1.0).compute(x_points=[0.0, 1.0, 2.0])
    assert [error(x) for x in (0.0, 1.0, 2.0)] == [0, 0, 0]
    # bound / 3! * (t - 0)(t - 1)(t - 2) at t = 3
    assert error(3.0) == pytest.approx(1.0)


def test_richardson_formula():
    # Order 2: error of the step-h solution = 4/3 * |y_h - y_(h/2)|
    error = RichardsonExtrapolationError().compute(prev=1.0, current=1.3, context={"p": 2})
    assert error == pytest.approx(4 / 3 * 0.3)


def test_richardson_rejects_order_zero():
    with pytest.raises(ValueError, match="order"):
        RichardsonExtrapolationError().compute(prev=1.0, current=1.3, context={"p": 0})
