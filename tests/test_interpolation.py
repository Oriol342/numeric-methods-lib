import numpy as np
import pytest

from error import (
    MaxInterpolationError,
    MeanSquaredInterpolationError,
    TheoreticalInterpolationError,
)
from interpolation import InterpolationResult
from interpolation.polynomial import (
    HermiteInterpolation,
    LagrangeBarycentricInterpolation,
    LagrangeInterpolation,
    LagrangeVandermondeInterpolation,
    NewtonInterpolation,
)

LAGRANGE_LIKE = [
    NewtonInterpolation,
    LagrangeInterpolation,
    LagrangeBarycentricInterpolation,
    LagrangeVandermondeInterpolation,
]


def cubic(x):
    return x**3 - 2 * x + 1


def d_cubic(x):
    return 3 * x**2 - 2


X_NODES = [0.0, 1.0, 2.0, 3.0]
Y_NODES = [cubic(x) for x in X_NODES]


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_interpolant_passes_through_the_nodes(method):
    result = method().fit(X_NODES, Y_NODES)
    assert isinstance(result, InterpolationResult)
    for x, y in zip(X_NODES, Y_NODES, strict=True):
        assert result(x) == pytest.approx(y, abs=1e-12)


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_interpolant_reproduces_a_polynomial_of_matching_degree(method):
    result = method().fit(X_NODES, Y_NODES)
    for x in np.linspace(-1, 4, 11):
        assert result(x) == pytest.approx(cubic(x), abs=1e-10)


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_interpolation_accepts_numpy_arrays(method):
    result = method().fit(np.array(X_NODES), np.array(Y_NODES))
    assert result(1.5) == pytest.approx(cubic(1.5), abs=1e-10)


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_all_methods_build_the_same_polynomial(method):
    reference = NewtonInterpolation().fit(X_NODES, Y_NODES)
    result = method().fit(X_NODES, Y_NODES)
    for x in (-0.5, 0.25, 1.7, 3.5):
        assert result(x) == pytest.approx(reference(x), abs=1e-10)


def test_vandermonde_coefficients_are_the_monomial_coefficients():
    result = LagrangeVandermondeInterpolation().fit(X_NODES, Y_NODES)
    # cubic(x) = x^3 + 0x^2 - 2x + 1, stored from high to low degree
    np.testing.assert_allclose(result.coefficients, [1, 0, -2, 1], atol=1e-12)


def test_hermite_rejects_derivatives_of_different_length():
    with pytest.raises(ValueError):
        HermiteInterpolation().fit([0.0, 1.0], [1.0, 2.0], [0.0])


def test_lagrange_rejects_nodes_of_different_length():
    with pytest.raises(ValueError):
        LagrangeInterpolation().fit([0.0, 1.0, 2.0], [1.0, 2.0])


def test_hermite_passes_through_the_nodes():
    x_nodes = [0.0, 1.0, 2.0]
    result = HermiteInterpolation().fit(
        x_nodes, [cubic(x) for x in x_nodes], [d_cubic(x) for x in x_nodes]
    )
    for x in x_nodes:
        assert result(x) == pytest.approx(cubic(x), abs=1e-12)


def test_hermite_matches_values_and_derivatives():
    x_nodes = [0.0, 1.0]
    result = HermiteInterpolation().fit(
        x_nodes, [cubic(x) for x in x_nodes], [d_cubic(x) for x in x_nodes]
    )
    # Two nodes with value + derivative determine a cubic exactly.
    for x in np.linspace(-1, 2, 7):
        assert result(x) == pytest.approx(cubic(x), abs=1e-10)


@pytest.mark.parametrize("criterion", [MaxInterpolationError, MeanSquaredInterpolationError])
def test_interpolation_with_error_criterion(criterion):
    result = NewtonInterpolation(error_criterion=criterion(true_function=cubic)).fit(
        X_NODES, Y_NODES
    )
    assert result.error == pytest.approx(0, abs=1e-10)


def test_interpolation_with_theoretical_error():
    criterion = TheoreticalInterpolationError(bound=6.0)
    result = NewtonInterpolation(error_criterion=criterion).fit(X_NODES, Y_NODES)
    assert callable(result.error)
    assert result.error(X_NODES[1]) == 0


ALL_METHODS = [
    *LAGRANGE_LIKE,
    HermiteInterpolation,
]


def fit(method, x_nodes):
    x_nodes = np.asarray(x_nodes, dtype=float)
    if method is HermiteInterpolation:
        return method().fit(x_nodes, cubic(x_nodes), d_cubic(x_nodes))
    return method().fit(x_nodes, cubic(x_nodes))


@pytest.mark.parametrize("method", ALL_METHODS)
def test_scalar_input_returns_a_float(method):
    value = fit(method, X_NODES)(1.5)
    assert isinstance(value, float)
    assert value == pytest.approx(cubic(1.5), abs=1e-10)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_array_input_is_evaluated_elementwise(method):
    points = np.array([[-0.5, 0.0, 1.0], [1.5, 2.0, 3.5]])  # includes nodes
    values = fit(method, X_NODES)(points)
    assert values.shape == points.shape
    np.testing.assert_allclose(values, cubic(points), atol=1e-9)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_list_input_is_evaluated_elementwise(method):
    np.testing.assert_allclose(fit(method, X_NODES)([0.5, 2.5]), cubic(np.array([0.5, 2.5])))


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_numpy_nodes_can_be_evaluated_at_a_node(method):
    result = method().fit(np.array(X_NODES), np.array(Y_NODES))
    assert result(1.0) == pytest.approx(cubic(1.0), abs=1e-12)


@pytest.mark.parametrize("method", LAGRANGE_LIKE)
def test_repeated_nodes_are_rejected(method):
    with pytest.raises(ValueError, match="distinct"):
        method().fit([0.0, 1.0, 1.0], [1.0, 2.0, 3.0])
