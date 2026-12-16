import math

import numpy as np
import pytest

from error import (
    AbsoluteDifferenceError,
    RelativeDifferenceError,
    SampleMeanTheoreticalError,
    SimpsonTheoreticalError,
    TrapezoidalTheoreticalError,
)
from integration import (
    Boole,
    GaussChebyshev,
    GaussHermite,
    GaussLegendre,
    HitOrMiss,
    IntegrationMode,
    SampleMean,
    Simpson,
    ThreeEighths,
    Trapezoidal,
)

EXP_0_1 = math.e - 1  # integral of exp(x) over [0, 1]


# --------------------------------------------------------------------------- #
# Newton-Cotes                                                                #
# --------------------------------------------------------------------------- #

# (method, degree of exactness, theoretical order of the composite rule)
NEWTON_COTES = [
    (Trapezoidal, 1, 2),
    (Simpson, 3, 4),
    (ThreeEighths, 3, 4),
    (Boole, 5, 6),
]


@pytest.mark.parametrize("method, exactness, _order", NEWTON_COTES)
def test_newton_cotes_simple_rule_is_exact_up_to_its_degree(method, exactness, _order):
    def poly(x):
        return sum((k + 1) * x**k for k in range(exactness + 1))

    exact = sum((k + 1) * (2 ** (k + 1) - 1) / (k + 1) for k in range(exactness + 1))
    [result] = method().integrate(poly, 1, 2)
    assert result.value == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("method, exactness, _order", NEWTON_COTES)
def test_newton_cotes_simple_rule_is_not_exact_above_its_degree(method, exactness, _order):
    [result] = method().integrate(lambda x: x ** (exactness + 1), 0, 1)
    assert result.value != pytest.approx(1 / (exactness + 2), rel=1e-12)


@pytest.mark.parametrize("method, _exactness, order", NEWTON_COTES)
def test_newton_cotes_composite_converges_with_theoretical_order(method, _exactness, order):
    integrator = method(mode=IntegrationMode.FIXED_N)
    errors = [abs(integrator.integrate(math.exp, 0, 1, n=n)[0].value - EXP_0_1) for n in (12, 24)]
    observed = math.log2(errors[0] / errors[1])
    assert observed == pytest.approx(order, abs=0.2)


@pytest.mark.parametrize(
    "method, bad_n",
    [(Trapezoidal, 0), (Simpson, 3), (ThreeEighths, 4), (Boole, 6)],
)
def test_newton_cotes_rejects_invalid_number_of_subintervals(method, bad_n):
    with pytest.raises(ValueError):
        method(mode=IntegrationMode.FIXED_N).integrate(math.exp, 0, 1, n=bad_n)


@pytest.mark.parametrize("criterion", [AbsoluteDifferenceError, RelativeDifferenceError])
def test_adaptive_mode_stops_once_tolerance_is_reached(criterion):
    tol = 1e-10
    results = Simpson(
        mode=IntegrationMode.ADAPTIVE, error_criterion=criterion(), tol=tol
    ).integrate(math.exp, 0, 1)

    assert results[-1].error < tol
    assert all(r.error is None or r.error >= tol for r in results[:-1])
    assert results[-1].value == pytest.approx(EXP_0_1, abs=1e-9)
    # n grows by the method's recommended step
    assert [r.n for r in results[:3]] == [2, 4, 6]


def test_adaptive_mode_respects_max_iter():
    results = Trapezoidal(
        mode=IntegrationMode.ADAPTIVE,
        error_criterion=AbsoluteDifferenceError(),
        tol=1e-30,
        max_iter=5,
    ).integrate(math.exp, 0, 1)
    assert len(results) == 6  # initial evaluation + max_iter refinements


@pytest.mark.parametrize(
    "method, criterion",
    [
        (Trapezoidal, TrapezoidalTheoreticalError(bound=math.e)),
        (Simpson, SimpsonTheoreticalError(bound=math.e)),
    ],
)
def test_theoretical_error_bounds_the_actual_error(method, criterion):
    [result] = method(mode=IntegrationMode.FIXED_N, error_criterion=criterion).integrate(
        math.exp, 0, 1, n=8
    )
    assert abs(result.value - EXP_0_1) <= result.error


# --------------------------------------------------------------------------- #
# Gaussian quadrature                                                         #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_gauss_legendre_is_exact_for_degree_2n_minus_1(degree):
    p = 2 * degree - 1
    [result] = GaussLegendre(degree).integrate(lambda x: x**p + x ** (p - 1), 0, 2)
    exact = 2 ** (p + 1) / (p + 1) + 2**p / p
    assert result.value == pytest.approx(exact, rel=1e-12)


def test_gauss_legendre_nodes_are_symmetric_roots():
    np.testing.assert_allclose(
        GaussLegendre(3).nodes, [-math.sqrt(3 / 5), 0, math.sqrt(3 / 5)], atol=1e-12
    )


def test_gauss_legendre_composite_matches_exact_value():
    [result] = GaussLegendre(3, mode=IntegrationMode.FIXED_N).integrate(math.exp, 0, 1, n=4)
    assert result.value == pytest.approx(EXP_0_1, rel=1e-9)


def test_gauss_chebyshev_integrates_against_its_weight():
    # integral over [-1, 1] of x^4 / sqrt(1 - x^2) = 3*pi/8
    [result] = GaussChebyshev(3).integrate(lambda x: x**4, -1, 1)
    assert result.value == pytest.approx(3 * math.pi / 8, rel=1e-12)


def test_gauss_hermite_integrates_against_its_weight():
    # integral over R of x^4 * exp(-x^2) = 3*sqrt(pi)/4
    [result] = GaussHermite(3).integrate(lambda x: x**4, -1, 1)
    assert result.value == pytest.approx(3 * math.sqrt(math.pi) / 4, rel=1e-12)


# --------------------------------------------------------------------------- #
# Monte Carlo                                                                 #
# --------------------------------------------------------------------------- #


def test_sample_mean_is_reproducible_with_a_seed():
    def run():
        return SampleMean(seed=123).integrate(lambda x: x**2, 0, 1, samples=1000)[0].value

    assert run() == run()


def test_sample_mean_approximates_the_integral():
    [result] = SampleMean(seed=1).integrate(lambda x: x**2, 0, 1, samples=50_000)
    assert result.value == pytest.approx(1 / 3, abs=0.01)


def test_sample_mean_composite_with_theoretical_error():
    [result] = SampleMean(
        mode=IntegrationMode.FIXED_N, seed=1, error_criterion=SampleMeanTheoreticalError()
    ).integrate(lambda x: x**2, 0, 1, n=10, samples=1000)
    assert result.value == pytest.approx(1 / 3, abs=0.005)
    assert 0 < result.error < 0.01


def test_hit_or_miss_approximates_the_integral():
    [result] = HitOrMiss(seed=1).integrate(lambda x: x**2, 0, 1, M=1)
    assert result.value == pytest.approx(1 / 3, abs=0.05)


def test_fixed_n_with_known_value_error():
    from error import AbsoluteErrorToKnownValue

    [result] = Trapezoidal(
        mode=IntegrationMode.FIXED_N,
        error_criterion=AbsoluteErrorToKnownValue(true_value=EXP_0_1),
    ).integrate(math.exp, 0, 1, n=4)
    assert result.error == pytest.approx(abs(result.value - EXP_0_1))
