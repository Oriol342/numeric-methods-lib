import math

import numpy as np
import pytest

from error import (
    AbsoluteDifferenceError,
    BooleTheoreticalError,
    GaussChebyshevTheoreticalError,
    GaussHermiteTheoreticalError,
    GaussLegendreTheoreticalError,
    HitOrMissTheoreticalError,
    ImportanceSamplingTheoreticalError,
    RelativeDifferenceError,
    SampleMeanTheoreticalError,
    SimpsonTheoreticalError,
    ThreeEighthsTheoreticalError,
    TrapezoidalTheoreticalError,
)
from integration import (
    Boole,
    GaussChebyshev,
    GaussHermite,
    GaussLegendre,
    HitOrMiss,
    ImportanceSampling,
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
    # n starts at the method's recommended value and doubles each iteration
    assert [r.n for r in results[:3]] == [2, 4, 8]


def test_adaptive_mode_respects_max_iter_and_warns():
    with pytest.warns(RuntimeWarning, match="did not reach tol"):
        results = Trapezoidal(
            mode=IntegrationMode.ADAPTIVE,
            error_criterion=AbsoluteDifferenceError(),
            tol=1e-30,
            max_iter=5,
        ).integrate(math.exp, 0, 1)
    assert [r.n for r in results] == [1, 2, 4, 8, 16, 32]  # initial + max_iter refinements


def test_adaptive_mode_respects_the_subinterval_cap(monkeypatch):
    monkeypatch.setattr(Simpson, "MAX_SUBINTERVALS", 64)
    with pytest.warns(RuntimeWarning):
        results = Simpson(
            mode=IntegrationMode.ADAPTIVE, error_criterion=AbsoluteDifferenceError(), tol=0
        ).integrate(math.exp, 0, 1)
    assert results[-1].n == 64


@pytest.mark.parametrize("method", [Simpson(), GaussLegendre(3), SampleMean(seed=1)])
def test_adaptive_mode_requires_an_error_criterion(method):
    method.mode = IntegrationMode.ADAPTIVE
    with pytest.raises(ValueError, match="error_criterion"):
        method.integrate(math.exp, 0, 1)


def test_adaptive_theoretical_error_needs_few_iterations():
    results = Trapezoidal(
        mode=IntegrationMode.ADAPTIVE,
        error_criterion=TrapezoidalTheoreticalError(bound=math.e),
        tol=1e-8,
    ).integrate(math.exp, 0, 1)
    assert results[-1].error < 1e-8
    assert len(results) < 20
    assert results[-1].value == pytest.approx(EXP_0_1, abs=1e-8)


def test_gauss_legendre_adaptive():
    results = GaussLegendre(
        3, mode=IntegrationMode.ADAPTIVE, error_criterion=AbsoluteDifferenceError(), tol=1e-12
    ).integrate(math.exp, 0, 1)
    assert [r.n for r in results[:3]] == [1, 2, 4]
    assert results[-1].value == pytest.approx(EXP_0_1, abs=1e-12)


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
    [result] = GaussHermite(3).integrate(lambda x: x**4)
    assert result.value == pytest.approx(3 * math.sqrt(math.pi) / 4, rel=1e-12)


def test_gauss_chebyshev_on_a_general_interval():
    # integral over [a, b] of 1 / sqrt((x - a)(b - x)) = pi, for any a < b
    [result] = GaussChebyshev(4).integrate(lambda x: 1.0, 0, 1)
    assert result.value == pytest.approx(math.pi, rel=1e-12)
    # integral over [2, 6] of x / sqrt((x - 2)(6 - x)) = 4 * pi
    [result] = GaussChebyshev(4).integrate(lambda x: x, 2, 6)
    assert result.value == pytest.approx(4 * math.pi, rel=1e-12)


def test_gauss_hermite_rejects_finite_bounds():
    with pytest.raises(ValueError, match="real line"):
        GaussHermite(3).integrate(lambda x: x**4, -1, 1)


@pytest.mark.parametrize("method", [GaussChebyshev, GaussHermite])
@pytest.mark.parametrize("mode", [IntegrationMode.FIXED_N, IntegrationMode.ADAPTIVE])
def test_weighted_gauss_rules_only_support_simple_mode(method, mode):
    integrator = method(3, mode=mode, error_criterion=AbsoluteDifferenceError())
    bounds = () if method is GaussHermite else (-1, 1)
    with pytest.raises(ValueError, match="SIMPLE"):
        integrator.integrate(lambda x: x**4, *bounds, n=4)


@pytest.mark.parametrize("subintervals", [1, 2, 4])
@pytest.mark.parametrize("degree", [2, 3])
def test_gauss_legendre_theoretical_error_bounds_the_actual_error(degree, subintervals):
    [result] = GaussLegendre(
        degree,
        mode=IntegrationMode.FIXED_N,
        error_criterion=GaussLegendreTheoreticalError(degree=degree, bound=math.e),
    ).integrate(math.exp, 0, 1, n=subintervals)
    assert abs(result.value - EXP_0_1) <= result.error


def test_gauss_chebyshev_theoretical_error_is_exact_for_degree_2n():
    # f(x) = ((x - 3) / 2)^4 on [1, 5]: f'''' = 24 / 16 is constant, so the
    # error formula is an equality. The exact weighted integral is 3*pi/8.
    criterion = GaussChebyshevTheoreticalError(degree=2, bound=24 / 16)
    [result] = GaussChebyshev(2, error_criterion=criterion).integrate(
        lambda x: ((x - 3) / 2) ** 4, 1, 5
    )
    assert 3 * math.pi / 8 - result.value == pytest.approx(result.error, rel=1e-12)


def test_gauss_hermite_theoretical_error_is_exact_for_degree_2n():
    criterion = GaussHermiteTheoreticalError(degree=2, bound=24)
    [result] = GaussHermite(2, error_criterion=criterion).integrate(lambda x: x**4)
    assert 3 * math.sqrt(math.pi) / 4 - result.value == pytest.approx(result.error, rel=1e-12)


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


def test_sample_mean_adaptive():
    results = SampleMean(
        mode=IntegrationMode.ADAPTIVE,
        seed=1,
        error_criterion=SampleMeanTheoreticalError(),
        tol=1e-3,
    ).integrate(lambda x: x**2, 0, 1, samples=1000)
    assert results[-1].error < 1e-3
    assert results[-1].value == pytest.approx(1 / 3, abs=0.01)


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


def test_hit_or_miss_composite():
    [result] = HitOrMiss(mode=IntegrationMode.FIXED_N, seed=1).integrate(
        lambda x: x**2, 0, 1, M=1, n=4, samples=5000
    )
    assert result.value == pytest.approx(1 / 3, abs=0.02)


def importance_sampling_args(seed=1):
    # Sample from g(x) = 2x on [0, 1] by inverse transform: x = sqrt(u)
    rng = np.random.default_rng(seed)

    def sampler(a, b, n):
        return a + (b - a) * np.sqrt(rng.random(n))

    def pdf(x):
        return 2 * x

    return {"g_pdf": pdf, "g_sampler": sampler}


def test_importance_sampling():
    [result] = ImportanceSampling(seed=1).integrate(
        lambda x: x**2, 0, 1, samples=20_000, **importance_sampling_args()
    )
    assert result.value == pytest.approx(1 / 3, abs=0.01)


@pytest.mark.parametrize("mode", [IntegrationMode.FIXED_N, IntegrationMode.ADAPTIVE])
def test_importance_sampling_only_supports_simple_mode(mode):
    method = ImportanceSampling(mode=mode, error_criterion=AbsoluteDifferenceError())
    with pytest.raises(ValueError, match="SIMPLE"):
        method.integrate(lambda x: x**2, 0, 1, n=4, **importance_sampling_args())


# --------------------------------------------------------------------------- #
# Theoretical errors                                                          #
# --------------------------------------------------------------------------- #

# (method, criterion, f, exact integral on [0, 1], constant derivative bound, n)
# f is a polynomial whose derivative of the relevant order is constant, so the
# error formula is an equality and must match the actual error exactly.
EXACT_NEWTON_COTES_ERRORS = [
    (Trapezoidal, TrapezoidalTheoreticalError, lambda x: x**2, 1 / 3, 2, 4),
    (Simpson, SimpsonTheoreticalError, lambda x: x**4, 1 / 5, 24, 4),
    (ThreeEighths, ThreeEighthsTheoreticalError, lambda x: x**4, 1 / 5, 24, 6),
    (Boole, BooleTheoreticalError, lambda x: x**6, 1 / 7, 720, 8),
]


@pytest.mark.parametrize("method, criterion, f, exact, bound, n", EXACT_NEWTON_COTES_ERRORS)
def test_newton_cotes_theoretical_error_is_exact_for_polynomials(
    method, criterion, f, exact, bound, n
):
    [result] = method(
        mode=IntegrationMode.FIXED_N, error_criterion=criterion(bound=bound)
    ).integrate(f, 0, 1, n=n)
    assert abs(result.value - exact) == pytest.approx(result.error, rel=1e-9)


def monte_carlo_spread(make, integrate, repetitions=200):
    """Empirical standard deviation of the estimates and mean predicted error."""
    results = [integrate(make(seed), seed)[0] for seed in range(repetitions)]
    return np.std([r.value for r in results]), np.mean([r.error for r in results])


MONTE_CARLO_ERRORS = {
    "sample mean": (
        lambda seed: SampleMean(seed=seed, error_criterion=SampleMeanTheoreticalError()),
        lambda m, seed: m.integrate(lambda x: x**2, 0, 1, samples=1000),
    ),
    "sample mean, composite": (
        lambda seed: SampleMean(
            mode=IntegrationMode.FIXED_N, seed=seed, error_criterion=SampleMeanTheoreticalError()
        ),
        lambda m, seed: m.integrate(lambda x: x**2, 0, 1, n=8, samples=125),
    ),
    "hit or miss": (
        lambda seed: HitOrMiss(seed=seed, error_criterion=HitOrMissTheoreticalError()),
        lambda m, seed: m.integrate(lambda x: x**2, 0, 1, M=1, samples=1000),
    ),
    "hit or miss, composite": (
        lambda seed: HitOrMiss(
            mode=IntegrationMode.FIXED_N, seed=seed, error_criterion=HitOrMissTheoreticalError()
        ),
        lambda m, seed: m.integrate(lambda x: x**2, 0, 1, M=1, n=8, samples=125),
    ),
    "hit or miss, negative part": (
        lambda seed: HitOrMiss(seed=seed, error_criterion=HitOrMissTheoreticalError()),
        lambda m, seed: m.integrate(lambda x: x - 0.5, 0, 1, M=0.5, m=-0.5, samples=1000),
    ),
    "importance sampling": (
        lambda seed: ImportanceSampling(
            seed=seed, error_criterion=ImportanceSamplingTheoreticalError()
        ),
        lambda m, seed: m.integrate(
            lambda x: x**2, 0, 1, samples=1000, **importance_sampling_args(1000 + seed)
        ),
    ),
}


@pytest.mark.parametrize("case", MONTE_CARLO_ERRORS)
def test_monte_carlo_theoretical_error_matches_the_actual_spread(case):
    make, integrate = MONTE_CARLO_ERRORS[case]
    actual, predicted = monte_carlo_spread(make, integrate)
    assert predicted == pytest.approx(actual, rel=0.2)


# --------------------------------------------------------------------------- #
# Vectorised evaluation                                                       #
# --------------------------------------------------------------------------- #


def piecewise(x):  # only works with scalars: `if` on an array is ambiguous
    return x if x < 0.5 else 1 - x


@pytest.mark.parametrize(
    "f, expected",
    [
        (np.exp, EXP_0_1),  # NumPy-aware: one vectorised call
        (math.exp, EXP_0_1),  # scalar-only: point-by-point fallback
        (piecewise, 0.25),  # scalar-only with a branch
        (lambda x: 2.0, 2.0),  # constant: returns a scalar for any input
    ],
)
@pytest.mark.parametrize("method", [Trapezoidal, Simpson, ThreeEighths, Boole])
def test_newton_cotes_accepts_any_kind_of_function(method, f, expected):
    [result] = method(mode=IntegrationMode.FIXED_N).integrate(f, 0, 1, n=1200)
    assert result.value == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "f, expected", [(np.exp, EXP_0_1), (math.exp, EXP_0_1), (lambda x: 2.0, 2.0)]
)
def test_gauss_legendre_accepts_any_kind_of_function(f, expected):
    [result] = GaussLegendre(3, mode=IntegrationMode.FIXED_N).integrate(f, 0, 1, n=8)
    assert result.value == pytest.approx(expected, rel=1e-9)


def test_vectorised_and_scalar_monte_carlo_agree():
    def run(f):
        return SampleMean(seed=7).integrate(f, 0, 1, samples=5000)[0].value

    assert run(np.exp) == pytest.approx(run(math.exp), rel=1e-12)


def test_vectorised_integration_calls_f_once():
    calls = []

    def f(x):
        calls.append(np.shape(x))
        return x**2

    Simpson(mode=IntegrationMode.FIXED_N).integrate(f, 0, 1, n=1000)
    assert calls == [(1001,)]
