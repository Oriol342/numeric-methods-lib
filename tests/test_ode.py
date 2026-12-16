import math

import numpy as np
import pytest

from error import EmbeddedError, GlobalErrorToKnownSolution, RichardsonExtrapolationError
from ode.cauchy_problem_solver import (
    AdamsBashforth2,
    AdamsBashforth3,
    AdamsBashforth4,
    AdamsBashforthMoulton3,
    AdamsBashforthMoulton4,
    AdamsMoulton3,
    AdamsMoulton4,
    AdamsMoulton5,
    Euler,
    Heun,
    RungeKutta2,
    RungeKutta3,
    RungeKutta4,
    RungeKuttaFehlberg45,
    Taylor2,
    Taylor3,
    Taylor4,
)

# Test problem: y' = y - t^2 + 1, y(0) = 0.5, exact solution below.
T0, Y0, TF = 0.0, 0.5, 2.0


def f(y, t):
    return y - t**2 + 1


def df(y, t):  # total derivative of f along the solution
    return f(y, t) - 2 * t


def ddf(y, t):
    return f(y, t) - 2 * t - 2


def exact(t):
    return (t + 1) ** 2 - 0.5 * math.exp(t)


def make(method, **extra):
    if method is Taylor2:
        return Taylor2(f=f, df=df, y0=Y0, t0=T0, **extra)
    if method is Taylor3:
        return Taylor3(f=f, df=df, ddf=ddf, y0=Y0, t0=T0, **extra)
    if method is Taylor4:
        return Taylor4(f=f, df=df, ddf=ddf, dddf=ddf, y0=Y0, t0=T0, **extra)
    if method in (AdamsMoulton3, AdamsMoulton4, AdamsMoulton5):
        # Tight tolerance for the implicit solve, so it does not limit the order.
        return method(f=f, y0=Y0, t0=T0, tol=1e-14, **extra)
    return method(f=f, y0=Y0, t0=T0, **extra)


def final_error(method, h):
    return abs(make(method).solve(tf=TF, h=h)[-1].y - exact(TF))


# (method, theoretical order of convergence)
METHODS = [
    (Euler, 1),
    (Heun, 2),
    (Taylor2, 2),
    (Taylor3, 3),
    (Taylor4, 4),
    (RungeKutta2, 2),
    (RungeKutta3, 3),
    (RungeKutta4, 4),
    (AdamsBashforth2, 2),
    (AdamsBashforth3, 3),
    (AdamsBashforth4, 4),
    (AdamsMoulton3, 3),
    (AdamsMoulton4, 4),
    (AdamsMoulton5, 5),
    (AdamsBashforthMoulton3, 3),
    (AdamsBashforthMoulton4, 4),
]


@pytest.mark.parametrize("method, order", METHODS)
def test_method_converges_to_the_exact_solution(method, order):
    h = 0.025
    assert final_error(method, h) < 5 * h**order


@pytest.mark.parametrize("method, order", METHODS)
def test_method_has_its_theoretical_order(method, order):
    e1, e2 = final_error(method, 0.05), final_error(method, 0.025)
    observed = math.log2(e1 / e2)
    assert observed == pytest.approx(order, abs=0.35)


@pytest.mark.parametrize("method", [m for m, _ in METHODS])
def test_solution_starts_at_the_initial_condition_and_ends_at_tf(method):
    results = make(method).solve(tf=TF, h=0.1)
    assert (results[0].t, results[0].y, results[0].error) == (T0, Y0, None)
    assert results[-1].t == pytest.approx(TF)
    assert len(results) == 21


def test_rkf45_starts_at_the_initial_condition():
    results = RungeKuttaFehlberg45(f=f, y0=Y0, t0=T0, error_criterion=EmbeddedError()).solve(
        tf=TF, h=0.1
    )
    assert (results[0].t, results[0].y, results[0].error) == (T0, Y0, None)


def test_system_of_equations():
    # y'' = -y as a first-order system; y(t) = sin(t)
    def harmonic(y, t):
        return np.array([y[1], -y[0]])

    results = RungeKutta4(f=harmonic, y0=np.array([0.0, 1.0]), t0=0.0).solve(tf=1.0, h=0.01)
    np.testing.assert_allclose(results[-1].y, [math.sin(1.0), math.cos(1.0)], atol=1e-9)


@pytest.mark.parametrize("method", [RungeKutta4, AdamsBashforth3, AdamsMoulton4])
def test_end_time_must_be_reachable_with_fixed_steps(method):
    with pytest.raises(ValueError, match="multiple"):
        make(method).solve(tf=1.0, h=0.3)


@pytest.mark.parametrize("h", [0.0, -0.1])
def test_step_must_be_positive(h):
    with pytest.raises(ValueError):
        Euler(f=f, y0=Y0, t0=T0).solve(tf=TF, h=h)


def test_grid_has_no_floating_point_drift():
    # np.arange(1.0, 1.3 + 0.1, 0.1) yields an extra point past 1.3
    results = Euler(f=f, y0=1.0, t0=1.0).solve(tf=1.3, h=0.1)
    assert len(results) == 4  # t0 and three steps
    assert results[-1].t == 1.3


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_initial_condition_check_rejects_singular_rhs():
    with pytest.raises(ValueError):
        Euler(f=lambda y, t: 1 / y, y0=0.0, t0=0.0)


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_initial_condition_check_can_be_disabled():
    Euler(f=lambda y, t: 1 / y, y0=0.0, t0=0.0, check_cond=False)


def test_rkf45_reaches_tf_within_tolerance():
    results = RungeKuttaFehlberg45(f=f, y0=Y0, t0=T0, error_criterion=EmbeddedError()).solve(
        tf=TF, h=0.1, tol=1e-8
    )
    assert results[-1].t == pytest.approx(TF)
    assert results[-1].y == pytest.approx(exact(TF), abs=1e-6)
    assert all(r.error <= 1e-8 for r in results[1:])


@pytest.mark.parametrize("method", [Euler, RungeKutta4, AdamsBashforth3, AdamsMoulton4])
def test_fixed_step_solver_with_global_error(method):
    results = make(method, error_criterion=GlobalErrorToKnownSolution(exact)).solve(tf=TF, h=0.1)
    for r in results:
        if r.error is not None:  # multi-step methods also report the initial point
            assert r.error == pytest.approx(abs(r.y - exact(r.t)))
    assert results[-1].error is not None


def test_condition_checks_do_not_touch_the_global_random_state():
    np.random.seed(123)
    expected = np.random.rand(3)

    np.random.seed(123)
    Euler(f=f, y0=Y0, t0=T0)
    RungeKutta4(f=lambda y, t: -y, y0=np.array([1.0, 2.0]), t0=T0)
    np.testing.assert_array_equal(np.random.rand(3), expected)


def test_condition_checks_are_reproducible():
    # A borderline function must always get the same verdict.
    def verdict():
        try:
            Euler(f=lambda y, t: 1e5 * y, y0=1.0, t0=0.0)
            return "accepted"
        except ValueError:
            return "rejected"

    assert len({verdict() for _ in range(5)}) == 1


@pytest.mark.parametrize(
    "method", [Euler, Heun, RungeKutta4, AdamsBashforth3, AdamsMoulton4, AdamsBashforthMoulton4]
)
def test_richardson_estimates_the_actual_global_error(method):
    results = make(method, error_criterion=RichardsonExtrapolationError()).solve(tf=TF, h=0.05)
    assert results[0].error is None
    actual = abs(results[-1].y - exact(TF))
    assert results[-1].error == pytest.approx(actual, rel=0.05)


def test_richardson_does_not_change_the_solution():
    plain = RungeKutta4(f=f, y0=Y0, t0=T0).solve(tf=TF, h=0.1)
    with_error = RungeKutta4(
        f=f, y0=Y0, t0=T0, error_criterion=RichardsonExtrapolationError()
    ).solve(tf=TF, h=0.1)
    assert [r.y for r in plain] == [r.y for r in with_error]


@pytest.mark.parametrize("method", [Euler, RungeKutta4, AdamsBashforth3])
def test_embedded_error_is_only_for_rkf45(method):
    with pytest.raises(ValueError, match="RungeKuttaFehlberg45"):
        make(method, error_criterion=EmbeddedError())
