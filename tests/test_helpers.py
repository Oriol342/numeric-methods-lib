import math

import numpy as np
import pytest

from error import AbsoluteDifferenceError
from helpers import compare, show, to_arrays
from integration import IntegrationMode, Simpson, Trapezoidal
from interpolation.polynomial import NewtonInterpolation
from ode.cauchy_problem_solver import Euler, RungeKutta4


def adaptive_results():
    return Simpson(
        mode=IntegrationMode.ADAPTIVE, error_criterion=AbsoluteDifferenceError(), tol=1e-8
    ).integrate(math.exp, 0, 1)


def test_show_integration_table(capsys):
    show(adaptive_results())
    assert "1.71828" in capsys.readouterr().out


def test_show_ode_table(capsys):
    show(Euler(f=lambda y, t: y, y0=1.0, t0=0.0).solve(tf=1.0, h=0.25))
    assert capsys.readouterr().out.strip()


def test_show_interpolation(capsys):
    show(NewtonInterpolation().fit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0]))
    assert capsys.readouterr().out.strip()


def test_show_single_integration_result(capsys):
    show(Simpson(mode=IntegrationMode.FIXED_N).integrate(math.exp, 0, 1, n=4))
    assert "1.7183188419" in capsys.readouterr().out


def test_show_single_ode_result(capsys):
    last_step = Euler(f=lambda y, t: y, y0=1.0, t0=0.0).solve(tf=0.5, h=0.5)[-1]
    show([last_step])
    assert "y(0.5000000000) = 1.5000000000" in capsys.readouterr().out


def test_show_rejects_empty_and_unknown_results():
    with pytest.raises(ValueError):
        show([])
    with pytest.raises(TypeError):
        show(42)


def test_compare_ode_methods_writes_a_file(tmp_path, capsys):
    def f(y, t):
        return y - t**2 + 1

    solvers = [Euler(f=f, y0=0.5, t0=0.0), RungeKutta4(f=f, y0=0.5, t0=0.0)]
    output = tmp_path / "results.txt"
    compare([(s, s.solve(tf=1.0, h=0.25)) for s in solvers], filename=str(output))

    content = output.read_text()
    assert "Euler" in content and "RK4" in content
    assert "Euler" in capsys.readouterr().out


def test_compare_integrators_writes_a_file(tmp_path):
    output = tmp_path / "integrators.txt"
    results = [
        (method, method.integrate(math.exp, 0, 1))
        for method in (
            Trapezoidal(
                mode=IntegrationMode.ADAPTIVE, error_criterion=AbsoluteDifferenceError(), tol=1e-4
            ),
            Simpson(
                mode=IntegrationMode.ADAPTIVE, error_criterion=AbsoluteDifferenceError(), tol=1e-4
            ),
        )
    ]
    compare(results, filename=str(output))
    assert output.read_text().strip()


def test_show_single_ode_result_of_a_system(capsys):
    last_step = Euler(f=lambda y, t: -y, y0=np.array([1.0, 2.0]), t0=0.0).solve(tf=0.5, h=0.5)[-1]
    show([last_step])
    assert "y(0.5000000000) = [0.5 1. ]" in capsys.readouterr().out


def test_compare_interpolators_writes_a_file(tmp_path):
    from interpolation.polynomial import LagrangeInterpolation

    x, y = [0.0, 1.0, 2.0], [1.0, 3.0, 5.0]
    methods = [NewtonInterpolation(), LagrangeInterpolation()]
    output = tmp_path / "interpolators.txt"
    compare([(m, m.fit(x, y)) for m in methods], filename=str(output))
    assert output.read_text().strip()


def test_to_arrays_for_an_ode_solution():
    results = Euler(f=lambda y, t: y, y0=1.0, t0=0.0).solve(tf=1.0, h=0.25)
    t, y, error = to_arrays(results)
    np.testing.assert_allclose(t, [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(y, [1.25**k for k in range(5)])
    assert np.isnan(error).all()


def test_to_arrays_for_a_system():
    results = Euler(f=lambda y, t: -y, y0=np.array([1.0, 2.0]), t0=0.0).solve(tf=1.0, h=0.5)
    _, y, _ = to_arrays(results)
    assert y.shape == (3, 2)
    np.testing.assert_allclose(y[:, 1], [2.0, 1.0, 0.5])


def test_to_arrays_for_adaptive_integration():
    n, value, error = to_arrays(adaptive_results())
    assert n.dtype.kind == "i"
    assert list(n[:3]) == [2, 4, 8]
    assert np.isnan(error[0]) and error[-1] < 1e-8
    assert value[-1] == pytest.approx(math.e - 1)


def test_to_arrays_rejects_unsupported_input():
    with pytest.raises(ValueError):
        to_arrays([])
    with pytest.raises(TypeError):
        to_arrays([1, 2])
