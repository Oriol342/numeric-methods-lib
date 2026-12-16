# NumProbMethods

[![CI](https://github.com/Oriol342/numeric-methods-lib/actions/workflows/ci.yml/badge.svg)](https://github.com/Oriol342/numeric-methods-lib/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Numerical and probabilistic methods library implemented in Python.

The project focuses on:

* numerical integration
* interpolation
* ordinary differential equations (ODEs)
* error estimation and convergence analysis

The library was developed during the *Computational Mathematics and Data Analytics* degree at the Universitat Autònoma de Barcelona (UAB).

> **Project status:** finished. The library is complete for its original purpose and is not under active development. The ideas listed in [Future Improvements](#future-improvements) may be picked up at some point, but there is no roadmap.

Catalan version: [README-catalan.md](README-catalan.md)

---

# Installation

The project is managed with [uv](https://docs.astral.sh/uv/) and requires Python 3.10 or newer. Its only runtime dependency is NumPy.

```bash
git clone <repository-url>
cd numeric-methods-lib
uv sync
```

`uv sync` creates a virtual environment in `.venv/` with the exact versions pinned in `uv.lock`.

The modules live at the repository root (`integration`, `interpolation`, `ode`, `error`, `helpers`), so scripts are run from the root folder:

```bash
uv run main.py
```

Without uv, any environment with NumPy works: `pip install numpy`, then `python main.py`.

---

# Features

## Numerical Integration

Implemented families:

* Newton–Cotes methods
* Gaussian quadrature
* Monte Carlo integration

Supported execution modes:

* Simple rule evaluation
* Composite integration
* Adaptive convergence iteration

Supported error criteria:

* Absolute error
* Relative error
* Error with respect to a known exact value
* Theoretical error estimation

The integrand is evaluated on all the points at once when it accepts NumPy arrays (`np.exp`, `lambda x: x**2`...), which is much faster. Functions that only accept scalars (`math.exp`, a function with an `if` on `x`...) also work: they are evaluated point by point.

Gauss–Chebyshev and Gauss–Hermite compute *weighted* integrals and only support the `SIMPLE` mode (increase `degree` for more accuracy), since their weight function does not split into subintervals:

* Gauss–Chebyshev: ∫ₐᵇ f(x) / √((x − a)(b − x)) dx.
* Gauss–Hermite: ∫ f(x)·e^(−x²) dx over the whole real line, so it is called without bounds: `GaussHermite(5).integrate(f)`.

Importance sampling also only supports the `SIMPLE` mode (increase `samples` for more accuracy): `g_pdf` is a density on the whole interval, not on each subinterval.

---

## Polynomial Interpolation

Implemented interpolation approaches:

* Newton interpolation
* Lagrange interpolation
* Barycentric Lagrange interpolation
* Vandermonde interpolation
* Hermite interpolation

The resulting interpolant can be evaluated at a single point (returns a `float`) or at a list or NumPy array of points of any shape (returns an array of the same shape), which makes plotting straightforward:

```python
xs = np.linspace(0, 2, 200)
plt.plot(xs, result(xs))
```

Supported error criteria:

* Max error
* Mean squared error
* Theoretical error

---

## Ordinary Differential Equations

Framework for solving initial value problems (IVPs / Cauchy problems).

Implemented methods:

* Taylor methods
* Runge-Kutta methods
* Adams-Bashforth methods
* Adams-Moulton methods
* Adams-Bashforth-Moulton methods
* Runge-Kutta-Fehlberg method

`solve()` returns one result per grid point, starting with the initial condition `(t0, y0)`, whose error is `None`.

With `RichardsonExtrapolationError`, the solver also solves the problem with step `h/2` and estimates the error of each point as 2ᵖ·|y_h − y_{h/2}| / (2ᵖ − 1), where p is the order of the method. `EmbeddedError` needs an embedded pair of methods, so it is only accepted by the adaptive RKF45 solver. Fixed-step solvers require `tf - t0` to be an integer multiple of the step `h`, so that the last point lands exactly on `tf`; otherwise `solve()` raises `ValueError`. The adaptive RKF45 solver has no such restriction.

Supported error criteria:

* Global error
* Embedded error
* Richardson Extrapolation error

---

## Extensible Architecture

The library is designed around abstract base classes and reusable components.

New methods can be added with minimal boilerplate by extending:

* integration base classes
* interpolation base classes
* ODE solver base classes
* error criteria

---

# Project Structure

```text
numeric-methods-lib/
│
├── main.py
├── helpers.py
├── pyproject.toml
├── uv.lock
├── LICENSE
├── README.md
├── README-catalan.md
│
├── error/
│   ├── base.py
│   ├── gaussian_theoretical_errors.py
│   ├── interpolation_errors.py
│   ├── monte_carlo_theoretical_errors.py
│   ├── newton_cotes_theoretical_errors.py
│   ├── ode_errors.py
│   └── relative_absolute_errors.py
│
├── integration/
│   ├── base.py
│   │
│   ├── gaussian/
│   │   ├── base.py
│   │   ├── gauss_legendre.py
│   │   ├── gauss_chebyshev.py
│   │   └── gauss_hermite.py
│   │
│   ├── monte_carlo/
│   │   ├── base.py
│   │   ├── sample_mean.py
│   │   ├── hit_or_miss.py
│   │   └── importance_sampling.py
│   │
│   └── newton_cotes/
│       ├── base.py
│       ├── trapezoidal.py
│       ├── simpson.py
│       ├── three_eighths.py
│       └── boole.py
│
├── interpolation/
│   ├── base.py
│   │
│   └── polynomial/
│       ├── base.py
│       ├── lagrange.py
│       ├── lagrange_barycentric.py
│       ├── lagrange_vandermonde.py
│       ├── newton.py
│       └── hermite.py
│
└── ode/
    ├── base.py
    │
    └── cauchy_problem_solver/
        ├── base.py
        │
        ├── adaptive_methods/
        │   └── RKF45.py
        │
        ├── one_step_methods/
        │   ├── euler.py
        │   ├── heun.py
        │   ├── RK2.py
        │   ├── RK3.py
        │   ├── RK4.py
        │   ├── taylor2.py
        │   ├── taylor3.py
        │   └── taylor4.py
        │
        ├── multi_step_explicit_methods/
        │   ├── AB2.py
        │   ├── AB3.py
        │   └── AB4.py
        │
        ├── multi_step_implicit_methods/
        │   ├── AM3.py
        │   ├── AM4.py
        │   └── AM5.py
        │
        └── multi_step_predictor_corrector/
            ├── ABM3.py
            └── ABM4.py
│
└── tests/
    ├── test_integration.py
    ├── test_interpolation.py
    ├── test_ode.py
    ├── test_errors.py
    └── test_helpers.py
```

---

# Supported Methods

## Newton–Cotes Methods

| Method           | Status |
| ---------------- | ------ |
| Trapezoidal Rule | [X]    |
| Simpson Rule     | [X]    |
| Simpson 3/8 Rule | [X]    |
| Boole Rule       | [X]    |

---

## Gaussian Quadrature

| Method          | Status |
| --------------- | ------ |
| Gauss–Legendre  | [X]    |
| Gauss–Chebyshev | [X]    |
| Gauss–Hermite   | [X]    |

---

## Monte Carlo Integration

| Method              | Status |
| ------------------- | ------ |
| Sample Mean         | [X]    |
| Hit-or-Miss         | [X]    |
| Importance Sampling | [X]    |

---

## Polynomial Interpolation

| Method               | Status |
| -------------------- | ------ |
| Newton               | [X]    |
| Lagrange             | [X]    |
| Barycentric Lagrange | [X]    |
| Vandermonde Lagrange | [X]    |
| Hermite              | [X]    |

---

## ODE Solvers

| Method                               | Status |
| -------------------------------------| ------ |
| Euler                                | [X]    |
| Heun                                 | [X]    |
| Second-order Taylor                  | [X]    |
| Third-order Taylor                   | [X]    |
| Fourth-order Taylor                  | [X]    |
| Second-order Runge-Kutta             | [X]    |
| Third-order Runge-Kutta              | [X]    |
| Fourth-order Runge-Kutta             | [X]    |
| Second-order Adams-Bashforth         | [X]    |
| Third-order Adams-Bashforth          | [X]    |
| Fourth-order Adams-Bashforth         | [X]    |
| Third-order Adams-Moulton            | [X]    |
| Fourth-order Adams-Moulton           | [X]    |
| Fifth-order Adams-Moulton            | [X]    |
| Third-order Adams-Bashforth-Moulton  | [X]    |
| Fourth-order Adams-Bashforth-Moulton | [X]    |
| Runge-Kutta-Fehlberg (RKF45)         | [X]    |


---

# Error Criteria

The library separates numerical methods from convergence criteria.

This allows the same integration method to be evaluated using different error models.

The error criteria are divided into iterative criteria (used by integration and ODE methods) and interpolation criteria.

## Iterative errors

| Error                       | Status |
| --------------------------- | ------ |
| Absolute                    | [X]    |
| Relative                    | [X]    |
| Absolute to known value     | [X]    |
| Method-specific theoretical | [X]    |

## ODE errors

| Error                       | Status |
| --------------------------- | ------ |
| Global                      | [X]    |
| Embedded                    | [X]    |
| Richardson Extrapolation    | [X]    |

## Interpolation errors

| Error                       | Status |
| --------------------------- | ------ |
| Max                         | [X]    |
| Mean squared                | [X]    |
| Theoretical                 | [X]    |


---

# Integration Modes

The integration framework supports multiple execution modes through `IntegrationMode`.

## SIMPLE

Applies the method once over the interval `[a,b]`.

Example:

```python
from integration.newton_cotes import Simpson
from integration import IntegrationMode

method = Simpson(mode=IntegrationMode.SIMPLE)
```

---

## FIXED_N

Uses a fixed number of subintervals.

```python
method = Simpson(mode=IntegrationMode.FIXED_N)

result = method.integrate(f, a, b, n=100)
```

---

## ADAPTIVE

Automatically refines the approximation until convergence: the number of subintervals doubles at every iteration (`n0, 2·n0, 4·n0, …`) until the error criterion falls below `tol`.

* An `error_criterion` is required; without one, `integrate()` raises `ValueError`.
* `max_iter` (default 20) is the maximum number of refinements. `n` is also capped at `IntegrationMethod.MAX_SUBINTERVALS` (2²², counted in total samples for Monte Carlo).
* If `tol` is not reached, a `RuntimeWarning` is emitted and all the approximations computed are returned.

```python
from error import AbsoluteDifferenceError

method = Simpson(
    mode=IntegrationMode.ADAPTIVE,
    error_criterion=AbsoluteDifferenceError(),  # Needed for ADAPTIVE mode
    tol=1e-10,
)
```

---

# Result Visualization

The library offers three ways to inspect the solutions generated by the numerical methods:

* **`show()`**: This is the standard way to display results. It takes the output of any implemented method and prints a neatly formatted version directly to the terminal.
* **`compare()`**: Use this function to evaluate two or more results side by side. It generates a comparison table for all provided method outputs. 
  * **Output**: The resulting table is both printed to the terminal and saved as a `.txt` file for future reference.
  * **Usage**: For detailed information on input formatting, please refer to the function's docstring.
* **`to_arrays()`**: Converts a list of results into NumPy arrays, ready to plot with matplotlib. It returns `(t, y, error)` for an ODE solution and `(n, value, error)` for an integration; missing errors become `NaN`.

```python
import matplotlib.pyplot as plt
from helpers import to_arrays

t, y, error = to_arrays(solver.solve(tf=2, h=0.1))
plt.plot(t, y)

n, value, error = to_arrays(method.integrate(f, a, b))  # ADAPTIVE mode
plt.loglog(n, error)
```

---

# Usage Examples

Run the examples from the repository root, e.g. by pasting them into `main.py` and running `uv run main.py`.

## Example 1 — Composite Simpson Method

```python
from integration.newton_cotes import Simpson
from integration import IntegrationMode
from helpers import show, compare


def f(x):
    return x**4


method = Simpson(mode=IntegrationMode.FIXED_N)

result = method.integrate(f=f, a=1, b=2, n=20)

show(result)
```

---

## Example 2 — Adaptive Trapezoidal Rule

```python
from integration.newton_cotes import Trapezoidal
from integration import IntegrationMode
from error import TrapezoidalTheoreticalError
from helpers import show, compare


def f(x):
    return x**2


function_bound = 2

method = Trapezoidal(
    mode=IntegrationMode.ADAPTIVE,
    error_criterion=TrapezoidalTheoreticalError(bound=function_bound),
    tol=1e-4,
)

result = method.integrate(f=f, a=0, b=1)

show(result)
```

---

## Example 3 — Simple Monte Carlo Integration

```python
from integration.monte_carlo import SampleMean
from integration import IntegrationMode
from helpers import show, compare


def f(x):
    return x**2


random_seed = 123

method = SampleMean(mode=IntegrationMode.SIMPLE, error_criterion=None, seed=random_seed)

result = method.integrate(f=f, a=0, b=1, samples=10000)

show(result)
```

---

## Example 4 — Polynomial Interpolation

```python
from interpolation.polynomial import LagrangeInterpolation
from error import MaxInterpolationError
from helpers import show, compare

x_nodes = [0, 1, 2]
y_nodes = [1, 3, 5]


def true_f(x):
    return 2 * x + 1


error_criterion = MaxInterpolationError(true_function=true_f)

method = LagrangeInterpolation(error_criterion=error_criterion)

result = method.fit(x_nodes=x_nodes, y_nodes=y_nodes)

show(result)
```

---

## Example 5 — ODE Solver

```python
from ode.cauchy_problem_solver import Euler
from helpers import show, compare


def f(y, t):
    return y - t**2 + 1


solver = Euler(f=f, t0=0, y0=0.5)

solution = solver.solve(tf=2, h=0.1)

show(solution)
```

---

## Example 6 — Compare 3 ODE solutions

```python
from ode.cauchy_problem_solver import Euler, RungeKutta4, AdamsMoulton3
from helpers import show, compare


def f(y, t):
    return y - t**2 + 1


solver1 = Euler(f=f, t0=0, y0=0.5)

solver2 = RungeKutta4(f=f, t0=0, y0=0.5)

solver3 = AdamsMoulton3(f=f, t0=0, y0=0.5)

solution1 = solver1.solve(tf=2, h=0.1)

solution2 = solver2.solve(tf=2, h=0.1)

solution3 = solver3.solve(tf=2, h=0.1)

additional_info = {  # optional
    "f": "y - t**2 + 1",
    "t0": 0,
    "y0": 0.5,
}

compare(
    [(solver1, solution1), (solver2, solution2), (solver3, solution3)],
    additional_info=additional_info,
    filename="Results.txt",
)
```
---

# Design Philosophy

The project prioritizes:

* Educational clarity
* Mathematical transparency
* Modularity
* Extensibility
* Explicit convergence handling

The goal is not only to provide implementations, but also to expose the internal numerical workflow of each method.

---

# Future Improvements

Planned additions include:

* Romberg integration
* Spline interpolation
* Multidimensional Monte Carlo
* Benchmark suite
* Broader test coverage
* Documentation generation

---

# Testing

The test suite uses [pytest](https://docs.pytest.org/) and is installed with the development dependencies by `uv sync`:

```bash
uv run pytest
```

The tests check the mathematical properties of each method rather than fixed outputs:

* **Integration:** degree of exactness of every Newton–Cotes and Gaussian rule, observed convergence order of the composite rules, adaptive stopping, theoretical error bounds, and reproducibility of Monte Carlo with a seed.
* **Interpolation:** every method passes through the nodes, reproduces a polynomial of matching degree, and all methods build the same polynomial.
* **ODEs:** every solver converges to the exact solution of a test problem with its theoretical order, plus systems of equations and adaptive RKF45.
* **Error criteria and helpers:** the formulas of the error criteria, and the output of `show()` and `compare()`.

---

# Development

Besides pytest, the development dependencies include two static checks:

* [Ruff](https://docs.astral.sh/ruff/) for linting and formatting (configured in `pyproject.toml`).
* [Import Linter](https://import-linter.readthedocs.io/) to enforce the architecture: the method families (`integration`, `interpolation`, `ode`) depend on `error`, never the other way round, and never on each other.

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run lint-imports          # architecture contracts
uv run pytest                # tests
```

All four run on GitHub Actions on every push (`.github/workflows/ci.yml`).

---

# Contributing

The project is not actively maintained, but issues, suggestions and corrections are welcome.

Recommended contribution areas:

* numerical stability improvements
* performance optimization
* additional numerical methods
* documentation improvements
* testing infrastructure

---

# License

This project is released under the [MIT License](LICENSE).

It was written primarily for educational and research purposes.
