# NumProbMethods

[![CI](https://github.com/Oriol342/numeric-methods-lib/actions/workflows/ci.yml/badge.svg)](https://github.com/Oriol342/numeric-methods-lib/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Llibreria de mètodes numèrics i probabilístics implementada en Python.

El projecte se centra en:

* integració numèrica
* interpolació
* equacions diferencials ordinàries (EDO)
* estimació de l'error i anàlisi de la convergència

La llibreria es va desenvolupar durant el grau de *Matemàtica Computacional i Analítica de Dades* a la Universitat Autònoma de Barcelona (UAB).

> **Estat del projecte:** finalitzat. La llibreria compleix el seu objectiu original i no està en desenvolupament actiu. Les idees de l'apartat [Millores futures](#millores-futures) potser es reprendran algun dia, però no hi ha cap full de ruta.

English version: [README.md](README.md)

---

# Instal·lació

El projecte es gestiona amb [uv](https://docs.astral.sh/uv/) i requereix Python 3.10 o superior. L'única dependència en temps d'execució és NumPy.

```bash
git clone <url-del-repositori>
cd numeric-methods-lib
uv sync
```

`uv sync` crea un entorn virtual a `.venv/` amb les versions exactes fixades a `uv.lock`.

Els mòduls són a l'arrel del repositori (`integration`, `interpolation`, `ode`, `error`, `helpers`), de manera que els scripts s'executen des de la carpeta arrel:

```bash
uv run main.py
```

Sense uv, qualsevol entorn amb NumPy funciona: `pip install numpy` i després `python main.py`.

---

# Funcionalitats

## Integració numèrica

Famílies implementades:

* Mètodes de Newton–Cotes
* Quadratura gaussiana
* Integració de Monte Carlo

Modes d'execució disponibles:

* Avaluació de la regla simple
* Integració composta
* Iteració adaptativa fins a convergència

Criteris d'error disponibles:

* Error absolut
* Error relatiu
* Error respecte d'un valor exacte conegut
* Estimació de l'error teòric

La funció a integrar s'avalua en tots els punts de cop quan accepta arrays de NumPy (`np.exp`, `lambda x: x**2`...), cosa que és molt més ràpida. Les funcions que només accepten escalars (`math.exp`, una funció amb un `if` sobre `x`...) també funcionen: s'avaluen punt per punt.

Gauss–Chebyshev i Gauss–Hermite calculen integrals *amb pes* i només admeten el mode `SIMPLE` (augmenteu `degree` per obtenir més precisió), ja que la seva funció de pes no es pot dividir en subintervals:

* Gauss–Chebyshev: ∫ₐᵇ f(x) / √((x − a)(b − x)) dx.
* Gauss–Hermite: ∫ f(x)·e^(−x²) dx sobre tota la recta real, de manera que es crida sense límits: `GaussHermite(5).integrate(f)`.

El mostreig per importància també només admet el mode `SIMPLE` (augmenteu `samples` per obtenir més precisió): `g_pdf` és una densitat sobre tot l'interval, no sobre cada subinterval.

---

## Interpolació polinòmica

Mètodes d'interpolació implementats:

* Interpolació de Newton
* Interpolació de Lagrange
* Interpolació de Lagrange baricèntrica
* Interpolació de Vandermonde
* Interpolació d'Hermite

L'interpolant resultant es pot avaluar en un sol punt (retorna un `float`) o en una llista o array de NumPy de punts de qualsevol forma (retorna un array de la mateixa forma), cosa que en facilita la representació gràfica:

```python
xs = np.linspace(0, 2, 200)
plt.plot(xs, result(xs))
```

Criteris d'error disponibles:

* Error màxim
* Error quadràtic mitjà
* Error teòric

---

## Equacions diferencials ordinàries

Marc per resoldre problemes de valor inicial (PVI / problemes de Cauchy).

Mètodes implementats:

* Mètodes de Taylor
* Mètodes de Runge-Kutta
* Mètodes d'Adams-Bashforth
* Mètodes d'Adams-Moulton
* Mètodes d'Adams-Bashforth-Moulton
* Mètode de Runge-Kutta-Fehlberg

`solve()` retorna un resultat per a cada punt de la malla, començant per la condició inicial `(t0, y0)`, que té error `None`.

Amb `RichardsonExtrapolationError`, el solucionador també resol el problema amb pas `h/2` i estima l'error de cada punt com a 2ᵖ·|y_h − y_{h/2}| / (2ᵖ − 1), on p és l'ordre del mètode. `EmbeddedError` necessita una parella de mètodes encastats, de manera que només l'accepta el solucionador adaptatiu RKF45. Els solucionadors de pas fix requereixen que `tf - t0` sigui un múltiple enter del pas `h`, perquè l'últim punt caigui exactament a `tf`; altrament, `solve()` llança un `ValueError`. El solucionador adaptatiu RKF45 no té aquesta restricció.

Criteris d'error disponibles:

* Error global
* Error encastat (*embedded*)
* Error per extrapolació de Richardson

---

## Arquitectura extensible

La llibreria està dissenyada al voltant de classes base abstractes i components reutilitzables.

Es poden afegir mètodes nous amb molt poc codi repetitiu estenent:

* les classes base d'integració
* les classes base d'interpolació
* les classes base dels solucionadors d'EDO
* els criteris d'error

---

# Estructura del projecte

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

# Mètodes disponibles

## Mètodes de Newton–Cotes

| Mètode                  | Estat |
| ----------------------- | ----- |
| Regla del trapezi       | [X]   |
| Regla de Simpson        | [X]   |
| Regla de Simpson 3/8    | [X]   |
| Regla de Boole          | [X]   |

---

## Quadratura gaussiana

| Mètode          | Estat |
| --------------- | ----- |
| Gauss–Legendre  | [X]   |
| Gauss–Chebyshev | [X]   |
| Gauss–Hermite   | [X]   |

---

## Integració de Monte Carlo

| Mètode                         | Estat |
| ------------------------------ | ----- |
| Mitjana mostral (*Sample Mean*) | [X]   |
| Encert o error (*Hit-or-Miss*)  | [X]   |
| Mostreig per importància        | [X]   |

---

## Interpolació polinòmica

| Mètode                 | Estat |
| ---------------------- | ----- |
| Newton                 | [X]   |
| Lagrange               | [X]   |
| Lagrange baricèntric   | [X]   |
| Lagrange (Vandermonde) | [X]   |
| Hermite                | [X]   |

---

## Solucionadors d'EDO

| Mètode                                  | Estat |
| --------------------------------------- | ----- |
| Euler                                   | [X]   |
| Heun                                    | [X]   |
| Taylor de segon ordre                   | [X]   |
| Taylor de tercer ordre                  | [X]   |
| Taylor de quart ordre                   | [X]   |
| Runge-Kutta de segon ordre              | [X]   |
| Runge-Kutta de tercer ordre             | [X]   |
| Runge-Kutta de quart ordre              | [X]   |
| Adams-Bashforth de segon ordre          | [X]   |
| Adams-Bashforth de tercer ordre         | [X]   |
| Adams-Bashforth de quart ordre          | [X]   |
| Adams-Moulton de tercer ordre           | [X]   |
| Adams-Moulton de quart ordre            | [X]   |
| Adams-Moulton de cinquè ordre           | [X]   |
| Adams-Bashforth-Moulton de tercer ordre | [X]   |
| Adams-Bashforth-Moulton de quart ordre  | [X]   |
| Runge-Kutta-Fehlberg (RKF45)            | [X]   |


---

# Criteris d'error

La llibreria separa els mètodes numèrics dels criteris de convergència.

Això permet avaluar un mateix mètode d'integració amb models d'error diferents.

Els criteris d'error es divideixen en criteris iteratius (fets servir pels mètodes d'integració i d'EDO) i criteris d'interpolació.

## Errors iteratius

| Error                              | Estat |
| ---------------------------------- | ----- |
| Absolut                            | [X]   |
| Relatiu                            | [X]   |
| Absolut respecte d'un valor conegut | [X]   |
| Teòric específic de cada mètode    | [X]   |

## Errors d'EDO

| Error                       | Estat |
| --------------------------- | ----- |
| Global                      | [X]   |
| Encastat                    | [X]   |
| Extrapolació de Richardson  | [X]   |

## Errors d'interpolació

| Error                       | Estat |
| --------------------------- | ----- |
| Màxim                       | [X]   |
| Quadràtic mitjà             | [X]   |
| Teòric                      | [X]   |


---

# Modes d'integració

El marc d'integració admet diversos modes d'execució mitjançant `IntegrationMode`.

## SIMPLE

Aplica el mètode una sola vegada sobre l'interval `[a,b]`.

Exemple:

```python
from integration.newton_cotes import Simpson
from integration import IntegrationMode

method = Simpson(mode=IntegrationMode.SIMPLE)
```

---

## FIXED_N

Fa servir un nombre fix de subintervals.

```python
method = Simpson(mode=IntegrationMode.FIXED_N)

result = method.integrate(f, a, b, n=100)
```

---

## ADAPTIVE

Refina automàticament l'aproximació fins que convergeix: el nombre de subintervals es dobla a cada iteració (`n0, 2·n0, 4·n0, …`) fins que el criteri d'error queda per sota de `tol`.

* Cal un `error_criterion`; sense, `integrate()` llança un `ValueError`.
* `max_iter` (20 per defecte) és el nombre màxim de refinaments. A més, `n` està limitat per `IntegrationMethod.MAX_SUBINTERVALS` (2²², comptat en mostres totals a Monte Carlo).
* Si no s'arriba a `tol`, s'emet un `RuntimeWarning` i es retornen totes les aproximacions calculades.

```python
from error import AbsoluteDifferenceError

method = Simpson(
    mode=IntegrationMode.ADAPTIVE,
    error_criterion=AbsoluteDifferenceError(),  # Necessari en mode ADAPTIVE
    tol=1e-10,
)
```

---

# Visualització dels resultats

La llibreria ofereix tres maneres d'examinar les solucions generades pels mètodes numèrics:

* **`show()`**: és la manera estàndard de mostrar resultats. Rep la sortida de qualsevol mètode implementat i n'imprimeix una versió ben formatada directament al terminal.
* **`compare()`**: serveix per avaluar dos o més resultats un al costat de l'altre. Genera una taula comparativa de totes les sortides dels mètodes indicats.
  * **Sortida**: la taula resultant s'imprimeix al terminal i també es desa en un fitxer `.txt` per consultar-la més endavant.
  * **Ús**: per a més informació sobre el format de l'entrada, consulteu el *docstring* de la funció.
* **`to_arrays()`**: converteix una llista de resultats en arrays de NumPy, a punt per dibuixar amb matplotlib. Retorna `(t, y, error)` per a una solució d'EDO i `(n, value, error)` per a una integració; els errors que no s'han calculat es converteixen en `NaN`.

```python
import matplotlib.pyplot as plt
from helpers import to_arrays

t, y, error = to_arrays(solver.solve(tf=2, h=0.1))
plt.plot(t, y)

n, value, error = to_arrays(method.integrate(f, a, b))  # mode ADAPTIVE
plt.loglog(n, error)
```

---

# Exemples d'ús

Executeu els exemples des de l'arrel del repositori, per exemple enganxant-los a `main.py` i executant `uv run main.py`.

## Exemple 1 — Mètode de Simpson compost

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

## Exemple 2 — Regla del trapezi adaptativa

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

## Exemple 3 — Integració de Monte Carlo simple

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

## Exemple 4 — Interpolació polinòmica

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

## Exemple 5 — Resolució d'una EDO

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

## Exemple 6 — Comparar 3 solucions d'una EDO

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

additional_info = {  # opcional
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

# Filosofia de disseny

El projecte prioritza:

* La claredat educativa
* La transparència matemàtica
* La modularitat
* L'extensibilitat
* La gestió explícita de la convergència

L'objectiu no és només oferir implementacions, sinó també exposar el funcionament numèric intern de cada mètode.

---

# Millores futures

Algunes ampliacions previstes:

* Integració de Romberg
* Interpolació per *splines*
* Monte Carlo multidimensional
* Conjunt de *benchmarks*
* Més cobertura de tests
* Generació de documentació

---

# Tests

Els tests fan servir [pytest](https://docs.pytest.org/), que `uv sync` instal·la amb les dependències de desenvolupament:

```bash
uv run pytest
```

Els tests comproven les propietats matemàtiques de cada mètode, no sortides fixes:

* **Integració:** grau d'exactitud de cada regla de Newton–Cotes i gaussiana, ordre de convergència observat de les regles compostes, criteri d'aturada adaptatiu, cotes d'error teòriques i reproductibilitat de Monte Carlo amb una llavor.
* **Interpolació:** tots els mètodes passen pels nodes, reprodueixen un polinomi del grau corresponent i construeixen el mateix polinomi.
* **EDO:** cada solucionador convergeix a la solució exacta d'un problema de prova amb el seu ordre teòric, a més de sistemes d'equacions i l'RKF45 adaptatiu.
* **Criteris d'error i utilitats:** les fórmules dels criteris d'error i la sortida de `show()` i `compare()`.

---

# Desenvolupament

A més de pytest, les dependències de desenvolupament inclouen dues comprovacions estàtiques:

* [Ruff](https://docs.astral.sh/ruff/) per al *linting* i el format (configurat a `pyproject.toml`).
* [Import Linter](https://import-linter.readthedocs.io/) per garantir l'arquitectura: les famílies de mètodes (`integration`, `interpolation`, `ode`) depenen d'`error`, mai a l'inrevés, i mai l'una de l'altra.

```bash
uv run ruff check .          # linting
uv run ruff format .         # format
uv run lint-imports          # contractes d'arquitectura
uv run pytest                # tests
```

Totes quatre s'executen a GitHub Actions a cada *push* (`.github/workflows/ci.yml`).

---

# Contribucions

El projecte no es manté activament, però les incidències (*issues*), suggeriments i correccions són benvinguts.

Àrees de contribució recomanades:

* millores d'estabilitat numèrica
* optimització del rendiment
* mètodes numèrics addicionals
* millores de la documentació
* infraestructura de tests

---

# Llicència

Aquest projecte es publica sota la [llicència MIT](LICENSE).

Es va escriure principalment amb finalitats educatives i de recerca.
