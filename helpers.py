from collections.abc import Callable

import numpy as np

from integration import IntegrationResult
from interpolation import InterpolationResult
from ode import ODEResult

########################### SHOW FUNCTIONS ####################################


def print_integration(result: IntegrationResult, n_decimals: int = 10) -> None:
    """
    Prints an integration result.

    Parameters
    ----------
    result : IntegrationResult
        The result object.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    print("----------------------------------")
    print(f"Number of subintervals: {result.n}")
    print(f"Approximated value: {result.value:.{n_decimals}f}")

    if result.error is None:
        print("No error computed.")
    else:
        print(f"Approximation error: {result.error:.{n_decimals}f}")

    print("----------------------------------")


def print_interpolation(result: InterpolationResult, n_decimals: int = 10) -> None:
    """
    Prints an interpolation result.

    Parameters
    ----------
    result : InterpolationResult
        The result object.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    print("----------------------------------")
    print(f"Interpolator function expression: {result.expression}")
    print(f"List of coefficients: {result.coefficients}")

    if result.error is None:
        print("No error computed.")
    else:
        if isinstance(result.error, Callable):
            print("The error is given with a function, to find the error at a 't' point execute: ")
            print("error_t = InterpolationResult.error(t)")
        else:
            print(f"Interpolation error: {result.error:.{n_decimals}f}")

    print("----------------------------------")


def print_ode(result: ODEResult, n_decimals: int = 10) -> None:
    """
    Prints an ode result.

    Parameters
    ----------
    result : ODEResult
        The result object.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    print("----------------------------------")
    if np.ndim(result.y) == 0:
        y_str = f"{result.y:.{n_decimals}f}"
    else:
        y_str = np.array2string(np.asarray(result.y), precision=n_decimals)
    print(f"y({result.t:.{n_decimals}f}) = {y_str}")

    if result.error is None:
        print("No error computed.")
    else:
        print(f"Approximation error: {result.error:.{n_decimals}f}")

    print("----------------------------------")


def print_integration_table(results: list[IntegrationResult], n_decimals: int = 10):
    """
    Prints all the approximations to show convergence progress.

    Parameters
    ----------
    results : list[IntegrationResult]
        The list of result objects.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    col_width = n_decimals + 8

    header = f"{'n':^6} | {'Value':^{col_width}}"

    has_error = any(r.error is not None for r in results)
    if has_error:
        header += f" | {'Error':^{col_width}}"

    print(header)
    print("-" * len(header))

    for res in results:
        row = f"{res.n:^6d} | {res.value:^{col_width}.{n_decimals}f}"

        if has_error:
            if res.error is not None:
                row += f" | {res.error:^{col_width}.{n_decimals}f}"
            else:
                row += f" | {'-':^{col_width}}"

        print(row)


def print_ode_table(results: list[ODEResult], n_decimals: int = 10):
    """
    Prints all the approximations to show convergence progress.

    Parameters
    ----------
    results : list[ODEResult]
        The list of result objects.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    if not results:
        return

    first_y = results[0].y
    is_vector = isinstance(first_y, np.ndarray)
    y_dim = first_y.size if is_vector else 1

    col_width = n_decimals + 8

    header = f"{'t':>{col_width}}"
    if is_vector:
        for i in range(y_dim):
            header += f" | {f'y[{i}]':^{col_width}}"
    else:
        header += f" | {'y(t)':^{col_width}}"

    # Add the error column if there is one
    has_error = any(r.error is not None for r in results)
    if has_error:
        header += f" | {'Error':^{col_width}}"

    print(header)
    print("-" * len(header))

    # Print the rows
    for res in results:
        row = f"{res.t:^{col_width}.{n_decimals}f}"

        if is_vector:
            for val in res.y:
                row += f" | {val:^{col_width}.{n_decimals}f}"
        else:
            row += f" | {res.y:^{col_width}.{n_decimals}f}"

        if has_error:
            if res.error is not None:
                row += f" | {res.error:^{col_width}.{n_decimals}f}"
            else:
                row += f" | {'-':^{col_width}}"

        print(row)


def show(
    result: list[ODEResult] | list[IntegrationResult] | InterpolationResult, n_decimals: int = 10
) -> None:
    """
    Shows all information in the results.

    Parameters
    ----------
    result : list[ODEResult] | list[IntegrationResult] | InterpolationResult
        The obtained results of an integrator, interpolator or ode solver.
    n_decimals : int, default = 10
        Number of decimals shown.
    """
    if isinstance(result, list):
        if len(result) == 0:
            raise ValueError("The results are empty.")

        if isinstance(result[0], IntegrationResult):
            if len(result) > 1:
                print_integration_table(results=result, n_decimals=n_decimals)

            else:
                print_integration(result=result[0], n_decimals=n_decimals)

        elif isinstance(result[0], ODEResult):
            if len(result) > 1:
                print_ode_table(results=result, n_decimals=n_decimals)

            else:
                print_ode(result=result[0], n_decimals=n_decimals)

    elif isinstance(result, InterpolationResult):
        print_interpolation(result=result, n_decimals=n_decimals)

    else:
        raise TypeError(
            "Unsupported type of result. Supported types are list[ODEResult], list[IntegrationResult] and InterpolationResult."
        )


###############################################################################

######################### COMPARE FUNCTIONS ###################################


def compare_integrators(
    results_dict: dict[str, list[IntegrationResult]],
    filename: str,
    additional_info: dict | None = None,
    n_decimals: int = 10,
) -> None:
    """
    Generates a comparison table for 2 or more integration methods.

    Parameters
    ----------
    results_dict : dict[str, list[IntegrationResult]]
        Dictionary containing the name of the method and a list of its results for each n.
    filename : str
        Name of the file.
    additional_info : dict, optional
        Additional information of the function used, the interval bounds and
        other parameters.
    n_decimals : int, default = 10
        Number of decimals used to format floats.
    """
    if not results_dict:
        print("There are no results.")
        return

    output_lines = []

    if additional_info:
        output_lines.append("=" * 60)
        output_lines.append("ADDITIONAL INFO")
        output_lines.append("=" * 60)
        if "f" in additional_info:
            print(f"  Function f(x) : {additional_info['f']}")
        if "a" in additional_info and "b" in additional_info:
            output_lines.append(f"  Interval    : [{additional_info['a']}, {additional_info['b']}]")
        if "error_criterion" in additional_info:
            output_lines.append(f"  Error criterion used: {additional_info['error_criterion']}")
        output_lines.append("=" * 60 + "\n")

    col_width = n_decimals + 8

    header = f"{'n':^6}"
    for method_name in results_dict:
        header += (
            f" | {f'Value {method_name}':^{col_width}} | {f'Error {method_name}':^{col_width}}"
        )

    output_lines.append(header)
    output_lines.append("-" * len(header))

    mapped_results: dict[str, dict[int, IntegrationResult]] = {}
    all_n_set = set()

    for method_name, list_of_res in results_dict.items():
        mapped_results[method_name] = {res.n: res for res in list_of_res}
        all_n_set.update(res.n for res in list_of_res)

    sorted_n_values = sorted(all_n_set)

    for n in sorted_n_values:
        row = f"{n:^6d}"

        for method_name in results_dict:
            if n in mapped_results[method_name]:
                res = mapped_results[method_name][n]

                row += f" | {res.value:^{col_width}.{n_decimals}f}"

                if res.error is not None:
                    row += f" | {res.error:^{col_width}.{n_decimals}f}"
                else:
                    row += f" | {'-':^{col_width}}"
            else:
                row += f" | {'-':^{col_width}} | {'-':^{col_width}}"

        output_lines.append(row)

    output_lines.append("\n" + "=" * 60 + "\n")

    full_table_text = "\n".join(output_lines)

    print(full_table_text)

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(full_table_text)
        print(f"\n Exported table to {filename}")
    except Exception as e:
        print(f"\n Error while trying to save results to {filename}: {e}")


def compare_polynomial_interpolators(
    results_dict: dict[str, InterpolationResult],
    filename: str,
    additional_info: dict | None = None,
    n_decimals: int = 10,
) -> None:
    """
    Generates a comparison table for 2 or more polynomial interpolation methods.

    Parameters
    ----------
    results_dict : dict[str, InterpolationResult]
        Dictionary containing the name of the method and a the results.
    filename : str
        Name of the file.
    additional_info : dict, optional
        Additional information of the function used, the interval bounds and
        other parameters.
    n_decimals : int, default = 10
        Number of decimals used to format floats.
    """
    if not results_dict:
        print("There are no results.")
        return

    output_lines = []

    if additional_info:
        output_lines.append("=" * 60)
        output_lines.append("ADDITIONAL INFO (POLYNOMIAL INTERPOLATORS)")
        output_lines.append("=" * 60)
        if "a" in additional_info and "b" in additional_info:
            output_lines.append(f"  Interval    : [{additional_info['a']}, {additional_info['b']}]")
        if "error_criterion" in additional_info:
            output_lines.append(f"  Error criterion used: {additional_info['error_criterion']}")
        output_lines.append("=" * 60 + "\n")

    max_name_len = max(max(len(name) for name in results_dict), 15)

    header_gen = f"{'Method':^{max_name_len}} | {'Nodes (N)':^9} | {'Degree':^5} | {'Error':^15}"
    output_lines.append(header_gen)
    output_lines.append("-" * len(header_gen))

    for name, res in results_dict.items():
        degree = (len(res.coefficients) if res.coefficients else len(res.x_nodes)) - 1

        if res.error is None:
            error_type = "-"
        elif isinstance(res.error, (int, float)):
            error_type = f"{res.error:^.{n_decimals}f}"
        else:
            error_type = "Function"

        output_lines.append(
            f"{name:^{max_name_len}} | {len(res.x_nodes):^9d} | {degree:^5d} | {error_type:^15}"
        )

    output_lines.append("\n" + "=" * 60 + "\n")

    full_table_text = "\n".join(output_lines)

    print(full_table_text)

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(full_table_text)
        print(f"\n Exported table to {filename}")
    except Exception as e:
        print(f"\n Error while trying to save results to {filename}: {e}")


def compare_ode_methods(
    results_dict: dict[str, list[ODEResult]],
    filename: str,
    additional_info: dict | None = None,
    n_decimals: int = 5,
) -> None:
    """
    Generates a comparison table for 2 or more ODE methods.
    It automatically aligns rows by time 't', even if methods use
    different time steps or adaptive steps.

    Parameters
    ----------
    results_dict : dict[str, InterpolationResult]
        Dictionary containing the name of the method and a the results.
    filename : str
        Name of the file.
    additional_info : dict, optional
        Additional information of the function used, the interval bounds and
        other parameters.
    n_decimals : int, default = 10
        Number of decimals used to format floats.
    """
    if not results_dict:
        print("There are no results.")
        return

    output_lines = []

    if additional_info:
        output_lines.append("=" * 60)
        output_lines.append("ADDITIONAL INFO (ODE SOLVERS)")
        output_lines.append("=" * 60)
        if "f" in additional_info:
            output_lines.append(f"  y' = {additional_info['f']}")
        if "y0" in additional_info and "t0" in additional_info:
            output_lines.append(f" y({additional_info['t0']}) = {additional_info['y0']}")
        if "error_criterion" in additional_info:
            output_lines.append(f"  Error criterion used: {additional_info['error_criterion']}")
        output_lines.append("=" * 60 + "\n")

    first_list = next(iter(results_dict.values()))
    first_y = first_list[0].y
    is_vector = isinstance(first_y, np.ndarray)
    y_dim = first_y.size if is_vector else 1

    col_width = n_decimals + 8

    mapped_results: dict[str, dict[float, ODEResult]] = {}
    all_t_set = set()

    for method_name, list_of_res in results_dict.items():
        mapped_results[method_name] = {}
        for res in list_of_res:
            t_rounded = round(res.t, n_decimals)
            mapped_results[method_name][t_rounded] = res
            all_t_set.add(t_rounded)

    sorted_t_values = sorted(all_t_set)
    header = f"{'t':^{col_width}}"
    for method_name in results_dict:
        if is_vector:
            for i in range(y_dim):
                header += f" | {f'{method_name} y[{i}]':^{col_width}}"
        else:
            header += f" | {f'{method_name} y(t)':^{col_width}}"
        header += f" | {f'{method_name} Error':^{col_width}}"

    output_lines.append(header)
    output_lines.append("-" * len(header))

    for t in sorted_t_values:
        row = f"{t:^{col_width}.{n_decimals}f}"

        for method_name in results_dict:
            if t in mapped_results[method_name]:
                res = mapped_results[method_name][t]

                if is_vector:
                    for val in res.y:
                        row += f" | {val:^{col_width}.{n_decimals}f}"
                else:
                    row += f" | {res.y:^{col_width}.{n_decimals}f}"

                if res.error is not None:
                    row += f" | {res.error:^{col_width}.{n_decimals}f}"
                else:
                    row += f" | {'-':>{col_width}}"
            else:
                blank_cols = y_dim + 1
                row += (" | " + f"{'-':>{col_width}}") * blank_cols

        output_lines.append(row)

    output_lines.append("\n" + "=" * 60 + "\n")

    full_table_text = "\n".join(output_lines)

    print(full_table_text)

    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(full_table_text)
        print(f"\n Exported table to {filename}")
    except Exception as e:
        print(f"\n Error while trying to save results to {filename}: {e}")


def compare(
    results: list[tuple[str, list[IntegrationResult] | list[ODEResult] | InterpolationResult]],
    filename: str,
    additional_info: dict | None = None,
) -> None:
    """
    Allows user to compare 2 or more methods of the same type (integration,
    interpolation or ode solving).

    The function expects all results to be of the same type, it does not check.

    Parameters
    ----------
    results : list[tuple[str, list[IntegrationResult] | list[ODEResult] | InterpolationResult]]
        List made from tuples containing the method name and the result they produce.
        All methods have the __str__ method, so `compare([method1, result1])` is
        allowed, there is no need for `compare([str(method1), result1])`.
    filename : str
        Name of the file where results will be saved.
    additional_info : dict
        Dictionary containing additional info that is shown in the comparison
        table. Depending on the type of method compared, the method expects
        certain parameters:
        - Integration: Expects f (in string format), a, b and error_criterion.
        - Interpolation: Expects a, b and error_criterion.
        - ODE: Expects f (in string format), y0, t0 and error_criterion.

    """
    if not results:
        print("There are no results.")
        return

    results_dict = {str(name): result for name, result in results}

    if isinstance(results[0][1], InterpolationResult):
        compare_polynomial_interpolators(
            results_dict=results_dict, filename=filename, additional_info=additional_info
        )

    elif isinstance(results[0][1], list) and len(results[0][1]) > 0:
        if isinstance(results[0][1][0], IntegrationResult):
            compare_integrators(
                results_dict=results_dict, filename=filename, additional_info=additional_info
            )

        elif isinstance(results[0][1][0], ODEResult):
            compare_ode_methods(
                results_dict=results_dict, filename=filename, additional_info=additional_info
            )

        else:
            raise ValueError("Unexpected type of result inside the list of results.")

    else:
        raise ValueError(
            "Unexpected type of result inside the tuples or a result inside the tuple is an empty list."
        )


###############################################################################

########################## CONVERSION FUNCTIONS ###############################


def _optional_floats(values: list) -> np.ndarray:
    """Converts a list that may contain None to a float array, with NaN for None."""
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def to_arrays(
    results: list[ODEResult] | list[IntegrationResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Converts a list of results into NumPy arrays, ready to plot.

    Parameters
    ----------
    results : list[ODEResult] | list[IntegrationResult]
        The results of an ODE solver or of an integration method.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        - ODE results: `(t, y, error)`. `y` has shape `(len(results),)` for a
          scalar equation and `(len(results), d)` for a system of `d` equations.
        - Integration results: `(n, value, error)`.

        Missing errors (and `n` in SIMPLE Monte Carlo) become NaN, which
        plotting libraries skip.

    Examples
    --------
    >>> t, y, error = to_arrays(solver.solve(tf=2, h=0.1))
    >>> plt.plot(t, y)

    >>> n, value, error = to_arrays(method.integrate(f, a, b))
    >>> plt.loglog(n, error)
    """
    if not isinstance(results, list) or len(results) == 0:
        raise ValueError("Expected a non-empty list of results.")

    if not isinstance(results[0], ODEResult | IntegrationResult):
        raise TypeError(
            "Unsupported type of result. Supported types are list[ODEResult] and "
            "list[IntegrationResult]."
        )

    errors = _optional_floats([r.error for r in results])

    if isinstance(results[0], ODEResult):
        t = np.array([r.t for r in results], dtype=float)
        y = np.array([r.y for r in results], dtype=float)
        return t, y, errors

    n_values = [r.n for r in results]
    n = _optional_floats(n_values) if None in n_values else np.array(n_values, dtype=int)
    values = np.array([r.value for r in results], dtype=float)
    return n, values, errors


###############################################################################
