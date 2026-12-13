# Jacob Kurtz

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp


# ==============================================================================
# Core Numerical Integration & Plotting Engine (Part 1 Tool)
# ==============================================================================
def riemann_sum(f, a, b, n, method="right"):
    """Calculates the Riemann sum of function f over [a, b] with n subintervals."""
    dx = (b - a) / n
    if method == "left":
        x_eval = np.linspace(a, b - dx, n)
        x_left = x_eval
    elif method == "right":
        x_eval = np.linspace(a + dx, b, n)
        x_left = np.linspace(a, b - dx, n)
    elif method == "midpoint":
        x_left = np.linspace(a, b - dx, n)
        x_eval = x_left + dx / 2.0
    else:
        raise ValueError("Method must be 'left', 'right', or 'midpoint'.")

    heights = f(x_eval)
    total_area = np.sum(heights * dx)
    return total_area, x_left, heights, dx


def plot_riemann(f, a, b, n, method="right", title="", func_label="Function f(x)",
                 x_pad=(0.0, 0.0), show_edges=True, xlabel="X-Value", ylabel="Y-Value"):
    """Generates a standardized Riemann sum plot matching the reference style."""
    area, x_left, heights, dx = riemann_sum(f, a, b, n, method=method)

    label_map = {
        "left": "Left Hand Measurements",
        "right": "Right Hand Measurements",
        "midpoint": "Midpoint Measurements",
    }

    x_smooth = np.linspace(a - x_pad[0], b + x_pad[1], 500)
    y_smooth = f(x_smooth)

    plt.figure(figsize=(6, 4.5))
    plt.plot(x_smooth, y_smooth, color="#1f4e78", linewidth=1.5, label=func_label)
    plt.bar(
        x_left,
        heights,
        width=dx,
        align="edge",
        color="#5b9bd5",
        edgecolor="#1f4e78" if show_edges else "none",
        alpha=0.85,
        label=label_map[method],
    )
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc="upper left")
    plt.tight_layout()
    return area


# ==============================================================================
# PART 1a: f(x) = sin(x) + 1 over [-pi, pi] with n = 4 (Left, Midpoint, Right)
# ==============================================================================
def part_1a():
    f = lambda x: np.sin(x) + 1
    a, b, n = -np.pi, np.pi, 4

    print("--- Task 1a: f(x) = sin(x) + 1 over [-pi, pi] (n=4) ---")
    for method, title in [
        ("left", "Left Riemann Sum"),
        ("midpoint", "Midpoint Riemann Sum"),
        ("right", "Right Riemann Sum"),
    ]:
        area = plot_riemann(f, a, b, n, method=method, title=title)
        print(f"Task 1a ({title}): Approximate integral = {area:.4f}")


# ==============================================================================
# PART 1b: f(x) = 3x + 2x^2 over [0, 1] (Symbolic + Right Riemann Plot)
# ==============================================================================
def part_1b():
    k, n = sp.symbols("k n", positive=True, integer=True)
    dx_sym = sp.Rational(1, 1) / n
    c_k = k / n
    f_ck = 3 * c_k + 2 * (c_k**2)

    riemann_formula = sp.simplify(sp.summation(f_ck * dx_sym, (k, 1, n)))
    exact_area = sp.limit(riemann_formula, n, sp.oo)

    f_num = lambda x: 3 * x + 2 * (x**2)
    approx_area = plot_riemann(
        f_num, 0, 1, n=20, method="right",
        title="Task 1b: Right Riemann Sum for f(x) = 3x + 2x² (n=20)"
    )

    print("\n--- Task 1b: f(x) = 3x + 2x^2 over [0, 1] ---")
    print(f"Symbolic Riemann sum formula: {riemann_formula}")
    print(f"Limit as n -> infinity (Exact Area): {exact_area} ({float(exact_area):.4f})")
    print(f"Numerical approximation (n=20): {approx_area:.4f}")


# ==============================================================================
# PART 1c-1: High-Granularity Left Riemann Sum for integral_1^e ln(x) dx
# ==============================================================================
def part_1c1():
    f = lambda x: np.log(x)
    a, b = 1.0, np.e
    n_high = 5000  # High granularity matching your screenshot

    area = plot_riemann(
        f, a, b, n=n_high, method="left",
        title="Left Riemann Sum",
        func_label="Function F(x)",
        x_pad=(0.0, 0.38),   # Extends x-axis smoothly to ~3.10 like your screenshot
        show_edges=False,    # Hides bar borders so high-granularity fill looks solid
        xlabel="X-Values",
        ylabel="V-Values",
    )

    print("\n--- Task 1c-1: Integral of ln(x) from 1 to e ---")
    print(f"High-granularity Riemann sum (n={n_high}): {area:.6f} (Exact = 1.000000)")


# ==============================================================================
# PART 1c-2: f(x) = x^2 - x^3 over [-1, 0] (Symbolic + Right Riemann Plots)
# ==============================================================================
def part_1c2():
    k, n = sp.symbols("k n", positive=True, integer=True)
    dx_sym = sp.Rational(1, 1) / n
    c_k = -1 + k / n
    f_ck = c_k**2 - c_k**3

    riemann_formula = sp.simplify(sp.summation(f_ck * dx_sym, (k, 1, n)))
    exact_area = sp.limit(riemann_formula, n, sp.oo)

    f_num = lambda x: x**2 - x**3

    # Plot 1: Coarse view (n = 16) showing individual right-hand rectangles
    approx_16 = plot_riemann(
        f_num, -1, 0, n=16, method="right",
        title="Task 1c-2: Right Riemann Sum for f(x) = x² - x³ (n=16)"
    )

    # Plot 2: High-granularity view (n = 1000) showing convergence as n -> infinity
    approx_1000 = plot_riemann(
        f_num, -1, 0, n=1000, method="right",
        title="Task 1c-2: High-Granularity Limit Approximation (n=1000)",
        show_edges=False
    )

    print("\n--- Task 1c-2: f(x) = x^2 - x^3 over [-1, 0] ---")
    print(f"Symbolic Riemann sum formula: {riemann_formula}")
    print(f"Limit as n -> infinity (Exact Area): {exact_area} ({float(exact_area):.4f})")
    print(f"Approximate integral (n=16, right endpoints): {approx_16:.4f}")
    print(f"Approximate integral (n=1000, right endpoints): {approx_1000:.4f}")


# ==============================================================================
# PART 2: Network Download Speed Integration over [0, 30]
# ==============================================================================
def part_2():
    t_intervals = np.arange(1, 31)
    download_rates_mbps = np.array([
        77.5, 78.6, 79.8, 80.1, 79.3, 78.8, 80.8, 70.3, 79.9, 79.0,
        80.9, 72.8, 80.1, 67.2, 67.4, 67.5, 77.1, 80.7, 79.7, 80.1,
        81.5, 81.2, 81.6, 81.1, 81.3, 73.2, 80.4, 82.8, 81.7, 81.3
    ])

    poly_coeffs = np.polyfit(t_intervals, download_rates_mbps, deg=5)
    R_func = np.poly1d(poly_coeffs)

    integral_val, _, _, _ = riemann_sum(R_func, 0, 30, n=3000, method="midpoint")
    total_megabytes = (integral_val * 60) / 8.0

    print("\n--- Part 2: Network Download Data Calculation ---")
    print(f"Integral of R(t) over [0, 30] min: {integral_val:.2f} Mbps·min")
    print(f"Total data transferred (converting Mbps to MB): {total_megabytes:.2f} MB")

    t_smooth = np.linspace(0.5, 31.5, 400)
    plt.figure(figsize=(7, 5))
    plt.bar(
        t_intervals,
        download_rates_mbps,
        width=0.85,
        color="#5b9bd5",
        edgecolor="#1f4e78",
        label="Raw Download Measurements",
    )
    plt.plot(
        t_smooth,
        R_func(t_smooth),
        color="#548235",
        linewidth=2.5,
        label="Polynomial Approximation of Transfer Speed",
    )
    plt.title("Transfer speed over time")
    plt.xlabel("Seconds Of Data Transfer")
    plt.ylabel("Transfer speed in Mbps")
    plt.ylim(67, 88)
    plt.legend(loc="upper left")
    plt.tight_layout()


if __name__ == "__main__":
    part_1a()
    part_1b()
    part_1c1()
    part_1c2()
    part_2()
    plt.show()