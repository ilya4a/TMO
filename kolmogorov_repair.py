"""Вероятности состояний двухветвевой системы с параллельным ремонтом.

Зависимости: numpy, scipy, matplotlib.
Запуск: python kolmogorov_repair.py
"""

from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator


FAILURE_RATE = 1.0  # λ для каждого исправного прибора
REPAIR_RATE = 2.0  # μ для каждого неисправного прибора
UPPER_SIZE = 2
LOWER_SIZE = 3


def build_generator(states):
    """Построить Q, где Q[a, b] — интенсивность перехода из a в b."""
    state_index = {state: index for index, state in enumerate(states)}
    generator = np.zeros((len(states), len(states)))

    for source, (i, j) in enumerate(states):
        transitions = (
            ((i + 1, j), (UPPER_SIZE - i) * FAILURE_RATE),
            ((i, j + 1), (LOWER_SIZE - j) * FAILURE_RATE),
            ((i - 1, j), i * REPAIR_RATE),
            ((i, j - 1), j * REPAIR_RATE),
        )
        for target, rate in transitions:
            if rate > 0:
                generator[source, state_index[target]] = rate

        generator[source, source] = -generator[source].sum()

    return generator


def solve_probabilities(states, times):
    """Решить p' = Qᵀp с начальным состоянием (0, 0)."""
    generator_transposed = build_generator(states).T
    initial = np.zeros(len(states))
    initial[states.index((0, 0))] = 1.0

    solution = solve_ivp(
        lambda t, probabilities: generator_transposed @ probabilities,
        (times[0], times[-1]),
        initial,
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-15,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    if not np.allclose(solution.y.sum(axis=0), 1.0, rtol=0, atol=1e-10):
        raise RuntimeError("Нарушена нормировка вероятностей.")

    return solution.y


def plot_probabilities(states, times, probabilities, output_path):
    """Построить все P_(i,j)(t) на общих осях и сохранить рисунок."""
    colors = (
        ("#0072B2", "#B64E00", "#008264", "#A44D85"),
        ("#244374", "#786000", "#244F34", "#662073"),
        ("#2587AA", "#E06B29", "#398F38", "#8853C0"),
    )
    line_styles = ("-", "--", ":")
    figure, axis = plt.subplots(figsize=(9, 6), layout="constrained")

    for (i, j), values in zip(states, probabilities):
        # В момент t=0 нулевые значения остаются в решении и скрыты на графике.
        axis.plot(
            times,
            np.ma.masked_less_equal(values, 0),
            label=rf"$P_{{{i},{j}}}(t)$",
            color=colors[i][j],
            linestyle=line_styles[i],
            linewidth=2,
        )

    axis.set_yscale("log")
    axis.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    axis.set_ylim(top=1.25)
    axis.set_xlim(times[0], times[-1])
    axis.set_xlabel(r"Время $t$")
    axis.set_ylabel("Вероятность состояния")
    axis.set_title(
        "Вероятности состояний системы с ремонтом\n"
        rf"$\lambda_i={FAILURE_RATE:g},\quad \mu={REPAIR_RATE:g}$"
    )
    axis.grid(which="major", color="#D9DEE4", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main():
    states = list(product(range(UPPER_SIZE + 1), range(LOWER_SIZE + 1)))
    times = np.linspace(0.0, 3.0, 301)
    probabilities = solve_probabilities(states, times)
    output_path = Path(__file__).resolve().with_name("state_probabilities.png")
    plot_probabilities(states, times, probabilities, output_path)
    print(f"График сохранён в {output_path}")


if __name__ == "__main__":
    main()
