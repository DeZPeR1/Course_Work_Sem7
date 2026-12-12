"""Графіки для звіту (PNG, 150 dpi)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import InventoryParams  # noqa: E402
from .simulation import RunResult  # noqa: E402


def _save(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trajectory(result: RunResult, params: InventoryParams, path: str) -> None:
    """Динаміка фізичного запасу та рівня запасу (on-hand + у дорозі)."""
    t = np.array([0.0] + [r[0] for r in result.trace])
    oh = np.array([params.initial_inventory] + [r[1] for r in result.trace])
    oo = np.array([0] + [r[2] for r in result.trace])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.step(t, oh, where="post", label="Фізичний запас (on-hand)")
    ax.step(t, oh + oo, where="post", alpha=0.7, label="Рівень запасу (on-hand + у дорозі)")
    ax.axhline(params.reorder_point, color="red", ls="--", label=f"s = {params.reorder_point}")
    ax.axhline(params.order_up_to, color="green", ls="--", label=f"S = {params.order_up_to}")
    ax.axvspan(0, params.warmup, color="grey", alpha=0.15, label="Розігрів")
    ax.set(xlabel="Модельний час, дні", ylabel="Одиниці",
           title="Динаміка запасу в базовому прогоні")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_lead_times(lead_times, mean: float, cv: float, path: str) -> None:
    """Гістограма часу доставки з міжнародного постачання."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(lead_times, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(mean, color="red", ls="--", label=f"Задане середнє = {mean} дн.")
    ax.set(xlabel="Час доставки, дні", ylabel="Кількість замовлень",
           title=f"Розподіл часу доставки (CV = {cv})")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_sweep(sweep: pd.DataFrame, path: str) -> None:
    """Середні витрати залежно від точки замовлення s."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(sweep["reorder_point"], sweep["avg_cost"], yerr=sweep["ci_half"],
                marker="o", capsize=3, color="darkorange")
    best = sweep.loc[sweep["avg_cost"].idxmin()]
    ax.scatter([best["reorder_point"]], [best["avg_cost"]], s=150, facecolors="none",
               edgecolors="red", label=f"Мінімум: s = {int(best['reorder_point'])}")
    ax.set(xlabel="Точка замовлення s, од.", ylabel="Середні витрати, USD/день",
           title="Вплив точки замовлення на витрати (95% ДІ)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_pareto(effects: pd.DataFrame, title: str, path: str) -> None:
    """Внесок факторів у дисперсію відгуку (діаграма Парето)."""
    d = effects.sort_values("contribution_pct")
    colors = ["seagreen" if sig else "lightgrey" for sig in d["significant"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(d["term"], d["contribution_pct"], color=colors, edgecolor="black", linewidth=0.5)
    for y, v in enumerate(d["contribution_pct"]):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=8)
    ax.set(xlabel="Внесок у дисперсію відгуку, %",
           title=f"{title}\n(зелені - статистично значущі, p < 0.05)")
    ax.grid(alpha=0.3, axis="x")
    _save(fig, path)


def plot_main_effects(df: pd.DataFrame, factors, response: str, ylabel: str, path: str) -> None:
    """Графіки головних ефектів: середній відгук на низькому та високому рівнях."""
    n = len(factors)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, f in zip(axes, factors):
        means = df.groupby(f.name)[response].mean()
        ax.plot([f.low, f.high], [means.iloc[0], means.iloc[-1]], "o-", color="purple")
        ax.set(title=f.label, xlabel=f.code, ylabel=ylabel)
        ax.set_xticks([f.low, f.high])
        ax.grid(alpha=0.3)
    for ax in axes[n:]:
        ax.set_visible(False)
    _save(fig, path)
