"""Запуск повного циклу: верифікація -> прогін -> пошук s -> факторний експеримент -> графіки."""
import os

from inventory_sim import visualization as viz
from inventory_sim.config import InventoryParams
from inventory_sim.experiment import (
    FACTORS, RESPONSES, analyze_effects, run_factorial, sweep_reorder_point,
)
from inventory_sim.simulation import simulate
from inventory_sim.verification import run_all_checks

OUT = "results"


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    base = InventoryParams()

    section("1. ВЕРИФІКАЦІЯ МОДЕЛІ")
    checks = run_all_checks(base)
    for name, ok, detail in checks:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}: {detail}")
    if not all(c[1] for c in checks):
        raise SystemExit("Верифікація не пройдена - результати не є коректними.")

    section("2. БАЗОВИЙ ПРОГІН")
    run = simulate(base, seed=42, trace=True)
    print(f"Середні витрати:      {run.avg_cost_per_day:,.2f} USD/день")
    print(f"  зберігання:         {run.holding_cost:,.0f} USD")
    print(f"  замовлення (фікс.): {run.ordering_cost:,.0f} USD")
    print(f"  закупівля (довідк., не входить у ЦФ): {run.purchase_cost:,.0f} USD")
    print(f"  втрачений попит:    {run.shortage_cost:,.0f} USD")
    print(f"Рівень сервісу:       {run.fill_rate:.3f}")
    print(f"Замовлень за період:  {run.orders_placed}")
    print(f"Середній запас:       {run.avg_on_hand:.1f} од.")
    viz.plot_trajectory(run, base, f"{OUT}/01_trajectory.png")
    viz.plot_lead_times(run.lead_times, base.lead_time_mean, base.lead_time_cv,
                        f"{OUT}/02_lead_times.png")

    section("3. ПОШУК ОПТИМАЛЬНОЇ ТОЧКИ ЗАМОВЛЕННЯ s (при S = const)")
    sweep = sweep_reorder_point(base, range(40, 290, 10), replications=20)
    sweep.to_csv(f"{OUT}/03_sweep_s.csv", index=False)
    viz.plot_sweep(sweep, f"{OUT}/03_sweep_s.png")
    best = sweep.loc[sweep["avg_cost"].idxmin()]
    print(f"Оптимальне s = {int(best['reorder_point'])}, витрати = {best['avg_cost']:,.2f} USD/день "
          f"(поточне s = {base.reorder_point})")

    section("4. ФАКТОРНИЙ ЕКСПЕРИМЕНТ 2^5 (32 точки x 10 реплікацій)")
    df = run_factorial(base, FACTORS, replications=10)
    df.to_csv(f"{OUT}/04_factorial_raw.csv", index=False)

    for resp, label in RESPONSES.items():
        eff = analyze_effects(df, FACTORS, resp)
        eff.to_csv(f"{OUT}/05_effects_{resp}.csv", index=False)
        print(f"\n--- Відгук: {label} (R² = {eff.attrs['r2']:.3f}) ---")
        print(eff[["term", "effect", "p_value", "contribution_pct", "significant"]]
              .to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
        print(f"Залишкова дисперсія (похибка): {eff.attrs['error_pct']:.1f}%")
        viz.plot_pareto(eff, f"Внесок факторів: {label}", f"{OUT}/06_pareto_{resp}.png")

    viz.plot_main_effects(df, FACTORS, "avg_cost", "USD/день", f"{OUT}/07_main_effects_cost.png")
    viz.plot_main_effects(df, FACTORS, "fill_rate", "fill rate", f"{OUT}/08_main_effects_service.png")

    section("ГОТОВО")
    print(f"Результати збережено у каталозі: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
