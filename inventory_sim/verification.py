"""Верифікація моделі: перевірка відповідності алгоритму імітації задуманій логіці."""
import numpy as np

from .config import InventoryParams
from .distributions import sample_lead_time
from .simulation import simulate

Check = tuple[str, bool, str]


def run_all_checks(base: InventoryParams, seeds=range(1, 6)) -> list[Check]:
    results: list[Check] = []
    s, S = base.reorder_point, base.order_up_to

    # 1. Баланс одиниць: попит = продано + втрачено;
    #    початковий запас + надходження - продаж = кінцевий запас;
    #    замовлено = надійшло + у дорозі
    ok_all = True
    for sd in seeds:
        r = simulate(base, seed=sd)
        ok_all &= r.total_demand == r.total_sold + r.total_lost
        ok_all &= r.initial_inventory + r.total_received - r.total_sold == r.on_hand_end
        ok_all &= r.total_ordered == r.total_received + r.on_order_end
    results.append(("Баланс одиниць", bool(ok_all), f"{len(seeds)} прогонів"))

    # 2. Логіка політики (s, S): замовлення лише при IP <= s, після замовлення IP = S
    r = simulate(base, seed=7)
    ok_policy = len(r.orders) > 0 and all(
        o.inv_position_before <= s and o.inv_position_after == S and o.qty > 0
        for o in r.orders
    )
    results.append(("Логіка політики (s, S)", ok_policy,
                    f"замовлень: {len(r.orders)}, перевірено IP до/після"))

    # 3. Нульовий попит: запас не змінюється, витрати зберігання = h * I0 * (H - W)
    r0 = simulate(base.with_(demand_rate=0.0), seed=1)
    expected = base.holding_cost * base.initial_inventory * (base.horizon - base.warmup)
    ok_zero = abs(r0.holding_cost - expected) < 1e-6 and r0.orders_placed == 0
    results.append(("Аналітичний випадок (попиту немає)", ok_zero,
                    f"holding={r0.holding_cost:.2f}, очікувано={expected:.2f}"))

    # 4. Генератор часу доставки: середнє та CV відповідають заданим
    rng = np.random.default_rng(0)
    lt = np.array([sample_lead_time(rng, base.lead_time_mean, base.lead_time_cv)
                   for _ in range(20000)])
    mean_err = abs(lt.mean() / base.lead_time_mean - 1)
    cv_err = abs(lt.std() / lt.mean() - base.lead_time_cv) / base.lead_time_cv
    ok_lt = mean_err < 0.02 and cv_err < 0.05
    results.append(("Розподіл часу доставки (mean, CV)", ok_lt,
                    f"похибка mean={mean_err:.2%}, CV={cv_err:.2%}"))

    # 5. Пуассонівський потік: кількість запитів за довгий горизонт ~ lambda * T
    long = base.with_(horizon=20000.0, warmup=0.0)
    rl = simulate(long, seed=3)
    expected_n = base.demand_rate * long.horizon
    rel = abs(rl.total_demand - expected_n) / expected_n
    ok_poisson = rel < 3 / np.sqrt(expected_n)  # 3-sigma
    results.append(("Інтенсивність попиту (Пуассон)", bool(ok_poisson),
                    f"отримано {rl.total_demand}, очікувано {expected_n:.0f}"))

    # 6. Детермінована доставка (CV = 0): усі часи доставки рівні середньому
    det = base.with_(lead_time_cv=0.0)
    rd = simulate(det, seed=5)
    ok_det = len(rd.lead_times) > 0 and all(
        abs(x - det.lead_time_mean) < 1e-12 for x in rd.lead_times)
    results.append(("Детермінована доставка (CV=0)", ok_det,
                    f"замовлень: {len(rd.lead_times)}"))

    # 7. Лінійність витрат зберігання: при подвоєнні h вартість зберігання подвоюється
    #    (та сама траєкторія, бо генератор випадкових чисел не залежить від вартостей)
    r1 = simulate(base, seed=9)
    r2 = simulate(base.with_(holding_cost=base.holding_cost * 2), seed=9)
    ok_lin = abs(r2.holding_cost - 2 * r1.holding_cost) < 1e-6 and r1.orders_placed == r2.orders_placed
    results.append(("Лінійність витрат зберігання", ok_lin, "h -> 2h"))

    # 8. Відтворюваність: однаковий seed -> однаковий результат
    a = simulate(base, seed=11).total_cost
    b = simulate(base, seed=11).total_cost
    results.append(("Відтворюваність (seed)", a == b, f"{a:.2f} == {b:.2f}"))

    # 9. Фізичні обмеження: рівень сервісу в [0, 1], запас не від'ємний
    rr = simulate(base, seed=13, trace=True)
    ok_bounds = 0.0 <= rr.fill_rate <= 1.0 and all(row[1] >= 0 for row in rr.trace)
    results.append(("Фізичні обмеження (0 <= fill rate, запас >= 0)", ok_bounds,
                    f"fill rate={rr.fill_rate:.3f}"))

    return results
