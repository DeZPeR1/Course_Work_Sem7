"""Дискретно-подійна модель системи керування запасами в ланцюгу поставок.

Схема: зовнішній попит -> склад-розподільник (політика (s, S)) -> міжнародне
постачання з випадковим часом доставки. Незадоволений попит втрачається.

Просування модельного часу: за подіями (next-event time advance).
Список подій: DEMAND (запит клієнта), ARRIVAL (надходження партії).
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

from .config import InventoryParams
from .distributions import sample_interarrival, sample_lead_time

DEMAND = 0
ARRIVAL = 1


@dataclass
class OrderRecord:
    time: float
    qty: int
    inv_position_before: int
    inv_position_after: int
    lead_time: float


@dataclass
class RunResult:
    seed: int | None
    avg_cost_per_day: float
    total_cost: float
    holding_cost: float
    ordering_cost: float
    purchase_cost: float
    shortage_cost: float
    fill_rate: float
    avg_on_hand: float
    orders_placed: int
    # Лічильники за весь горизонт (для перевірки балансу одиниць)
    initial_inventory: int
    total_demand: int
    total_sold: int
    total_lost: int
    total_ordered: int
    total_received: int
    on_hand_end: int
    on_order_end: int
    orders: list[OrderRecord] = field(default_factory=list)
    lead_times: list[float] = field(default_factory=list)
    trace: list[tuple[float, int, int]] = field(default_factory=list)


def simulate(params: InventoryParams, seed: int | None = None, trace: bool = False) -> RunResult:
    """Запускає один прогін моделі та повертає результати."""
    p = params
    rng = np.random.default_rng(seed)
    H, W = p.horizon, p.warmup
    s, S = int(p.reorder_point), int(p.order_up_to)

    on_hand = int(p.initial_inventory)
    on_order = 0
    t_last = 0.0

    events: list = []
    counter = itertools.count()

    def schedule(time: float, kind: int, qty: int = 0) -> None:
        heapq.heappush(events, (time, next(counter), kind, qty))

    # Інтегрування витрат зберігання по часу (кусково-постійний запас)
    holding = 0.0
    on_hand_area = 0.0

    def accrue(t_new: float) -> None:
        nonlocal holding, on_hand_area, t_last
        lo, hi = max(t_last, W), min(t_new, H)
        if hi > lo:
            dt = hi - lo
            holding += p.holding_cost * on_hand * dt
            on_hand_area += on_hand * dt
        t_last = t_new

    # Лічильники
    tot_demand = tot_sold = tot_lost = tot_ordered = tot_received = 0
    w_demand = w_sold = w_orders = 0
    ordering = purchase = shortage = 0.0
    orders: list[OrderRecord] = []
    lead_times: list[float] = []
    trace_rows: list[tuple[float, int, int]] = []

    if p.demand_rate > 0:
        schedule(sample_interarrival(rng, p.demand_rate), DEMAND)

    while events:
        time, _, kind, qty = heapq.heappop(events)
        if time > H:
            break
        accrue(time)
        in_window = time >= W

        if kind == DEMAND:
            tot_demand += 1
            if in_window:
                w_demand += 1

            if on_hand > 0:
                on_hand -= 1
                tot_sold += 1
                if in_window:
                    w_sold += 1
            else:
                tot_lost += 1
                if in_window:
                    shortage += p.shortage_cost

            # Політика (s, S) з неперервним контролем
            ip_before = on_hand + on_order
            if ip_before <= s:
                q = S - ip_before
                lt = sample_lead_time(rng, p.lead_time_mean, p.lead_time_cv)
                on_order += q
                tot_ordered += q
                lead_times.append(lt)
                orders.append(OrderRecord(time, q, ip_before, on_hand + on_order, lt))
                if in_window:
                    w_orders += 1
                    ordering += p.fixed_order_cost
                    purchase += p.unit_cost * q
                schedule(time + lt, ARRIVAL, q)

            schedule(time + sample_interarrival(rng, p.demand_rate), DEMAND)

        else:  # ARRIVAL
            on_hand += qty
            on_order -= qty
            tot_received += qty

        if trace:
            trace_rows.append((time, on_hand, on_order))

    accrue(H)

    post_days = H - W
    # Цільова функція: витрати замовлення + зберігання + втрачена маржа.
    # Закупівля (purchase) у неї не входить: вона компенсується виручкою від
    # проданих одиниць, тому включати її разом із втраченою маржею некоректно
    # (інакше кожна втрачена одиниця "економила" б закупівлю).
    total_cost = holding + ordering + shortage

    return RunResult(
        seed=seed,
        avg_cost_per_day=total_cost / post_days,
        total_cost=total_cost,
        holding_cost=holding,
        ordering_cost=ordering,
        purchase_cost=purchase,
        shortage_cost=shortage,
        fill_rate=w_sold / w_demand if w_demand else 1.0,
        avg_on_hand=on_hand_area / post_days,
        orders_placed=w_orders,
        initial_inventory=int(p.initial_inventory),
        total_demand=tot_demand,
        total_sold=tot_sold,
        total_lost=tot_lost,
        total_ordered=tot_ordered,
        total_received=tot_received,
        on_hand_end=on_hand,
        on_order_end=on_order,
        orders=orders,
        lead_times=lead_times,
        trace=trace_rows,
    )
