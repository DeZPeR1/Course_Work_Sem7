"""Факторний експеримент 2^k, регресійний аналіз та пошук оптимальної точки замовлення."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .config import InventoryParams
from .simulation import simulate


@dataclass(frozen=True)
class Factor:
    code: str        # позначення у роботі (A, B, ...)
    name: str        # назва поля InventoryParams
    label: str       # опис для звіту
    low: float       # нижній рівень (кодування -1)
    high: float      # верхній рівень (кодування +1)


FACTORS = [
    Factor("A", "reorder_point", "Точка замовлення s, од.", 150, 210),
    Factor("B", "order_up_to", "Рівень поповнення S, од.", 280, 380),
    Factor("C", "lead_time_mean", "Середній час доставки, днів", 20, 45),
    Factor("D", "lead_time_cv", "Варіативність доставки (CV)", 0.1, 0.5),
    Factor("E", "demand_rate", "Інтенсивність попиту, од./день", 4, 6),
]

RESPONSES = {
    "avg_cost": "Середні витрати, USD/день",
    "fill_rate": "Рівень сервісу (fill rate)",
}


def full_factorial(k: int) -> np.ndarray:
    """Матриця повного факторного плану 2^k у кодованих значеннях (-1, +1)."""
    return np.array(list(itertools.product([-1, 1], repeat=k)))


def run_factorial(base: InventoryParams, factors: list[Factor] = FACTORS,
                  replications: int = 10, base_seed: int = 1000) -> pd.DataFrame:
    """Проводить експеримент. Для кожної точки плану використовуються ті самі seed
    (common random numbers), що зменшує дисперсію порівняння між точками."""
    X = full_factorial(len(factors))
    rows = []
    for run_id, coded in enumerate(X):
        levels = {f.name: (f.high if c > 0 else f.low) for f, c in zip(factors, coded)}
        params = base.with_(**levels)
        for rep in range(replications):
            r = simulate(params, seed=base_seed + rep)
            row = {"run": run_id, "rep": rep}
            row.update({f"x_{f.code}": int(c) for f, c in zip(factors, coded)})
            row.update(levels)
            row.update({
                "avg_cost": r.avg_cost_per_day,
                "fill_rate": r.fill_rate,
                "orders": r.orders_placed,
                "avg_on_hand": r.avg_on_hand,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def analyze_effects(df: pd.DataFrame, factors: list[Factor], response: str,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Регресійна модель з головними ефектами та парними взаємодіями.

    Ефект фактора = зміна відгуку при переході з низького рівня у високий (2*beta).
    Внесок у дисперсію = SS_term / SS_total, для ортогонального плану SS_term = beta^2 * N.
    """
    codes = [f.code for f in factors]
    k = len(codes)
    X_coded = df[[f"x_{c}" for c in codes]].to_numpy(float)
    n = len(df)

    terms: list[tuple[str, tuple[int, ...]]] = [("mean", ())]
    terms += [(codes[i], (i,)) for i in range(k)]
    terms += [(codes[i] + codes[j], (i, j)) for i, j in itertools.combinations(range(k), 2)]

    X = np.column_stack([
        np.ones(n) if not idx else np.prod(X_coded[:, list(idx)], axis=1)
        for _, idx in terms
    ])
    y = df[response].to_numpy(float)

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    dof = n - X.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    tstat = beta / se
    pval = 2 * stats.t.sf(np.abs(tstat), dof)

    ss_total = ((y - y.mean()) ** 2).sum()
    ss_term = beta ** 2 * n

    out = pd.DataFrame({
        "term": [name for name, _ in terms[1:]],
        "beta": beta[1:],
        "effect": 2 * beta[1:],
        "se": se[1:],
        "t": tstat[1:],
        "p_value": pval[1:],
        "contribution_pct": ss_term[1:] / ss_total * 100,
    })
    out["significant"] = out["p_value"] < alpha
    error_pct = 100 - out["contribution_pct"].sum()
    out.attrs["error_pct"] = error_pct
    out.attrs["r2"] = 1 - (resid @ resid) / ss_total
    return out.sort_values("contribution_pct", ascending=False).reset_index(drop=True)


def sweep_reorder_point(base: InventoryParams, s_values, replications: int = 20,
                        base_seed: int = 1000, alpha: float = 0.05) -> pd.DataFrame:
    """Залежність середніх витрат від s при фіксованому S, з довірчими інтервалами."""
    tcrit = stats.t.ppf(1 - alpha / 2, replications - 1)
    rows = []
    for s in s_values:
        params = base.with_(reorder_point=int(s))
        costs = np.array([simulate(params, seed=base_seed + r).avg_cost_per_day
                          for r in range(replications)])
        half = tcrit * costs.std(ddof=1) / np.sqrt(replications)
        rows.append({"reorder_point": int(s), "avg_cost": costs.mean(), "ci_half": half})
    return pd.DataFrame(rows)
