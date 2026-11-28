"""One metric set for every run, with the annualisation convention made explicit.

The legacy engines annualise slightly differently and the published numbers depend on it:

* ``plan``  (plan_backtest.sweep)     CAGR = (final / capital) ** (242 / len(series)) - 1
* ``tail``  (equity_bond_tail.metrics) CAGR = (final / capital) ** (242 / (len - 1)) - 1
* ``topk``  (e1_topk.metrics)         CAGR = (last / first) ** (242 / len(series)) - 1

New strategies use ``plan``.  A preset keeps its family's convention so the page reproduces the
document it came from; the convention is stored with every run and shown next to the number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = 242


def cagr(series, capital, convention="plan"):
    series = pd.Series(series).dropna()
    if len(series) < 2:
        return None
    if convention == "topk":
        return float((series.iloc[-1] / series.iloc[0]) ** (ANNUAL / len(series)) - 1)
    steps = len(series) - 1 if convention == "tail" else len(series)
    return float((series.iloc[-1] / capital) ** (ANNUAL / steps) - 1)


def drawdowns(series):
    series = pd.Series(series)
    return series / series.cummax() - 1.0


def recovery_days(series):
    """Longest stretch, in sessions, spent below a previous peak."""
    under = (drawdowns(series) < 0).to_numpy()
    longest = current = 0
    for flag in under:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return int(longest)


def metrics(result, capital, convention="plan"):
    series = result["series"]
    daily = series.pct_change().dropna()
    years = max(len(series) - 1, 1) / ANNUAL
    vol = float(daily.std(ddof=1)) if len(daily) > 2 else float("nan")
    traded = result.get("traded")
    turnover = (float(traded) / float(series.mean()) / years) if traded is not None and traded == traded \
        else (float(result["turnover"]) / years if "turnover" in result else None)
    if "cost" in result:
        cost_drag = float(result["cost"]) / years
    else:
        cost_drag = float(result.get("fees", 0.0)) / float(series.mean()) / years
    return dict(
        start=str(series.index[0].date()), end=str(series.index[-1].date()), days=int(len(series)),
        convention=convention, final=float(series.iloc[-1]),
        total_return=float(series.iloc[-1] / capital - 1),
        cagr=cagr(series, capital, convention),
        vol=vol * np.sqrt(ANNUAL) if vol == vol else None,
        sharpe=float(daily.mean() / vol * np.sqrt(ANNUAL)) if vol and vol == vol else None,
        max_drawdown=float(drawdowns(series).min()),
        recovery_days=recovery_days(series),
        turnover_per_year=turnover,
        cost_per_year=cost_drag,
        fills=len([f for f in result.get("fills", []) if f.get("action") in ("buy", "sell")]),
        costless=bool(result.get("costless", False)),
    )


def excess(series, benchmark, lag=20):
    """Annualised excess return over a benchmark and its Newey-West t (daily, aligned)."""
    from tools.stats import nw_se
    joined = pd.concat([pd.Series(series).pct_change(), pd.Series(benchmark).pct_change()], axis=1).dropna()
    if len(joined) < 30:
        return dict(excess=None, t=None)
    diff = (joined.iloc[:, 0] - joined.iloc[:, 1]).to_numpy()
    se = nw_se(diff, lag)
    return dict(excess=float(diff.mean() * ANNUAL), t=float(diff.mean() / se) if se else None)


def summarize(rows, target_return=0.07, drawdown_cap=0.10):
    """Multi-start summary in plan_backtest.summarize's terms."""
    if not rows:
        return dict(status="no_runs")
    annual = np.array([row["cagr"] for row in rows], dtype=float)
    draw = np.array([row["max_drawdown"] for row in rows], dtype=float)
    return dict(status="ready", runs=len(rows), first=rows[0]["start"], last=rows[-1]["start"],
                cagr_median=float(np.median(annual)), cagr_min=float(annual.min()), cagr_max=float(annual.max()),
                drawdown_median=float(np.median(draw)), drawdown_worst=float(draw.min()),
                share_under_cap=float((draw >= -drawdown_cap).mean()),
                share_over_target=float((annual >= target_return).mean()),
                share_both=float(((draw >= -drawdown_cap) & (annual >= target_return)).mean()))


def breakeven_cost(run_at_cost, base_excess, multipliers=(0.0, 1.0, 2.0, 4.0, 8.0)):
    """Cost multiple at which excess return crosses zero, by linear interpolation of re-runs.

    ``run_at_cost(m)`` must return the excess at cost multiple ``m``.  Returns None when the excess
    is already negative at zero cost, or stays positive at the largest multiple tried (reported as
    "> 8x").
    """
    points = [(m, run_at_cost(m)) for m in multipliers]
    for (m0, e0), (m1, e1) in zip(points, points[1:]):
        if e0 is None or e1 is None:
            continue
        if e0 >= 0 > e1:
            return float(m0 + (m1 - m0) * e0 / (e0 - e1))
    return None
