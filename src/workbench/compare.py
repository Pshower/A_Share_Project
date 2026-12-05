"""Side-by-side comparison, robustness checks, yield buckets and pre-registration drafts.

Everything here obeys the repository's honesty rules:
* Every metric carries a sample-window badge. Only runs strictly inside ``forward`` are labelled
  "样本外"; anything touching ``dev`` or ``holdout`` is "样本内".
* Excess return is only shown when a valid benchmark is supplied -- and for stock-selection runs,
  only when both a same-pool equal-weight benchmark and a random control are present in the
  comparison (otherwise ``excess`` is None and the UI renders "—").
* Robustness cost scaling (including 0x for breakeven interpolation) runs purely in memory on an
  already-saved run and never creates a zero-cost backtest record.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import ROOT

from . import paths, samples, strategies, trials
from .engine import data as engine_data
from .engine import metrics as engine_metrics
from .engine import runs, simulate

ROLLING_DAYS = engine_metrics.ANNUAL          # ~12 months (242 trading sessions)
SHIFT_SESSIONS = 21                           # ~1 trading month
BREAKEVEN_MULTIPLIERS = (0.0, 1.0, 2.0, 4.0, 8.0)
COST_MULTIPLIERS = (0.5, 1.0, 2.0)


def _check_run_id(run_id: str) -> str:
    if not (isinstance(run_id, str) and run_id.startswith("r_") and run_id[2:].isalnum()):
        raise ValueError("invalid run id: %r" % (run_id,))
    return run_id


def _cost_text(spec: dict) -> str:
    if not spec:
        return "—"
    if (spec.get("signal") or {}).get("type") == "pool_equal":
        return "无成本参照"
    t = spec.get("trading") or {}
    if t.get("fidelity") == "weight":
        return "单边 %.0fbp" % (float(t.get("cost_per_side", 0)) * 10000)
    return "佣%.1f‱/税%.1f‰/滑%.0fbp" % (
        float(t.get("commission", 0)) * 10000,
        float(t.get("sell_tax", 0)) * 1000,
        float(t.get("slippage", 0)) * 10000,
    )


def registry_rows(root=ROOT, limit=200) -> list[dict]:
    """Enrich runs.registry with sample badge, cost summary, signal type and robustness cache flag."""
    out = []
    for row in runs.registry(root, limit=limit):
        folder = Path(root) / runs.OUTPUT / row["run_id"]
        spec = {}
        if (folder / "spec.json").exists():
            try:
                spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                spec = {}
        enriched = dict(row)
        enriched["sample"] = sample_status(row.get("windows"))
        enriched["cost_text"] = _cost_text(spec)
        enriched["signal_type"] = (spec.get("signal") or {}).get("type")
        enriched["dataset"] = (spec.get("universe") or {}).get("dataset")
        enriched["codes"] = (spec.get("universe") or {}).get("codes")
        enriched["family"] = spec.get("family")
        enriched["has_robustness"] = (folder / "robustness.json").exists()
        out.append(enriched)
    return out


def sample_status(windows) -> dict:
    """Only pure-forward runs may be labelled out-of-sample."""
    win_list = list(windows or [])
    is_oos = win_list == ["forward"]
    names = {"dev": "开发段", "holdout": "留出段", "forward": "前向段"}
    joined = "+".join(names.get(w, w) for w in win_list) or "未知"
    return dict(windows=win_list, label=joined, is_oos=is_oos, oos_badge="样本外" if is_oos else "样本内")


def load_run(run_id: str, root=ROOT) -> dict:
    """Load summary, spec and NAV series (pd.Series) for one saved backtest run."""
    run_id = _check_run_id(run_id)
    folder = Path(root) / runs.OUTPUT / run_id
    if not (folder / "summary.json").exists():
        raise ValueError("回测不存在：%s" % run_id)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8")) \
        if (folder / "spec.json").exists() else {}
    frame = pd.read_csv(folder / "nav.csv")
    frame["date"] = pd.to_datetime(frame["date"])
    series = pd.Series(frame["nav"].astype(float).to_numpy(), index=frame["date"]).sort_index()
    rob_path = folder / "robustness.json"
    robustness_cache = None
    if rob_path.exists():
        try:
            robustness_cache = json.loads(rob_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            robustness_cache = None
    return dict(run_id=run_id, summary=summary, spec=spec, series=series, robustness=robustness_cache)


def _scale_trading(spec: dict, multiplier: float) -> dict:
    """Return a copy of ``spec`` with all trading cost parameters scaled by ``multiplier``."""
    scaled = copy.deepcopy(spec)
    trading = scaled["trading"]
    for key in ("commission", "min_commission", "sell_tax", "slippage", "cost_per_side"):
        if key in trading and trading[key] is not None:
            trading[key] = float(trading[key]) * float(multiplier)
    return scaled


def _simulate_at_cost(spec: dict, data: dict, start, end, multiplier: float, score=None):
    """Run the simulation loop at a scaled cost without altering the stored spec."""
    scaled = _scale_trading(spec, multiplier)
    if scaled["kind"] == "selection" and scaled["signal"]["type"] != "pool_equal":
        return simulate.selection(scaled, data, start, end, score=score)
    return simulate.run(scaled, data, start, end)


def compute_breakeven(spec: dict, data: dict, start, end, benchmark_series: pd.Series,
                      multipliers=BREAKEVEN_MULTIPLIERS, score=None) -> dict:
    """Find the cost multiple at which annualised excess over ``benchmark_series`` crosses zero."""
    if spec.get("signal", {}).get("type") == "pool_equal":
        return dict(status="costless", multiple=None, label="无成本参照", points=[])

    points = []
    for m in multipliers:
        res = _simulate_at_cost(spec, data, start, end, m, score=score)
        if res is None:
            points.append(dict(multiplier=float(m), excess=None, cagr=None))
            continue
        ex = engine_metrics.excess(res["series"], benchmark_series)
        cap = float(spec["capital"])
        conv = spec.get("convention") or "plan"
        points.append(dict(multiplier=float(m), excess=ex["excess"], t=ex["t"],
                           cagr=engine_metrics.cagr(res["series"], cap, conv)))

    if not points or points[0]["excess"] is None:
        return dict(status="unavailable", multiple=None, label="—", points=points)
    if points[0]["excess"] <= 0:
        return dict(status="negative_at_zero", multiple=0.0, label="零成本即负超额", points=points)

    # Reuse engine_metrics.breakeven_cost for linear interpolation
    lookup = {p["multiplier"]: p["excess"] for p in points}
    cross = engine_metrics.breakeven_cost(lambda m: lookup[float(m)], lookup[0.0], multipliers=multipliers)
    if cross is not None:
        bps = None
        if spec["trading"].get("fidelity") == "weight":
            bps = round(cross * float(spec["trading"]["cost_per_side"]) * 10000, 1)
        label = "%.2f×" % cross + ("（约 %.1fbp/边）" % bps if bps is not None else "")
        return dict(status="found", multiple=round(float(cross), 4), bps_per_side=bps, label=label, points=points)

    if points[-1]["excess"] is not None and points[-1]["excess"] >= 0:
        max_m = multipliers[-1]
        return dict(status="above_max", multiple=None, label="> %g×" % max_m, points=points)
    return dict(status="unavailable", multiple=None, label="—", points=points)


def annual_returns(series: pd.Series) -> dict:
    """Calendar-year returns from a daily NAV series: {year_str: float}."""
    series = pd.Series(series).dropna().sort_index()
    if len(series) < 2:
        return {}
    out = {}
    years = sorted(set(series.index.year))
    prev_end = None
    for yr in years:
        chunk = series[series.index.year == yr]
        if chunk.empty:
            continue
        base = prev_end if prev_end is not None else float(chunk.iloc[0])
        end_val = float(chunk.iloc[-1])
        if base > 0:
            out[str(yr)] = float(end_val / base - 1.0)
        prev_end = end_val
    return out


def drop_best_year(series: pd.Series, capital: float, convention: str = "plan") -> dict:
    """Remove the single best calendar year's daily returns and recompute metrics."""
    series = pd.Series(series).dropna().sort_index()
    daily = series.pct_change().dropna()
    if len(daily) < 30:
        return dict(status="too_short")
    by_year = {}
    for yr, chunk in daily.groupby(daily.index.year):
        by_year[int(yr)] = float((1.0 + chunk).prod() - 1.0)
    if len(by_year) < 2:
        return dict(status="single_year", annual=by_year)
    best_year = max(by_year, key=by_year.get)
    kept = daily[daily.index.year != best_year]
    if len(kept) < 20:
        return dict(status="too_short", best_year=best_year, best_year_return=by_year[best_year])
    # Reconstruct synthetic NAV starting from capital
    synth = pd.concat([pd.Series([float(capital)], index=[kept.index[0] - pd.Timedelta(days=1)]),
                       float(capital) * (1.0 + kept).cumprod()])
    vol = float(kept.std(ddof=1)) if len(kept) > 2 else float("nan")
    return dict(
        status="ready",
        best_year=int(best_year),
        best_year_return=by_year[best_year],
        years_kept=len(by_year) - 1,
        days_kept=int(len(kept)),
        cagr=engine_metrics.cagr(synth, capital, convention),
        vol=vol * float(np.sqrt(engine_metrics.ANNUAL)) if vol == vol else None,
        sharpe=float(kept.mean() / vol * np.sqrt(engine_metrics.ANNUAL)) if vol and vol == vol else None,
        max_drawdown=float(engine_metrics.drawdowns(synth).min()),
        total_return=float(synth.iloc[-1] / capital - 1.0),
        annual={str(k): v for k, v in sorted(by_year.items())},
    )


def yield_bucket_breakdown(sweep_rows: list[dict], buckets: dict | None = None) -> list[dict]:
    """Group multi-start sweep rows by the 10-year yield bucket at each start date."""
    if not sweep_rows:
        return []
    starts = [row["start"] for row in sweep_rows if row.get("start")]
    if buckets is None:
        try:
            from tools import equity_bond_tail as ebt
            buckets = ebt.yield_buckets(starts)
        except Exception:                                     # noqa: BLE001 - yields cache may be absent
            return []
    grouped: dict[str, list[dict]] = {}
    for row in sweep_rows:
        info = buckets.get(row["start"])
        label = info["bucket"] if info else "未分档"
        grouped.setdefault(label, []).append(row)
    order = ["< 2.0%", "2.0% – 3.0%", ">= 3.0%", "未分档"]
    keys = [k for k in order if k in grouped] + [k for k in grouped if k not in order]
    out = []
    for label in keys:
        rows_in = grouped[label]
        cagrs = np.array([r["cagr"] for r in rows_in if r.get("cagr") is not None], dtype=float)
        dds = np.array([r["max_drawdown"] for r in rows_in if r.get("max_drawdown") is not None], dtype=float)
        out.append(dict(
            bucket=label,
            runs=len(rows_in),
            cagr_median=float(np.median(cagrs)) if len(cagrs) else None,
            cagr_min=float(cagrs.min()) if len(cagrs) else None,
            cagr_max=float(cagrs.max()) if len(cagrs) else None,
            drawdown_median=float(np.median(dds)) if len(dds) else None,
            drawdown_worst=float(dds.min()) if len(dds) else None,
        ))
    return out


def _sweep_quantiles(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    cagrs = np.array([r["cagr"] for r in rows if r.get("cagr") is not None], dtype=float)
    dds = np.array([r["max_drawdown"] for r in rows if r.get("max_drawdown") is not None], dtype=float)
    if not len(cagrs):
        return None
    qc = np.percentile(cagrs, [0, 25, 50, 75, 100])
    qd = np.percentile(dds, [0, 25, 50, 75, 100]) if len(dds) else [0, 0, 0, 0, 0]
    return dict(
        runs=len(rows),
        cagr=dict(min=float(qc[0]), q25=float(qc[1]), median=float(qc[2]), q75=float(qc[3]), max=float(qc[4])),
        drawdown=dict(worst=float(qd[0]), q25=float(qd[1]), median=float(qd[2]), q75=float(qd[3]), best=float(qd[4])),
    )


def _round_list(values, digits=4):
    return [None if (v is None or not np.isfinite(v)) else round(float(v), digits) for v in values]


def compare(run_ids: list[str], benchmark_id: str | None = None, random_id: str | None = None,
            with_breakeven: bool = False, root=ROOT) -> dict:
    """Compare 1–6 saved backtest runs on aligned charts, metrics, excess and trials."""
    if not run_ids or not isinstance(run_ids, list):
        raise ValueError("请至少选择 1 次回测")
    seen = []
    for rid in run_ids:
        if rid not in seen:
            seen.append(rid)
    if len(seen) > 6:
        raise ValueError("最多同时比较 6 次回测")

    loaded = [load_run(rid, root) for rid in seen]
    by_id = {item["run_id"]: item for item in loaded}

    benchmark = None
    if benchmark_id:
        benchmark = by_id.get(benchmark_id) or load_run(benchmark_id, root)

    random_run = None
    if random_id:
        random_run = by_id.get(random_id) or load_run(random_id, root)
    else:
        # Check if any selected run is already a random control
        for item in loaded:
            if item["spec"].get("signal", {}).get("type") == "random":
                random_run = item
                break

    # Determine common dates across the selected runs
    common = loaded[0]["series"].index
    for item in loaded[1:]:
        common = common.intersection(item["series"].index)
    common = common.sort_values()

    if len(common) >= 2:
        chart_index = common
        aligned_mode = "common"
    else:
        union = loaded[0]["series"].index
        for item in loaded[1:]:
            union = union.union(item["series"].index)
        chart_index = union.sort_values()
        aligned_mode = "union"

    dates = [str(ts.date()) for ts in chart_index]
    nav_series = []
    dd_series = []
    rolling_frame = {}
    all_years: set[str] = set()
    annual_by_run: dict[str, dict[str, float]] = {}

    for item in loaded:
        s = item["series"]
        if aligned_mode == "common":
            sub = s.reindex(chart_index)
            norm = sub / float(sub.iloc[0])
            dd = engine_metrics.drawdowns(sub)
        else:
            norm = (s / float(s.iloc[0])).reindex(chart_index)
            dd = engine_metrics.drawdowns(s).reindex(chart_index)
        nav_series.append(dict(run_id=item["run_id"], name=item["summary"]["name"], values=_round_list(norm, 4)))
        dd_series.append(dict(run_id=item["run_id"], name=item["summary"]["name"], values=_round_list(dd, 4)))
        roll = (s / s.shift(ROLLING_DAYS) - 1.0).reindex(chart_index)
        rolling_frame[item["run_id"]] = roll
        ann = annual_returns(s)
        annual_by_run[item["run_id"]] = ann
        all_years.update(ann.keys())

    # Trim leading all-NaN rows from rolling 12-month return chart
    roll_df = pd.DataFrame(rolling_frame, index=chart_index).dropna(how="all")
    rolling = dict(
        dates=[str(ts.date()) for ts in roll_df.index],
        series=[
            dict(run_id=item["run_id"], name=item["summary"]["name"],
                 values=_round_list(roll_df[item["run_id"]], 4) if item["run_id"] in roll_df else [])
            for item in loaded
        ],
    )

    sorted_years = sorted(all_years)
    annual_table = dict(
        years=sorted_years,
        series=[
            dict(run_id=item["run_id"], name=item["summary"]["name"],
                 values=[annual_by_run[item["run_id"]].get(yr) for yr in sorted_years])
            for item in loaded
        ],
    )

    # Honesty checks + per-run table rows
    sample_cfg = samples.config(root)
    contaminated_cfg = sample_cfg.get("contaminated_families") or {}
    contaminated_notes = {}
    table_rows = []
    multi_start_rows = []

    for item in loaded:
        summ = item["summary"]
        spec = item["spec"]
        fam = spec.get("family")
        if fam and fam in contaminated_cfg:
            contaminated_notes[fam] = contaminated_cfg[fam]

        badge = sample_status(summ.get("windows"))
        ex_val, ex_t, ex_reason = None, None, None
        breakeven_info = None

        if benchmark is None:
            ex_reason = "未选基准"
        elif benchmark["run_id"] == item["run_id"]:
            ex_reason = "基准本身"
        elif summ.get("kind") == "selection":
            ds = (spec.get("universe") or {}).get("dataset")
            bench_ds = (benchmark["spec"].get("universe") or {}).get("dataset")
            bench_is_pool = benchmark["spec"].get("signal", {}).get("type") == "pool_equal" and bench_ds == ds
            has_random = random_run is not None and (random_run["spec"].get("universe") or {}).get("dataset") == ds
            if not (bench_is_pool and has_random):
                missing_parts = []
                if not bench_is_pool:
                    missing_parts.append("同池等权基准")
                if not has_random:
                    missing_parts.append("随机对照")
                ex_reason = "选股策略需同时指定%s才显示超额" % "和".join(missing_parts)
            else:
                ex = engine_metrics.excess(item["series"], benchmark["series"])
                ex_val, ex_t = ex["excess"], ex["t"]
        else:
            ex = engine_metrics.excess(item["series"], benchmark["series"])
            ex_val, ex_t = ex["excess"], ex["t"]
            if ex_val is None:
                ex_reason = "与基准重叠不足 30 个交易日"

        # Reuse cached breakeven from robustness.json if it matches the selected benchmark
        rob = item.get("robustness")
        if rob and benchmark is not None and rob.get("benchmark_id") == benchmark["run_id"] and rob.get("breakeven"):
            breakeven_info = rob["breakeven"]
        elif with_breakeven and benchmark is not None and ex_val is not None:
            try:
                data = engine_data.load(spec, root)
                score = simulate.selection_scores(spec, data) \
                    if spec.get("kind") == "selection" and spec["signal"]["type"] != "pool_equal" else None
                breakeven_info = compute_breakeven(spec, data, summ["start"], summ["end"],
                                                   benchmark["series"], score=score)
            except Exception:                                 # noqa: BLE001
                breakeven_info = None

        table_rows.append(dict(
            run_id=item["run_id"],
            name=summ["name"],
            spec_hash=summ["spec_hash"],
            preset=summ.get("preset"),
            kind=summ.get("kind"),
            family=fam,
            fidelity=summ.get("fidelity"),
            convention=summ.get("convention"),
            start=summ["start"],
            end=summ["end"],
            data_last=summ.get("data_last"),
            sample=badge,
            note=summ.get("note"),
            metrics=summ.get("metrics") or {},
            excess=ex_val,
            excess_t=ex_t,
            excess_reason=ex_reason,
            breakeven=breakeven_info,
            has_sweep=bool((summ.get("sweep") or {}).get("rows")),
            has_robustness=bool(rob),
        ))

        sweep = (summ.get("sweep") or {}).get("rows")
        if sweep:
            multi_start_rows.append(dict(
                run_id=item["run_id"],
                name=summ["name"],
                summary=(summ.get("sweep") or {}).get("summary"),
                quantiles=_sweep_quantiles(sweep),
                yield_buckets=yield_bucket_breakdown(sweep),
            ))

    names_in = [item["summary"]["name"] for item in loaded]
    hashes_in = [item["summary"]["spec_hash"] for item in loaded]
    trial_info = trials.summary(names=names_in, spec_hashes=hashes_in, root=root)

    return dict(
        run_ids=seen,
        benchmark_id=benchmark["run_id"] if benchmark else None,
        benchmark_name=benchmark["summary"]["name"] if benchmark else None,
        random_id=random_run["run_id"] if random_run else None,
        random_name=random_run["summary"]["name"] if random_run else None,
        aligned_mode=aligned_mode,
        common_days=int(len(common)),
        common_range=[str(common[0].date()), str(common[-1].date())] if len(common) >= 2 else None,
        rows=table_rows,
        charts=dict(
            dates=dates,
            nav=nav_series,
            drawdown=dd_series,
            rolling_12m=rolling,
            annual=annual_table,
        ),
        multi_start=multi_start_rows,
        trials=dict(
            workbench_total=trial_info["workbench_total"],
            matched_total=trial_info["matched_total"],
            ledger_total=trial_info["ledger_total"],
            by_window=trial_info["by_window"],
        ),
        contaminated_families=contaminated_notes,
    )


def robustness(run_id: str, benchmark_id: str | None = None, root=ROOT, data=None,
               buckets: dict | None = None, save_cache: bool = True) -> dict:
    """Run cost sensitivity (0.5x/1x/2x + breakeven), +-1m start shift, and drop-best-year."""
    item = load_run(run_id, root)
    summ = item["summary"]
    spec = item["spec"]
    if not spec:
        raise ValueError("回测 %s 缺少 spec.json，无法重跑稳健性检验" % run_id)

    bench = load_run(benchmark_id, root) if (benchmark_id and benchmark_id != run_id) else None
    capital = float(spec["capital"])
    convention = summ.get("convention") or spec.get("convention") or "plan"
    start = pd.Timestamp(summ["start"])
    end = pd.Timestamp(summ["end"])

    data = data if data is not None else engine_data.load(spec, root)
    score = None
    if spec["kind"] == "selection" and spec["signal"]["type"] != "pool_equal":
        score = simulate.selection_scores(spec, data)

    # 1. Cost sensitivity: 0.5x / 1x / 2x
    cost_rows = []
    if spec.get("signal", {}).get("type") == "pool_equal":
        cost_rows.append(dict(multiplier=1.0, label="无成本参照", metrics=summ["metrics"],
                              excess=None, excess_t=None, note="同池等权参照不计交易成本"))
    else:
        for mult in COST_MULTIPLIERS:
            res = _simulate_at_cost(spec, data, start, end, mult, score=score)
            if res is None:
                continue
            m = engine_metrics.metrics(res, capital, convention)
            ex = engine_metrics.excess(res["series"], bench["series"]) if bench else dict(excess=None, t=None)
            cost_rows.append(dict(
                multiplier=float(mult),
                label="%g×" % mult,
                metrics=m,
                excess=ex["excess"],
                excess_t=ex["t"],
                note="敏感性参考（真实不可低于法定费率）" if mult < 1.0 else ("当前设定" if mult == 1.0 else "压力测试"),
            ))

    # 2. Breakeven cost (requires benchmark)
    breakeven = compute_breakeven(spec, data, start, end, bench["series"], score=score) if bench else None

    # 3. Start-date shift: -1m (-21 sessions) / base / +1m (+21 sessions)
    date_index = (data.get("prices") if "prices" in data else data.get("index") if "index" in data else data["close"]).index
    # Locate the first trading day >= start
    pos_candidates = date_index.searchsorted(start)
    base_pos = min(int(pos_candidates), len(date_index) - 1)
    min_pos = 0
    if spec["kind"] == "allocation" and spec["signal"]["type"] == "dynamic":
        min_pos = int(spec["signal"].get("window", 0)) - 1
    end_pos = int(date_index.searchsorted(end, side="right")) - 1

    shift_rows = []
    for delta, label in ((-SHIFT_SESSIONS, "提前 1 个月（-21 日）"), (0, "原起点"), (SHIFT_SESSIONS, "延后 1 个月（+21 日）")):
        target_pos = base_pos + delta
        if target_pos < min_pos or target_pos > end_pos - 30:
            shift_rows.append(dict(shift=delta, label=label, status="out_of_range"))
            continue
        shifted_start = date_index[target_pos]
        if delta == 0:
            m = summ["metrics"]
        else:
            res = simulate.selection(spec, data, shifted_start, end, score=score) \
                if (spec["kind"] == "selection" and spec["signal"]["type"] != "pool_equal") \
                else simulate.run(spec, data, shifted_start, end)
            if res is None:
                shift_rows.append(dict(shift=delta, label=label, status="too_short"))
                continue
            m = engine_metrics.metrics(res, capital, convention)
        shift_rows.append(dict(shift=delta, label=label, status="ready",
                               start=str(shifted_start.date()), end=str(end.date()), metrics=m))

    # 4. Drop best calendar year
    drop_best = drop_best_year(item["series"], capital, convention)

    # 5. Yield-bucket breakdown if multi-start sweep exists
    sweep_rows = (summ.get("sweep") or {}).get("rows") or []
    y_buckets = yield_bucket_breakdown(sweep_rows, buckets=buckets) if sweep_rows else []

    out = dict(
        run_id=run_id,
        name=summ["name"],
        spec_hash=summ["spec_hash"],
        start=summ["start"],
        end=summ["end"],
        fidelity=summ.get("fidelity"),
        convention=convention,
        sample=sample_status(summ.get("windows")),
        benchmark_id=bench["run_id"] if bench else None,
        benchmark_name=bench["summary"]["name"] if bench else None,
        computed_at=datetime.now(timezone.utc).isoformat(),
        base_metrics=summ["metrics"],
        cost_sensitivity=cost_rows,
        breakeven=breakeven,
        start_shift=shift_rows,
        drop_best_year=drop_best,
        yield_buckets=y_buckets,
    )
    if save_cache:
        target = Path(root) / runs.OUTPUT / run_id / "robustness.json"
        paths.write_atomic(target, json.dumps(out, ensure_ascii=False, indent=2, default=str), root)
    return out


def prereg_draft(strategy_id: str, root=ROOT) -> dict:
    """Render a pre-registration Markdown draft from doc/preregistration_template.md (read-only)."""
    row = strategies.get(strategy_id, root)
    spec = row["spec"]
    latest = row.get("latest")
    digest = row.get("spec_hash") or ""
    trial_info = trials.summary(names=[spec["name"]], spec_hashes=[digest] if digest else None, root=root)
    sample_cfg = samples.config(root)
    win = sample_cfg["windows"]
    today = datetime.now().strftime("%Y%m%d")
    slug = "".join(ch if ch.isalnum() else "_" for ch in strategy_id).strip("_") or "strategy"
    suggested_file = "doc/%s_protocol_%s.md" % (slug, today)

    t = spec.get("trading") or {}
    if t.get("fidelity") == "weight":
        cost_text = "权重级近似，单边 %.1fbp" % (float(t.get("cost_per_side", 0)) * 10000)
    else:
        cost_text = "股数级，%s股一手，佣金 %.1f‱（最低 %.0f 元），卖出印花税 %.1f‰（ETF 免），滑点 %.0fbp" % (
            t.get("lot", 100), float(t.get("commission", 0)) * 10000, float(t.get("min_commission", 5)),
            float(t.get("sell_tax", 0)) * 1000, float(t.get("slippage", 0)) * 10000,
        )

    universe_text = "、".join((spec.get("universe") or {}).get("codes") or []) \
        if spec["kind"] == "allocation" else ("特征面板 " + str((spec.get("universe") or {}).get("dataset")))
    reb = spec.get("rebalance") or {}
    reb_text = "每天检查" if reb.get("daily") else ("每月首个交易日" if reb.get("monthly") else "每 %s 个交易日" % reb.get("every_sessions"))
    latest_line = "尚未回测"
    if latest and latest.get("metrics"):
        m = latest["metrics"]
        latest_line = "%s → %s（%s），年化 %.2f%%，最大回撤 %.2f%%" % (
            latest["start"], latest["end"], "、".join(latest.get("windows") or []),
            100 * (m.get("cagr") or 0), 100 * (m.get("max_drawdown") or 0),
        )

    draft = f"""# 预登记：{spec["name"]}（{today}）

> 本草稿由工作台自动生成（只读，未写入仓库）。请补全“为什么做 / 守卫 / 判据 / 之后怎样”，另存为 `{suggested_file}` 并**提交到 Git 之后**，再在“策略比较 → 每日任务与前向”用文件名或提交号解封留出段；真正加入定时任务仍需在命令行确认。

## 0. 开跑前清单（全部打勾才运行）

- [ ] [试验账本](trial_ledger.md) 已核对（当前全库 {trial_info["ledger_total"]} 条，工作台自动记录 {trial_info["workbench_total"]} 条，与本策略直接相关 {trial_info["matched_total"]} 条）
- [ ] 写明本检验在同族里是第 ____ 次（第二次及以后须提高门槛）
- [ ] 目标样本窗：留出段（{win["holdout"]["start"]} ~ {win["holdout"]["end"]}，每个 `spec_hash` 仅允许解封一次）或前向段（{win["forward"]["start"]} 起）
- [ ] 本文已提交，提交号：`________`

## 1. 为什么做

（请填写：本策略要回答什么问题、如果通过会改变哪个现行决策。）

## 2. 六行标准（arXiv:2611.18934 §4）

| # | 字段 | 本检验 |
| --- | --- | --- |
| 1 | 测试窗与资产数 | 留出段 {win["holdout"]["start"]} ~ {win["holdout"]["end"]} / 前向段 {win["forward"]["start"]} 起；标的：{universe_text} |
| 2 | 主模型与参数截止日 | 规格哈希 `{digest[:12]}`（{spec["kind"]} / {spec["signal"].get("type")}）；开发段参数截止 {win["dev"]["end"]} |
| 3 | 成本模型与盈亏平衡成本 | {cost_text}；盈亏平衡成本见稳健性检验报告 |
| 4 | 搜索规模 | 本策略已记录 {trial_info["matched_total"]} 次；工作台累计 {trial_info["workbench_total"]} 次 |
| 5 | 多重性处理 | 单次留出解封只判一次；起点重叠时只看中位数与方向一致率 |
| 6 | 基准与对照 | {"同池等权（pool_equal）+ 随机 30 只（random_30）" if spec["kind"] == "selection" else "沪深300ETF 买入持有 / 四腿等权 / 固定 60/40"} |

## 3. 固定的构造（运行前写死）

| 项 | 取值 |
| --- | --- |
| 策略 ID / 哈希 | `{strategy_id}` / `{digest}` |
| 标的 | {universe_text} |
| 信号 | `{json.dumps(spec.get("signal"), ensure_ascii=False)}` |
| 调仓节奏 | {reb_text} |
| 交易规则 | {cost_text} |
| 风控叠加 | `{json.dumps(spec.get("overlay") or {"type": "none"}, ensure_ascii=False)}` |
| 本金 | {spec.get("capital"):,.0f} |
| 最近开发段回测 | {latest_line} |

## 4. 有效性守卫（先判；不过则整轮 void）

| # | 守卫 | 阈值 |
| --- | --- | --- |
| G1 | 数据覆盖率与无缺失交易日 | ≥ 95% |

## 5. 判据（机械可判；其余一律描述性）

| # | 假设 | 通过条件 |
| --- | --- | --- |
| H1 | 扣成本后跑赢基准 | 超额 > 0 且满足预设回撤上限 |

## 6. 之后怎样（现在写死）

- 通过：进入只读前向影子跟踪，不在无命令行确认的情况下改动实盘或定时任务。
- 不通过：记录负结果并关闭本参数方向。
- void：修数据后重评，不改规则。

## 7. 不能主张的

1. 开发段结果均为样本内，不代表样本外表现；
2. 模拟与真实执行存在整手、流动性、折溢价差异；
3. 未扣费用（如基金申赎、资金闲置利差等）不计入收益；
4. 盈亏平衡成本为线性插值估计，不代表可按零成本交易。
"""
    return dict(strategy_id=strategy_id, name=spec["name"], spec_hash=digest,
                suggested_file=suggested_file, markdown=draft)
