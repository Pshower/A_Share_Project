"""Read-only views of the three execution books and the S2 shadow record.

The workbench is a PPO-era tool and had no view of the plan's account at all: the three books
(live / paper / backtest) and the shadow recorder existed only on the command line.  These
helpers add the missing read path and nothing else -- no writes, no order placement.

Every number here is computed by ``tools.account_ledger`` itself (``curve``, ``replay``), not
re-derived: a dashboard that rounds its own way is a second source of truth, and the whole point
of the ledger is that there is only one.  ``tests/test_web_execution.py`` asserts the page and the
CLI agree on the real books.
"""
from __future__ import annotations

import json
from pathlib import Path

from tools import account_ledger as ledger

BOOKS = ledger.ACCOUNTS
SHADOW = Path("reports") / "shadow" / "e1_shadow.jsonl"
SHADOW_STATE = Path("reports") / "shadow" / "e1_state.json"
VARIANTS = Path("reports") / "shadow" / "variants"
ALLOC = Path("reports") / "shadow" / "alloc"
VARIANT_LABELS = {"A": "20 特征等权（对照）", "B": "反转两因子", "C": "反转+低波", "D": "随机对照"}
ALLOC_LABELS = {"fixed6040": "现行腿（静态参照）", "minvar": "最小方差", "cvar": "CVaR95"}
NAMES = Path("data") / "stock_list" / "stock_names.csv"

_name_cache = {"key": None, "map": {}}


def names(root):
    """Code to Chinese short name, from the one local snapshot; empty when it is absent.

    The shadow ledger stores codes only -- that is the right unit for the record and the wrong
    unit for a person reading a list of thirty of them.
    """
    path = Path(root) / NAMES
    if not path.exists():
        return {}
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    if _name_cache["key"] != (str(path), stamp):
        import pandas as pd
        frame = pd.read_csv(path)
        frame["code"] = frame["code"].astype(str).str.zfill(6)
        _name_cache["map"] = dict(zip(frame["code"], frame["name"].astype(str)))
        _name_cache["key"] = (str(path), stamp)
    return _name_cache["map"]


def _read(path):
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _paths(root, name):
    base = Path(root) / "reports" / "account" / name
    return dict(base=base, config=base / "account.json", trades=base / "trades.jsonl",
                snapshots=base / "snapshots.jsonl")


def books(root):
    """One row per book: what it is worth now, and whether it has been opened at all."""
    rows = []
    for name in BOOKS:
        path = _paths(root, name)
        if not path["config"].exists():
            rows.append(dict(name=name, opened=False))
            continue
        cfg = ledger.config(path["config"])
        snapshots = _read(path["snapshots"])
        trades = _read(path["trades"])
        curve = ledger.curve(snapshots=snapshots, cfg=cfg) if snapshots else dict(status="no_snapshots")
        rows.append(dict(name=name, opened=True, capital=cfg["capital"], start_date=cfg["start_date"],
                         fills=len([row for row in trades if row.get("action") != "dividend"]),
                         dividends=len([row for row in trades if row.get("action") == "dividend"]),
                         last=curve.get("last"), nav=curve.get("nav"),
                         total_return=curve.get("total_return"),
                         worst_drawdown=curve.get("worst_drawdown"), status=curve.get("status")))
    return rows


def book(root, name):
    """Curve, holdings and fills for one book, as the CLI reports them."""
    if name not in BOOKS:
        raise ValueError("unknown book %r; choose one of %s" % (name, ", ".join(BOOKS)))
    path = _paths(root, name)
    if not path["config"].exists():
        return dict(name=name, opened=False)
    cfg = ledger.config(path["config"])
    snapshots = _read(path["snapshots"])
    trades = _read(path["trades"])
    live_book = ledger.replay(trades, cfg["capital"])
    curve = ledger.curve(snapshots=snapshots, cfg=cfg) if snapshots else dict(status="no_snapshots")
    last = max(snapshots, key=lambda row: str(row["date"])) if snapshots else None
    prices = (last or {}).get("prices") or {}
    positions = []
    for code, shares in sorted(live_book["positions"].items()):
        price = float(prices.get(code) or 0.0)
        value = price * shares
        positions.append(dict(code=code, shares=shares, price=price, value=value,
                              weight=value / float((last or {}).get("nav") or 1.0)))
    fills = [row for row in trades if row.get("action") != "dividend"]
    fees = sum(float(row.get("fee") or 0.0) for row in fills)
    series = curve.get("series") or {}
    return dict(name=name, opened=True, capital=cfg["capital"], start_date=cfg["start_date"],
                curve=curve, dates=list(series.keys()), navs=list(series.values()),
                cash=live_book["cash"], positions=positions,
                trades=dict(count=len(fills), fees=round(fees, 2),
                            last=[dict(date=row.get("date"), code=row.get("code"),
                                       action=row.get("action"), shares=row.get("shares"),
                                       price=row.get("price"), source=row.get("source"))
                                  for row in fills[-8:]]),
                last_snapshot=dict(date=(last or {}).get("date"),
                                   price_dates=(last or {}).get("price_dates") or {},
                                   provisional=bool((last or {}).get("provisional"))))


def _chain(rows):
    """Cumulative book, pool and index levels, one entry per row (stale rows included)."""
    level, pool, index = 1.0, 1.0, 1.0
    out = []
    for row in rows:
        change = (row.get("interval") or {}).get("return")
        if change is not None:
            level *= 1.0 + float(change)
        comparison = row.get("benchmark") or {}
        if comparison.get("pool_equal") is not None:
            pool *= 1.0 + float(comparison["pool_equal"])
        if comparison.get("hs300") is not None:
            index *= 1.0 + float(comparison["hs300"])
        out.append((level, pool, index))
    return out


def shadow(root, limit=8):
    """The S2 recorder's decisions, the names it picked, and what state it is holding.

    ``days`` is the list a reader actually wants: every session that produced a book, the thirty
    names in it, and what was bought/dropped against the previous decision.  The recorder stores
    codes and scores; names are joined from the local snapshot when it exists.
    """
    rows = _read(Path(root) / SHADOW)
    state_path = Path(root) / SHADOW_STATE
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    lookup = names(root)
    recent = []
    for row in rows[-limit:]:
        recent.append(dict(recorded_at=row.get("recorded_at"), status=row.get("status"),
                           panel_date=row.get("panel_date"), holdings=len(row.get("book") or []),
                           held_from=row.get("held_from"), rebalance_due=row.get("rebalance_due"),
                           decision=row.get("decision") or "legacy",
                           sessions_held=row.get("sessions_held"),
                           reason=row.get("reason"), construction=row.get("construction")))
    days, previous = [], set()
    chain = []
    # ``chain`` has one entry per row, so the second loop must index it by the row's own position.
    # A separate counter that only advanced on ``decided`` rows left every day after the first stale
    # row reading an older entry -- harmless while all levels were 1.0000, wrong from the first real
    # interval onward, and wrong by however many stale rows came before it.
    chain = _chain(rows)
    for position, row in enumerate(rows):
        if row.get("status") != "decided" or not row.get("book"):
            continue
        # A row whose ``held_from`` is empty is a book being opened, not a book being rotated:
        # the first entry in the ledger is the archived 2024-12-31 seed, and diffing the forward
        # run against it would report 26 spurious "buy" decisions.
        fresh = not row.get("held_from")
        if fresh:
            previous = set()
        book = list(row["book"])
        scores = row.get("score") or {}
        ordered = sorted(book, key=lambda code: scores.get(code, float("inf")))
        current = set(book)
        interval = row.get("interval") or {}
        days.append(dict(
            panel_date=str(row.get("panel_date") or ""),
            recorded_at=row.get("recorded_at"),
            held_from=row.get("held_from"),
            decision=row.get("decision") or "legacy",   # rows written before the 20-session cadence
            sessions_held=row.get("sessions_held"),
            interval=interval,
            int_return=interval.get("return"),
            interval_from=interval.get("from"),
            chained_nav=round(chain[position][0], 6),
            chained_pool=round(chain[position][1], 6),
            chained_hs300=round(chain[position][2], 6),
            pool_return=(row.get("benchmark") or {}).get("pool_equal"),
            hs300_return=(row.get("benchmark") or {}).get("hs300"),
            rebalance_due=bool(row.get("rebalance_due")),
            names=[dict(code=code, name=lookup.get(code, ""), score=round(float(scores[code]), 4)
                        if code in scores else None, change="in" if previous and code not in previous
                        else ("held" if previous else "new"))
                   for code in ordered],
            entries=[dict(code=code, name=lookup.get(code, ""))
                     for code in (sorted(current - previous) if previous else [])],
            exits=[dict(code=code, name=lookup.get(code, ""))
                   for code in (sorted(previous - current) if previous else [])],
            overlap=len(current & previous) if previous else None,
        ))
        previous = current
    return dict(rows=len(rows), decided=len([row for row in rows if row.get("status") == "decided"]),
                stale=len([row for row in rows if row.get("status") == "stale"]),
                recent=recent, days=days,
                chained_nav=round(chain[-1][0], 6) if chain else 1.0,
                chained_pool=round(chain[-1][1], 6) if chain else 1.0,
                chained_hs300=round(chain[-1][2], 6) if chain else 1.0,
                state=dict(holdings=len(state.get("holdings") or []),
                           entry_date=state.get("entry_date"),
                           last_panel_date=state.get("last_panel_date"),
                           runs=state.get("runs")))


def variant_books(root):
    """The four frozen weightings, side by side: each chain, its latest decision, its stale rows.

    Reads only what the variant recorder wrote -- same rule as every other view here, the books
    are the only truth and this page never re-derives a number they do not already carry.
    """
    out = []
    for letter in sorted(VARIANT_LABELS):
        rows = _read(Path(root) / VARIANTS / ("%s_shadow.jsonl" % letter))
        if not rows:
            out.append(dict(letter=letter, label=VARIANT_LABELS[letter], opened=False))
            continue
        chain = _chain(rows)
        decided = [row for row in rows if row.get("status") == "decided"]
        latest = decided[-1] if decided else None
        out.append(dict(
            letter=letter, label=VARIANT_LABELS[letter], opened=True,
            rows=len(rows), decided=len(decided),
            stale=len([row for row in rows if row.get("status") == "stale"]),
            latest=dict(panel_date=(latest or {}).get("panel_date"),
                        decision=(latest or {}).get("decision"),
                        sessions_held=(latest or {}).get("sessions_held"),
                        holdings=len((latest or {}).get("book") or []),
                        interval=(latest or {}).get("interval")),
            chained_nav=round(chain[-1][0], 6) if chain else 1.0,
            chained_pool=round(chain[-1][1], 6) if chain else 1.0,
            chained_hs300=round(chain[-1][2], 6) if chain else 1.0,
            recent=[dict(recorded_at=row.get("recorded_at"), status=row.get("status"),
                         panel_date=row.get("panel_date"), reason=row.get("reason"))
                    for row in rows[-4:]]))
    return out


def alloc_books(root):
    """The three allocation shadow books: latest decision row each, with the weights it holds.

    The books are unit-level (nav starts at 1 - cost on the establishment row), and the page
    shows them exactly at that level -- no annualisation, no verdicts before the frozen date.
    """
    out = []
    for arm in ("fixed6040", "minvar", "cvar"):
        rows = _read(Path(root) / ALLOC / ("%s_alloc.jsonl" % arm))
        decisions = [row for row in rows if row.get("kind") == "decision"]
        if not decisions:
            out.append(dict(arm=arm, label=ALLOC_LABELS[arm], opened=False))
            continue
        latest = decisions[-1]
        status_rows = [row for row in rows if row.get("kind") == "status"]
        out.append(dict(
            arm=arm, label=ALLOC_LABELS[arm], opened=True, rows=len(rows),
            decisions=len(decisions),
            latest=dict(price_date=latest.get("price_date"), steps=latest.get("steps"),
                        action=latest.get("action"), nav=latest.get("nav"),
                        weights=latest.get("weights") or {},
                        turnover_total=latest.get("turnover_total"),
                        cost_total=latest.get("cost_total"),
                        rebalance_every=latest.get("rebalance_every"),
                        capital=latest.get("capital")),
            last_status=(status_rows[-1].get("status") if status_rows else None),
            judged_from="2026-11-20",            # the frozen open date; first read due ~2027-11
            stopped="2026-11-28",                # recording stopped; see doc/shadow_alloc_20261123.md §5
        ))
    return out


# ---------------------------------------------------------------------------------------------
# Overview: one page answering "how is the strategy doing, and what does it pick today".
#
# Same rule as above -- every number is read from the books, the shadow ledger or the recommender;
# the only derivations are presentational (a drawdown series from the ledger's own NAV series, a
# 20-session countdown from the exchange calendar).  Pre-registered labels travel with the data so
# the page cannot show a stock list without saying what that list has and has not proven.
# ---------------------------------------------------------------------------------------------
JOBS_HISTORY = Path("logs") / "jobs" / "history.tsv"
E1_HOLD = 20

STRATEGY = dict(
    name="CPPI 四腿 ETF 配置",
    rule="楼层 0.90 × 峰值、倍数 6、不交易带 5%；风险腿 = 6 × (净值 − 0.9 × 峰值) / 净值，夹在 0–100%",
    legs=[dict(code="510300", name="沪深300ETF", share="风险腿 25%"),
          dict(code="510500", name="中证500ETF", share="风险腿 25%"),
          dict(code="513500", name="标普500ETF（QDII）", share="风险腿 50%"),
          dict(code="511010", name="国债ETF", share="安全腿 = 1 − 风险腿")],
    expectations=[
        dict(label="真实 ETF 129 个起点，日频中位年化", value="+4.43%", note="2016–2026，多为 2–3% 利率环境"),
        dict(label="今天的利率档（10y < 2%）同档起点中位", value="0.67% 日频 / 1.24% 月频",
             note="22 个起点、窗口不足 3 年；作者稳态判断 2–4%"),
        dict(label="日频最差回撤", value="−8.24%", note="月频 −11.91%；长样本 −10.35%，≤10% 不是结构保证"),
        dict(label="年化 ≥ 7% 的起点占比", value="3.9%", note="7% 是尾部，不是预期"),
    ],
    sources=["doc/conclusions_20261128.md", "doc/plan_backtest_20261112.md", "doc/delivery_20261116.md"],
)

STOCK_CAVEAT = (
    "这份名单来自 E1 影子规则（20 个价格特征取反转方向、等权打分、买分数最低的 30 只、跌出前 60 才换、持有 20 个交易日）。"
    "它所属的“价格特征 alpha”族在 E1（t 0.42）与 E2（t 0.23）两次预登记中都没有通过，已永久关闭；"
    "影子只是按冻结规则前向记账，不是经过验证的选股，也不是投资建议。"
)


def _drawdowns(navs, capital):
    peak, out = float(capital), []
    for value in navs:
        peak = max(peak, float(value))
        out.append(round(float(value) / peak - 1.0, 6))
    return out


def _book_summary(root, name, note):
    detail = book(root, name)
    if not detail.get("opened"):
        return dict(name=name, opened=False, note=note)
    curve = detail["curve"]
    return dict(name=name, opened=True, note=note, capital=detail["capital"],
                start_date=detail["start_date"], first=curve.get("first"), last=curve.get("last"),
                days=curve.get("days"), nav=curve.get("nav"), total_return=curve.get("total_return"),
                annualised=curve.get("annualised"), drawdown=curve.get("drawdown"),
                worst_drawdown=curve.get("worst_drawdown"), dates=detail["dates"],
                navs=[round(float(value) / float(detail["capital"]), 6) for value in detail["navs"]],
                drawdowns=_drawdowns(detail["navs"], detail["capital"]),
                positions=detail["positions"], cash=detail["cash"], trades=detail["trades"])


def _session_after(start, count):
    """The ``count``-th exchange session strictly after ``start``; None when the calendar cannot say."""
    try:
        import pandas as pd
        from tools import trading_calendar
        dates = trading_calendar.load()
        later = dates[dates > pd.Timestamp(start)].sort_values()
        return str(later.iloc[count - 1].date()) if len(later) >= count else None
    except Exception:                                              # noqa: BLE001 - presentational
        return None


def _jobs(root, limit=9):
    path = Path(root) / JOBS_HISTORY
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines()[-limit:]:
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append(dict(at=parts[0], job=parts[1], status=parts[2]))
    return rows


def _expected_last_session(today=None):
    """The latest session whose close should already be booked (today counts after 21:30)."""
    try:
        import pandas as pd
        from tools import trading_calendar
        now = pd.Timestamp.now() if today is None else pd.Timestamp(today)
        dates = trading_calendar.load()
        cutoff = now.normalize() if now.hour * 60 + now.minute >= 21 * 60 + 30 else now.normalize() - pd.Timedelta(days=1)
        past = dates[dates <= cutoff]
        return str(past.max().date()) if len(past) else None
    except Exception:                                              # noqa: BLE001 - presentational
        return None


def _short_term_volatility(root, paper, backtest):
    """Short-term fluctuation diagnostics: historical quantile, sigma, static gap & 4-leg ER."""
    if not paper.get("opened") or not paper.get("dates"):
        return None
    try:
        import math
        import numpy as np
        import pandas as pd

        fund_dir = Path(root) / "data" / "online" / "fund"
        leg_series = {}
        for leg in STRATEGY["legs"]:
            code = leg["code"]
            path = fund_dir / ("hist_%s.csv" % code)
            if not path.exists():
                continue
            df = pd.read_csv(path, encoding="utf-8-sig")
            df["date"] = pd.to_datetime(df["date"])
            s = pd.Series(df["close"].astype(float).to_numpy(), index=df["date"]).sort_index().dropna()
            leg_series[code] = s

        first_str, last_str = paper["first"], paper["last"]
        first_ts, last_ts = pd.Timestamp(first_str), pd.Timestamp(last_str)
        # Count actual trading sessions between first and last using the primary ETF cache if present
        ref = leg_series.get("510300")
        if ref is None and leg_series:
            ref = next(iter(leg_series.values()))
        if ref is not None:
            elapsed = int(len(ref.loc[first_ts:last_ts]) - 1)
        else:
            elapsed = max(len(paper["dates"]) - 1, 1)
        elapsed = max(elapsed, 1)

        # Evaluate since-start while <= 60 sessions; switch to trailing 20 sessions once older
        if elapsed <= 60 or len(paper["navs"]) <= 21:
            horizon = elapsed
            window_label = "开账至今（%d 个交易日）" % horizon
            current_return = float(paper["total_return"])
            win_start_ts = first_ts
        else:
            horizon = 20
            window_label = "近 20 个交易日"
            current_return = float(paper["navs"][-1] / paper["navs"][-21] - 1.0)
            win_start_ts = pd.Timestamp(paper["dates"][-21])

        # 1. Historical同期限分布 & sigma from the sealed backtest book
        hist = None
        if backtest.get("opened") and len(backtest.get("navs") or []) > horizon + 30:
            bt_s = pd.Series([float(v) for v in backtest["navs"]])
            bt_daily = bt_s.pct_change().dropna()
            daily_vol = float(bt_daily.std(ddof=1)) if len(bt_daily) > 2 else 0.0
            ann_vol = daily_vol * math.sqrt(242)
            horizon_sigma = daily_vol * math.sqrt(horizon)
            rolling = (bt_s / bt_s.shift(horizon) - 1.0).dropna()
            if len(rolling) >= 20:
                qs = np.percentile(rolling, [1, 5, 10, 50, 95])
                pct_rank = float((rolling <= current_return).mean())
                z_score = float(current_return / horizon_sigma) if horizon_sigma > 0 else None
                drawdown = float(paper.get("drawdown") or 0.0)
                if pct_rank < 0.01 or drawdown <= -0.07:
                    status, status_label = "alert", "异常偏弱（需排查）"
                elif pct_rank < 0.05 or (z_score is not None and z_score <= -2.0):
                    status, status_label = "watch", "偏弱（接近历史 P5）"
                else:
                    status, status_label = "normal", "正常波动区间"
                hist = dict(
                    samples=int(len(rolling)),
                    ann_vol=round(ann_vol, 4),
                    horizon_sigma=round(horizon_sigma, 4),
                    z_score=round(z_score, 2) if z_score is not None else None,
                    percentile=round(pct_rank, 4),
                    p1=round(float(qs[0]), 4),
                    p5=round(float(qs[1]), 4),
                    p10=round(float(qs[2]), 4),
                    p50=round(float(qs[3]), 4),
                    p95=round(float(qs[4]), 4),
                    worst=round(float(rolling.min()), 4),
                    status=status,
                    status_label=status_label,
                )

        # 2. Active deviation vs static buy-and-hold of initial opening trades (separates market vs CPPI whipsaw)
        static_return = active_gap = whipsaw_est = None
        trades_path = Path(root) / "reports" / "account" / "paper" / "trades.jsonl"
        all_trades = _read(trades_path)
        if all_trades and leg_series:
            open_date = all_trades[0].get("date")
            open_trades = [t for t in all_trades if t.get("date") == open_date and t.get("action") == "buy"]
            later_fees = sum(float(t.get("fee", 0.0)) for t in all_trades if t.get("date") != open_date)
            capital = float(paper["capital"])
            if open_trades and all(t["code"] in leg_series for t in open_trades):
                bh_pnl = 0.0
                for t in open_trades:
                    s = leg_series[t["code"]]
                    s_to = s.loc[:last_ts]
                    if s_to.empty:
                        bh_pnl = None
                        break
                    px_now = float(s_to.iloc[-1])
                    bh_pnl += float(t["shares"]) * (px_now - float(t["price"])) - float(t.get("fee", 0.0))
                if bh_pnl is not None and capital > 0:
                    static_return = round(bh_pnl / capital, 4)
                    active_gap = round(float(paper["total_return"]) - static_return, 4)
                    whipsaw_est = round(active_gap + later_fees / capital, 4)

        # 3. Four legs: realized vol, own 1y vol quantile, Vol10/Vol60 ratio, and Efficiency Ratio (ER)
        leg_rows = []
        for leg in STRATEGY["legs"]:
            code, name = leg["code"], leg["name"]
            s = leg_series.get(code)
            if s is None:
                continue
            s_to = s.loc[:last_ts]
            if len(s_to) < 25:
                continue
            log_r = np.log(s_to / s_to.shift(1)).dropna()
            vol20_series = log_r.rolling(20).std(ddof=0) * math.sqrt(242)
            vol20 = float(vol20_series.iloc[-1]) if len(vol20_series) and np.isfinite(vol20_series.iloc[-1]) else None
            vol10 = float(log_r.iloc[-10:].std(ddof=0) * math.sqrt(242)) if len(log_r) >= 10 else None
            vol60 = float(log_r.iloc[-60:].std(ddof=0) * math.sqrt(242)) if len(log_r) >= 60 else None
            vol_ratio = round(vol10 / vol60, 2) if (vol10 and vol60 and vol60 > 0) else None
            recent_v = vol20_series.dropna().iloc[-252:]
            vol_pct = round(float((recent_v <= vol20).mean()), 3) if (vol20 is not None and len(recent_v) >= 20) else None

            win_s = s_to.loc[win_start_ts:]
            if len(win_s) < 3:
                win_s = s_to.iloc[-min(len(s_to), 21):]
            ret_win = float(win_s.iloc[-1] / win_s.iloc[0] - 1.0)
            path_len = float(win_s.diff().abs().sum())
            er = float(abs(win_s.iloc[-1] - win_s.iloc[0]) / path_len) if path_len > 0 else None
            if er is None:
                regime_tag = "—"
            elif er < 0.20:
                regime_tag = "强震荡（锯齿高发）"
            elif er < 0.45:
                regime_tag = "温和震荡"
            else:
                regime_tag = "单边趋势"
            leg_rows.append(dict(
                code=code, name=name, ret=round(ret_win, 4),
                vol_20=round(vol20, 4) if vol20 is not None else None,
                vol_pct=vol_pct, vol_ratio=vol_ratio,
                er=round(er, 3) if er is not None else None,
                regime=regime_tag,
            ))

        return dict(
            as_of=last_str,
            window_days=horizon,
            window_label=window_label,
            current_return=round(current_return, 4),
            historical=hist,
            static_return=static_return,
            active_gap=active_gap,
            whipsaw_est=whipsaw_est,
            legs=leg_rows,
        )
    except Exception:                                              # noqa: BLE001 - presentational
        return None


def overview(root):
    """Strategy performance, today's allocation and today's stock list, in one read."""
    paper = _book_summary(root, "paper", "前向模拟：每天按收盘价自动落账，是这套方案唯一的样本外记录")
    backtest = _book_summary(root, "backtest", "历史回测：2019-01-02 单一起点的同引擎导出（封口件，非样本外）")

    allocation = None
    try:
        from tools import daily_allocation
        advice = daily_allocation.recommendation(book="paper")
        allocation = dict(as_of=advice.get("as_of"), action=advice.get("action"),
                          risky_target=advice.get("risky_target"), risky_now=advice.get("risky_now"),
                          nav=advice.get("nav"), drawdown=advice.get("drawdown"),
                          sleeves=advice.get("sleeves") or [], warnings=advice.get("warnings") or [])
    except Exception as error:                                     # noqa: BLE001
        allocation = dict(error="%s: %s" % (type(error).__name__, str(error)[:200]))

    regime = None
    try:
        from tools import daily_ops
        regime = daily_ops.regime()
    except Exception:                                              # noqa: BLE001
        regime = None

    record = shadow(root, limit=1)
    days = record["days"]
    latest = days[-1] if days else None
    entry = (record.get("state") or {}).get("entry_date")
    judgment = _session_after(entry, E1_HOLD) if entry else None
    stocks = dict(
        caveat=STOCK_CAVEAT, entry_date=entry, judgment_date=judgment,
        judgment_rule="第一期（第 20 个交易日）结算：链式净值 − 同池等权 > 0 才算“有信息”，否则关闭；与沪深300 差异号按“无结论”。即使为正也只是一期 20 天、功效极低。",
        panel_date=(latest or {}).get("panel_date"), decision=(latest or {}).get("decision"),
        sessions_held=(latest or {}).get("sessions_held"),
        names=(latest or {}).get("names") or [],
        chained_nav=record["chained_nav"], chained_pool=record["chained_pool"],
        chained_hs300=record["chained_hs300"],
        curve=dict(dates=[day["panel_date"] for day in days],
                   book=[day["chained_nav"] for day in days],
                   pool=[day["chained_pool"] for day in days],
                   hs300=[day["chained_hs300"] for day in days]))

    expected = _expected_last_session()
    stale = [label for label, last in (("模拟盘", paper.get("last")), ("股票影子", stocks["panel_date"]))
             if expected and last and str(last) < expected]
    volatility = _short_term_volatility(root, paper, backtest)
    return dict(strategy=STRATEGY, regime=regime, paper=paper, backtest=backtest,
                volatility=volatility, allocation=allocation, stocks=stocks,
                freshness=dict(expected_session=expected, paper_last=paper.get("last"),
                               shadow_last=stocks["panel_date"], stale=stale, jobs=_jobs(root)),
                stopped=[dict(name="四变体 A/B/C/D", since="2026-11-28",
                              doc="doc/shadow_variants_20261118.md"),
                         dict(name="配置影子 fixed6040 / minvar / cvar", since="2026-11-28",
                              doc="doc/shadow_alloc_20261123.md")],
                live=dict(opened=False, note="用户决定不建仓（2026-11-28）；实盘账保留但不再每日出建议"))


# Fixed schedule of ops/register_tasks.ps1 (Mon-Fri, gated on trading days inside run_job.ps1).
SCHEDULE = {"e1": "20:00", "daily": "21:30", "backup": "22:00"}


def _next_run(clock, now=None):
    """The next trading session at ``clock`` local time, from the exchange calendar."""
    try:
        import pandas as pd
        from tools import trading_calendar
        now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
        hour, minute = (int(part) for part in clock.split(":"))
        dates = trading_calendar.load()
        for day in dates[dates >= now.normalize()].sort_values():
            moment = pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=minute)
            if moment > now:
                return moment.strftime("%Y-%m-%d %H:%M")
    except Exception:                                              # noqa: BLE001 - presentational
        return None
    return None


def freshness(root):
    """How current each daily product is, and when the fixed job that refreshes it runs next."""
    expected = _expected_last_session()
    state_path = Path(root) / SHADOW_STATE
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    paper = [row for row in books(root) if row["name"] == "paper"]
    items = dict(
        shadow=dict(label="E1 影子名单（每日推荐）", last=state.get("last_panel_date"), job="e1",
                    next_run=_next_run(SCHEDULE["e1"])),
        paper=dict(label="模拟盘与全资产建议", last=(paper[0].get("last") if paper else None), job="daily",
                   next_run=_next_run(SCHEDULE["daily"])))
    for item in items.values():
        item["stale"] = bool(expected and item["last"] and str(item["last"]) < expected)
    return dict(expected_session=expected, items=items, jobs=_jobs(root))
