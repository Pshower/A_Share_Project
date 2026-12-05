"""The event loops.  Each one reproduces a legacy engine's convention exactly; see the parity tests.

``allocation_share``   units, cash, real lots, commission floor, payouts as cash, fill at the
                       close with slippage, sells before buys, a buy that does not fit is skipped
                       (``tools.plan_backtest.simulate_book``).
``allocation_weight``  a unit-NAV book on total-return indices, cost = turnover x cost per side,
                       rebalance every N sessions (``tools.equity_bond_tail.run_arm``).
``selection``          decide on day t's score, fill at t+1's open, sells first, the freed cash
                       split equally across entrants, held names are not resized
                       (``tools.e1_topk.backtest``).
``pool_equal``         the costless equal-weight buy-and-hold reference (``e1_topk.benchmark``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------- shared pieces
def month_starts(index):
    grouped = pd.Series(index, index=index).groupby([index.year, index.month]).min()
    return [pd.Timestamp(value) for value in grouped.values]


def decision_days(index, rebalance):
    if rebalance.get("daily"):
        return set(index)
    if rebalance.get("monthly"):
        return set(month_starts(index))
    step = int(rebalance["every_sessions"])
    return {index[i] for i in range(0, len(index), step)}


def is_stock(code):
    """Stamp duty applies to shares, not to exchange-traded funds (5xxxxx / 1xxxxx)."""
    return not str(code).startswith(("5", "1"))


def commission(amount, trading):
    return max(float(trading["min_commission"]), amount * float(trading["commission"]))


def simplex_grid(n, step):
    """Every long-only weight vector on the ``step`` simplex, in ``equity_bond_tail``'s order."""
    units = int(round(1.0 / step))
    points = []

    def walk(prefix, left, slots):
        if slots == 1:
            points.append(prefix + [left])
            return
        for value in range(left + 1):
            walk(prefix + [value], left - value, slots - 1)

    walk([], units, n)
    return np.array(points, dtype=float) / units


def dynamic_weights(method, window, grid=None, tail=0.05):
    if method == "invvol":
        vol = window.std(axis=0, ddof=1)
        weights = 1.0 / vol
        return weights / weights.sum()
    portfolios = grid @ window.T
    if method == "minvar":
        return grid[int(np.argmin(portfolios.var(axis=1, ddof=1)))]
    depth = max(int(portfolios.shape[1] * tail), 1)
    worst = np.partition(portfolios, depth - 1, axis=1)[:, :depth]
    return grid[int(np.argmax(worst.mean(axis=1)))]


# ---------------------------------------------------------------------------- allocation, units
def allocation_share(spec, data, start, end=None):
    prices, payouts = data["prices"], data["payouts"]
    codes = list(spec["universe"]["codes"])
    trading, capital = spec["trading"], float(spec["capital"])
    lot, slip = int(trading["lot"]), float(trading["slippage"])
    overlay = spec.get("overlay") or {"type": "none"}
    window = prices.loc[pd.Timestamp(start):]
    if end:
        window = window.loc[:pd.Timestamp(end)]
    if len(window) < 30:
        return None
    returns = prices[codes].pct_change().to_numpy()
    grid = None
    if spec["signal"]["type"] == "dynamic" and spec["signal"]["method"] != "invvol":
        grid = simplex_grid(len(codes), float(spec["signal"]["grid_step"]))
    units = {code: 0 for code in codes}
    cash, peak, fees = capital, capital, 0.0
    marks = decision_days(window.index, spec["rebalance"])
    rows, fills = [], []
    for day in window.index:
        row = window.loc[day]
        for code in codes:
            if day in payouts.get(code, {}) and units[code] > 0:
                per_unit = float(payouts[code][day])
                cash += units[code] * per_unit
                fills.append(dict(date=str(day.date()), code=code, action="dividend", shares=int(units[code]),
                                  cash_per_share=per_unit, amount=units[code] * per_unit, fee=0.0))
        value = cash + sum(units[code] * float(row[code]) for code in codes)
        peak = max(peak, value)
        if day in marks and value > 0:
            wanted = _allocation_targets(spec, overlay, codes, units, row, value, peak, returns,
                                         prices.index.get_loc(day), grid)
            if wanted is not None:
                for side in ("sell", "buy"):
                    for code in codes:
                        price = float(row[code])
                        goal = int(wanted[code] // price // lot * lot)
                        delta = goal - units[code]
                        if (side == "sell" and delta >= 0) or (side == "buy" and delta <= 0):
                            continue
                        amount = abs(delta) * price
                        fee = commission(amount, trading)
                        if side == "sell":
                            if is_stock(code):
                                fee += amount * float(trading["sell_tax"])
                            cash += amount * (1 - slip) - fee
                        else:
                            if amount * (1 + slip) + fee > cash:
                                if overlay["type"] == "cppi":
                                    continue          # plan_backtest: a buy that does not fit is skipped
                                # A target weight of 100% cannot be paid for once slippage and the
                                # commission are added; shrink to the lots the cash covers instead of
                                # silently staying in cash (the CPPI path keeps the legacy rule).
                                fits = int((cash - float(trading["min_commission"])) / (price * (1 + slip)
                                           * (1 + float(trading["commission"]))) // lot * lot)
                                delta = fits - units[code]
                                if delta <= 0:
                                    continue
                                amount = delta * price
                                fee = commission(amount, trading)
                                if amount * (1 + slip) + fee > cash:
                                    continue
                            cash -= amount * (1 + slip) + fee
                        fees += fee
                        units[code] += delta
                        moved = price * (1 + slip) if side == "buy" else price * (1 - slip)
                        fills.append(dict(date=str(day.date()), code=code, action=side, shares=abs(int(delta)),
                                          price=moved, decision_price=round(price, 4), fee=round(fee, 2)))
                value = cash + sum(units[code] * float(row[code]) for code in codes)
        rows.append((day, value, cash, dict(units)))
    series = pd.Series({day: value for day, value, _, _ in rows}).sort_index()
    traded = sum(f["shares"] * f["price"] for f in fills if f["action"] in ("buy", "sell"))
    return dict(series=series, fills=fills, fees=round(fees, 2), final=float(series.iloc[-1]),
                traded=traded, units=units, cash=cash)


def _allocation_targets(spec, overlay, codes, units, row, value, peak, returns, pos, grid):
    """Target yuan per code, or None when the band says hold."""
    if overlay["type"] == "cppi":
        floor, multiplier, band = float(overlay["floor"]), float(overlay["multiplier"]), float(overlay["band"])
        risky = overlay["risky"]
        target = min(max(multiplier * (value - floor * peak) / value, 0.0), 1.0)
        held = sum(units[code] * float(row[code]) for code in risky) / value
        if abs(target - held) < band:
            return None
        wanted = {code: target * float(share) * value for code, share in risky.items()}
        wanted[overlay["safe"]] = (1.0 - target) * value
        for code in codes:
            wanted.setdefault(code, 0.0)
        return wanted
    weights = _signal_weights(spec, codes, returns, pos, grid)
    band = float(spec.get("band", 0.0))
    current = np.array([units[code] * float(row[code]) / value for code in codes])
    if band > 0 and float(np.abs(weights - current).max()) < band:
        return None
    return {code: float(weight) * value for code, weight in zip(codes, weights)}


def _signal_weights(spec, codes, returns, pos, grid):
    signal = spec["signal"]
    if signal["type"] == "static":
        return np.array([float(signal["weights"].get(code, 0.0)) for code in codes])
    lo = max(pos - int(signal["window"]) + 1, 1)
    window = returns[lo:pos + 1]
    return dynamic_weights(signal["method"], window, grid, float(signal["tail"]))


# ---------------------------------------------------------------------------- allocation, weights
def allocation_weight(spec, data, start, end=None):
    frame = data["index"]
    codes = list(spec["universe"]["codes"])
    frame = frame[codes]
    if end:
        frame = frame.loc[:pd.Timestamp(end)]
    index = frame.index
    begin = index.get_loc(pd.Timestamp(start))
    days = len(index) - begin
    if days < 30:
        return None
    returns = frame.pct_change().to_numpy()
    returns[0] = 0.0
    signal, overlay = spec["signal"], spec.get("overlay") or {"type": "none"}
    cadence = int(spec["rebalance"]["every_sessions"])
    cost_side = float(spec["trading"]["cost_per_side"])
    grid = simplex_grid(len(codes), float(signal["grid_step"])) \
        if signal["type"] == "dynamic" and signal["method"] != "invvol" else None

    def target_for(pos, nav, peak):
        if overlay["type"] == "cppi":
            share = min(max(float(overlay["multiplier"]) * (nav - float(overlay["floor"]) * peak) / nav, 0.0), 1.0)
            weights = np.array([share * float(overlay["risky"].get(code, 0.0)) for code in codes])
            weights[codes.index(overlay["safe"])] += 1.0 - share
            return weights
        if signal["type"] == "static":
            return np.array([float(signal["weights"].get(code, 0.0)) for code in codes])
        lo = max(pos - int(signal["window"]) + 1, 0)
        return dynamic_weights(signal["method"], returns[lo:pos + 1], grid, float(signal["tail"]))

    nav, peak, turnover, cost = 1.0, 1.0, 0.0, 0.0
    weights, navs = None, []
    for step in range(days):
        pos = begin + step
        if step == 0:
            moved = 1.0
            nav *= 1.0 - cost_side * moved
            turnover += moved
            cost += cost_side * moved
            weights = target_for(pos, nav, peak)
            navs.append(nav)
            continue
        row = returns[pos]
        growth = 1.0 + float(np.dot(weights, row))
        nav *= growth
        weights = weights * (1.0 + row) / growth
        peak = max(peak, nav)
        if step % cadence == 0:
            target = target_for(pos, nav, peak)
            band = float(overlay.get("band", 0.0)) if overlay["type"] == "cppi" else 0.0
            moved = float(np.abs(target - weights).sum())
            if moved > 0 and (band == 0.0 or moved / 2 >= band):
                nav *= 1.0 - cost_side * moved
                turnover += moved
                cost += cost_side * moved
                weights = target
        navs.append(nav)
    series = pd.Series(navs, index=index[begin:begin + days]) * float(spec["capital"])
    return dict(series=series, fills=[], turnover=turnover, cost=cost, final=float(series.iloc[-1]))


# ---------------------------------------------------------------------------- selection
def selection_scores(spec, data):
    signal = spec["signal"]
    if signal["type"] == "score":
        from tools import e1_rule
        features = data["features"] if signal["features"] == "all" else list(signal["features"])
        return e1_rule.composite_frame(data["panel"], data["codes"], features)
    if signal["type"] == "linear":
        close = data["close"]
        raw = data.get("model_scores")
        if raw is None:
            raise ValueError("线性模型缺少 model_scores（请通过 engine.data.load 加载）")
        aligned = raw.reindex(index=close.index, columns=close.columns).where(close.notna())
        # e1_rule.decide ranks smaller scores first; negate predicted return so highest prediction is bought.
        return -aligned
    if signal["type"] == "random":
        close = data["close"]
        rng = np.random.default_rng(int(signal["seed"]))
        values = rng.random(size=close.shape)
        return pd.DataFrame(values, index=close.index, columns=close.columns).where(close.notna())
    raise ValueError("no score for signal %r" % signal["type"])


def selection(spec, data, start, end, score=None):
    from tools import e1_rule
    trading, portfolio = spec["trading"], spec["portfolio"]
    open_, close = data["open"], data["close"]
    score = selection_scores(spec, data) if score is None else score
    top_k = int(portfolio["top_k"])
    buffer = 2 * top_k if portfolio.get("buffer") is None else int(portfolio["buffer"])
    interval = 1 if spec["rebalance"].get("daily") else int(spec["rebalance"].get("every_sessions") or 1)
    lot, slip, tax = int(trading["lot"]), float(trading["slippage"]), float(trading["sell_tax"])
    days = [day for day in close.index if pd.Timestamp(start) <= day <= pd.Timestamp(end)]
    if len(days) < 30:
        raise ValueError("window too short: %d sessions between %s and %s" % (len(days), start, end))
    held, units, cash = [], {}, float(spec["capital"])
    last_close, rows, fills = {}, [], []
    for index, day in enumerate(days[:-1]):
        row = score.loc[day] if day in score.index else None
        if row is None or row.dropna().empty:
            continue
        wanted = e1_rule.decide(row, held, top_k=top_k, buffer=buffer) if index % max(interval, 1) == 0 \
            else list(held)
        next_day = days[index + 1]
        prices = open_.loc[next_day].reindex(close.columns)
        for code in list(units):
            if code not in wanted:
                price = float(prices.get(code, np.nan))
                if not np.isfinite(price):
                    continue
                shares = units[code]
                amount = shares * price * (1 - slip)
                fee = commission(amount, trading) + amount * tax
                cash += amount - fee
                fills.append(dict(date=str(next_day.date()), code=code, action="sell", shares=shares,
                                  price=price * (1 - slip), fee=round(fee, 2)))
                units.pop(code)
                held.remove(code)
        free = [code for code in wanted if code not in units]
        if free:
            budget = cash / len(free)
            for code in free:
                price = float(prices.get(code, np.nan))
                if not np.isfinite(price) or price <= 0:
                    continue
                shares = int(budget // (price * (1 + slip)) // lot * lot)
                if shares <= 0:
                    continue
                amount = shares * price * (1 + slip)
                fee = commission(amount, trading)
                if amount + fee > cash:
                    shares -= lot
                    if shares <= 0:
                        continue
                    amount = shares * price * (1 + slip)
                    fee = commission(amount, trading)
                cash -= amount + fee
                units[code] = units.get(code, 0) + shares
                held.append(code)
                fills.append(dict(date=str(next_day.date()), code=code, action="buy", shares=shares,
                                  price=price * (1 + slip), fee=round(fee, 2)))
        for code, price in close.loc[next_day].items():
            if np.isfinite(price):
                last_close[code] = float(price)
        missing = [code for code in units if code not in last_close]
        if missing:
            raise ValueError("no price has ever been seen for %s" % ", ".join(sorted(missing)))
        value = cash + sum(units[code] * last_close[code] for code in units)
        rows.append((next_day, value))
    series = pd.Series(dict(rows)).sort_index()
    traded = sum(f["shares"] * f["price"] for f in fills)
    return dict(series=series, fills=fills, fees=round(sum(f["fee"] for f in fills), 2),
                final=float(series.iloc[-1]), traded=traded, held=list(held))


def pool_equal(spec, data, start, end):
    close = data["close"]
    days = [day for day in close.index if pd.Timestamp(start) <= day <= pd.Timestamp(end)]
    first = close.loc[days[0]]
    usable = [code for code in close.columns if np.isfinite(first.get(code, np.nan))]
    series = close.loc[days, usable].div(close.loc[days[0], usable]).mean(axis=1) * float(spec["capital"])
    return dict(series=series, fills=[], fees=0.0, final=float(series.iloc[-1]), traded=0.0,
                costless=True, names=len(usable))


def run(spec, data, start, end=None):
    """Dispatch a validated spec to its loop."""
    if spec["kind"] == "allocation":
        if spec["trading"]["fidelity"] == "share":
            return allocation_share(spec, data, start, end)
        return allocation_weight(spec, data, start, end)
    end = end or str(data["close"].index.max().date())
    if spec["signal"]["type"] == "pool_equal":
        return pool_equal(spec, data, start, end)
    return selection(spec, data, start, end)
