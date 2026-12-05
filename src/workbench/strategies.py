"""Saved strategies, the latest run of each, and today's target holdings.

Presets live in code (``engine.presets``) and cannot be edited; a page copies one, changes it and
saves it under ``configs/strategies/<id>.json``.  A saved strategy is just a spec plus a little
metadata -- it is never a different kind of object from a preset, so the engine, the run registry,
the holdout lock and the trial ledger treat both the same way.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import ROOT

from . import paths
from .engine import data as engine_data
from .engine import runs, simulate
from .engine.presets import PRESETS
from .engine.spec import SpecError, spec_hash, validate

FOLDER = Path("configs") / "strategies"
ID = re.compile(r"^s_[0-9a-f]{10}$")


def _saved(root):
    out = {}
    for path in sorted((Path(root) / FOLDER).glob("s_*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[path.stem] = record
    return out


def _latest_runs(root):
    latest = {}
    for row in runs.registry(root, limit=1000):
        latest.setdefault(row["spec_hash"], row)          # registry is newest first
    return latest


def listing(root=ROOT):
    latest = _latest_runs(root)
    rows = []
    for key, spec in PRESETS.items():
        digest = spec_hash(spec)
        rows.append(dict(id=key, preset=True, spec=spec, spec_hash=digest, latest=latest.get(digest)))
    for key, record in _saved(root).items():
        try:
            digest = spec_hash(record["spec"])
        except SpecError:
            digest = None
        rows.append(dict(id=key, preset=False, spec=record["spec"], spec_hash=digest,
                         saved_at=record.get("saved_at"), copied_from=record.get("copied_from"),
                         latest=latest.get(digest) if digest else None))
    return rows


def get(identifier, root=ROOT):
    for row in listing(root):
        if row["id"] == identifier:
            return row
    raise KeyError(identifier)


def check(spec):
    """Validation result the editor shows live: ok + normalised spec + hash, or the first error."""
    try:
        normal = validate(spec)
        digest = spec_hash(spec)
        return dict(ok=True, spec=normal, spec_hash=digest, preset=runs.preset_of(spec))
    except SpecError as error:
        return dict(ok=False, error=str(error))


def save(spec, identifier=None, copied_from=None, root=ROOT):
    normal = validate(spec)
    if identifier is None:
        identifier = "s_" + uuid.uuid4().hex[:10]
    if not ID.match(identifier):
        raise ValueError("只能保存为自定义策略（预设不可修改，请先复制）")
    record = dict(id=identifier, spec=normal, copied_from=copied_from,
                  saved_at=datetime.now(timezone.utc).isoformat())
    paths.write_atomic(Path(root) / FOLDER / ("%s.json" % identifier),
                       json.dumps(record, ensure_ascii=False, indent=2), root)
    return dict(record, spec_hash=spec_hash(normal))


def delete(identifier, root=ROOT):
    if not ID.match(str(identifier)):
        raise ValueError("预设不能删除")
    target = paths.writable(Path(root) / FOLDER / ("%s.json" % identifier), root)
    if target.exists():
        target.unlink()
    return dict(deleted=identifier)


def signal(identifier, capital=None, root=ROOT):
    """Today's target holdings for a strategy on the newest local data (read-only).

    Allocation: the weights the rule would hold if a book were opened today with ``capital``
    (CPPI from a fresh peak), turned into whole lots at the last close.
    Selection: the top-K list on the panel's last date -- which says plainly how old that date is.
    """
    row = get(identifier, root)
    spec = validate(row["spec"])
    capital = float(capital or spec["capital"])
    data = engine_data.load(spec, root)
    last = engine_data.last_date(data)
    age = int(np.busday_count(last.date(), pd.Timestamp.now().date()))
    out = dict(id=identifier, name=spec["name"], kind=spec["kind"], data_date=str(last.date()),
               sessions_behind=age, capital=capital, stale=age > 1)
    if spec["kind"] == "allocation":
        codes = list(spec["universe"]["codes"])
        if spec["trading"]["fidelity"] == "share":
            prices = data["prices"].iloc[-1]
            returns = data["prices"][codes].pct_change().to_numpy()
        else:
            raw = engine_data.etf_share_panel(codes)["prices"]
            prices = raw.iloc[-1]
            returns = data["index"][codes].pct_change().to_numpy()
        overlay = spec.get("overlay") or {"type": "none"}
        if overlay["type"] == "cppi":
            risky = min(max(float(overlay["multiplier"]) * (1 - float(overlay["floor"])), 0.0), 1.0)
            weights = {code: risky * float(overlay["risky"].get(code, 0.0)) for code in codes}
            weights[overlay["safe"]] = weights.get(overlay["safe"], 0.0) + 1 - risky
            out["note"] = "按新开账计算（峰值 = 本金，风险腿 %.0f%%）；已有账本请看“执行记录 → 全资产建议”" % (100 * risky)
        else:
            grid = None
            if spec["signal"]["type"] == "dynamic" and spec["signal"]["method"] != "invvol":
                grid = simulate.simplex_grid(len(codes), float(spec["signal"]["grid_step"]))
            vector = simulate._signal_weights(spec, codes, returns, len(returns) - 1, grid)
            weights = dict(zip(codes, [float(v) for v in vector]))
        lot = int(spec["trading"]["lot"])
        orders = []
        for code in codes:
            price = float(prices[code])
            shares = int(weights[code] * capital // price // lot * lot)
            orders.append(dict(code=code, weight=round(weights[code], 4), price=price, shares=shares,
                               value=round(shares * price, 2)))
        out.update(weights=weights, orders=orders, cash=round(capital - sum(o["value"] for o in orders), 2))
    else:
        if spec["signal"]["type"] == "pool_equal":
            out.update(names=[], note="参照策略：持有全池，不产生名单")
            return out
        # The research panel ends 2024-12-31; the daily forward panel is the same 297-name pool
        # rebuilt every evening, so a "today" list for a score rule reads it instead.
        from tools import shadow_run
        forward = shadow_run.latest_panel()
        source_note = None
        if forward is not None and age > 5 and spec["signal"]["type"] in ("score", "linear"):
            try:
                fresh = engine_data.selection_panel(str(forward), root)
                fresh_last = pd.Timestamp(fresh["close"].index.max())
                if fresh_last > last:
                    if spec["signal"]["type"] == "linear" and data.get("model_meta"):
                        from . import models
                        preds = models.score_panel_with_weights(
                            fresh["panel"], fresh["codes"], data["model_meta"]["last_weights"]
                        )
                        fresh["model_scores"] = preds
                        fresh["model_meta"] = data["model_meta"]
                    data, last = fresh, fresh_last
                    age = int(np.busday_count(last.date(), pd.Timestamp.now().date()))
                    out.update(data_date=str(last.date()), sessions_behind=age, stale=age > 1)
                    source_note = "名单用最新的前向面板 %s 计算（与 E1 影子记录同源）" % Path(forward).name
            except Exception:                                  # noqa: BLE001 - fall back to the spec's panel
                source_note = None
        score = simulate.selection_scores(spec, data)
        day = score.dropna(how="all").index.max()
        from tools import e1_rule
        book = e1_rule.decide(score.loc[day], [], top_k=int(spec["portfolio"]["top_k"]),
                              buffer=spec["portfolio"].get("buffer"))
        from src.web.execution import names
        lookup = names(root)
        is_linear = spec["signal"]["type"] == "linear"
        out.update(score_date=str(pd.Timestamp(day).date()),
                   names=[dict(rank=i + 1, code=code, name=lookup.get(code, ""),
                               score=round(float(-score.loc[day, code] if is_linear else score.loc[day, code]), 4))
                          for i, code in enumerate(book)])
        if source_note:
            out["note"] = source_note
        elif age > 5:
            out["note"] = "特征面板只到 %s；要得到今天的名单，需要先补齐近期日线并重建面板" % last.date()
    return out
