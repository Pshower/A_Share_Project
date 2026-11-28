"""Sample windows and the holdout lock.

The repository's scarcest resource is data nobody has looked at.  The workbench makes looking
cheap -- a click runs a backtest or an IC -- so the windows are enforced in code, not by memory:

* ``dev``      everything up to 2024-12-31: design, diagnostics, parameter choice, backtests.
* ``holdout``  2025-01-01 .. 2026-11-27: sealed.  A strategy spec may be evaluated on it **once**,
               only with a pre-registration id, and the result is logged whatever it says.
* ``forward``  2026-11-30 onward: data that lands after the rules are frozen.

``clip`` is the single gate every data-reading feature (backtests, feature diagnostics) calls.
Requests that reach into the holdout without an unlock are cut back to the dev end -- and the
response says so -- rather than silently served.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT

from . import paths

CONFIG = Path("configs") / "samples.json"
UNLOCKS = Path(".workbench") / "holdout_unlocks.jsonl"


class HoldoutLocked(PermissionError):
    pass


def config(root=ROOT):
    return json.loads((Path(root) / CONFIG).read_text(encoding="utf-8"))


def window(name, root=ROOT):
    item = config(root)["windows"][name]
    return pd.Timestamp(item["start"]), (pd.Timestamp(item["end"]) if item["end"] else None)


def label_for(start, end, root=ROOT):
    """Which windows a date range touches, e.g. ['dev'] or ['dev', 'holdout']."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    touched = []
    for name in ("dev", "holdout", "forward"):
        lo, hi = window(name, root)
        if start <= (hi or pd.Timestamp.max) and end >= lo:
            touched.append(name)
    return touched


def unlocks(root=ROOT):
    path = Path(root) / UNLOCKS
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unlocked(spec_hash, root=ROOT):
    return next((row for row in unlocks(root) if row["spec_hash"] == spec_hash), None)


def unlock(spec_hash, prereg, strategy, root=ROOT):
    """Spend the holdout on one spec.  Refused without a pre-registration, and refused twice."""
    if not prereg or not str(prereg).strip():
        raise HoldoutLocked("解封留出段需要先写预登记（doc/preregistration_template.md），并填写它的文件名或提交号")
    if unlocked(spec_hash, root):
        raise HoldoutLocked("这个策略规格已经解封过一次留出段；再测就不再是留出检验")
    record = dict(spec_hash=spec_hash, prereg=str(prereg).strip(), strategy=strategy,
                  at=datetime.now(timezone.utc).isoformat())
    target = paths.writable(Path(root) / UNLOCKS, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    from . import trials
    trials.record(kind="留出检验", what=strategy, detail="解封留出段：%s（预登记 %s）" % (spec_hash[:12], prereg),
                  windows=["holdout"], root=root)
    return record


def clip(start, end, spec_hash=None, root=ROOT):
    """Cut a requested range to what may be read; returns (start, end, windows, note)."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    dev_lo, dev_hi = window("dev", root)
    hold_lo, hold_hi = window("holdout", root)
    note = None
    if end > dev_hi and not (spec_hash and unlocked(spec_hash, root)):
        if start > dev_hi:
            raise HoldoutLocked("请求的区间完全落在留出段 / 前向段（%s 之后），需要先按预登记解封"
                                % dev_hi.date())
        end = dev_hi
        note = "区间已截到开发段末尾 %s：留出段封存中" % dev_hi.date()
    return start, end, label_for(start, end, root), note
