"""Run a spec: clip to the allowed window, simulate, measure, file the result, count the trial.

Results live under ``reports/runs/backtests/<run_id>/`` (spec.json, summary.json, nav.csv,
fills.csv).  The run id is derived from the spec hash, the window and the data's last date, so the
same question asked twice is answered from disk and is not counted as a second trial.

Presets may reproduce their published windows even where those windows reach into the holdout:
those families have already spent it (``configs/samples.json``), and refusing to show the numbers
the documents quote would hide history, not protect it.  The result is labelled as a reproduction.
Every other spec is cut at the end of the development window unless its holdout was unlocked.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT

from .. import paths, samples, trials
from . import data as engine_data
from . import metrics as engine_metrics
from . import simulate
from .presets import PRESETS
from .spec import spec_hash, validate

OUTPUT = Path("reports") / "runs" / "backtests"


def preset_of(spec):
    """The preset name if ``spec`` is materially identical to a preset, else None."""
    digest = spec_hash(spec)
    for name, item in PRESETS.items():
        if spec_hash(item) == digest:
            return name
    return None


def _run_id(digest, start, end, last, mode):
    text = "|".join([digest, str(start), str(end), str(last), mode])
    return "r_" + hashlib.sha256(text.encode()).hexdigest()[:14]


def starts_for(spec, data, start, end, convention):
    """Monthly first sessions in [start, end), with warmup for estimated weights."""
    if spec["kind"] == "allocation" and spec["trading"]["fidelity"] == "weight":
        index = data["index"].index
        need = int(spec["signal"].get("window", 0)) if spec["signal"]["type"] == "dynamic" else 0
        # equity_bond_tail judged every arm on the same starts: those that own a full 504-day warmup.
        if (spec.get("reference") or {}).get("sweep") == "monthly_starts_after_warmup":
            need = 504
    else:
        index = (data.get("prices") if "prices" in data else data["close"]).index
        need = 0
    index = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    out = []
    all_index = data["index"].index if "index" in data else index
    for stamp in simulate.month_starts(index):
        if need and all_index.get_loc(stamp) < need - 1:
            continue
        out.append(stamp)
    return out


def run(spec, start=None, end=None, sweep=False, root=ROOT, use_cache=True, data=None):
    spec = validate(spec)
    digest = spec_hash(spec)
    preset = preset_of(spec)
    reference = (spec.get("reference") or {}) if preset else {}
    data = data or engine_data.load(spec, root)
    last = engine_data.last_date(data)
    default_start = reference.get("start")
    if not default_start and data.get("model_meta"):
        default_start = data["model_meta"].get("oos_start")
    start = pd.Timestamp(start or default_start or "2016-01-04")
    end = pd.Timestamp(end or reference.get("end") or last)
    end = min(end, last)
    note = None
    if preset and start >= pd.Timestamp(reference.get("start", start)) - pd.Timedelta(days=1):
        windows = samples.label_for(start, end, root)
        if "holdout" in windows:
            note = "复现已发表结果：该研究族的留出段此前已被使用（configs/samples.json）"
    else:
        start, end, windows, note = samples.clip(start, end, digest, root)
    mode = "sweep" if sweep else "single"
    run_id = _run_id(digest, start.date(), end.date(), last.date(), mode)
    folder = paths.writable(Path(root) / OUTPUT / run_id, root)
    if use_cache and (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    convention = spec.get("convention") or "plan"
    capital = float(spec["capital"])
    single = simulate.run(spec, data, start, end)
    if single is None:
        raise ValueError("区间太短（少于 30 个交易日）：%s → %s" % (start.date(), end.date()))
    summary = dict(run_id=run_id, spec_hash=digest, name=spec["name"], preset=preset, kind=spec["kind"],
                   fidelity=spec["trading"]["fidelity"], convention=convention,
                   start=str(start.date()), end=str(end.date()), data_last=str(last.date()),
                   windows=windows, note=note, created_at=datetime.now(timezone.utc).isoformat(),
                   metrics=engine_metrics.metrics(single, capital, convention), sweep=None)
    if sweep:
        rows = []
        for stamp in starts_for(spec, data, start, end, convention):
            result = simulate.run(spec, data, stamp, end)
            if result is not None:
                rows.append(engine_metrics.metrics(result, capital, convention))
        summary["sweep"] = dict(summary=engine_metrics.summarize(rows), rows=rows)

    folder.mkdir(parents=True, exist_ok=True)
    paths.write_atomic(folder / "spec.json", json.dumps(spec, ensure_ascii=False, indent=2), root)
    nav = single["series"].rename("nav").to_frame()
    nav.index.name = "date"
    paths.write_atomic(folder / "nav.csv", nav.to_csv(float_format="%.4f"), root)
    if single.get("fills"):
        paths.write_atomic(folder / "fills.csv", pd.DataFrame(single["fills"]).to_csv(index=False), root)
    paths.write_atomic(folder / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2, default=str), root)
    trials.record(kind="复检" if preset else ("留出检验" if "holdout" in windows else "搜索"),
                  what=spec["name"], detail="%s %s→%s%s" % (run_id, summary["start"], summary["end"],
                                                         "（多起点）" if sweep else ""),
                  windows=windows, spec_hash=digest, root=root)
    return summary


def registry(root=ROOT, limit=200):
    folder = Path(root) / OUTPUT
    rows = []
    for path in folder.glob("r_*/summary.json"):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    rows.sort(key=lambda row: row.get("created_at") or "", reverse=True)
    return rows[:limit]


def nav(run_id, root=ROOT):
    if not (isinstance(run_id, str) and run_id.startswith("r_") and run_id[2:].isalnum()):
        raise ValueError("invalid run id")
    frame = pd.read_csv(Path(root) / OUTPUT / run_id / "nav.csv")
    return dict(dates=frame["date"].tolist(), nav=[round(float(v), 2) for v in frame["nav"]])
