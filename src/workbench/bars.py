"""Read one instrument's daily series from whichever file the catalog says holds it.

Returns a uniform shape for the chart: dates plus open/high/low/close/volume (OHLC sources) or
close only (close-only sources such as the full-market panel, the bond indices, the yield curve).
Nothing is resampled or adjusted here: the basis shown is the basis on disk, and the response says
which file it came from.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT

from . import catalog

CHINESE = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume"}
FIELDS = ("open", "high", "low", "close", "volume")


def _frame(root, source):
    path = Path(root) / source["path"]
    kind = source["kind"]
    if kind == "snapshot":
        frame = pd.read_parquet(path)
    elif kind == "panel":
        frame = pd.read_parquet(path, columns=[source["column"]]).rename(columns={source["column"]: "close"})
        frame = frame.dropna().reset_index().rename(columns={"index": "date"})
        frame = frame.rename(columns={frame.columns[0]: "date"})
    elif kind in {"raw", "etf_em"}:
        frame = pd.read_csv(path).rename(columns=CHINESE)
    elif kind == "treasury":
        frame = pd.read_csv(path)[["日期", source["column"]]].rename(
            columns={"日期": "date", source["column"]: "close"})
    elif kind in {"cbond", "shibor"}:
        frame = pd.read_csv(path).rename(columns={source["column"]: "close"})
    else:                                     # etf_daily, etf_close, index_*, global
        frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date", keep="last")
    return frame


def load(root=ROOT, kind="stock", code="", basis=None, source_index=None, start=None, end=None):
    item = catalog.find(root, kind, code)
    sources = item["sources"]
    if not sources:
        raise ValueError("%s %s 还没有数据，可以在“数据下载”里下载" % (catalog.TYPE_NAMES.get(kind, kind), code))
    if source_index is not None:
        if not 0 <= int(source_index) < len(sources):
            raise ValueError("no such source")
        source = sources[int(source_index)]
    else:
        candidates = [s for s in sources if not basis or s.get("basis") in (None, basis)]
        source = catalog._pick(candidates or sources, prefer_basis=basis)
    frame = _frame(root, source)
    if start:
        frame = frame[frame["date"] >= pd.Timestamp(start)]
    if end:
        frame = frame[frame["date"] <= pd.Timestamp(end)]
    ohlc = bool(source["ohlc"]) and all(column in frame for column in ("open", "high", "low"))
    out = dict(id=item["id"], type=kind, code=code, name=item["name"], source=source,
               sources=sources, ohlc=ohlc, dates=frame["date"].dt.strftime("%Y-%m-%d").tolist())
    for field in FIELDS:
        if field in frame and (ohlc or field == "close"):
            out[field] = [None if pd.isna(v) else round(float(v), 4) for v in frame[field]]
    if "volume" in frame and "volume" not in out:
        out["volume"] = [None if pd.isna(v) else float(v) for v in frame["volume"]]
    return out
