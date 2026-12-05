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


def quality_report(frame: pd.DataFrame, kind: str, code: str, source: dict, root=ROOT) -> dict:
    """Offline quality check: missing trading days, extreme moves, split suspects, invalid OHLC."""
    if frame.empty:
        return dict(missing_sessions=0, missing_sample=[], extreme_moves=[], split_suspects=[],
                    invalid_ohlc=0, zero_volume=0, checked_calendar=False)

    dates = pd.to_datetime(frame["date"]).dt.normalize()
    first, last = dates.min(), dates.max()
    missing_sessions = 0
    missing_sample: list[str] = []
    checked_calendar = False

    # Check missing A-share sessions strictly from local calendar file (never touches network).
    cal_path = Path(root) / "data" / "online" / "calendar" / "trade_dates.csv"
    if kind in ("stock", "etf", "index", "bond") and cal_path.exists():
        try:
            cal = pd.to_datetime(pd.read_csv(cal_path)["trade_date"]).dt.normalize()
            expected = cal[(cal >= first) & (cal <= last)]
            if len(expected) > 0:
                checked_calendar = True
                present = set(dates)
                missing = [str(d.date()) for d in expected if d not in present]
                missing_sessions = len(missing)
                missing_sample = missing[:10]
        except Exception:                                     # noqa: BLE001
            checked_calendar = False

    close = pd.to_numeric(frame["close"], errors="coerce")
    ratios = close / close.shift(1)
    rets = ratios - 1.0

    # Limit thresholds by board
    if kind == "stock" and str(code).startswith(("300", "301", "688", "689")):
        limit = 0.21
    elif kind == "stock" and str(code).startswith(("8", "9", "4")):
        limit = 0.31
    elif kind in ("stock", "etf", "index"):
        limit = 0.11
    else:
        limit = 0.25

    extreme_moves = []
    split_suspects = []
    from tools.plan_backtest import looks_like_a_split
    is_unadjusted = source.get("basis") != "hfq"
    for idx in range(1, len(frame)):
        r = float(rets.iloc[idx]) if pd.notna(rets.iloc[idx]) else None
        mv = float(ratios.iloc[idx]) if pd.notna(ratios.iloc[idx]) else None
        day_str = str(dates.iloc[idx].date())
        if r is not None and abs(r) > limit and kind != "rate":
            extreme_moves.append(dict(date=day_str, ret=round(r, 4)))
        if is_unadjusted and mv is not None and 0 < mv <= 0.70 and looks_like_a_split(mv) and kind in ("stock", "etf"):
            split_suspects.append(dict(date=day_str, ratio=round(mv, 4)))

    invalid_ohlc = 0
    if all(col in frame for col in ("open", "high", "low", "close")):
        o = pd.to_numeric(frame["open"], errors="coerce")
        h = pd.to_numeric(frame["high"], errors="coerce")
        l = pd.to_numeric(frame["low"], errors="coerce")
        bad = (close <= 0) | (h < l) | (h < o) | (h < close) | (l > o) | (l > close)
        invalid_ohlc = int(bad.fillna(False).sum())
    else:
        invalid_ohlc = int((close <= 0).fillna(False).sum())

    zero_volume = int((pd.to_numeric(frame["volume"], errors="coerce") == 0).fillna(False).sum()) \
        if "volume" in frame else 0

    return dict(
        checked_calendar=checked_calendar,
        missing_sessions=missing_sessions,
        missing_sample=missing_sample,
        extreme_count=len(extreme_moves),
        extreme_moves=extreme_moves[:10],
        split_suspects=split_suspects[:10],
        invalid_ohlc=invalid_ohlc,
        zero_volume=zero_volume,
    )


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
               sources=sources, ohlc=ohlc, dates=frame["date"].dt.strftime("%Y-%m-%d").tolist(),
               quality=quality_report(frame, kind, code, source, root=root))
    for field in FIELDS:
        if field in frame and (ohlc or field == "close"):
            out[field] = [None if pd.isna(v) else round(float(v), 4) for v in frame[field]]
    if "volume" in frame and "volume" not in out:
        out["volume"] = [None if pd.isna(v) else float(v) for v in frame["volume"]]
    return out
