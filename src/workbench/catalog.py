"""Every investable instrument the repository knows about, and where its data lives.

The data grew up in many places -- download snapshots, the 2017-2024 research CSVs, the full-market
close panel, ETF caches, index archives, bond indices, the treasury curve.  This module is the one
index over all of them.  It never copies data; it records, per instrument, which files hold it,
their date range and row count, and which one a chart should read.

Types:  stock · etf · index · global · bond (中债指数) · rate (收益率与 SHIBOR)
Plus "datasets": the alternative data (margin, fund flow, ...) that feed features, not charts.

The index is cached in ``.workbench/catalog.json`` and rebuilt when any source directory changes.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT

from . import paths

CACHE = Path(".workbench") / "catalog.json"
SCHEMA = 2

TYPE_NAMES = {"stock": "A 股", "etf": "ETF", "index": "指数", "global": "海外与商品",
              "bond": "债券指数", "rate": "利率"}
INDEX_NAMES = {"000300": "沪深300", "000905": "中证500", "000852": "中证1000", "000016": "上证50",
               "000001": "上证指数", "399001": "深证成指", "399006": "创业板指", "000012": "上证国债",
               "000015": "上证红利", "000922": "中证红利", "399317": "国证A指", "399324": "深证红利",
               "399481": "企债指数", "000985": "中证全指", "000688": "科创50"}
GLOBAL_NAMES = {"sp500": "标普500", "hsi": "恒生指数", "gold": "黄金", "usdcny": "美元兑人民币"}
BOND_NAMES = {"cbond_b13": "中债 1-3 年国债", "cbond_b35": "中债 3-5 年国债", "cbond_b57": "中债 5-7 年国债",
              "cbond_b710": "中债 7-10 年国债", "cbond_composite": "中债综合", "cbond_credit": "中债信用债",
              "cbond_gov5": "中债 5 年国债", "cbond_gov7": "中债 7 年国债", "cbond_gov10": "中债 10 年国债",
              "cbond_gov30": "中债 30 年国债", "cbond_hy": "中债高收益"}
TREASURY_COLUMNS = {"中国国债收益率2年": ("CN2Y", "中国国债 2 年"), "中国国债收益率5年": ("CN5Y", "中国国债 5 年"),
                    "中国国债收益率10年": ("CN10Y", "中国国债 10 年"), "中国国债收益率30年": ("CN30Y", "中国国债 30 年"),
                    "美国国债收益率2年": ("US2Y", "美国国债 2 年"), "美国国债收益率10年": ("US10Y", "美国国债 10 年")}
DATASETS = {"margin": "融资融券", "fund_flow": "个股资金流", "lhb": "龙虎榜", "gdhs": "股东户数",
            "unlock": "限售解禁", "preannounce": "业绩预告", "yjbb": "业绩报表", "fundamentals": "基本面快照",
            "dividend": "个股分红", "macro": "宏观"}
# What the repository's own tests concluded about each dataset (doc/data_effectiveness_20261115.md
# and the archived IC reports): shown next to the data so nobody mistakes "available" for "useful".
DATASET_NOTES = {"margin": "IC 过门槛（t −4.64），组合层 −1.06%，多头用法已关闭",
                 "fund_flow": "历史只有约半年，测不了 IC",
                 "lhb": "覆盖 0.8%，t 0.83，未通过",
                 "gdhs": "t −7.01 但量级差 9%，未通过",
                 "unlock": "IC t −2.82 但覆盖 4%，只适合风控排除",
                 "preannounce": "t 0.98，未通过",
                 "yjbb": "t 0.24，未通过",
                 "fundamentals": "bp 有方向但属风格暴露",
                 "dividend": "用于股息与除权核对",
                 "macro": "CPI/PPI 有发布滞后，谨慎使用"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _mtime(path):
    try:
        return int(Path(path).stat().st_mtime)
    except OSError:
        return 0


def fingerprint(root):
    root = Path(root)
    online = root / "data" / "online"
    parts = [(name, _mtime(online / name)) for name in
             ("history", "fund", "etf_daily", "index_long", "index_daily", "global", "yields", "universe")]
    parts += [("raw", _mtime(root / "data" / "raw")), ("panel", _mtime(root / "data/clean/panel_full")),
              ("names", _mtime(root / "data/stock_list/stock_names.csv"))]
    return dict(parts)


# ---- scanning helpers ------------------------------------------------------------------------
def _names_csv(path, code_col, name_col):
    if not Path(path).exists():
        return {}
    try:
        frame = pd.read_csv(path, dtype=str, usecols=[code_col, name_col])
    except (ValueError, OSError):
        return {}
    frame = frame.dropna()
    return dict(zip(frame[code_col].str[-6:].str.zfill(6), frame[name_col].str.strip()))


def _csv_range(path, date_col):
    try:
        frame = pd.read_csv(path, usecols=[date_col], dtype=str)
    except (ValueError, OSError):
        return None
    dates = frame[date_col].dropna()
    if dates.empty:
        return None
    dates = pd.to_datetime(dates, errors="coerce").dropna()
    if dates.empty:
        return None
    return dict(first=str(dates.min().date()), last=str(dates.max().date()), rows=int(len(dates)))


def _source(kind, path, root, ohlc, basis=None, column=None, **extra):
    rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    return dict(kind=kind, path=rel, ohlc=ohlc, basis=basis, column=column, **extra)


def _scan_snapshots(root):
    """Latest ready file per (code, basis) across every history download snapshot."""
    best = {}
    for manifest in sorted((Path(root) / "data/online/history").glob("h_*/manifest.json")):
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        created = meta.get("created_at") or ""
        for entry in meta.get("entries", []):
            if entry.get("status") != "ready":
                continue
            key = (entry["code"], entry["basis"])
            rank = (entry.get("last_date") or "", created)
            if key not in best or rank > best[key][0]:
                path = manifest.parent / entry["basis"] / ("%s.parquet" % entry["code"])
                best[key] = (rank, _source("snapshot", path, root, True, basis=entry["basis"],
                                           first=entry.get("first_date"), last=entry.get("last_date"),
                                           rows=entry.get("rows"), snapshot=meta.get("id")))
    return {key: value[1] for key, value in best.items()}


def _scan_raw(root):
    found = {}
    for path in (Path(root) / "data/raw").glob("*_data_*.csv"):
        name = path.stem
        code = name[:6]
        basis = "hfq" if name.endswith("_hfq") else "unadjusted"
        span = _csv_range(path, "日期")
        if span:
            found[(code, basis)] = _source("raw", path, root, True, basis=basis, **span)
    return found


def _scan_panel(root):
    found = {}
    for basis, filename in (("unadjusted", "unadj_close.parquet"), ("hfq", "hfq_close.parquet")):
        path = Path(root) / "data/clean/panel_full" / filename
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        present = frame.notna()
        counts = present.sum()
        firsts = present.idxmax()
        lasts = present[::-1].idxmax()
        for code in frame.columns:
            if counts[code]:
                found[(str(code), basis)] = _source(
                    "panel", path, root, False, basis=basis, column=str(code),
                    first=str(pd.Timestamp(firsts[code]).date()), last=str(pd.Timestamp(lasts[code]).date()),
                    rows=int(counts[code]))
    return found


def _pick(sources, prefer_basis=None):
    """The source a chart should read: newest data first, OHLC over close-only, then basis."""
    if not sources:
        return None
    def rank(source):
        return (source.get("last") or "", source["ohlc"], source.get("basis") == (prefer_basis or "unadjusted"))
    return max(sources, key=rank)


def _instrument(kind, code, name, sources, tags=()):
    best = _pick(sources)
    return dict(id="%s:%s" % (kind, code), type=kind, code=code, name=name or "",
                has_data=bool(best), first=(best or {}).get("first"), last=(best or {}).get("last"),
                rows=(best or {}).get("rows"), ohlc=bool(best and best["ohlc"]),
                bases=sorted({s.get("basis") for s in sources if s.get("basis")}),
                sources=sources, tags=list(tags))


# ---- build -----------------------------------------------------------------------------------
def _stocks(root):
    names = _names_csv(Path(root) / "data/stock_list/stock_names.csv", "code", "name")
    names.update(_names_csv(Path(root) / "data/online/universe/stocks.csv", "code", "name"))
    by_code = {}
    for scan in (_scan_snapshots(root), _scan_raw(root), _scan_panel(root)):
        for (code, _basis), source in scan.items():
            by_code.setdefault(code, []).append(source)
    codes = sorted(set(names) | set(by_code))
    out = []
    for code in codes:
        tags = []
        if code.startswith(("8", "4", "92")):
            tags.append("北交所")
        out.append(_instrument("stock", code, names.get(code), by_code.get(code, []), tags))
    return out


def _etfs(root):
    online = Path(root) / "data/online"
    names = _names_csv(online / "fund/etf_nav.csv", "基金代码", "基金简称")
    names.update(_names_csv(online / "fund/etf_spot.csv", "代码", "名称"))
    names.update(_names_csv(online / "universe/etfs.csv", "code", "name"))
    by_code = {}
    for path in (online / "etf_daily").glob("*.csv"):
        span = _csv_range(path, "date")
        if span:
            by_code.setdefault(path.stem, []).append(_source("etf_daily", path, root, True, **span))
    for path in (online / "fund").glob("etf_[0-9]*.csv"):
        span = _csv_range(path, "日期")
        if span:
            by_code.setdefault(path.stem[4:], []).append(_source("etf_em", path, root, True, **span))
    for path in (online / "fund").glob("hist_*.csv"):
        span = _csv_range(path, "date")
        if span:
            dist = online / "fund" / ("dist_%s.csv" % path.stem[5:])
            by_code.setdefault(path.stem[5:], []).append(
                _source("etf_close", path, root, False, dividends=dist.exists(), **span))
    out = []
    for code in sorted(set(names) | set(by_code)):
        tags = ["QDII"] if code in {"513500", "513100", "513650", "159941", "513050"} else []
        if any(s.get("dividends") for s in by_code.get(code, [])):
            tags.append("含分红记录")
        out.append(_instrument("etf", code, names.get(code), by_code.get(code, []), tags))
    return out


def _simple_dir(root, kind, folders, names):
    by_code = {}
    for folder in folders:
        for path in (Path(root) / "data/online" / folder).glob("*.csv"):
            span = _csv_range(path, "date")
            if span:
                by_code.setdefault(path.stem, []).append(_source(folder, path, root, True, **span))
    return [_instrument(kind, code, names.get(code), sources) for code, sources in sorted(by_code.items())]


def _bonds(root):
    out = []
    for path in sorted((Path(root) / "data/online/yields").glob("cbond_*.csv")):
        span = _csv_range(path, "date")
        if span:
            out.append(_instrument("bond", path.stem, BOND_NAMES.get(path.stem),
                                   [_source("cbond", path, root, False, column="value", **span)],
                                   ["全收益指数"]))
    return out


def _rates(root):
    out = []
    curve = Path(root) / "data/online/yields/china_treasury.csv"
    if curve.exists():
        frame = pd.read_csv(curve)
        dates = pd.to_datetime(frame["日期"], errors="coerce")
        for column, (code, name) in TREASURY_COLUMNS.items():
            if column not in frame:
                continue
            valid = frame[column].notna() & dates.notna()
            if valid.any():
                out.append(_instrument("rate", code, name, [_source(
                    "treasury", curve, root, False, column=column, first=str(dates[valid].min().date()),
                    last=str(dates[valid].max().date()), rows=int(valid.sum()))], ["收益率 %"]))
    shibor = Path(root) / "data/online/yields/shibor_3m.csv"
    span = _csv_range(shibor, "date") if shibor.exists() else None
    if span:
        out.append(_instrument("rate", "SHIBOR3M", "SHIBOR 3 个月",
                               [_source("shibor", shibor, root, False, column="m3", **span)], ["利率 %"]))
    return out


def _datasets(root):
    out = []
    for folder, name in DATASETS.items():
        directory = Path(root) / "data/online" / folder
        files = [p for p in directory.rglob("*") if p.is_file()] if directory.exists() else []
        out.append(dict(id=folder, name=name, files=len(files),
                        size_mb=round(sum(p.stat().st_size for p in files) / 2 ** 20, 1),
                        modified=(datetime.fromtimestamp(max(p.stat().st_mtime for p in files)).strftime("%Y-%m-%d")
                                  if files else None),
                        note=DATASET_NOTES.get(folder, "")))
    return out


def build(root=ROOT, force=False):
    root = Path(root).resolve()
    cache = root / CACHE
    stamp = fingerprint(root)
    if not force and cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("schema") == SCHEMA and cached.get("fingerprint") == stamp:
                return cached
        except (OSError, ValueError):
            pass
    instruments = (_stocks(root) + _etfs(root)
                   + _simple_dir(root, "index", ("index_long", "index_daily"), INDEX_NAMES)
                   + _simple_dir(root, "global", ("global",), GLOBAL_NAMES)
                   + _bonds(root) + _rates(root))
    counts = {}
    for item in instruments:
        bucket = counts.setdefault(item["type"], dict(total=0, with_data=0))
        bucket["total"] += 1
        bucket["with_data"] += int(item["has_data"])
    built = dict(schema=SCHEMA, fingerprint=stamp, built_at=_now(), counts=counts,
                 instruments=instruments, datasets=_datasets(root))
    paths.write_atomic(cache, json.dumps(built, ensure_ascii=False), root)
    return built


_memo = {"key": None, "value": None}


def get(root=ROOT):
    """The catalog, from memory when the source directories have not changed."""
    key = (str(Path(root).resolve()), json.dumps(fingerprint(root), sort_keys=True))
    if _memo["key"] != key:
        _memo["value"] = build(root)
        _memo["key"] = key
    return _memo["value"]


def search(root=ROOT, kind=None, q=None, has_data=None, page=1, size=50):
    data = get(root)
    rows = data["instruments"]
    if kind:
        rows = [row for row in rows if row["type"] == kind]
    if q:
        needle = str(q).strip().lower()
        rows = [row for row in rows if needle in row["code"].lower() or needle in (row["name"] or "").lower()]
    if has_data is not None:
        rows = [row for row in rows if row["has_data"] == has_data]
    total = len(rows)
    size = max(1, min(int(size), 500))
    page = max(1, int(page))
    window = rows[(page - 1) * size: page * size]
    slim = [{k: v for k, v in row.items() if k != "sources"} for row in window]
    return dict(total=total, page=page, size=size, rows=slim, counts=data["counts"], built_at=data["built_at"])


def find(root, kind, code):
    for row in get(root)["instruments"]:
        if row["type"] == kind and row["code"] == code:
            return row
    raise KeyError("%s:%s" % (kind, code))
