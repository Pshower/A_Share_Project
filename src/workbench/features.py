"""Safe causal feature recipes, versioned feature sets, panel builder and diagnostics.

Design rules:
* Whitelist only -- users choose recipe kinds, integer windows and cross-sectional transforms; no
  arbitrary expressions or code are ever evaluated.
* Every recipe is strictly causal (uses information available at or before day t).  Alternative
  datasets are aligned strictly point-in-time (gdhs by ``announced`` date; margin shifted by 1
  session because exchange margin figures for day t publish before t+1 open).
* Diagnostics clip requested date ranges through ``samples.clip`` (defaulting to the development
  V window 2019-01-01 .. 2024-12-31), compute forward returns strictly from T+1 open to T+1+h open,
  use Newey-West standard errors with lag = holding period, and record every look in the trial
  ledger automatically.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.feature_definitions import KINDS as LEGACY_KINDS
from src.data.preprocess import ROOT

from . import paths, samples, trials

CONFIG_DIR = Path("configs") / "features"
OUTPUT_DIR = Path("data") / "clean" / "features"
SET_ID = re.compile(r"^f_[0-9a-f]{10}$")
FEAT_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")

TRANSFORMS = {
    "none": ("无变换", "保持原始特征值"),
    "cs_rank": ("截面百分位排名", "同日所有股票按该特征排百分位 rank_t(x) ∈ (0, 1]"),
    "cs_zscore": ("截面标准化", "同日去均值除标准差 (x - mean_t) / std_t，截断在 [-5, 5]"),
}

# Whitelist of causal recipes with repository audit history attached.
RECIPES = [
    dict(kind="momentum", name="窗口收益", category="价格与动量", formula=LEGACY_KINDS["momentum"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="20 个价格特征 V 段方向全负（反转）；60 日 0/20 显著，量级够但确认不了（price_feature_ic）"),
    dict(kind="ma_gap", name="均线偏离", category="价格与动量", formula=LEGACY_KINDS["ma_gap"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="V 段 20 日 IC −0.0385（60 日均线偏离），方向为反转；20 日 E1/E2 预登记均未过"),
    dict(kind="return_1d", name="1 日收益（短期反转）", category="价格与动量", formula="C / C.shift(1) - 1",
         needs_window=False, min_window=1, max_window=1, default_window=1,
         columns=["close"], lookahead=False,
         verdict="1 日反转 IC 强但毛利 ~0.139%/日 < 往返成本 ~0.31%，任何滑点下都输给等权（reversal_backtest）"),
    dict(kind="body_ratio", name="实体比例（开收幅）", category="价格与动量", formula="(C - O) / O",
         needs_window=False, min_window=1, max_window=1, default_window=1,
         columns=["open", "close"], lookahead=False,
         verdict="1 日开盘到收盘 IC −0.0258（t −5.69），同样无法覆盖每日换手成本（autocorrelation）"),
    dict(kind="drawdown", name="窗口回撤", category="价格与动量", formula=LEGACY_KINDS["drawdown"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="属于 20 价格特征族，V 段呈反转方向但 60 日显著数为 0"),
    dict(kind="log_volatility", name="对数收益波动率", category="波动与流动性", formula=LEGACY_KINDS["log_volatility"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="高波动股票后市偏弱（负 IC），但在 298 池与前 1800 池中均无法确认独立超额"),
    dict(kind="skewness", name="收益偏度", category="波动与流动性", formula="rolling_skew(C.pct_change(), n)",
         needs_window=True, min_window=5, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="新增扩展价格配方，尚未独立预登记；使用前需在开发段诊断并记入试验账本"),
    dict(kind="atr_ratio", name="ATR 比例", category="波动与流动性", formula=LEGACY_KINDS["atr_ratio"][1],
         needs_window=True, min_window=2, max_window=250, default_window=14,
         columns=["high", "low", "close"], lookahead=False,
         verdict="振幅/波动代理变量，与其他波动特征高度共线"),
    dict(kind="bb_width", name="布林带宽", category="波动与流动性", formula=LEGACY_KINDS["bb_width"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["close"], lookahead=False,
         verdict="价格波动宽度代理，与 log_volatility 高度相关"),
    dict(kind="relative_volume", name="相对成交量", category="波动与流动性", formula=LEGACY_KINDS["relative_volume"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["volume"], lookahead=False,
         verdict="量能放缩指标，历史 20 特征中为负 IC 且 60 日不显著"),
    dict(kind="relative_amount", name="相对成交额", category="波动与流动性", formula=LEGACY_KINDS["relative_amount"][1],
         needs_window=True, min_window=2, max_window=250, default_window=20,
         columns=["amount"], lookahead=False,
         verdict="成交额放缩指标（缺成交额列时自动以 close*volume 近似）"),
    dict(kind="turnover_ratio", name="相对换手率", category="波动与流动性", formula="turnover / rolling_mean(turnover.shift(1), n)",
         needs_window=True, min_window=5, max_window=250, default_window=20,
         columns=["turnover (缺省用 volume)"], lookahead=False,
         verdict="全窗 60 日换手类最大 |IC| 约 0.0358，但 lag-h NW 检验仍不显著"),
    dict(kind="margin_growth", name="融资余额增速（PIT）", category="另类数据（PIT）",
         formula="balance(t-1) / balance(t-1-n) - 1（滞后 1 交易日防前视）",
         needs_window=True, min_window=5, max_window=120, default_window=20,
         columns=["data/online/margin/margin.parquet"], lookahead=False,
         verdict="唯一过 IC 门槛的另类源（IC −0.0403, t −4.64），但多头组合层 −1.06%（t −0.149），效应在 A 股做不了的空头腿"),
    dict(kind="gdhs_change", name="股东户数变化（PIT）", category="另类数据（PIT）",
         formula="按公告日 announced 向后对齐最近一期 change_pct（≤180 日有效）",
         needs_window=False, min_window=1, max_window=1, default_window=1,
         columns=["data/online/gdhs/gdhs.parquet"], lookahead=False,
         verdict="IC −0.0282（t −7.01），统计上很准但量级差经济门槛 9%（gdhs_ic）"),
]
RECIPE_MAP = {item["kind"]: item for item in RECIPES}

POOLS = [
    dict(id="research_298", name="研究池（298 只，data/raw）", note="2017–2024 完整前复权 CSV，建库快"),
    dict(id="hs300", name="沪深300 成分（2026-06-29）", note="约 300 只大盘股，支持到 2026-11"),
    dict(id="custom", name="自定义代码列表", note="手动输入 6 位股票代码（2–500 只）"),
]


def recipe_catalog() -> dict:
    return dict(
        recipes=RECIPES,
        transforms=[dict(id=k, name=v[0], formula=v[1]) for k, v in TRANSFORMS.items()],
        pools=POOLS,
    )


def validate_spec(spec: dict) -> dict:
    """Validate and normalise a feature-set specification; refuses unknown/lookahead definitions."""
    if not isinstance(spec, dict):
        raise ValueError("特征集规格必须是对象")
    name = str(spec.get("name") or "").strip()
    if not name:
        raise ValueError("缺少特征集名称 name")
    pool = str(spec.get("pool") or "research_298")
    if pool not in {p["id"] for p in POOLS}:
        raise ValueError("未知标的池：%r" % (pool,))
    codes = spec.get("codes") or []
    if pool == "custom":
        if not isinstance(codes, list) or not (2 <= len(codes) <= 500):
            raise ValueError("自定义标的池需要 2–500 个 6 位股票代码")
        clean_codes = []
        for c in codes:
            c_str = str(c).strip()
            if not re.fullmatch(r"\d{6}", c_str):
                raise ValueError("无效股票代码：%r" % (c,))
            if c_str not in clean_codes:
                clean_codes.append(c_str)
        codes = clean_codes
    else:
        codes = []

    basis = str(spec.get("basis") or "hfq")
    if basis not in ("hfq", "unadjusted"):
        raise ValueError("basis 必须是 hfq 或 unadjusted")
    start = str(pd.Timestamp(spec.get("start") or "2017-01-03").date())
    end = str(pd.Timestamp(spec.get("end") or "2024-12-31").date())
    if start >= end:
        raise ValueError("开始日期必须早于结束日期")

    raw_recipes = spec.get("recipes")
    if not isinstance(raw_recipes, list) or not (1 <= len(raw_recipes) <= 40):
        raise ValueError("需要 1–40 条特征配方")
    seen_names: set[str] = set()
    clean_recipes = []
    for item in raw_recipes:
        if not isinstance(item, dict):
            raise ValueError("每条特征配方必须是对象")
        # Refuse any arbitrary expression or lookahead hint
        bad_keys = set(item) - {"name", "kind", "window", "transform"}
        if bad_keys:
            raise ValueError("配方包含不允许的字段（不支持自定义表达式或前视参数）：%s" % ", ".join(sorted(bad_keys)))
        kind = str(item.get("kind") or "")
        if kind not in RECIPE_MAP:
            raise ValueError("未知或不允许的特征配方（禁止前视/自定义代码）：%r" % (kind,))
        meta = RECIPE_MAP[kind]
        if meta["needs_window"]:
            win = item.get("window", meta["default_window"])
            if isinstance(win, bool) or not isinstance(win, (int, float)) or int(win) != win:
                raise ValueError("特征 %s 的窗口必须是整数" % kind)
            win = int(win)
            if not (meta["min_window"] <= win <= meta["max_window"]):
                raise ValueError("特征 %s 窗口必须在 %d..%d 之间（收到 %d）"
                                 % (kind, meta["min_window"], meta["max_window"], win))
        else:
            win = 1
        transform = str(item.get("transform") or "none")
        if transform not in TRANSFORMS:
            raise ValueError("未知截面变换：%r" % (transform,))
        default_name = "%s_%d" % (kind, win) if meta["needs_window"] else kind
        if transform != "none":
            default_name = "%s_%s" % (default_name, transform)
        fname = str(item.get("name") or default_name).strip().lower()
        if not FEAT_NAME.match(fname):
            raise ValueError("特征名 %r 不合法（需小写字母开头，2–40 位字母/数字/下划线）" % (fname,))
        if fname in seen_names:
            raise ValueError("特征名重复：%s" % fname)
        seen_names.add(fname)
        clean_recipes.append(dict(name=fname, kind=kind, window=win, transform=transform))

    return dict(
        version=1,
        name=name,
        pool=pool,
        codes=codes,
        start=start,
        end=end,
        basis=basis,
        recipes=clean_recipes,
    )


def spec_hash(spec: dict) -> str:
    normal = validate_spec(spec)
    material = {k: v for k, v in normal.items() if k != "name"}
    text = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_causality(compute_fn, frame: pd.DataFrame, cut: int | None = None) -> None:
    """Verify truncation invariance: perturbing rows after ``cut`` must not alter values <= ``cut``."""
    if len(frame) < 10:
        return
    cut = cut if cut is not None else len(frame) // 2
    base = compute_fn(frame)
    perturbed = frame.copy()
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
        if col in perturbed.columns:
            perturbed.iloc[cut + 1:, perturbed.columns.get_loc(col)] = (
                perturbed.iloc[cut + 1:, perturbed.columns.get_loc(col)] * 1.37 + 5.0
            )
    after = compute_fn(perturbed)
    a = base.iloc[:cut + 1].to_numpy(dtype=float)
    b = after.iloc[:cut + 1].to_numpy(dtype=float)
    both_fin = np.isfinite(a) & np.isfinite(b)
    if (np.isfinite(a) != np.isfinite(b)).any() or (both_fin.any() and not np.allclose(a[both_fin], b[both_fin], rtol=1e-9, atol=1e-12)):
        raise ValueError("检测到前视偏差（lookahead）：截断未来数据后历史特征值发生了变化")


def compute_single_stock_features(df: pd.DataFrame, recipes: list[dict]) -> pd.DataFrame:
    """Compute time-series causal recipes for a single stock's OHLCV DataFrame (indexed by date)."""
    close = pd.to_numeric(df["close"], errors="coerce")
    open_ = pd.to_numeric(df["open"], errors="coerce") if "open" in df else close
    high = pd.to_numeric(df["high"], errors="coerce") if "high" in df else close
    low = pd.to_numeric(df["low"], errors="coerce") if "low" in df else close
    vol = pd.to_numeric(df["volume"], errors="coerce") if "volume" in df else pd.Series(np.nan, index=df.index)
    amt = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df else (close * vol)
    turn = pd.to_numeric(df["turnover"], errors="coerce") if "turnover" in df else vol
    valid = close.notna() & (close > 0)
    close = close.where(valid)

    out = pd.DataFrame(index=df.index)
    for r in recipes:
        kind, n, name = r["kind"], int(r["window"]), r["name"]
        if kind in ("margin_growth", "gdhs_change"):
            continue
        if kind == "momentum":
            val = close.pct_change(n, fill_method=None)
        elif kind == "ma_gap":
            val = close / close.rolling(n).mean().replace(0, np.nan) - 1.0
        elif kind == "return_1d":
            val = close.pct_change(1, fill_method=None)
        elif kind == "body_ratio":
            val = (close - open_) / open_.replace(0, np.nan)
        elif kind == "drawdown":
            val = close / close.rolling(n).max().replace(0, np.nan) - 1.0
        elif kind == "log_volatility":
            val = np.log(close / close.shift(1)).rolling(n).std(ddof=0)
        elif kind == "skewness":
            val = close.pct_change(1, fill_method=None).rolling(n).skew()
        elif kind == "atr_ratio":
            tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
            val = tr.rolling(n).mean() / close
        elif kind == "bb_width":
            mean = close.rolling(n).mean().replace(0, np.nan)
            val = 4.0 * close.rolling(n).std(ddof=0) / mean
        elif kind == "relative_volume":
            val = vol / vol.shift(1).rolling(n).mean().replace(0, np.nan)
        elif kind == "relative_amount":
            val = amt / amt.shift(1).rolling(n).mean().replace(0, np.nan)
        elif kind == "turnover_ratio":
            val = turn / turn.shift(1).rolling(n).mean().replace(0, np.nan)
        else:
            raise ValueError("未知特征配方：%s" % kind)
        out[name] = val.where(valid)
    return out.replace([np.inf, -np.inf], np.nan)


def _load_pit_margin(codes: list[str], dates: pd.DatetimeIndex, window: int, root=ROOT) -> pd.DataFrame:
    """PIT margin balance growth shifted by 1 trading session so day t only sees t-1 balance."""
    path = Path(root) / "data" / "online" / "margin" / "margin.parquet"
    if not path.exists():
        return pd.DataFrame(np.nan, index=dates, columns=codes)
    df = pd.read_parquet(path, columns=["code", "date", "balance"])
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df[df["code"].isin(set(codes))]
    if df.empty:
        return pd.DataFrame(np.nan, index=dates, columns=codes)
    df["date"] = pd.to_datetime(df["date"])
    piv = df.pivot_table(index="date", columns="code", values="balance", aggfunc="last").sort_index()
    # Shift 1 session so day t features only use day t-1's published balance
    piv = piv.reindex(dates).ffill(limit=3)
    lagged = piv.shift(1)
    growth = lagged / lagged.shift(window).replace(0, np.nan) - 1.0
    return growth.reindex(columns=codes).replace([np.inf, -np.inf], np.nan)


def _load_pit_gdhs(codes: list[str], dates: pd.DatetimeIndex, root=ROOT) -> pd.DataFrame:
    """PIT shareholder-count change aligned strictly by announcement date (backward merge_asof <=180d)."""
    path = Path(root) / "data" / "online" / "gdhs" / "gdhs.parquet"
    if not path.exists():
        return pd.DataFrame(np.nan, index=dates, columns=codes)
    df = pd.read_parquet(path, columns=["code", "announced", "change_pct"])
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df[df["code"].isin(set(codes))].dropna(subset=["announced", "change_pct"])
    if df.empty:
        return pd.DataFrame(np.nan, index=dates, columns=codes)
    df["announced"] = pd.to_datetime(df["announced"])
    grid = pd.DataFrame({"date": dates})
    out = pd.DataFrame(np.nan, index=dates, columns=codes)
    for code, sub in df.groupby("code"):
        sub = sub.sort_values("announced").drop_duplicates("announced", keep="last")
        merged = pd.merge_asof(
            grid, sub[["announced", "change_pct"]],
            left_on="date", right_on="announced",
            direction="backward", tolerance=pd.Timedelta(days=180),
        )
        out[code] = merged["change_pct"].to_numpy(dtype=float)
    return out


def _resolve_pool_codes(spec: dict, root=ROOT) -> list[str]:
    pool = spec["pool"]
    if pool == "custom":
        return list(spec["codes"])
    if pool == "hs300":
        p = Path(root) / "data/stock_list/hs300_20260629.txt"
        if p.exists():
            return [line.strip()[-6:] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    # research_298 default
    manifest = Path(root) / "data/clean/research_v3/manifest.json"
    if manifest.exists():
        return list(json.loads(manifest.read_text(encoding="utf-8")).get("stock_codes") or [])
    raw_dir = Path(root) / "data/raw"
    return sorted({p.name[:6] for p in raw_dir.glob("*_hfq.csv") if p.name[:6].isdigit()})


def _load_stock_ohlcv(code: str, basis: str, root=ROOT) -> pd.DataFrame | None:
    """Load offline OHLCV for one stock from data/raw and/or data/online/history snapshots."""
    frames = []
    # 1. data/raw (research 298 stocks, 2017–2024)
    if basis == "hfq":
        for path in sorted((Path(root) / "data/raw").glob(f"{code}_data_*_hfq.csv")):
            try:
                raw = pd.read_csv(path)
                rename = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
                          "最低": "low", "成交量": "volume", "成交额": "amount", "换手率": "turnover"}
                raw = raw.rename(columns=rename)
                raw["date"] = pd.to_datetime(raw["date"])
                keep = [c for c in ("date", "open", "high", "low", "close", "volume", "amount", "turnover") if c in raw]
                frames.append(raw[keep])
            except Exception:                                 # noqa: BLE001
                continue
    else:
        for path in sorted((Path(root) / "data/raw").glob(f"{code}_data_*.csv")):
            if "hfq" in path.name:
                continue
            try:
                raw = pd.read_csv(path)
                rename = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
                          "最低": "low", "成交量": "volume", "成交额": "amount", "换手率": "turnover"}
                raw = raw.rename(columns=rename)
                raw["date"] = pd.to_datetime(raw["date"])
                keep = [c for c in ("date", "open", "high", "low", "close", "volume", "amount", "turnover") if c in raw]
                frames.append(raw[keep])
            except Exception:                                 # noqa: BLE001
                continue

    # 2. Online history snapshots (newest overrides older dates)
    hist_root = Path(root) / "data/online/history"
    if hist_root.exists():
        snaps = sorted(hist_root.glob(f"h_*/{basis}/{code}.parquet"), key=lambda p: p.stat().st_mtime)
        for sp in snaps[-3:]:
            try:
                df = pd.read_parquet(sp)
                df["date"] = pd.to_datetime(df["date"])
                keep = [c for c in ("date", "open", "high", "low", "close", "volume", "amount", "turnover") if c in df]
                frames.append(df[keep])
            except Exception:                                 # noqa: BLE001
                continue

    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last")
    return merged.set_index("date").sort_index()


def _apply_cs_transform(frame: pd.DataFrame, transform: str) -> pd.DataFrame:
    if transform == "none":
        return frame
    if transform == "cs_rank":
        return frame.rank(axis=1, pct=True)
    if transform == "cs_zscore":
        mean = frame.mean(axis=1)
        std = frame.std(axis=1, ddof=0).replace(0, np.nan)
        return frame.sub(mean, axis=0).div(std, axis=0).clip(-5.0, 5.0)
    raise ValueError("unknown transform %r" % (transform,))


# ---- Feature-set CRUD & Builder -----------------------------------------------------------------
def save_set(spec: dict, identifier: str | None = None, root=ROOT) -> dict:
    normal = validate_spec(spec)
    if identifier is None:
        identifier = "f_" + uuid.uuid4().hex[:10]
    if not SET_ID.match(identifier):
        raise ValueError("特征集 ID 格式不合法")
    digest = spec_hash(normal)
    record = dict(id=identifier, spec=normal, spec_hash=digest,
                  saved_at=datetime.now(timezone.utc).isoformat())
    paths.write_atomic(Path(root) / CONFIG_DIR / ("%s.json" % identifier),
                       json.dumps(record, ensure_ascii=False, indent=2), root)
    return record


def delete_set(identifier: str, root=ROOT) -> dict:
    if not SET_ID.match(str(identifier)):
        raise ValueError("内置面板不能删除")
    target = paths.writable(Path(root) / CONFIG_DIR / ("%s.json" % identifier), root)
    if target.exists():
        target.unlink()
    return dict(deleted=identifier)


def _built_info(dataset_rel: str, root=ROOT) -> dict | None:
    folder = Path(root) / "data" / "clean" / dataset_rel
    mf = folder / "manifest.json"
    if not mf.exists():
        return None
    try:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        size = sum(p.stat().st_size for p in folder.glob("*.parquet"))
        return dict(
            dataset=dataset_rel,
            n_codes=len(meta.get("stock_codes") or []),
            n_features=len(meta.get("feature_cols") or []),
            features=meta.get("feature_cols") or [],
            n_dates=meta.get("n_dates"),
            rows=meta.get("rows"),
            coverage=meta.get("coverage"),
            start=meta.get("start_date"),
            end=meta.get("end_date"),
            size_bytes=size,
            built_at=meta.get("built_at"),
        )
    except (OSError, ValueError):
        return None


def listing(root=ROOT) -> list[dict]:
    """List built-in research panels plus saved custom feature sets (with build status)."""
    out = []
    # Built-in research_v3 panel (ready immediately for diagnostics & linear training)
    rv3 = _built_info("research_v3", root)
    if rv3:
        out.append(dict(
            id="research_v3",
            builtin=True,
            name="研究面板 research_v3（298 只 × 20 价格特征）",
            spec_hash="builtin_research_v3",
            dataset="research_v3",
            built=rv3,
            spec=dict(name="研究面板 research_v3", pool="research_298", start=rv3["start"],
                      end=rv3["end"], basis="hfq", recipes=[]),
        ))
    cfg_dir = Path(root) / CONFIG_DIR
    if cfg_dir.exists():
        for path in sorted(cfg_dir.glob("f_*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ds_rel = "features/%s_%s" % (rec["id"], rec["spec_hash"][:10])
            built = _built_info(ds_rel, root)
            out.append(dict(
                id=rec["id"],
                builtin=False,
                name=rec["spec"]["name"],
                spec_hash=rec["spec_hash"],
                dataset=ds_rel if built else None,
                saved_at=rec.get("saved_at"),
                spec=rec["spec"],
                built=built,
            ))
    return out


def get_set(identifier: str, root=ROOT) -> dict:
    for item in listing(root):
        if item["id"] == identifier:
            return item
    raise KeyError(identifier)


def build_set(identifier: str, root=ROOT, progress=None, force: bool = False) -> dict:
    """Build a saved feature set into data/clean/features/<id>_<hash>/ (cached by spec_hash)."""
    rec = get_set(identifier, root)
    if rec["builtin"]:
        return rec["built"]
    spec = validate_spec(rec["spec"])
    digest = rec["spec_hash"]
    ds_rel = "features/%s_%s" % (identifier, digest[:10])
    folder = paths.writable(Path(root) / "data" / "clean" / ds_rel, root)
    if not force and (folder / "manifest.json").exists():
        return _built_info(ds_rel, root)

    codes = _resolve_pool_codes(spec, root)
    if not codes:
        raise ValueError("标的池没有找到任何股票代码")
    start_ts, end_ts = pd.Timestamp(spec["start"]), pd.Timestamp(spec["end"])
    # Load extra warmup before start_ts so rolling windows are ready on start_ts
    max_win = max(int(r["window"]) for r in spec["recipes"])
    warmup_start = start_ts - pd.Timedelta(days=max_win * 2 + 30)

    ts_recipes = [r for r in spec["recipes"] if r["kind"] not in ("margin_growth", "gdhs_change")]
    per_code_feat: dict[str, pd.DataFrame] = {}
    opens: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    usable_codes: list[str] = []

    for idx, code in enumerate(codes):
        if progress:
            progress(idx, len(codes), code)
        df = _load_stock_ohlcv(code, spec["basis"], root)
        if df is None or df.empty:
            continue
        sub = df.loc[warmup_start:end_ts]
        if len(sub) < 10:
            continue
        feats = compute_single_stock_features(sub, ts_recipes) if ts_recipes else pd.DataFrame(index=sub.index)
        sliced = sub.loc[start_ts:end_ts]
        if sliced.empty:
            continue
        usable_codes.append(code)
        opens[code] = sliced["open"] if "open" in sliced else sliced["close"]
        closes[code] = sliced["close"]
        per_code_feat[code] = feats.reindex(sliced.index)

    if len(usable_codes) < 2:
        raise ValueError("有效标的不足 2 只（共检查 %d 只），请先在“数据展示”下载日线" % len(codes))

    open_df = pd.DataFrame(opens).sort_index()
    close_df = pd.DataFrame(closes).sort_index()
    dates = close_df.index

    # Assemble per-feature (dates x codes) blocks so cross-sectional transforms & PIT alt data work uniformly
    feature_blocks: dict[str, pd.DataFrame] = {}
    for r in spec["recipes"]:
        fname, kind, win, transform = r["name"], r["kind"], int(r["window"]), r["transform"]
        if kind == "margin_growth":
            raw_block = _load_pit_margin(usable_codes, dates, win, root=root)
        elif kind == "gdhs_change":
            raw_block = _load_pit_gdhs(usable_codes, dates, root=root)
        else:
            raw_block = pd.DataFrame({c: per_code_feat[c][fname] for c in usable_codes}, index=dates)
        feature_blocks[fname] = _apply_cs_transform(raw_block, transform)

    # Combine into (code, feature) MultiIndex panel matching tools.e1_topk.load
    feature_names = [r["name"] for r in spec["recipes"]]
    arrays = {}
    for c in usable_codes:
        for fname in feature_names:
            arrays[(c, fname)] = feature_blocks[fname][c].to_numpy(dtype=float)
    panel = pd.DataFrame(arrays, index=dates)
    panel.columns = pd.MultiIndex.from_tuples(panel.columns, names=["code", "feature"])

    price_arrays = {}
    for c in usable_codes:
        price_arrays[(c, "open")] = open_df[c].to_numpy(dtype=float)
        price_arrays[(c, "close")] = close_df[c].to_numpy(dtype=float)
    prices = pd.DataFrame(price_arrays, index=dates)
    prices.columns = pd.MultiIndex.from_tuples(prices.columns, names=["code", "feature"])

    total_cells = panel.size
    coverage = float(panel.notna().sum().sum() / total_cells) if total_cells else 0.0

    folder.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(paths.writable(folder / "panel_data.parquet", root))
    prices.to_parquet(paths.writable(folder / "prices.parquet", root))
    manifest = dict(
        version=1,
        id=identifier,
        name=spec["name"],
        spec_hash=digest,
        price_basis=spec["basis"],
        stock_codes=usable_codes,
        feature_cols=feature_names,
        n_dates=int(len(dates)),
        rows=int(len(dates) * len(usable_codes)),
        coverage=round(coverage, 4),
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
        built_at=datetime.now(timezone.utc).isoformat(),
        spec=spec,
    )
    paths.write_atomic(folder / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2), root)
    if progress:
        progress(len(codes), len(codes), "done")
    return _built_info(ds_rel, root)


# ---- Diagnostics --------------------------------------------------------------------------------
def _load_panel_for_id(dataset_or_id: str, root=ROOT) -> tuple[str, dict]:
    from tools import e1_topk
    # Allow passing either a feature-set id ("research_v3" or "f_xxx") or relative dataset path
    for item in listing(root):
        if item["id"] == dataset_or_id:
            if not item.get("dataset"):
                raise ValueError("特征集 %s 尚未生成面板，请先点击“生成”" % item["name"])
            path = Path(root) / "data" / "clean" / item["dataset"]
            return item["name"], e1_topk.load(path)
    path = Path(dataset_or_id)
    if not path.is_absolute():
        path = Path(root) / "data" / "clean" / dataset_or_id
    if not path.exists():
        raise ValueError("找不到特征面板：%s" % dataset_or_id)
    return path.name, e1_topk.load(path)


def forward_open_returns(open_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Strictly causal forward return aligned to decision date t: open[t+1+h] / open[t+1] - 1."""
    if horizon < 1:
        raise ValueError("horizon 必须 >= 1")
    entry = open_df.shift(-1)
    exit_ = open_df.shift(-(1 + horizon))
    valid = entry.notna() & (entry > 0) & exit_.notna() & (exit_ > 0)
    return (exit_ / entry - 1.0).where(valid)


def _cross_sectional_rank_ic(feat_df: pd.DataFrame, fwd_df: pd.DataFrame, min_obs: int = 10) -> pd.Series:
    """Fast vectorised daily cross-sectional Spearman rank correlation."""
    mask = feat_df.notna() & fwd_df.notna()
    counts = mask.sum(axis=1)
    good_days = counts >= min_obs
    if not good_days.any():
        return pd.Series(dtype=float)
    f_sub = feat_df.loc[good_days].where(mask.loc[good_days])
    y_sub = fwd_df.loc[good_days].where(mask.loc[good_days])
    rf = f_sub.rank(axis=1)
    ry = y_sub.rank(axis=1)
    rf_c = rf.sub(rf.mean(axis=1), axis=0)
    ry_c = ry.sub(ry.mean(axis=1), axis=0)
    num = (rf_c * ry_c).sum(axis=1)
    den = np.sqrt((rf_c ** 2).sum(axis=1) * (ry_c ** 2).sum(axis=1))
    ic = (num / den.replace(0, np.nan)).dropna()
    return ic


def diagnose(dataset_or_id: str, horizon: int = 20, start: str | None = None, end: str | None = None,
             feature_names: list[str] | None = None, root=ROOT, log_trial: bool = True) -> dict:
    """Run causal feature diagnostics on dev window (clipped by samples.clip) and log the trial."""
    from tools.stats import nw_se

    if horizon not in (1, 5, 10, 20, 60):
        raise ValueError("horizon 必须是 1 / 5 / 10 / 20 / 60 之一")
    label_name, loaded = _load_panel_for_id(dataset_or_id, root)
    panel, open_, codes = loaded["panel"], loaded["open"], loaded["codes"]
    avail_features = list(loaded["features"])
    chosen = [f for f in (feature_names or avail_features) if f in avail_features]
    if not chosen:
        raise ValueError("没有可诊断的特征列")

    idx_start, idx_end = pd.Timestamp(open_.index.min()), pd.Timestamp(open_.index.max())
    # Default to V window (2019-01-01 .. 2024-12-31) when available, else dataset range inside dev
    req_start = pd.Timestamp(start) if start else max(idx_start, pd.Timestamp("2019-01-01"))
    if req_start >= idx_end:
        req_start = idx_start
    req_end = pd.Timestamp(end) if end else min(idx_end, pd.Timestamp("2024-12-31"))
    req_start, req_end, windows, clip_note = samples.clip(req_start, req_end, spec_hash=None, root=root)

    # Compute forward open->open returns BEFORE slicing end? No: strictly inside [req_start, req_end]
    # so we never read prices past req_end (prevents leaking holdout prices into dev labels!).
    open_win = open_.loc[req_start:req_end, codes]
    if len(open_win) < horizon + 10:
        raise ValueError("窗口内交易日太少（%d 日），无法计算 %d 日未来收益" % (len(open_win), horizon))
    fwd = forward_open_returns(open_win, horizon)
    panel_win = panel.loc[open_win.index]

    # Monthly coverage heatmap
    month_labels = open_win.index.to_period("M").astype(str)
    months = sorted(set(month_labels))
    cov_matrix = []
    feature_summaries = []
    pooled_for_corr: dict[str, np.ndarray] = {}

    for fname in chosen:
        block = panel_win.xs(fname, axis=1, level=1).reindex(columns=codes)
        vals = block.to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        coverage = float(len(finite) / vals.size) if vals.size else 0.0
        if len(finite) >= 5:
            q05, q50, q95 = [float(x) for x in np.percentile(finite, [5, 50, 95])]
            f_mean, f_std = float(finite.mean()), float(finite.std(ddof=0))
            lo, hi = np.percentile(finite, [1, 99])
            clipped = finite[(finite >= lo) & (finite <= hi)]
            counts, edges = np.histogram(clipped if len(clipped) >= 5 else finite, bins=20)
            hist = dict(bins=[round(float((edges[i] + edges[i + 1]) / 2), 4) for i in range(len(counts))],
                        counts=[int(c) for c in counts])
        else:
            q05 = q50 = q95 = f_mean = f_std = None
            hist = dict(bins=[], counts=[])

        # Monthly coverage vector
        per_day_cov = block.notna().mean(axis=1)
        by_month = per_day_cov.groupby(month_labels).mean()
        cov_matrix.append([round(float(by_month.get(m, 0.0)), 3) for m in months])

        # Cross-sectional Spearman rank IC
        ic = _cross_sectional_rank_ic(block, fwd)
        if len(ic) >= 5:
            ic_mean = float(ic.mean())
            ic_std = float(ic.std(ddof=1))
            se_h = float(nw_se(ic.to_numpy(), horizon))
            se_5 = float(nw_se(ic.to_numpy(), 5))
            nw_t = float(ic_mean / se_h) if (np.isfinite(se_h) and se_h > 0) else None
            nw5_t = float(ic_mean / se_5) if (np.isfinite(se_5) and se_5 > 0) else None
            ic_ir = float(ic_mean / ic_std) if ic_std > 0 else None
            pos_rate = float((ic > 0).mean())
            # Monthly IC series for compact UI charting
            ic_m = ic.groupby(ic.index.to_period("M").astype(str)).mean()
            ic_series = dict(
                dates=list(ic_m.index),
                values=[round(float(v), 5) for v in ic_m.values],
                cum=[round(float(v), 5) for v in ic_m.cumsum().values],
            )
        else:
            ic_mean = ic_std = nw_t = nw5_t = ic_ir = pos_rate = None
            ic_series = dict(dates=[], values=[], cum=[])

        # 10-quantile forward return mean (cross-sectional deciles per day, then averaged across days)
        mask = block.notna() & fwd.notna()
        pct_rank = block.where(mask).rank(axis=1, pct=True)
        deciles = []
        for q in range(10):
            lo_q = q / 10.0
            hi_q = (q + 1) / 10.0
            in_q = (pct_rank > lo_q) & (pct_rank <= hi_q) if q > 0 else (pct_rank <= hi_q)
            daily_means = fwd.where(in_q).mean(axis=1).dropna()
            deciles.append(round(float(daily_means.mean()), 5) if len(daily_means) else None)
        spread = (deciles[-1] - deciles[0]) if (deciles[0] is not None and deciles[-1] is not None) else None

        # Downsampled cross-sectional rank vector for correlation matrix (fast even on 20+ features)
        step = max(len(block) // 120, 1)
        pooled_for_corr[fname] = block.iloc[::step].rank(axis=1, pct=True).to_numpy(dtype=float).ravel()

        feature_summaries.append(dict(
            feature=fname,
            coverage=round(coverage, 4),
            mean=round(f_mean, 5) if f_mean is not None else None,
            std=round(f_std, 5) if f_std is not None else None,
            q05=round(q05, 5) if q05 is not None else None,
            median=round(q50, 5) if q50 is not None else None,
            q95=round(q95, 5) if q95 is not None else None,
            ic_mean=round(ic_mean, 5) if ic_mean is not None else None,
            ic_std=round(ic_std, 5) if ic_std is not None else None,
            ic_ir=round(ic_ir, 4) if ic_ir is not None else None,
            ic_nw_t=round(nw_t, 3) if nw_t is not None else None,
            ic_nw5_t=round(nw5_t, 3) if nw5_t is not None else None,
            ic_pos_rate=round(pos_rate, 4) if pos_rate is not None else None,
            n_days=int(len(ic)),
            deciles=deciles,
            decile_spread=round(spread, 5) if spread is not None else None,
            histogram=hist,
            ic_series=ic_series,
        ))

    # Cross-feature Spearman correlation matrix
    corr_df = pd.DataFrame(pooled_for_corr).corr()
    corr_matrix = [[None if not np.isfinite(v) else round(float(v), 3) for v in row]
                   for row in corr_df.to_numpy(dtype=float)]

    if log_trial:
        trials.record(
            kind="诊断",
            what=label_name,
            detail="h=%d 日 %s→%s（%d 特征）" % (horizon, req_start.date(), req_end.date(), len(chosen)),
            windows=windows,
            root=root,
        )
    trial_info = trials.summary(root=root)

    return dict(
        dataset=dataset_or_id,
        name=label_name,
        horizon=horizon,
        return_convention="T+1 开盘 → T+1+%d 开盘（与引擎撮合口径一致）" % horizon,
        start=str(req_start.date()),
        end=str(req_end.date()),
        n_dates=int(len(open_win)),
        n_codes=int(len(codes)),
        windows=windows,
        note=clip_note,
        window_usage=trial_info["by_window"],
        workbench_trials=trial_info["workbench_total"],
        features=feature_summaries,
        coverage_heatmap=dict(months=months, features=chosen, matrix=cov_matrix),
        correlation=dict(features=list(corr_df.columns), matrix=corr_matrix),
    )
