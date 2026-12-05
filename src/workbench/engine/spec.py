"""Strategy specification: what to hold, how to trade it, checked before anything runs.

A spec is a plain dict (JSON on disk under configs/strategies/).  ``validate`` fills defaults and
refuses anything the engine cannot do honestly -- e.g. zero trading costs, or a fill at the same
close that produced a stock-selection signal.  ``spec_hash`` is the identity a run, a trial and a
holdout unlock are filed under: any change to anything that can move the result changes it.
"""
from __future__ import annotations

import copy
import hashlib
import json

KINDS = ("allocation", "selection")
FIDELITY = ("share", "weight")
EXECUTION = ("close", "next_open")
SIGNALS = {"allocation": ("static", "dynamic"), "selection": ("score", "linear", "random", "pool_equal")}
DYNAMIC = ("invvol", "minvar", "cvar")
OVERLAYS = ("none", "cppi")

DEFAULT_TRADING = dict(fidelity="share", execution="close", lot=100, commission=0.0003,
                       min_commission=5.0, sell_tax=0.0005, slippage=0.001, cost_per_side=0.0013)
# Legal minimums: the page may raise costs, never lower them below what a broker charges.
FLOORS = dict(commission=0.0001, sell_tax_stock=0.0005, cost_per_side=0.0003)


class SpecError(ValueError):
    pass


def _need(condition, message):
    if not condition:
        raise SpecError(message)


def validate(spec):
    """Return a normalised copy of ``spec`` with defaults filled, or raise ``SpecError``."""
    _need(isinstance(spec, dict), "策略规格必须是一个对象")
    out = copy.deepcopy(spec)
    _need(isinstance(out.get("name"), str) and out["name"].strip(), "缺少策略名称 name")
    kind = out.get("kind")
    _need(kind in KINDS, "kind 必须是 %s 之一" % "/".join(KINDS))
    out["capital"] = float(out.get("capital", 1_000_000.0))
    _need(out["capital"] >= 10_000, "本金至少 1 万元")

    trading = dict(DEFAULT_TRADING, **(out.get("trading") or {}))
    _need(trading["fidelity"] in FIDELITY, "trading.fidelity 必须是 share 或 weight")
    _need(trading["execution"] in EXECUTION, "trading.execution 必须是 close 或 next_open")
    _need(int(trading["lot"]) >= 1, "整手 lot 至少为 1")
    _need(trading["commission"] >= FLOORS["commission"], "佣金不能低于万一：零成本回测没有意义")
    _need(trading["cost_per_side"] >= FLOORS["cost_per_side"], "单边成本不能低于 3bp")
    _need(0 <= trading["slippage"] < 0.05, "滑点必须在 0–5% 之间")
    out["trading"] = trading

    universe = out.get("universe") or {}
    signal = out.get("signal") or {}
    _need(signal.get("type") in SIGNALS[kind], "%s 策略的 signal.type 必须是 %s 之一"
          % (kind, "/".join(SIGNALS[kind])))
    rebalance = out.get("rebalance") or {}
    _need(len([k for k in ("every_sessions", "monthly", "daily") if rebalance.get(k)]) == 1,
          "rebalance 必须且只能指定 every_sessions / monthly / daily 之一")
    if rebalance.get("every_sessions"):
        _need(int(rebalance["every_sessions"]) >= 1, "every_sessions 至少为 1")

    if kind == "allocation":
        codes = universe.get("codes")
        _need(isinstance(codes, list) and 1 <= len(codes) <= 12, "配置策略需要 1–12 个标的 universe.codes")
        _need(trading["execution"] == "close",
              "ETF 配置目前只有收盘价历史，只能按收盘成交（execution=close）")
        if trading["fidelity"] == "weight":
            _need(bool(rebalance.get("every_sessions")), "权重级回测的调仓节奏需用 every_sessions 指定")
        if signal["type"] == "static":
            weights = signal.get("weights") or {}
            _need(set(weights) <= set(codes), "静态权重里有标的不在 universe.codes 中")
            _need(abs(sum(weights.values()) - 1.0) < 1e-9 or out.get("overlay", {}).get("type") == "cppi",
                  "静态权重之和必须为 1")
        else:
            _need(signal.get("method") in DYNAMIC, "动态权重方法必须是 %s 之一" % "/".join(DYNAMIC))
            signal.setdefault("window", 504)
            signal.setdefault("grid_step", 0.10)
            signal.setdefault("tail", 0.05)
        overlay = dict(out.get("overlay") or {})
        overlay.setdefault("type", "none")
        _need(overlay["type"] in OVERLAYS, "overlay.type 必须是 none 或 cppi")
        if overlay["type"] == "cppi":
            _need(0 < float(overlay.get("floor", 0)) < 1, "CPPI 楼层必须在 0–1 之间")
            _need(0 < float(overlay.get("multiplier", 0)) <= 20, "CPPI 倍数必须在 0–20 之间")
            _need(isinstance(overlay.get("risky"), dict) and overlay["risky"], "CPPI 需要 risky 风险腿份额")
            _need(abs(sum(overlay["risky"].values()) - 1.0) < 1e-9, "风险腿份额之和必须为 1")
            _need(overlay.get("safe") in codes, "CPPI 安全腿 safe 必须在 universe.codes 中")
            overlay.setdefault("band", 0.05)
        out["overlay"] = overlay
        out.setdefault("include_manual_payouts", False)
    else:
        _need(isinstance(universe.get("dataset"), str), "选股策略需要 universe.dataset（特征面板）")
        portfolio = dict(dict(top_k=30, buffer=None, weighting="equal"), **(out.get("portfolio") or {}))
        _need(1 <= int(portfolio["top_k"]) <= 500, "top_k 必须在 1–500 之间")
        out["portfolio"] = portfolio
        _need(trading["fidelity"] == "share", "选股策略只支持股数级精度")
        _need(trading["execution"] == "next_open",
              "选股信号用当日收盘数据算出，只能在次日开盘成交（execution=next_open）")
        if signal["type"] == "score":
            signal.setdefault("features", "all")
        elif signal["type"] == "linear":
            mid = signal.get("model_id")
            _need(isinstance(mid, str) and mid.startswith("m_") and len(mid) == 12,
                  "线性模型信号需要有效的 model_id（先在“特征工程 → 线性模型”训练）")
        elif signal["type"] == "random":
            signal.setdefault("seed", 0)
    out["signal"] = signal
    out["rebalance"] = rebalance
    return out


def spec_hash(spec):
    """Stable identity of everything that can move the result (the name and notes excluded)."""
    normal = validate(spec)
    material = {key: value for key, value in normal.items() if key not in ("name", "note", "preset", "family", "reference", "convention")}
    text = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
