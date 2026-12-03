"""The seven strategies the repository already researched, as specs.

Every number here is copied from the engine that produced the published result -- not tuned.
``family`` names the research line, which is how ``configs/samples.json`` knows the holdout has
already been touched for it; ``convention`` is the annualisation the published number used.
"""
from __future__ import annotations

LEGS = ["510300", "510500", "513500", "511010"]
RISKY = {"510300": 0.25, "510500": 0.25, "513500": 0.50}
ETF_TRADING_SHARE = dict(fidelity="share", execution="close", lot=100, commission=0.0003,
                         min_commission=5.0, sell_tax=0.0005, slippage=0.001)
ETF_TRADING_WEIGHT = dict(fidelity="weight", execution="close", cost_per_side=0.0013)
STOCK_TRADING = dict(fidelity="share", execution="next_open", lot=100, commission=0.0003,
                     min_commission=5.0, sell_tax=0.0005, slippage=0.0005)

PRESETS = {
    "cppi_four_legs": dict(
        name="CPPI 四腿（现行方案）", kind="allocation", family="cppi_four_legs", convention="plan",
        note="楼层 0.90 × 峰值、倍数 6、不交易带 5%；风险腿 25/25/50，安全腿国债；每天检查。出处 doc/plan_backtest_20261112.md",
        universe=dict(codes=LEGS), signal=dict(type="static", weights={}),
        overlay=dict(type="cppi", floor=0.90, multiplier=6.0, band=0.05, risky=RISKY, safe="511010"),
        rebalance=dict(daily=True), trading=ETF_TRADING_SHARE, capital=1_000_000.0,
        reference=dict(start="2016-01-04", end="2026-11-11", sweep="monthly_starts",
                       published=dict(cagr_median=0.0443, drawdown_worst=-0.0824, share_over_target=0.039))),
    "fixed_6040": dict(
        name="固定 60/40（15/15/30/40）", kind="allocation", family="allocation_arms", convention="tail",
        note="现行方案的腿权重，静态，每 252 个交易日再平衡，单边 13bp。出处 doc/equity_bond_tail_20261123.md",
        universe=dict(codes=LEGS),
        signal=dict(type="static", weights={"510300": 0.15, "510500": 0.15, "513500": 0.30, "511010": 0.40}),
        rebalance=dict(every_sessions=252), trading=ETF_TRADING_WEIGHT, include_manual_payouts=True,
        capital=1_000_000.0, reference=dict(start="2016-01-04", end="2026-11-20", sweep="monthly_starts_after_warmup")),
    "equal_four": dict(
        name="四腿等权（25/25/25/25）", kind="allocation", family="allocation_arms", convention="tail",
        note="论文式天真等权基准，每 252 个交易日再平衡",
        universe=dict(codes=LEGS),
        signal=dict(type="static", weights={code: 0.25 for code in LEGS}),
        rebalance=dict(every_sessions=252), trading=ETF_TRADING_WEIGHT, include_manual_payouts=True,
        capital=1_000_000.0, reference=dict(start="2016-01-04", end="2026-11-20", sweep="monthly_starts_after_warmup")),
    "min_variance": dict(
        name="最小方差（504 日、10% 网格）", kind="allocation", family="allocation_arms", convention="tail",
        note="每 63 个交易日按过去 504 日协方差在 10% 网格上取最小方差；实测几乎全仓国债",
        universe=dict(codes=LEGS), signal=dict(type="dynamic", method="minvar", window=504, grid_step=0.10),
        rebalance=dict(every_sessions=63), trading=ETF_TRADING_WEIGHT, include_manual_payouts=True,
        capital=1_000_000.0, reference=dict(start="2016-01-04", end="2026-11-20", sweep="monthly_starts_after_warmup")),
    "min_cvar": dict(
        name="最小 CVaR95（504 日、10% 网格）", kind="allocation", family="allocation_arms", convention="tail",
        note="每 63 个交易日取尾部最浅的网格点；实测几乎全仓国债",
        universe=dict(codes=LEGS),
        signal=dict(type="dynamic", method="cvar", window=504, grid_step=0.10, tail=0.05),
        rebalance=dict(every_sessions=63), trading=ETF_TRADING_WEIGHT, include_manual_payouts=True,
        capital=1_000_000.0, reference=dict(start="2016-01-04", end="2026-11-20", sweep="monthly_starts_after_warmup")),
    "e1_reversal_top30": dict(
        name="E1 反转 top30（20 日一判）", kind="selection", family="e1_price_features", convention="topk",
        note="20 个价格特征取反转方向等权打分、买分数最低的 30 只、跌出前 60 才换、20 个交易日一判、次日开盘成交。该族已永久关闭",
        universe=dict(dataset="research_v3"), signal=dict(type="score", features="all"),
        portfolio=dict(top_k=30, buffer=60), rebalance=dict(every_sessions=20), trading=STOCK_TRADING,
        capital=1_000_000.0, reference=dict(start="2019-01-01", end="2024-12-31")),
    "pool_equal": dict(
        name="同池等权买入持有（参照）", kind="selection", family="e1_price_features", convention="topk",
        note="研究池全部股票等权买入后持有，不计成本——乐观参照：要靠它的成本才能赢的策略不算赢",
        universe=dict(dataset="research_v3"), signal=dict(type="pool_equal"),
        rebalance=dict(daily=True), trading=STOCK_TRADING, capital=1_000_000.0,
        reference=dict(start="2019-01-01", end="2024-12-31", published=dict(cagr=0.1710))),
    "hs300_hold": dict(
        name="沪深300ETF 买入持有（基准）", kind="allocation", family="benchmarks", convention="plan",
        note="开始日全部买入 510300 后不再调仓，分红留作现金；真实整手与佣金",
        universe=dict(codes=["510300"]), signal=dict(type="static", weights={"510300": 1.0}),
        rebalance=dict(every_sessions=1000000), trading=ETF_TRADING_SHARE, capital=1_000_000.0,
        reference=dict(start="2016-01-04", end="2026-11-11", sweep="monthly_starts")),
    "random_30": dict(
        name="随机 30 只（对照）", kind="selection", family="e1_price_features", convention="topk",
        note="同一构造（top30、缓冲 60、20 日一判、次日开盘）但分数是随机数：选股规则赢不了它就没有信息",
        universe=dict(dataset="research_v3"), signal=dict(type="random", seed=0),
        portfolio=dict(top_k=30, buffer=60), rebalance=dict(every_sessions=20), trading=STOCK_TRADING,
        capital=1_000_000.0, reference=dict(start="2019-01-01", end="2024-12-31")),
}
