"""The unified engine must be the legacy engines, bit for bit, before any page shows its numbers.

Synthetic series are used so the suite stays offline and CI-safe; the real-data reproduction of
the published headline numbers lives in ``test_engine_reproduction`` and skips without caches.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.workbench import samples, trials
from src.workbench.engine import metrics, runs, simulate
from src.workbench.engine.presets import PRESETS
from src.workbench.engine.spec import SpecError, spec_hash, validate
from tools import e1_topk
from tools import equity_bond_tail as ebt
from tools import plan_backtest as pb

ROOT = Path(__file__).resolve().parents[1]


def etf_prices(days=400, seed=7):
    index = pd.bdate_range("2020-01-02", periods=days)
    rng = np.random.default_rng(seed)
    base = {"510300": 4.0, "510500": 6.0, "513500": 2.5, "511010": 140.0}
    return pd.DataFrame({code: level * np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=days))
                         for code, level in base.items()}, index=index)


def tail_frame(days=700, seed=17):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2019-01-01", periods=days)
    vols = {"510300": 0.012, "510500": 0.016, "513500": 0.011, "511010": 0.0004}
    return pd.DataFrame({code: np.cumprod(1.0 + rng.normal(0.0003, vol, size=days))
                         for code, vol in vols.items()}, index=index)


# ---- CPPI on units == plan_backtest.simulate_book ----------------------------------------------
@pytest.mark.parametrize("rebalance,cadence", [({"daily": True}, "daily"), ({"monthly": True}, "monthly")])
def test_cppi_share_book_is_plan_backtest(rebalance, cadence):
    prices = etf_prices()
    payouts = {code: {} for code in pb.CODES}
    payouts["510300"] = {prices.index[100]: 0.05, prices.index[300]: 0.04}
    spec = validate(dict(PRESETS["cppi_four_legs"], rebalance=rebalance))
    ours = simulate.allocation_share(spec, dict(prices=prices, payouts=payouts), prices.index[0])
    theirs = pb.simulate_book(prices, payouts, prices.index[0], cadence=cadence)
    assert ours["final"] == theirs["final"]
    assert ours["series"].equals(theirs["series"])
    assert ours["fills"] == theirs["fills"]
    assert ours["fees"] == theirs["fees"]


# ---- weight-level arms == equity_bond_tail.run_arm ----------------------------------------------
@pytest.mark.parametrize("preset,arm", [("fixed_6040", "fixed6040"), ("equal_four", "eqw"),
                                        ("min_variance", "minvar"), ("min_cvar", "cvar")])
def test_weight_arms_are_equity_bond_tail(preset, arm):
    frame = tail_frame()
    start = frame.index[520]
    spec = validate(PRESETS[preset])
    ours = simulate.allocation_weight(spec, dict(index=frame), start)
    theirs = ebt.run_arm(arm, frame, start)
    assert np.allclose(ours["series"].to_numpy() / spec["capital"], theirs["series"].to_numpy(), rtol=0, atol=1e-12)
    assert ours["turnover"] == pytest.approx(theirs["turnover"], abs=1e-12)
    assert ours["cost"] == pytest.approx(theirs["cost"], abs=1e-12)


def test_the_generic_simplex_grid_is_the_four_asset_grid_in_the_same_order():
    assert np.array_equal(simulate.simplex_grid(4, 0.10), ebt.simplex_grid(0.10))


# ---- selection == e1_topk.backtest --------------------------------------------------------------
def stock_data(days=120, names=40, seed=3):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2021-01-04", periods=days)
    codes = ["%06d" % i for i in range(1, names + 1)]
    close = pd.DataFrame(10 * np.cumprod(1 + rng.normal(0.0005, 0.02, size=(days, names)), axis=0),
                         index=index, columns=codes)
    open_ = close.shift(1).fillna(close) * (1 + rng.normal(0, 0.003, size=(days, names)))
    close.iloc[50:55, 3] = np.nan                                     # a suspension
    features = ["f1", "f2"]
    blocks = {name: pd.DataFrame(rng.normal(size=(days, names)), index=index, columns=codes) for name in features}
    panel = pd.concat({code: pd.concat({name: blocks[name][code] for name in features}, axis=1)
                       for code in codes}, axis=1)
    panel.columns = panel.columns.set_names(["code", "feature"])
    return dict(panel=panel, open=open_, close=close, codes=codes, features=features)


@pytest.mark.parametrize("interval", [1, 20])
def test_selection_book_is_e1_topk(interval):
    data = stock_data()
    spec = validate(dict(PRESETS["e1_reversal_top30"], portfolio=dict(top_k=10, buffer=20),
                         rebalance=dict(every_sessions=interval)))
    start, end = data["close"].index[0], data["close"].index[-1]
    ours = simulate.selection(spec, data, start, end)
    score = simulate.selection_scores(spec, data)
    theirs = e1_topk.backtest(data["panel"], score, data["open"], data["close"], 10, start, end,
                              costs=e1_topk.Costs(slippage=0.0005), interval=interval, buffer=20)
    assert ours["series"].equals(theirs["series"])
    assert ours["fills"] == theirs["trades"]


def test_pool_equal_is_the_e1_benchmark():
    data = stock_data()
    spec = validate(PRESETS["pool_equal"])
    start, end = data["close"].index[0], data["close"].index[-1]
    ours = simulate.pool_equal(spec, data, start, end)
    theirs, named = e1_topk.benchmark(data["close"], start, end)
    assert ours["series"].equals(theirs) and ours["names"] == named


def test_each_convention_matches_its_legacy_annualisation():
    series = pd.Series(np.linspace(1_000_000, 1_300_000, 500), index=pd.bdate_range("2020-01-01", periods=500))
    assert metrics.cagr(series, 1e6, "plan") == pytest.approx((1.3) ** (242 / 500) - 1)
    assert metrics.cagr(series, 1e6, "tail") == pytest.approx((1.3) ** (242 / 499) - 1)
    assert metrics.cagr(series, 1e6, "topk") == pytest.approx(e1_topk.metrics(series, [])["annualised"])


# ---- specs refuse what cannot be done honestly ---------------------------------------------------
@pytest.mark.parametrize("change,message", [
    (dict(trading=dict(commission=0.0)), "佣金"),
    (dict(trading=dict(execution="next_open")), "收盘"),
    (dict(rebalance=dict()), "rebalance"),
    (dict(kind="futures"), "kind"),
])
def test_invalid_allocation_specs_are_refused(change, message):
    spec = copy.deepcopy(PRESETS["fixed_6040"])
    for key, value in change.items():
        spec[key] = dict(spec.get(key) or {}, **value) if isinstance(value, dict) and value else value
    with pytest.raises(SpecError, match=message):
        validate(spec)


def test_a_stock_signal_cannot_fill_at_the_close_that_produced_it():
    spec = copy.deepcopy(PRESETS["e1_reversal_top30"])
    spec["trading"] = dict(spec["trading"], execution="close")
    with pytest.raises(SpecError, match="次日开盘"):
        validate(spec)


def test_the_hash_ignores_names_and_notes_but_not_parameters():
    base = PRESETS["cppi_four_legs"]
    renamed = dict(base, name="改个名字", note="随便写")
    changed = dict(base, overlay=dict(base["overlay"], multiplier=5.0))
    assert spec_hash(renamed) == spec_hash(base)
    assert spec_hash(changed) != spec_hash(base)
    assert runs.preset_of(renamed) == "cppi_four_legs" and runs.preset_of(changed) is None


# ---- holdout lock and trial counting -------------------------------------------------------------
@pytest.fixture
def sandbox(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "samples.json", tmp_path / "configs" / "samples.json")
    (tmp_path / "doc").mkdir()
    (tmp_path / "doc" / "trial_ledger.md").write_text("# 试验账本\n\n正文。\n", encoding="utf-8")
    return tmp_path


def test_a_request_into_the_holdout_is_cut_back_and_says_so(sandbox):
    start, end, windows, note = samples.clip("2023-01-01", "2026-06-30", "abc", sandbox)
    assert str(end.date()) == "2024-12-31" and windows == ["dev"] and "封存" in note
    with pytest.raises(samples.HoldoutLocked):
        samples.clip("2025-03-01", "2025-06-30", "abc", sandbox)


def test_the_holdout_opens_once_per_spec_and_only_with_a_preregistration(sandbox):
    with pytest.raises(samples.HoldoutLocked, match="预登记"):
        samples.unlock("abc", "", "测试策略", sandbox)
    samples.unlock("abc", "doc/x_protocol_20261201.md", "测试策略", sandbox)
    start, end, windows, note = samples.clip("2023-01-01", "2026-06-30", "abc", sandbox)
    assert "holdout" in windows and note is None
    with pytest.raises(samples.HoldoutLocked, match="一次"):
        samples.unlock("abc", "doc/x_protocol_20261201.md", "测试策略", sandbox)
    ledger = (sandbox / "doc" / "trial_ledger.md").read_text(encoding="utf-8")
    assert "## 工作台自动记录" in ledger and "留出检验" in ledger and ledger.startswith("# 试验账本\n\n正文。")


def test_a_modified_spec_is_clipped_cached_and_counted_once(sandbox):
    prices = etf_prices(days=1500)
    prices.index = pd.bdate_range("2021-01-04", periods=len(prices))
    spec = dict(PRESETS["cppi_four_legs"], overlay=dict(PRESETS["cppi_four_legs"]["overlay"], multiplier=5.0))
    data = dict(prices=prices, payouts={code: {} for code in pb.CODES})
    first = runs.run(spec, start="2021-02-01", end="2026-01-01", root=sandbox, data=data)
    assert first["end"] == "2024-12-31" and first["windows"] == ["dev"] and first["preset"] is None
    again = runs.run(spec, start="2021-02-01", end="2026-01-01", root=sandbox, data=data)
    assert again["run_id"] == first["run_id"]
    assert trials.count(root=sandbox) == 1
    assert (sandbox / "reports" / "runs" / "backtests" / first["run_id"] / "nav.csv").exists()


def test_an_untouched_preset_reproduces_its_published_window_with_a_label(sandbox):
    prices = etf_prices(days=1500)
    prices.index = pd.bdate_range("2021-01-04", periods=len(prices))
    data = dict(prices=prices, payouts={code: {} for code in pb.CODES})
    result = runs.run(PRESETS["cppi_four_legs"], start="2021-02-01", root=sandbox, data=data)
    assert result["preset"] == "cppi_four_legs" and "holdout" in result["windows"]
    assert "复现" in result["note"]


def test_a_full_weight_static_book_buys_what_the_cash_covers_instead_of_staying_in_cash():
    """hs300_hold first reported 0.00%: a 100% target plus slippage and commission never fit."""
    prices = etf_prices()[["510300"]]
    spec = validate(PRESETS["hs300_hold"])
    result = simulate.allocation_share(spec, dict(prices=prices, payouts={"510300": {}}), prices.index[0])
    bought = [f for f in result["fills"] if f["action"] == "buy"]
    assert len(bought) == 1 and bought[0]["shares"] % 100 == 0
    assert 0 <= result["cash"] < float(prices.iloc[0, 0]) * 100 * 1.01 + 10
    assert result["final"] != pytest.approx(spec["capital"])
