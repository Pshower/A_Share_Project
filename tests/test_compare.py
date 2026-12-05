"""Tests for P4: side-by-side comparison, honesty constraints, breakeven cost, robustness and unlocks."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.workbench import compare, samples, strategies, trials
from src.workbench.engine import runs, simulate

ROOT = Path(__file__).resolve().parents[1]


def _setup_workspace(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs/samples.json", tmp_path / "configs/samples.json")
    return tmp_path


def _synthetic_alloc_data(days=600, start="2020-01-02"):
    """Two-asset synthetic total-return indices with deterministic alternating advantage."""
    dates = pd.bdate_range(start, periods=days)
    # Asset A rises steadily ~14%/yr with gentle oscillation; Asset B rises ~4%/yr
    rng = np.random.default_rng(7)
    r_a = np.full(days, 0.00055) + 0.004 * np.sin(np.arange(days) / 7.0) + rng.normal(0, 0.001, days)
    r_b = np.full(days, 0.00015) - 0.003 * np.sin(np.arange(days) / 7.0)
    idx_a = 100.0 * np.cumprod(1.0 + r_a)
    idx_b = 100.0 * np.cumprod(1.0 + r_b)
    frame = pd.DataFrame({"510300": idx_a, "511010": idx_b}, index=dates)
    return dict(index=frame, repairs={})


def _weight_spec(name, w_a, cost=0.002, every=20):
    return dict(
        name=name,
        kind="allocation",
        convention="plan",
        universe=dict(codes=["510300", "511010"]),
        signal=dict(type="static", weights={"510300": w_a, "511010": round(1.0 - w_a, 6)}),
        rebalance=dict(every_sessions=every),
        trading=dict(fidelity="weight", execution="close", cost_per_side=cost),
        capital=1_000_000.0,
    )


def _synthetic_selection_data(days=300, n_stocks=40, start="2021-01-04"):
    dates = pd.bdate_range(start, periods=days)
    codes = [f"{600000 + i:06d}" for i in range(n_stocks)]
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0004, 0.015, size=(days, n_stocks))
    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=codes)
    open_ = close.shift(1).bfill()
    # MultiIndex columns (code, feature), indexed by date, matching e1_topk.load
    cols = pd.MultiIndex.from_product([codes, ["f1"]], names=["code", "feature"])
    panel = pd.DataFrame(close.pct_change(5).fillna(0.0).to_numpy(), index=dates, columns=cols)
    return dict(open=open_, close=close, panel=panel, codes=codes, features=["f1"])


def test_sample_status_labels_only_pure_forward_as_oos():
    assert compare.sample_status(["dev"])["oos_badge"] == "样本内"
    assert compare.sample_status(["dev", "holdout"])["oos_badge"] == "样本内"
    assert compare.sample_status(["holdout", "forward"])["oos_badge"] == "样本内"
    assert compare.sample_status(["forward"])["oos_badge"] == "样本外"
    assert compare.sample_status(["forward"])["is_oos"] is True


def test_breakeven_cost_matches_hand_calculation():
    """Exact hand check: strategy holds 50/50 rebalanced daily on an oscillating asset vs zero-return cash.

    Daily rebalancing harvests positive drift at 0x cost while generating steady turnover every day,
    so excess crosses zero cleanly inside (0x, 8x).  Verify interpolated breakeven matches direct
    linear interpolation between the two bracketing grid points.
    """
    dates = pd.bdate_range("2020-01-02", periods=250)
    alt = np.where((np.arange(250) % 2) == 0, 0.03, -0.028)
    idx_a = 100.0 * np.cumprod(1.0 + alt)
    idx_b = np.full(250, 100.0)
    data = dict(index=pd.DataFrame({"510300": idx_a, "511010": idx_b}, index=dates), repairs={})
    spec = _weight_spec("高换手策略", 0.5, cost=0.01, every=1)
    bench_spec = _weight_spec("零收益基准", 0.0, cost=0.0003, every=250)
    bench_series = simulate.run(bench_spec, data, "2020-01-02", "2020-12-31")["series"]

    be = compare.compute_breakeven(spec, data, "2020-01-02", "2020-12-31", bench_series)
    assert be["status"] == "found"
    pts = [(p["multiplier"], p["excess"]) for p in be["points"]]
    bracket = [(m0, e0, m1, e1) for (m0, e0), (m1, e1) in zip(pts, pts[1:]) if e0 >= 0 > e1]
    assert len(bracket) == 1
    m0, e0, m1, e1 = bracket[0]
    hand = m0 + (m1 - m0) * e0 / (e0 - e1)
    assert be["multiple"] == pytest.approx(hand, rel=1e-4)
    assert be["bps_per_side"] == pytest.approx(hand * 100.0, abs=0.2)


def test_drop_best_year_removes_the_highest_calendar_year():
    # Year 2021: +100% (best); Year 2022: +0%; Year 2023: +10%
    d1 = pd.bdate_range("2021-01-04", periods=242)
    d2 = pd.bdate_range("2022-01-04", periods=242)
    d3 = pd.bdate_range("2023-01-03", periods=242)
    dates = d1.append(d2).append(d3)
    r = np.concatenate([
        np.full(len(d1), (2.0 ** (1 / (len(d1) - 1))) - 1),
        np.zeros(len(d2)),
        np.full(len(d3), (1.10 ** (1 / len(d3))) - 1),
    ])
    r[0] = 0.0
    nav = pd.Series(1_000_000.0 * np.cumprod(1.0 + r), index=dates)
    res = compare.drop_best_year(nav, capital=1_000_000.0, convention="plan")
    assert res["status"] == "ready"
    assert res["best_year"] == 2021
    assert res["best_year_return"] == pytest.approx(1.0, rel=1e-2)
    # Remaining two years: 0% and +10% => cumulative +10%
    assert res["total_return"] == pytest.approx(0.10, rel=1e-2)


def test_compare_requires_benchmark_and_enforces_selection_controls(tmp_path):
    ws = _setup_workspace(tmp_path)
    data = _synthetic_alloc_data()
    s1 = runs.run(_weight_spec("策略 A", 0.8), start="2020-01-02", end="2022-04-01", root=ws, data=data)
    s2 = runs.run(_weight_spec("基准 B", 0.2), start="2020-01-02", end="2022-04-01", root=ws, data=data)

    # Without benchmark: excess must be None
    no_bench = compare.compare([s1["run_id"], s2["run_id"]], benchmark_id=None, root=ws)
    assert all(row["excess"] is None for row in no_bench["rows"])
    assert no_bench["aligned_mode"] == "common"
    assert len(no_bench["charts"]["dates"]) == no_bench["common_days"]
    assert no_bench["charts"]["nav"][0]["values"][0] == pytest.approx(1.0)
    assert no_bench["trials"]["workbench_total"] >= 2

    # With benchmark: strategy A gets excess & NW-t, benchmark itself gets None
    with_bench = compare.compare([s1["run_id"], s2["run_id"]], benchmark_id=s2["run_id"], root=ws)
    by_id = {row["run_id"]: row for row in with_bench["rows"]}
    assert by_id[s1["run_id"]]["excess"] is not None
    assert by_id[s1["run_id"]]["excess_t"] is not None
    assert by_id[s2["run_id"]]["excess"] is None

    # Selection honesty guardrail: missing random control => excess stays None
    sel_data = _synthetic_selection_data()
    base_trading = dict(fidelity="share", execution="next_open", lot=100,
                        commission=0.0003, min_commission=5.0, sell_tax=0.0005, slippage=0.0005)
    sel_score = runs.run(
        dict(name="选股测试", kind="selection", convention="topk",
             universe=dict(dataset="synth"), signal=dict(type="score", features="all"),
             portfolio=dict(top_k=10, buffer=20), rebalance=dict(every_sessions=20),
             trading=base_trading, capital=1_000_000.0),
        start="2021-01-04", end="2022-02-28", root=ws, data=sel_data,
    )
    sel_pool = runs.run(
        dict(name="同池等权", kind="selection", convention="topk",
             universe=dict(dataset="synth"), signal=dict(type="pool_equal"),
             rebalance=dict(daily=True), trading=base_trading, capital=1_000_000.0),
        start="2021-01-04", end="2022-02-28", root=ws, data=sel_data,
    )
    sel_rand = runs.run(
        dict(name="随机对照", kind="selection", convention="topk",
             universe=dict(dataset="synth"), signal=dict(type="random", seed=1),
             portfolio=dict(top_k=10, buffer=20), rebalance=dict(every_sessions=20),
             trading=base_trading, capital=1_000_000.0),
        start="2021-01-04", end="2022-02-28", root=ws, data=sel_data,
    )
    missing_rnd = compare.compare([sel_score["run_id"], sel_pool["run_id"]],
                                  benchmark_id=sel_pool["run_id"], root=ws)
    row_score = next(r for r in missing_rnd["rows"] if r["run_id"] == sel_score["run_id"])
    assert row_score["excess"] is None
    assert "随机对照" in (row_score["excess_reason"] or "")

    with_rnd = compare.compare([sel_score["run_id"], sel_pool["run_id"], sel_rand["run_id"]],
                               benchmark_id=sel_pool["run_id"], root=ws)
    row_score_ok = next(r for r in with_rnd["rows"] if r["run_id"] == sel_score["run_id"])
    assert row_score_ok["excess"] is not None


def test_robustness_cost_shift_drop_year_and_yield_buckets(tmp_path):
    ws = _setup_workspace(tmp_path)
    data = _synthetic_alloc_data(days=750, start="2020-01-02")
    s1 = runs.run(_weight_spec("策略 A", 0.7, cost=0.002), start="2020-03-02", end="2022-12-30",
                  sweep=True, root=ws, data=data)
    bench = runs.run(_weight_spec("基准 B", 0.2, cost=0.001), start="2020-03-02", end="2022-12-30",
                     root=ws, data=data)
    fake_buckets = {row["start"]: dict(y10=2.5, bucket="2.0% – 3.0%") for row in s1["sweep"]["rows"]}
    rob = compare.robustness(s1["run_id"], benchmark_id=bench["run_id"], root=ws, data=data, buckets=fake_buckets)
    assert [r["multiplier"] for r in rob["cost_sensitivity"]] == [0.5, 1.0, 2.0]
    # Higher cost must reduce or keep equal final NAV / CAGR
    cagrs = [r["metrics"]["cagr"] for r in rob["cost_sensitivity"]]
    assert cagrs[0] >= cagrs[1] >= cagrs[2]
    assert len(rob["start_shift"]) == 3
    assert all(r["status"] == "ready" for r in rob["start_shift"])
    assert rob["drop_best_year"]["status"] == "ready"
    assert rob["breakeven"] is not None
    assert len(rob["yield_buckets"]) == 1 and rob["yield_buckets"][0]["bucket"] == "2.0% – 3.0%"
    assert (ws / "reports/runs/backtests" / s1["run_id"] / "robustness.json").exists()


@pytest.mark.local_ipc
def test_compare_unlock_and_prereg_http_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from src.web.app import create_app

    ws = _setup_workspace(tmp_path)
    data = _synthetic_alloc_data()
    r1 = runs.run(_weight_spec("方案 1", 0.7), start="2020-01-02", end="2022-04-01", root=ws, data=data)
    r2 = runs.run(_weight_spec("方案 2", 0.3), start="2020-01-02", end="2022-04-01", root=ws, data=data)
    saved = strategies.save(_weight_spec("自建策略", 0.6), root=ws)

    client = TestClient(create_app(root=ws))
    token = client.get("/api/session").json()["token"]
    headers = {"x-csrf-token": token}

    # Backtest registry includes sample badge & cost text
    reg = client.get("/api/backtests").json()
    assert len(reg) == 2 and reg[0]["sample"]["oos_badge"] == "样本内"

    # Compare endpoint
    cmp_resp = client.post("/api/compare", headers=headers,
                           json={"run_ids": [r1["run_id"], r2["run_id"]], "benchmark_id": r2["run_id"]})
    assert cmp_resp.status_code == 200
    body = cmp_resp.json()
    assert len(body["rows"]) == 2 and body["benchmark_id"] == r2["run_id"]

    # Trials endpoint
    tr = client.get("/api/trials").json()
    assert tr["workbench_total"] >= 2

    # Pre-registration draft endpoint
    draft = client.get(f"/api/strategies/{saved['id']}/prereg-draft")
    assert draft.status_code == 200
    assert saved["spec_hash"] in draft.json()["markdown"]
    assert "arXiv:2611.18934" in draft.json()["markdown"]

    # Holdout unlock: missing prereg refused, first unlock succeeds, second refused
    bad = client.post("/api/samples/unlock", headers=headers,
                      json={"spec_hash": saved["spec_hash"], "prereg": "", "strategy": "自建策略"})
    assert bad.status_code == 409
    ok = client.post("/api/samples/unlock", headers=headers,
                     json={"spec_hash": saved["spec_hash"], "prereg": "doc/test_protocol_20261206.md", "strategy": "自建策略"})
    assert ok.status_code == 200
    again = client.post("/api/samples/unlock", headers=headers,
                        json={"spec_hash": saved["spec_hash"], "prereg": "doc/test_protocol_20261206.md", "strategy": "自建策略"})
    assert again.status_code == 409
