"""On the real local data, the engine reproduces the numbers the documents publish.

Skipped where the caches are absent (CI checks out code only).  Kept light: the full multi-start
sweeps were reproduced once at build time (CPPI 129 starts: median 4.43%, worst -8.24%, 3.9% above
7%; fixed6040 / eqw medians 6.37% / 5.73%; E1 V-window K=30 16.32%; pool equal 17.10%) and are
recorded in doc/workbench_plan_20261128.md section 7; these tests pin a few exact points of them.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.workbench.engine import data as engine_data
from src.workbench.engine import metrics, simulate
from src.workbench.engine.presets import PRESETS
from src.workbench.engine.spec import validate

ROOT = Path(__file__).resolve().parents[1]
HAVE_ETF = all((ROOT / "data/online/fund" / ("hist_%s.csv" % code)).exists()
               for code in ("510300", "510500", "513500", "511010"))
HAVE_PANEL = (ROOT / "data/clean/research_v3/panel_data.parquet").exists()


@pytest.mark.skipif(not HAVE_ETF, reason="ETF caches not present")
def test_the_sealed_backtest_book_is_reproduced_from_2019_01_02():
    """The exported book (reports/account/backtest) ends at 1,582,725.46 since the 2026-11-16 re-export.

    1,687,443 was the pre-correction figure, inflated by a false 2025-04-07 distribution.
    """
    import json
    from tools import plan_backtest as pb
    spec = validate(PRESETS["cppi_four_legs"])
    panel = engine_data.etf_share_panel(spec["universe"]["codes"])
    prices = panel["prices"].loc[:"2026-11-11"]
    ours = simulate.allocation_share(spec, dict(prices=prices, payouts=panel["payouts"]), "2019-01-02")
    theirs = pb.simulate_book(prices, panel["payouts"], "2019-01-02", cadence="daily")
    assert ours["final"] == theirs["final"]
    book = ROOT / "reports/account/backtest/snapshots.jsonl"
    if book.exists():
        last = json.loads(book.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert round(ours["final"], 2) == pytest.approx(last["nav"], abs=0.01)
    assert round(ours["final"]) == 1_582_725


@pytest.mark.skipif(not HAVE_ETF, reason="ETF caches not present")
def test_the_allocation_arms_match_the_tail_study_on_real_legs():
    from tools import equity_bond_tail as ebt
    frame, _, _ = ebt.total_return_legs(include_manual=True, log=lambda *a: None)
    start = ebt.feasible_starts(frame)[0]
    for preset, arm in (("fixed_6040", "fixed6040"), ("min_cvar", "cvar")):
        ours = simulate.allocation_weight(validate(PRESETS[preset]), dict(index=frame), start)
        theirs = ebt.run_arm(arm, frame, start)
        assert metrics.metrics(ours, 1e6, "tail")["cagr"] == pytest.approx(
            ebt.metrics(theirs["series"], theirs["turnover"], theirs["cost"])["cagr"], abs=1e-12)


@pytest.mark.skipif(not HAVE_PANEL, reason="research_v3 panel not present")
def test_the_e1_book_matches_the_topk_engine_on_the_research_panel():
    from tools import e1_topk
    spec = validate(PRESETS["e1_reversal_top30"])
    data = engine_data.selection_panel("research_v3")
    ours = simulate.selection(spec, data, "2019-01-01", "2019-12-31")
    score = simulate.selection_scores(spec, data)
    theirs = e1_topk.backtest(data["panel"], score, data["open"], data["close"], 30, "2019-01-01", "2019-12-31",
                              costs=e1_topk.Costs(), interval=20, buffer=60)
    assert ours["series"].equals(theirs["series"])
