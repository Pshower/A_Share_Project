"""Saved strategies are specs like any preset; presets cannot be overwritten or deleted."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.workbench import strategies
from src.workbench.engine.presets import PRESETS

ROOT = Path(__file__).resolve().parents[1]
HAVE_ETF = all((ROOT / "data/online/fund" / ("hist_%s.csv" % code)).exists()
               for code in ("510300", "510500", "513500", "511010"))


def test_a_copied_and_changed_preset_saves_lists_and_deletes(tmp_path):
    spec = copy.deepcopy(PRESETS["cppi_four_legs"])
    spec["name"] = "CPPI 倍数 5"
    spec["overlay"]["multiplier"] = 5.0
    saved = strategies.save(spec, copied_from="cppi_four_legs", root=tmp_path)
    assert saved["id"].startswith("s_") and (tmp_path / "configs/strategies" / (saved["id"] + ".json")).exists()
    rows = {row["id"]: row for row in strategies.listing(tmp_path)}
    assert rows[saved["id"]]["preset"] is False and rows["cppi_four_legs"]["preset"] is True
    assert rows[saved["id"]]["spec_hash"] != rows["cppi_four_legs"]["spec_hash"]
    strategies.delete(saved["id"], tmp_path)
    assert saved["id"] not in {row["id"] for row in strategies.listing(tmp_path)}


def test_presets_cannot_be_overwritten_or_deleted(tmp_path):
    with pytest.raises(ValueError, match="预设"):
        strategies.save(PRESETS["fixed_6040"], identifier="fixed_6040", root=tmp_path)
    with pytest.raises(ValueError, match="预设"):
        strategies.delete("fixed_6040", tmp_path)


def test_the_live_check_reports_the_first_problem_and_recognises_presets():
    assert strategies.check({"name": "x", "kind": "allocation"})["ok"] is False
    good = strategies.check(PRESETS["min_cvar"])
    assert good["ok"] and good["preset"] == "min_cvar"


@pytest.mark.skipif(not HAVE_ETF, reason="ETF caches not present")
def test_todays_cppi_signal_is_a_fresh_book_in_whole_lots():
    signal = strategies.signal("cppi_four_legs", capital=1_000_000)
    assert {row["code"] for row in signal["orders"]} == {"510300", "510500", "513500", "511010"}
    assert all(row["shares"] % 100 == 0 for row in signal["orders"])
    assert sum(signal["weights"].values()) == pytest.approx(1.0)
    assert signal["weights"]["511010"] == pytest.approx(0.4)          # 6 x (1 - 0.9) = 60% risky
    assert signal["cash"] >= 0
