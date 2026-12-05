"""The workbench may write data and results, never the books; its catalog and queue must be honest."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from src.workbench import bars, catalog, jobs, paths, tasks

ROOT = Path(__file__).resolve().parents[1]


# ---- write boundary ---------------------------------------------------------------------------
@pytest.mark.parametrize("target", ["data/online/etf_daily/510300.csv", "configs/features/a.json",
                                    "reports/runs/backtests/x/run.json", ".workbench/jobs/j_1/job.json"])
def test_the_workbench_may_write_its_own_outputs(tmp_path, target):
    assert paths.writable(target, tmp_path) == (tmp_path / target).resolve()


@pytest.mark.parametrize("target", ["reports/account/live/trades.jsonl", "reports/shadow/e1_shadow.jsonl",
                                    "tools/daily_ops.py", "reports/runs/daily_ops/x.json", "../outside.txt"])
def test_the_workbench_never_writes_books_code_or_outside(tmp_path, target):
    with pytest.raises(PermissionError):
        paths.writable(target, tmp_path)


# ---- task validation --------------------------------------------------------------------------
@pytest.mark.parametrize("kind,params,message", [
    ("nope", {}, "unknown task"),
    ("download_stocks", {"codes": ["000001"], "start": "2020-01-01", "end": "2019-01-01",
                         "bases": ["hfq"]}, "start must not be after end"),
    ("download_stocks", {"codes": ["000001"], "start": "2020-01-01", "end": "2020-02-01",
                         "bases": ["qfq"]}, "bases"),
    ("download_stocks", {"codes": ["1"], "start": "2020-01-01", "end": "2020-02-01",
                         "bases": ["hfq"]}, "six-digit"),
    ("download_etfs", {"codes": ["510300", "510300"]}, "unique"),
    ("download_indices", {"codes": []}, "non-empty"),
    ("refresh_catalog", {"x": 1}, "no parameters"),
])
def test_bad_task_requests_are_refused_before_anything_runs(kind, params, message):
    with pytest.raises(ValueError, match=message):
        tasks.validate(kind, params)


def test_a_future_end_date_is_refused():
    with pytest.raises(ValueError, match="future"):
        tasks.validate("download_stocks", {"codes": ["000001"], "start": "2020-01-01",
                                           "end": "2999-01-01", "bases": ["hfq"]})


# ---- job queue --------------------------------------------------------------------------------
def test_a_queued_job_runs_in_a_subprocess_and_records_its_result(tmp_path):
    queue = jobs.JobQueue(tmp_path, python=sys.executable, autostart=False)
    record = queue.submit("selftest", {})
    assert record["status"] == "queued" and queue.list()[0]["id"] == record["id"]
    finished = queue.run_one(record)
    assert finished["status"] == "done", queue.log(record["id"])["text"]
    assert finished["result"] == {"ok": True}
    assert "自检" in queue.log(record["id"])["text"]
    assert queue.get(record["id"])["progress"]["done"] == 1


def test_stopping_a_queued_job_means_it_never_starts(tmp_path):
    queue = jobs.JobQueue(tmp_path, python=sys.executable, autostart=False)
    record = queue.submit("selftest", {})
    assert queue.stop(record["id"])["status"] == "stopped"
    assert queue._next() is None


def test_a_job_left_running_by_a_dead_server_is_marked_interrupted(tmp_path):
    queue = jobs.JobQueue(tmp_path, python=sys.executable, autostart=False)
    record = queue.submit("selftest", {})
    record["status"] = "running"
    queue._write(record)
    again = jobs.JobQueue(tmp_path, python=sys.executable, autostart=False)
    assert again.get(record["id"])["status"] == "interrupted"


def test_job_ids_cannot_walk_out_of_the_jobs_directory(tmp_path):
    queue = jobs.JobQueue(tmp_path, python=sys.executable, autostart=False)
    with pytest.raises(ValueError):
        queue.get("../../reports")


# ---- catalog and bars on a miniature repository ------------------------------------------------
@pytest.fixture
def mini(tmp_path):
    online = tmp_path / "data" / "online"
    (online / "index_long").mkdir(parents=True)
    pd.DataFrame(dict(date=["2024-01-02", "2024-01-03"], open=[1, 2], high=[2, 3], low=[1, 2],
                      close=[2, 3], volume=[10, 20])).to_csv(online / "index_long" / "000300.csv", index=False)
    (online / "yields").mkdir()
    pd.DataFrame(dict(date=["2024-01-02", "2024-01-03"], value=[100.0, 100.5])).to_csv(
        online / "yields" / "cbond_gov10.csv", index=False)
    pd.DataFrame({"日期": ["2024-01-02", "2024-01-03"], "中国国债收益率10年": [2.5, None]}).to_csv(
        online / "yields" / "china_treasury.csv", index=False)
    (online / "fund").mkdir()
    pd.DataFrame(dict(date=["2024-01-02"], close=[3.5])).to_csv(online / "fund" / "hist_510300.csv", index=False)
    pd.DataFrame({"代码": ["510300", "159206"], "名称": ["沪深300ETF", "卫星ETF"]}).to_csv(
        online / "fund" / "etf_spot.csv", index=False)
    (tmp_path / "data" / "stock_list").mkdir(parents=True)
    pd.DataFrame(dict(code=["000001", "600000"], name=["平安银行", "浦发银行"])).to_csv(
        tmp_path / "data" / "stock_list" / "stock_names.csv", index=False)
    (tmp_path / "data" / "raw").mkdir()
    pd.DataFrame({"日期": ["2024-01-02", "2024-01-03"], "开盘": [9, 10], "收盘": [10, 11], "最高": [10, 11],
                  "最低": [9, 10], "成交量": [100, 200]}).to_csv(
        tmp_path / "data" / "raw" / "000001_data_2017_2024.csv", index=False)
    snapshot = online / "history" / "h_0123456789abcdef"
    (snapshot / "hfq").mkdir(parents=True)
    pd.DataFrame(dict(date=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), code="000001",
                      open=[90.0, 100, 110], close=[100.0, 110, 120], high=[100.0, 110, 120],
                      low=[90.0, 100, 110], volume=[1.0, 2, 3])).to_parquet(snapshot / "hfq" / "000001.parquet")
    (snapshot / "manifest.json").write_text(json.dumps(dict(
        id="h_0123456789abcdef", created_at="2026-01-01", entries=[dict(
            code="000001", basis="hfq", status="ready", rows=3, first_date="2024-01-02",
            last_date="2024-01-04")])), encoding="utf-8")
    return tmp_path


def test_the_catalog_lists_every_instrument_with_or_without_data(mini):
    built = catalog.build(mini, force=True)
    assert built["counts"]["stock"] == dict(total=2, with_data=1)
    assert built["counts"]["etf"] == dict(total=2, with_data=1)
    assert built["counts"]["index"]["with_data"] == 1
    assert built["counts"]["bond"]["with_data"] == 1 and built["counts"]["rate"]["with_data"] == 1
    stock = catalog.find(mini, "stock", "000001")
    assert stock["bases"] == ["hfq", "unadjusted"] and stock["last"] == "2024-01-04"
    assert catalog.find(mini, "stock", "600000")["has_data"] is False
    assert catalog.search(mini, kind="etf", q="卫星")["rows"][0]["has_data"] is False


def test_bars_follow_the_requested_basis_and_say_which_file_they_read(mini):
    catalog.build(mini, force=True)
    plain = bars.load(mini, "stock", "000001", basis="unadjusted")
    assert plain["source"]["kind"] == "raw" and plain["close"] == [10.0, 11.0] and plain["ohlc"]
    adjusted = bars.load(mini, "stock", "000001", basis="hfq")
    assert adjusted["source"]["kind"] == "snapshot" and adjusted["close"][-1] == 120.0
    curve = bars.load(mini, "rate", "CN10Y")
    assert curve["ohlc"] is False and curve["close"] == [2.5]
    bond = bars.load(mini, "bond", "cbond_gov10")
    assert bond["dates"] == ["2024-01-02", "2024-01-03"]


def test_an_instrument_without_data_says_how_to_get_it(mini):
    catalog.build(mini, force=True)
    with pytest.raises(ValueError, match="数据下载"):
        bars.load(mini, "etf", "159206")


def test_the_catalog_cache_is_reused_until_a_source_changes(mini):
    first = catalog.build(mini, force=True)
    assert catalog.build(mini)["built_at"] == first["built_at"]
    time.sleep(1.1)
    (mini / "data" / "online" / "index_long" / "000905.csv").write_text(
        "date,open,high,low,close,volume\n2024-01-02,1,1,1,1,1\n", encoding="utf-8")
    assert catalog.build(mini)["counts"]["index"]["total"] == 2


# ---- HTTP -------------------------------------------------------------------------------------
@pytest.mark.local_ipc
def test_starting_a_job_needs_the_session_token(mini):
    from fastapi.testclient import TestClient
    from src.web.app import create_app
    client = TestClient(create_app(mini))
    catalog.build(mini, force=True)
    assert client.get("/api/data/instruments?type=stock").json()["total"] == 2
    refused = client.post("/api/jobs", json=dict(kind="selftest", params={}))
    assert refused.status_code == 403
    token = client.get("/api/session").json()["token"]
    bad = client.post("/api/jobs", json=dict(kind="download_etfs", params={"codes": []}),
                      headers={"x-csrf-token": token})
    assert bad.status_code == 409


def test_bars_quality_detects_missing_sessions_and_split_suspects(mini):
    (mini / "data/online/calendar").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(trade_date=["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])).to_csv(
        mini / "data/online/calendar/trade_dates.csv", index=False)
    # Write a 1:2 split on 2024-01-05 and skip 2024-01-04
    pd.DataFrame(dict(date=["2024-01-02", "2024-01-03", "2024-01-05"], close=[4.0, 4.0, 2.0])).to_csv(
        mini / "data/online/fund/hist_510300.csv", index=False)
    catalog.build(mini, force=True)
    loaded = bars.load(mini, "etf", "510300")
    q = loaded["quality"]
    assert q["checked_calendar"] is True
    assert q["missing_sessions"] == 1 and q["missing_sample"] == ["2024-01-04"]
    assert len(q["split_suspects"]) == 1 and q["split_suspects"][0]["date"] == "2024-01-05"


def test_incremental_stock_update_groups_from_last_plus_one(mini):
    catalog.build(mini, force=True)
    # 000001 ends 2024-01-04; 600000 has no data yet
    groups, skipped = tasks.plan_incremental_groups(["000001", "600000"], end="2024-01-10", root=mini)
    assert skipped == 0
    assert groups["2024-01-05"] == ["000001"]
    assert groups["2017-01-01"] == ["600000"]
    # Already up-to-date code is skipped
    groups2, skipped2 = tasks.plan_incremental_groups(["000001"], end="2024-01-04", root=mini)
    assert skipped2 == 1 and groups2 == {}
