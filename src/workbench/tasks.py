"""Background tasks the workbench can start, and the subprocess entry point that runs them.

Every task declares its parameters up front (``validate``) so a malformed request is refused by
the API, not discovered half-way through a download.  Every file a task writes goes through
``paths.writable``.  Network access is explicit: a task only fetches because a person pressed the
button that queued it.

    python -B -m src.workbench.tasks --job-dir .workbench/jobs/<id>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT
from src.runtime import events

from . import paths

CODE = re.compile(r"^[0-9]{6}$")
MAX_CODES = 6000
STOCK_BATCH = 100
PACE_SECONDS = 0.5

ETF_DAILY = Path("data") / "online" / "etf_daily"
INDEX_DAILY = Path("data") / "online" / "index_daily"
UNIVERSE = Path("data") / "online" / "universe"


def _codes(params, limit=MAX_CODES):
    codes = params.get("codes")
    if not isinstance(codes, list) or not codes or len(codes) > limit:
        raise ValueError("codes must be a non-empty list of at most %d six-digit codes" % limit)
    if len(set(codes)) != len(codes) or not all(isinstance(c, str) and CODE.match(c) for c in codes):
        raise ValueError("codes must be unique six-digit strings")
    return codes


def _date(value, name):
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a date (YYYY-MM-DD)" % name) from None
    if stamp.date() > pd.Timestamp.now().date():
        raise ValueError("%s is in the future" % name)
    return str(stamp.date())


def _validate_stocks(params):
    _codes(params)
    start, end = _date(params.get("start"), "start"), _date(params.get("end"), "end")
    if start > end:
        raise ValueError("start must not be after end")
    bases = params.get("bases")
    if not isinstance(bases, list) or not bases or not set(bases) <= {"hfq", "unadjusted"} \
            or len(set(bases)) != len(bases):
        raise ValueError("bases must be a non-empty subset of ['hfq', 'unadjusted']")


def _validate_stocks_incremental(params):
    _codes(params)
    if params.get("end"):
        _date(params["end"], "end")
    bases = params.get("bases")
    if not isinstance(bases, list) or not bases or not set(bases) <= {"hfq", "unadjusted"} \
            or len(set(bases)) != len(bases):
        raise ValueError("bases must be a non-empty subset of ['hfq', 'unadjusted']")


def _validate_codes_only(params):
    _codes(params, limit=2000)


def _validate_backtest(params):
    from .engine.presets import PRESETS
    from .engine.spec import validate as validate_spec
    if bool(params.get("preset")) == bool(params.get("spec")):
        raise ValueError("give exactly one of preset or spec")
    if params.get("preset") and params["preset"] not in PRESETS:
        raise ValueError("unknown preset %r" % params["preset"])
    if params.get("spec"):
        validate_spec(params["spec"])
    for key in ("start", "end"):
        if params.get(key):
            _date(params[key], key)


def _validate_robustness(params):
    run_id = params.get("run_id")
    if not (isinstance(run_id, str) and run_id.startswith("r_") and run_id[2:].isalnum()):
        raise ValueError("run_id must be a valid backtest id")
    bench = params.get("benchmark_id")
    if bench is not None and not (isinstance(bench, str) and bench.startswith("r_") and bench[2:].isalnum()):
        raise ValueError("benchmark_id must be a valid backtest id")


def _validate_build_features(params):
    set_id = params.get("set_id")
    if not (isinstance(set_id, str) and set_id.startswith("f_") and len(set_id) == 12):
        raise ValueError("set_id must be a valid feature-set id (f_...)")


def _validate_train_linear(params):
    from . import models
    models.validate_train_params(params)


def _validate_nothing(params):
    if params not in ({}, None):
        raise ValueError("this task takes no parameters")


TASKS = {
    "download_stocks": dict(label="下载 A 股日线", validate=_validate_stocks),
    "update_stocks_incremental": dict(label="增量更新 A 股到今天", validate=_validate_stocks_incremental),
    "download_etfs": dict(label="下载 ETF 日线", validate=_validate_codes_only),
    "download_indices": dict(label="下载指数日线", validate=_validate_codes_only),
    "refresh_universe": dict(label="刷新标的列表（A 股与 ETF）", validate=_validate_nothing),
    "refresh_catalog": dict(label="重建标的目录", validate=_validate_nothing),
    "selftest": dict(label="任务队列自检", validate=_validate_nothing),
    "backtest": dict(label="回测", validate=_validate_backtest),
    "robustness": dict(label="稳健性检验", validate=_validate_robustness),
    "build_features": dict(label="生成特征集面板", validate=_validate_build_features),
    "train_linear": dict(label="训练滚动线性模型", validate=_validate_train_linear),
}


def validate(kind, params):
    if kind not in TASKS:
        raise ValueError("unknown task %r; choose one of %s" % (kind, ", ".join(sorted(TASKS))))
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    TASKS[kind]["validate"](params)


def label(kind, params):
    text = TASKS[kind]["label"]
    if kind == "backtest":
        from .engine.presets import PRESETS
        name = PRESETS[params["preset"]]["name"] if params.get("preset") else params["spec"].get("name")
        return "回测：%s%s" % (name, "（多起点）" if params.get("sweep") else "")
    codes = (params or {}).get("codes")
    if codes:
        text += "（%d 个：%s%s）" % (len(codes), "、".join(codes[:3]), "…" if len(codes) > 3 else "")
    return text


# ---- task bodies -------------------------------------------------------------------------------
def say(text):
    print(text, flush=True)


def run_download_stocks(params, root):
    from src.data import online
    codes, bases = params["codes"], params["bases"]
    start, end = params["start"], params["end"]
    saved = failed = 0
    snapshots = []
    batches = [codes[i:i + STOCK_BATCH] for i in range(0, len(codes), STOCK_BATCH)]
    for number, batch in enumerate(batches, start=1):
        events.check_cancel()
        say("批次 %d/%d：%d 只（%s → %s，%s）" % (number, len(batches), len(batch), start, end, "+".join(bases)))
        events.emit("progress", done=(number - 1) * STOCK_BATCH, total=len(codes), batch=number)
        try:
            result = online.download_history(batch, start, end, bases, allow_network=True, root=root,
                                             source="sina")
        except events.Cancelled:
            raise
        except Exception as error:                                    # noqa: BLE001
            say("  批次失败：%s" % error)
            failed += len(batch) * len(bases)
            continue
        ready = sum(entry["status"] == "ready" for entry in result["entries"])
        saved += ready
        failed += len(result["entries"]) - ready
        snapshots.append(result["id"])
        say("  快照 %s：成功 %d，失败 %d" % (result["id"], ready, len(result["entries"]) - ready))
        for error in result.get("errors", [])[:5]:
            say("    %s %s：%s" % (error["code"], error["basis"], str(error.get("error"))[:120]))
    events.emit("progress", done=len(codes), total=len(codes))
    _rebuild_catalog(root)
    return dict(saved=saved, failed=failed, snapshots=snapshots)


def plan_incremental_groups(codes, end, root=ROOT, fallback_start="2017-01-01"):
    """Group stock codes by their next missing date (last + 1 day), skipping already-current ones."""
    from . import catalog
    end_ts = pd.Timestamp(end)
    by_code = {
        row["code"]: row.get("last")
        for row in catalog.get(root)["instruments"]
        if row["type"] == "stock"
    }
    groups: dict[str, list[str]] = {}
    skipped = 0
    for code in codes:
        last = by_code.get(code)
        if last:
            next_day = pd.Timestamp(last) + pd.Timedelta(days=1)
            if next_day > end_ts:
                skipped += 1
                continue
            start_str = str(next_day.date())
        else:
            start_str = fallback_start
        groups.setdefault(start_str, []).append(code)
    return dict(sorted(groups.items())), skipped


def run_update_stocks_incremental(params, root):
    from src.data import online
    codes, bases = params["codes"], params["bases"]
    end = params.get("end") or str(pd.Timestamp.now().date())
    groups, skipped = plan_incremental_groups(codes, end, root=root)
    say("增量更新 %d 只 A 股至 %s：跳过已最新 %d 只，分 %d 个起点组" % (len(codes), end, skipped, len(groups)))
    if not groups:
        events.emit("progress", done=len(codes), total=len(codes))
        return dict(saved=0, failed=0, skipped=skipped, snapshots=[])
    saved = failed = done = skipped
    snapshots = []
    for start_str, group_codes in groups.items():
        batches = [group_codes[i:i + STOCK_BATCH] for i in range(0, len(group_codes), STOCK_BATCH)]
        for batch in batches:
            events.check_cancel()
            say("增量段 %s → %s：%d 只（%s）" % (start_str, end, len(batch), "+".join(bases)))
            events.emit("progress", done=done, total=len(codes))
            try:
                result = online.download_history(batch, start_str, end, bases, allow_network=True, root=root,
                                                 source="sina")
            except events.Cancelled:
                raise
            except Exception as error:                                # noqa: BLE001
                say("  批次失败：%s" % error)
                failed += len(batch) * len(bases)
                done += len(batch)
                continue
            ready = sum(entry["status"] == "ready" for entry in result["entries"])
            saved += ready
            failed += len(result["entries"]) - ready
            snapshots.append(result["id"])
            done += len(batch)
            say("  快照 %s：成功 %d，失败 %d" % (result["id"], ready, len(result["entries"]) - ready))
    events.emit("progress", done=len(codes), total=len(codes))
    _rebuild_catalog(root)
    return dict(saved=saved, failed=failed, skipped=skipped, snapshots=snapshots)


def _fetch_etf(code):
    import akshare as ak
    prefix = "sh" if code.startswith("5") else "sz"
    frame = ak.fund_etf_hist_sina(symbol=prefix + code)
    if frame is None or frame.empty:
        raise ValueError("no ETF history returned")
    frame = frame.rename(columns=str.lower)
    keep = [column for column in ("date", "open", "high", "low", "close", "volume") if column in frame]
    frame = frame[keep].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    return frame.sort_values("date")


def _fetch_index(code, root):
    from src.data.sina import Sina
    frame = Sina(root).index_history(code, None, None)
    frame = frame.rename(columns=str.lower)
    keep = [column for column in ("date", "open", "high", "low", "close", "volume") if column in frame]
    frame = frame[keep].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    return frame.sort_values("date")


def _download_each(codes, fetch, target_dir, root, what):
    saved, failures = [], []
    streak = 0
    for number, code in enumerate(codes, start=1):
        events.check_cancel()
        events.emit("progress", done=number - 1, total=len(codes), code=code)
        try:
            frame = fetch(code)
            paths.write_atomic(Path(target_dir) / ("%s.csv" % code), frame.to_csv(index=False), root)
            saved.append(code)
            streak = 0
            say("%s %s：%d 行，%s → %s" % (what, code, len(frame), frame["date"].iloc[0], frame["date"].iloc[-1]))
        except events.Cancelled:
            raise
        except Exception as error:                                    # noqa: BLE001
            failures.append(dict(code=code, error=str(error)[:200]))
            streak += 1
            say("%s %s 失败：%s" % (what, code, str(error)[:200]))
            # Some listed codes simply have no history at the source (LOF-style 158xxx, delisted
            # funds); a long unbroken run of failures is what says the source itself is down.
            if streak >= 25:
                say("连续 25 个失败，停止（数据源可能不可用）；已完成的部分已保存")
                break
        time.sleep(PACE_SECONDS)
    events.emit("progress", done=len(codes), total=len(codes))
    _rebuild_catalog(root)
    return dict(saved=len(saved), failed=len(failures), failures=failures[:20])


def run_download_etfs(params, root):
    return _download_each(params["codes"], _fetch_etf, ETF_DAILY, root, "ETF")


def run_download_indices(params, root):
    return _download_each(params["codes"], lambda code: _fetch_index(code, root), INDEX_DAILY, root, "指数")


def run_refresh_universe(params, root):
    import akshare as ak
    stocks = ak.stock_info_a_code_name()
    stocks = stocks.rename(columns={"code": "code", "name": "name"})[["code", "name"]]
    stocks["code"] = stocks["code"].astype(str).str.zfill(6)
    paths.write_atomic(UNIVERSE / "stocks.csv", stocks.to_csv(index=False), root)
    say("A 股：%d 只" % len(stocks))
    etfs = ak.fund_etf_category_sina(symbol="ETF基金")
    etfs = etfs.rename(columns={"代码": "code", "名称": "name"})[["code", "name"]]
    etfs["code"] = etfs["code"].astype(str).str[-6:]
    paths.write_atomic(UNIVERSE / "etfs.csv", etfs.to_csv(index=False), root)
    say("ETF：%d 只" % len(etfs))
    _rebuild_catalog(root)
    return dict(stocks=len(stocks), etfs=len(etfs))


def run_refresh_catalog(params, root):
    summary = _rebuild_catalog(root)
    return summary


def run_backtest(params, root):
    from .engine import runs
    from .engine.presets import PRESETS
    spec = PRESETS[params["preset"]] if params.get("preset") else params["spec"]
    say("回测 %s：%s → %s%s" % (spec["name"], params.get("start") or "默认起点", params.get("end") or "数据末尾",
                              "，月度多起点" if params.get("sweep") else ""))
    events.emit("progress", done=0, total=1)
    summary = runs.run(spec, start=params.get("start"), end=params.get("end"), sweep=bool(params.get("sweep")),
                       root=root)
    events.emit("progress", done=1, total=1)
    m = summary["metrics"]
    say("区间 %s → %s，样本窗 %s%s" % (summary["start"], summary["end"], "、".join(summary["windows"]),
                                 "；" + summary["note"] if summary.get("note") else ""))
    say("年化 %.2f%%，最大回撤 %.2f%%，Sharpe %s" % (100 * (m["cagr"] or 0), 100 * m["max_drawdown"],
                                                "%.2f" % m["sharpe"] if m["sharpe"] is not None else "—"))
    if summary.get("sweep"):
        s = summary["sweep"]["summary"]
        say("多起点 %d 个：年化中位 %.2f%%，最差回撤 %.2f%%" % (s["runs"], 100 * s["cagr_median"], 100 * s["drawdown_worst"]))
    return dict(run_id=summary["run_id"])


def run_robustness(params, root):
    from . import compare
    run_id = params["run_id"]
    say("稳健性检验 %s…" % run_id)
    events.emit("progress", done=0, total=1)
    result = compare.robustness(run_id, benchmark_id=params.get("benchmark_id"), root=root)
    events.emit("progress", done=1, total=1)
    say("完成：成本敏感性 %d 档，起点平移 %d 档" % (len(result["cost_sensitivity"]), len(result["start_shift"])))
    return dict(run_id=run_id, benchmark_id=result.get("benchmark_id"))


def run_build_features(params, root):
    from . import features
    set_id = params["set_id"]
    say("生成特征集 %s…" % set_id)

    def _prog(done, total, detail):
        events.check_cancel()
        events.emit("progress", done=done, total=total, detail=detail)

    info = features.build_set(set_id, root=root, progress=_prog, force=bool(params.get("force")))
    say("完成：%s（%d 只 × %d 特征，覆盖率 %.1f%%）" % (
        info["dataset"], info["n_codes"], info["n_features"], 100 * (info.get("coverage") or 0)
    ))
    return info


def run_train_linear(params, root):
    from . import models
    say("训练滚动线性模型：%s…" % params.get("name"))

    def _prog(done, total, detail):
        events.check_cancel()
        events.emit("progress", done=done, total=total, detail=detail)

    meta = models.train_linear(params, root=root, progress=_prog)
    say("完成：%s（OOS IC %s，NW t %s，%d 期滚动）" % (
        meta["id"],
        "%.4f" % meta["oos_ic_mean"] if meta["oos_ic_mean"] is not None else "—",
        "%.2f" % meta["oos_ic_nw_t"] if meta["oos_ic_nw_t"] is not None else "—",
        len(meta["periods"]),
    ))
    return dict(model_id=meta["id"], oos_ic_mean=meta["oos_ic_mean"], oos_ic_nw_t=meta["oos_ic_nw_t"])


def run_selftest(params, root):
    """Proves the queue end to end without touching the network or the data."""
    events.emit("progress", done=0, total=1)
    say("自检：子进程启动正常，根目录 %s" % root)
    events.check_cancel()
    events.emit("progress", done=1, total=1)
    return dict(ok=True)


def _rebuild_catalog(root):
    from . import catalog
    say("重建标的目录…")
    built = catalog.build(root, force=True)
    say("目录：%s" % json.dumps(built["counts"], ensure_ascii=False))
    return dict(counts=built["counts"])


RUNNERS = {
    "download_stocks": run_download_stocks,
    "update_stocks_incremental": run_update_stocks_incremental,
    "download_etfs": run_download_etfs,
    "download_indices": run_download_indices,
    "refresh_universe": run_refresh_universe,
    "refresh_catalog": run_refresh_catalog,
    "selftest": run_selftest,
    "backtest": run_backtest,
    "robustness": run_robustness,
    "build_features": run_build_features,
    "train_linear": run_train_linear,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    directory = paths.writable(args.job_dir, root)
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    events.configure(directory)
    say("任务 %s：%s" % (job["id"], job["label"]))
    try:
        validate(job["kind"], job["params"])
        result = RUNNERS[job["kind"]](job["params"], root)
        paths.write_atomic(directory / "result.json", json.dumps(result, ensure_ascii=False, default=str), root)
        say("完成：%s" % json.dumps(result, ensure_ascii=False, default=str)[:500])
        return 0
    except events.Cancelled as stop:
        paths.write_atomic(directory / "result.json", json.dumps(dict(stopped=str(stop)), ensure_ascii=False), root)
        say("已停止：%s" % stop)
        return 3
    except Exception as error:                                        # noqa: BLE001
        traceback.print_exc()
        paths.write_atomic(directory / "result.json",
                           json.dumps(dict(error="%s: %s" % (type(error).__name__, error)), ensure_ascii=False), root)
        return 1


if __name__ == "__main__":
    sys.exit(main())
