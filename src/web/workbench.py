"""HTTP routes for the full workbench (data display now; features, strategies, comparison next).

Read routes are plain GETs.  The few write routes (start / stop a job, rebuild the catalog) are
POSTs and therefore pass the session CSRF check in ``app.local_security``; what a job may write is
enforced again inside the task (``src.workbench.paths``).
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Query

from src.workbench import bars, catalog
from src.workbench import jobs as job_queue


def router(root):
    api = APIRouter(prefix="/api")

    # ---- 数据展示 ---------------------------------------------------------------------------
    @api.get("/data/instruments")
    def instruments(type: str | None = None, q: str | None = None, has_data: bool | None = None,
                    page: int = 1, size: int = Query(50, le=500)):
        return catalog.search(root, kind=type, q=q, has_data=has_data, page=page, size=size)

    @api.get("/data/instruments/{kind}/{code}")
    def instrument(kind: str, code: str):
        try:
            return catalog.find(root, kind, code)
        except KeyError:
            raise ValueError("unknown instrument %s:%s" % (kind, code)) from None

    @api.get("/data/bars/{kind}/{code}")
    def instrument_bars(kind: str, code: str, basis: str | None = None, source: int | None = None,
                        start: str | None = None, end: str | None = None):
        try:
            return bars.load(root, kind, code, basis=basis, source_index=source, start=start, end=end)
        except KeyError:
            raise ValueError("unknown instrument %s:%s" % (kind, code)) from None

    @api.get("/data/datasets")
    def datasets():
        return catalog.get(root)["datasets"]

    @api.get("/data/health")
    def health():
        from tools import data_health, daily_ops
        try:
            report = data_health.report()
        except Exception as error:                                   # noqa: BLE001
            report = dict(error=str(error)[:300])
        data = catalog.get(root)
        latest = {}
        for row in data["instruments"]:
            if row["has_data"]:
                bucket = latest.setdefault(row["type"], dict(last=None, with_data=0))
                bucket["with_data"] += 1
                if row["last"] and (bucket["last"] is None or row["last"] > bucket["last"]):
                    bucket["last"] = row["last"]
        return dict(health=report, calendar_days_left=daily_ops.calendar_left(),
                    latest=latest, built_at=data["built_at"])

    @api.post("/data/catalog/refresh")
    def refresh_catalog():
        built = catalog.build(root, force=True)
        return dict(counts=built["counts"], built_at=built["built_at"])

    @api.get("/data/presets")
    def presets():
        """Ready-made code lists for the download form."""
        from pathlib import Path
        out = []
        hs300 = Path(root) / "data/stock_list/hs300_20260629.txt"
        if hs300.exists():
            codes = [line.strip()[-6:] for line in hs300.read_text(encoding="utf-8").splitlines() if line.strip()]
            out.append(dict(id="hs300", type="stock", name="沪深300 成分（2026-06-29）", codes=codes))
        rows = catalog.get(root)["instruments"]
        stale_stocks = [
            r["code"] for r in rows
            if r["type"] == "stock" and r["has_data"] and (r.get("last") or "") < "2025-01-01"
            and not str(r["code"]).startswith(("92", "8", "4"))
        ]
        if stale_stocks:
            out.append(dict(id="stocks_stale_2025", type="stock",
                            name="缺 2025 年后数据的 A 股（前 500 只，支持增量）",
                            codes=stale_stocks[:500]))
        missing_etf = [r["code"] for r in rows if r["type"] == "etf" and not r["has_data"]]
        out.append(dict(id="etf_missing", type="etf", name="还没有数据的 ETF", codes=missing_etf[:2000]))
        out.append(dict(id="etf_core", type="etf", name="方案四腿 + 货币/黄金/债券",
                        codes=["510300", "510500", "513500", "511010", "511880", "518880", "511260", "159919"]))
        out.append(dict(id="index_core", type="index", name="主要宽基指数",
                        codes=["000300", "000905", "000852", "000016", "000001", "399001", "399006", "000985"]))
        return out

    # ---- 任务 -------------------------------------------------------------------------------
    @api.get("/jobs")
    def jobs_list():
        return job_queue.queue(root).list()

    @api.post("/jobs")
    def jobs_submit(payload: dict = Body(...)):
        return job_queue.queue(root).submit(payload.get("kind"), payload.get("params") or {},
                                            label=payload.get("label"))

    @api.get("/jobs/{identifier}")
    def jobs_get(identifier: str):
        try:
            return job_queue.queue(root).get(identifier)
        except KeyError:
            raise ValueError("unknown job %s" % identifier) from None

    @api.get("/jobs/{identifier}/log")
    def jobs_log(identifier: str, offset: int = 0):
        return job_queue.queue(root).log(identifier, offset=offset)

    @api.post("/jobs/{identifier}/stop")
    def jobs_stop(identifier: str):
        try:
            return job_queue.queue(root).stop(identifier)
        except KeyError:
            raise ValueError("unknown job %s" % identifier) from None

    # ---- 投资策略 / 策略比较（P2：引擎与预设；页面在 P3/P4） ------------------------------------
    @api.get("/strategies/presets")
    def strategy_presets():
        from src.workbench.engine.presets import PRESETS
        from src.workbench.engine.spec import spec_hash
        return [dict(id=key, spec_hash=spec_hash(spec), **spec) for key, spec in PRESETS.items()]

    @api.get("/samples")
    def sample_windows():
        from src.workbench import samples
        return dict(config=samples.config(root), unlocks=samples.unlocks(root))

    @api.post("/samples/unlock")
    def sample_unlock(payload: dict = Body(...)):
        from src.workbench import samples
        return samples.unlock(
            spec_hash=str(payload.get("spec_hash") or "").strip(),
            prereg=str(payload.get("prereg") or "").strip(),
            strategy=str(payload.get("strategy") or "").strip() or "未命名策略",
            root=root,
        )

    @api.get("/trials")
    def trial_summary():
        from src.workbench import trials
        return trials.summary(root=root)

    @api.get("/backtests")
    def backtests():
        from src.workbench import compare
        return compare.registry_rows(root)

    @api.get("/backtests/{run_id}/nav")
    def backtest_nav(run_id: str):
        from src.workbench.engine import runs
        return runs.nav(run_id, root)

    @api.get("/backtests/{run_id}/robustness")
    def backtest_robustness_get(run_id: str):
        from src.workbench import compare
        item = compare.load_run(run_id, root)
        if item.get("robustness"):
            return dict(ready=True, **item["robustness"])
        return dict(ready=False, run_id=run_id)

    @api.post("/backtests/{run_id}/robustness")
    def backtest_robustness_run(run_id: str, payload: dict = Body(default={})):
        from src.workbench import compare
        result = compare.robustness(run_id, benchmark_id=(payload or {}).get("benchmark_id") or None, root=root)
        return dict(ready=True, **result)

    @api.post("/compare")
    def compare_runs(payload: dict = Body(...)):
        from src.workbench import compare
        return compare.compare(
            run_ids=payload.get("run_ids") or [],
            benchmark_id=payload.get("benchmark_id") or None,
            random_id=payload.get("random_id") or None,
            with_breakeven=bool(payload.get("with_breakeven")),
            root=root,
        )

    @api.get("/strategies")
    def strategies_list():
        from src.workbench import strategies
        return strategies.listing(root)

    @api.post("/strategies/check")
    def strategies_check(payload: dict = Body(...)):
        from src.workbench import strategies
        return strategies.check(payload.get("spec") or {})

    @api.post("/strategies")
    def strategies_save(payload: dict = Body(...)):
        from src.workbench import strategies
        return strategies.save(payload.get("spec") or {}, identifier=payload.get("id"),
                               copied_from=payload.get("copied_from"), root=root)

    @api.post("/strategies/{identifier}/delete")
    def strategies_delete(identifier: str):
        from src.workbench import strategies
        return strategies.delete(identifier, root)

    @api.get("/strategies/{identifier}/signal")
    def strategies_signal(identifier: str, capital: float | None = None):
        from src.workbench import strategies
        try:
            return strategies.signal(identifier, capital=capital, root=root)
        except KeyError:
            raise ValueError("unknown strategy %s" % identifier) from None

    @api.get("/strategies/{identifier}/prereg-draft")
    def strategies_prereg(identifier: str):
        from src.workbench import compare
        try:
            return compare.prereg_draft(identifier, root=root)
        except KeyError:
            raise ValueError("unknown strategy %s" % identifier) from None

    # ---- 特征工程与线性模型（P5） ---------------------------------------------------------------
    @api.get("/features/recipes")
    def feature_recipes():
        from src.workbench import features
        return features.recipe_catalog()

    @api.get("/features/sets")
    def feature_sets_list():
        from src.workbench import features
        return features.listing(root)

    @api.post("/features/sets")
    def feature_sets_save(payload: dict = Body(...)):
        from src.workbench import features
        return features.save_set(payload.get("spec") or payload, identifier=payload.get("id"), root=root)

    @api.post("/features/sets/{set_id}/delete")
    def feature_sets_delete(set_id: str):
        from src.workbench import features
        return features.delete_set(set_id, root)

    @api.post("/features/diagnose")
    def feature_diagnose(payload: dict = Body(...)):
        from src.workbench import features
        return features.diagnose(
            dataset_or_id=str(payload.get("dataset") or "").strip(),
            horizon=int(payload.get("horizon", 20)),
            start=payload.get("start") or None,
            end=payload.get("end") or None,
            feature_names=payload.get("features") or None,
            root=root,
        )

    @api.get("/models")
    def models_list():
        from src.workbench import models
        return models.listing(root)

    @api.get("/models/{model_id}")
    def models_get(model_id: str):
        from src.workbench import models
        try:
            return models.get(model_id, root)
        except KeyError:
            raise ValueError("unknown model %s" % model_id) from None

    @api.post("/models/train")
    def models_train(payload: dict = Body(...)):
        from src.workbench import models
        return models.train_linear(payload, root=root)

    @api.post("/models/{model_id}/delete")
    def models_delete(model_id: str):
        from src.workbench import models
        return models.delete(model_id, root)

    return api
