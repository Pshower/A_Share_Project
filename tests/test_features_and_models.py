"""Tests for P5: causal feature library, lookahead rejection, PIT alignment, diagnostics & Ridge models."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.workbench import compare, features, models, paths, strategies
from src.workbench.engine import runs, spec

ROOT = Path(__file__).resolve().parents[1]
HAVE_RV3 = (ROOT / "data/clean/research_v3/panel_data.parquet").exists()


def _setup_ws(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs/samples.json", tmp_path / "configs/samples.json")
    return tmp_path


def _write_synthetic_raw(ws: Path, n_stocks=24, n_days=680, start="2021-01-04"):
    """Write synthetic HFQ CSVs under data/raw/ with a strong known reversal + momentum signal."""
    raw_dir = ws / "data/raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start, periods=n_days)
    rng = np.random.default_rng(123)
    codes = [f"{600000 + i:06d}" for i in range(n_stocks)]
    for i, code in enumerate(codes):
        # Mean-reverting log-price process around gentle drift => negative 5-day return predicts bounce
        shock = rng.normal(0.0, 0.02, size=n_days)
        rets = np.zeros(n_days)
        for t in range(1, n_days):
            rets[t] = 0.0005 - 0.35 * rets[t - 1] + shock[t]
        close = 10.0 * np.cumprod(1.0 + rets)
        open_ = np.r_[close[0], close[:-1] * (1.0 + rng.normal(0.0, 0.002, size=n_days - 1))]
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        vol = rng.uniform(1e5, 5e5, size=n_days)
        df = pd.DataFrame({
            "日期": dates.strftime("%Y-%m-%d"),
            "开盘": open_,
            "收盘": close,
            "最高": high,
            "最低": low,
            "成交量": vol,
            "成交额": close * vol,
            "换手率": rng.uniform(0.5, 5.0, size=n_days),
        })
        df.to_csv(raw_dir / f"{code}_data_2021_2024_hfq.csv", index=False)
    return codes, dates


def test_recipe_validation_refuses_unknown_or_expression_definitions():
    with pytest.raises(ValueError, match="不允许"):
        features.validate_spec(dict(
            name="bad_expr", pool="research_298",
            recipes=[dict(name="leak", kind="momentum", window=5, expr="close.shift(-1)")],
        ))
    with pytest.raises(ValueError, match="未知"):
        features.validate_spec(dict(
            name="bad_kind", pool="research_298",
            recipes=[dict(name="future_ret", kind="future_return", window=5)],
        ))
    with pytest.raises(ValueError, match="窗口"):
        features.validate_spec(dict(
            name="bad_win", pool="research_298",
            recipes=[dict(name="mom_neg", kind="momentum", window=-5)],
        ))


def test_causality_check_passes_all_recipes_and_rejects_lookahead():
    dates = pd.bdate_range("2022-01-04", periods=80)
    rng = np.random.default_rng(1)
    close = pd.Series(10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, 80)), index=dates)
    frame = pd.DataFrame(dict(
        open=close * 0.999, high=close * 1.01, low=close * 0.99, close=close,
        volume=rng.uniform(1e4, 1e5, 80), amount=close * 5e4, turnover=rng.uniform(1, 3, 80),
    ), index=dates)

    # Every time-series recipe must be truncation-invariant
    ts_recipes = [
        dict(name=r["kind"], kind=r["kind"], window=r["default_window"], transform="none")
        for r in features.RECIPES if r["kind"] not in ("margin_growth", "gdhs_change")
    ]
    features.check_causality(lambda df: features.compute_single_stock_features(df, ts_recipes), frame)

    # A deliberately lookahead feature MUST be rejected
    def leaky_feature(df):
        return pd.DataFrame({"future": df["close"].shift(-1) / df["close"] - 1.0}, index=df.index)

    with pytest.raises(ValueError, match="前视偏差"):
        features.check_causality(leaky_feature, frame)


def test_pit_alt_data_alignment_prevents_lookahead(tmp_path):
    ws = _setup_ws(tmp_path)
    dates = pd.bdate_range("2024-03-01", periods=15)
    # Margin: balance on day t must NOT appear in day t's feature (1-session lag)
    (ws / "data/online/margin").mkdir(parents=True)
    m_df = pd.DataFrame(dict(
        code=["000001"] * len(dates),
        date=dates,
        balance=[100.0 + i * 10.0 for i in range(len(dates))],
    ))
    m_df.to_parquet(ws / "data/online/margin/margin.parquet")
    g1 = features._load_pit_margin(["000001"], dates, window=5, root=ws)

    # Perturb the LAST day's margin balance and verify the LAST day's feature is unchanged
    m_df2 = m_df.copy()
    m_df2.loc[m_df2.index[-1], "balance"] = 999999.0
    m_df2.to_parquet(ws / "data/online/margin/margin.parquet")
    g2 = features._load_pit_margin(["000001"], dates, window=5, root=ws)
    assert np.allclose(g1.to_numpy(), g2.to_numpy(), equal_nan=True)

    # GDHS: announced 2024-03-11 (cutoff 2024-02-29) must be NaN before 2024-03-11
    (ws / "data/online/gdhs").mkdir(parents=True)
    pd.DataFrame(dict(
        code=["000001"],
        announced=[pd.Timestamp("2024-03-11")],
        change_pct=[-5.5],
        cutoff=["2024-02-29"],
    )).to_parquet(ws / "data/online/gdhs/gdhs.parquet")
    gd = features._load_pit_gdhs(["000001"], dates, root=ws)
    assert pd.isna(gd.loc[pd.Timestamp("2024-03-08"), "000001"])
    assert gd.loc[pd.Timestamp("2024-03-11"), "000001"] == pytest.approx(-5.5)


def test_feature_set_build_diagnose_linear_model_and_unified_backtest(tmp_path):
    ws = _setup_ws(tmp_path)
    codes, _ = _write_synthetic_raw(ws, n_stocks=24, n_days=680, start="2021-01-04")

    # 1. Save & build custom feature set
    saved = features.save_set(dict(
        name="合成反转集",
        pool="custom",
        codes=codes,
        start="2021-02-01",
        end="2023-08-31",
        basis="hfq",
        recipes=[
            dict(name="ret1", kind="return_1d", window=1, transform="cs_rank"),
            dict(name="mom5", kind="momentum", window=5, transform="cs_rank"),
            dict(name="vol20", kind="log_volatility", window=20, transform="cs_zscore"),
        ],
    ), root=ws)
    built = features.build_set(saved["id"], root=ws)
    assert built["n_codes"] == 24 and built["n_features"] == 3 and built["coverage"] > 0.9

    # 2. Diagnose feature set (auto-logs trial, computes rank IC + 10 deciles + correlation)
    diag = features.diagnose(saved["id"], horizon=1, start="2021-03-01", end="2023-08-31", root=ws)
    assert diag["windows"] == ["dev"]
    assert diag["workbench_trials"] >= 1
    by_feat = {f["feature"]: f for f in diag["features"]}
    # Because synthetic process has AR(1) = -0.35, 1-day return should have strong negative rank IC
    assert by_feat["ret1"]["ic_mean"] < -0.05
    assert len(by_feat["ret1"]["deciles"]) == 10
    assert len(diag["correlation"]["matrix"]) == 3

    # 3. Train walk-forward Ridge linear model (strict gap = h + 2)
    model = models.train_linear(dict(
        name="合成反转 Ridge",
        dataset=saved["id"],
        horizon=1,
        train_years=1,
        retrain_months=6,
        alpha=1.0,
    ), root=ws)
    assert model["id"].startswith("m_")
    assert model["gap_sessions"] == 3
    assert len(model["periods"]) >= 2
    for p in model["periods"]:
        assert p["train_end"] < p["test_start"]
    # Model should learn negative coefficient on ret1 and achieve positive OOS IC
    assert model["mean_weights"]["ret1"] < 0
    assert model["oos_ic_mean"] > 0.05
    assert paths.writable(f"reports/runs/models/{model['id']}/model.json", ws).exists()

    # 4. Run linear model strategy through unified backtest engine & compare with pool_equal + random
    trading = dict(fidelity="share", execution="next_open", lot=100,
                   commission=0.0003, min_commission=5.0, sell_tax=0.0005, slippage=0.0005)
    lin_spec = dict(
        name="线性反转策略",
        kind="selection",
        convention="topk",
        universe=dict(dataset=model["dataset"]),
        signal=dict(type="linear", model_id=model["id"]),
        portfolio=dict(top_k=6, buffer=12),
        rebalance=dict(every_sessions=5),
        trading=trading,
        capital=1_000_000.0,
    )
    assert spec.validate(lin_spec)["signal"]["model_id"] == model["id"]
    r_lin = runs.run(lin_spec, root=ws)
    r_pool = runs.run(dict(lin_spec, name="同池等权", signal=dict(type="pool_equal"), rebalance=dict(daily=True)),
                      start=r_lin["start"], end=r_lin["end"], root=ws)
    r_rnd = runs.run(dict(lin_spec, name="随机对照", signal=dict(type="random", seed=0)),
                     start=r_lin["start"], end=r_lin["end"], root=ws)

    cmp_res = compare.compare([r_lin["run_id"], r_pool["run_id"], r_rnd["run_id"]],
                              benchmark_id=r_pool["run_id"], root=ws)
    row_lin = next(r for r in cmp_res["rows"] if r["run_id"] == r_lin["run_id"])
    assert row_lin["excess"] is not None

    # Today's signal works for a linear strategy too
    saved_strat = strategies.save(lin_spec, root=ws)
    sig = strategies.signal(saved_strat["id"], root=ws)
    assert len(sig["names"]) == 6


@pytest.mark.skipif(not HAVE_RV3, reason="research_v3 panel not present")
def test_research_v3_reproduces_historical_price_feature_ic():
    """Matches doc/archive/price_feature_ic_20261106.md: negative direction & 0/20 sig at 60d."""
    d20 = features.diagnose("research_v3", horizon=20, start="2019-01-01", end="2024-12-31", log_trial=False)
    by_feat = {f["feature"]: f for f in d20["features"]}
    assert by_feat["macd_signal_ratio"]["ic_mean"] < -0.03
    assert by_feat["close_ma_ratio_60"]["ic_mean"] < -0.03
    assert by_feat["momentum_20"]["ic_mean"] < -0.02
    assert sum(1 for f in d20["features"] if (f["ic_mean"] or 0) < 0) >= 19

    d60 = features.diagnose("research_v3", horizon=60, start="2019-01-01", end="2024-12-31", log_trial=False)
    sig60 = sum(1 for f in d60["features"] if abs(f["ic_nw_t"] or 0) >= 2.0)
    assert sig60 == 0


@pytest.mark.local_ipc
def test_features_and_models_http_routes(tmp_path):
    from fastapi.testclient import TestClient
    from src.web.app import create_app

    ws = _setup_ws(tmp_path)
    codes, _ = _write_synthetic_raw(ws, n_stocks=16, n_days=450, start="2021-01-04")
    client = TestClient(create_app(root=ws))
    token = client.get("/api/session").json()["token"]
    headers = {"x-csrf-token": token}

    cat = client.get("/api/features/recipes").json()
    assert len(cat["recipes"]) >= 12
    assert all(r["lookahead"] is False for r in cat["recipes"])

    resp = client.post("/api/features/sets", headers=headers, json=dict(
        name="API 特征集", pool="custom", codes=codes, start="2021-02-01", end="2022-09-30",
        basis="hfq", recipes=[dict(name="ret1", kind="return_1d", window=1, transform="cs_rank"),
                              dict(name="mom5", kind="momentum", window=5, transform="none")],
    ))
    assert resp.status_code == 200
    set_id = resp.json()["id"]
    features.build_set(set_id, root=ws)

    diag = client.post("/api/features/diagnose", headers=headers, json=dict(dataset=set_id, horizon=5))
    assert diag.status_code == 200 and len(diag.json()["features"]) == 2

    tr = client.post("/api/models/train", headers=headers, json=dict(
        name="API Ridge", dataset=set_id, horizon=5, train_years=1, retrain_months=3, alpha=1.0,
    ))
    assert tr.status_code == 200
    mid = tr.json()["id"]
    assert client.get("/api/models").json()[0]["id"] == mid
    assert client.get(f"/api/models/{mid}").status_code == 200
