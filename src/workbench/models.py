"""Walk-forward Ridge linear model in pure numpy (no sklearn required).

Design rules:
* Target: cross-sectional percentile rank of forward h-day open->open return, centred in [-0.5, 0.5].
* Inputs: cross-sectional percentile ranks of the chosen features, centred in [-0.5, 0.5] (missing
  values filled with 0.0, the cross-sectional median).
* Strict walk-forward anti-leakage: at every refit date ``t_cut``, the training set ends at
  ``t_cut - (horizon + 2)`` trading sessions so no training target overlaps with the out-of-sample
  prediction period ``[t_cut, next_t_cut)``.
* Outputs: model metadata + per-period coefficients + OOS validation IC + ``scores.parquet``
  (higher value = higher predicted return) written to ``reports/runs/models/<model_id>/``.
  When plugged into a ``StrategySpec`` with ``signal: {type: "linear", model_id: ...}``, the
  unified engine buys the top-K highest predicted-return names under the same trading rules and
  costs as every rule strategy.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import ROOT

from . import features as wb_features
from . import paths, samples, trials

MODEL_DIR = Path("reports") / "runs" / "models"
MODEL_ID = re.compile(r"^m_[0-9a-f]{10}$")


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form Ridge: argmin_w (1/n)||Xw - y||^2 + alpha ||w||^2."""
    n, p = X.shape
    if n < max(p + 5, 20):
        return np.zeros(p, dtype=float)
    gram = (X.T @ X) / float(n) + float(alpha) * np.eye(p, dtype=float)
    rhs = (X.T @ y) / float(n)
    return np.linalg.solve(gram, rhs)


def _rank_centred(frame: pd.DataFrame) -> np.ndarray:
    """Cross-sectional rank in [-0.5, 0.5] with NaNs set to 0.0 (neutral median)."""
    ranked = frame.rank(axis=1, pct=True) - 0.5
    return np.nan_to_num(ranked.to_numpy(dtype=float), nan=0.0)


def validate_train_params(params: dict) -> dict:
    if not isinstance(params, dict):
        raise ValueError("训练参数必须是对象")
    name = str(params.get("name") or "").strip()
    if not name:
        raise ValueError("缺少模型名称 name")
    dataset = str(params.get("dataset") or "").strip()
    if not dataset:
        raise ValueError("请选择特征集 dataset")
    horizon = int(params.get("horizon", 20))
    if horizon not in (1, 5, 10, 20, 60):
        raise ValueError("目标持有期 horizon 必须是 1 / 5 / 10 / 20 / 60 之一")
    train_years = int(params.get("train_years", 2))
    if not (1 <= train_years <= 10):
        raise ValueError("滚动训练窗 train_years 必须在 1–10 年之间")
    retrain_months = int(params.get("retrain_months", 12))
    if not (1 <= retrain_months <= 24):
        raise ValueError("重训频率 retrain_months 必须在 1–24 个月之间")
    alpha = float(params.get("alpha", 1.0))
    if not (1e-4 <= alpha <= 1e4):
        raise ValueError("正则强度 alpha 必须在 0.0001–10000 之间")
    feat_list = params.get("features")
    if feat_list is not None and (not isinstance(feat_list, list) or not all(isinstance(f, str) for f in feat_list)):
        raise ValueError("features 必须是特征名列表或留空（全部特征）")
    return dict(
        name=name,
        dataset=dataset,
        features=feat_list or None,
        horizon=horizon,
        train_years=train_years,
        retrain_months=retrain_months,
        alpha=alpha,
        start=params.get("start") or None,
        end=params.get("end") or None,
    )


def train_linear(params: dict, root=ROOT, progress=None) -> dict:
    """Train a strictly causal walk-forward Ridge model and save under reports/runs/models/."""
    from tools.stats import nw_se

    cfg = validate_train_params(params)
    ds_name, loaded = wb_features._load_panel_for_id(cfg["dataset"], root)
    # Resolve actual clean dataset path stored so StrategySpec can reference it directly
    resolved_dataset = cfg["dataset"]
    for item in wb_features.listing(root):
        if item["id"] == cfg["dataset"] and item.get("dataset"):
            resolved_dataset = item["dataset"]
            break

    panel, open_, codes = loaded["panel"], loaded["open"], loaded["codes"]
    avail_features = list(loaded["features"])
    chosen = [f for f in (cfg["features"] or avail_features) if f in avail_features]
    if not chosen:
        raise ValueError("特征面板里没有选中的特征列")

    idx_start, idx_end = pd.Timestamp(open_.index.min()), pd.Timestamp(open_.index.max())
    req_start = pd.Timestamp(cfg["start"]) if cfg["start"] else idx_start
    req_end = pd.Timestamp(cfg["end"]) if cfg["end"] else min(idx_end, pd.Timestamp("2024-12-31"))
    req_start, req_end, windows, clip_note = samples.clip(req_start, req_end, spec_hash=None, root=root)

    open_win = open_.loc[req_start:req_end, codes]
    dates = open_win.index
    horizon = cfg["horizon"]
    train_days = int(cfg["train_years"] * 242)
    step_days = max(int(round(cfg["retrain_months"] * 21)), 21)
    gap = horizon + 2

    if len(dates) < train_days + gap + 30:
        raise ValueError("区间交易日不足（共有 %d 日，训练窗 %d 日 + 隔离 %d 日 + 至少 30 日样本外预测）"
                         % (len(dates), train_days, gap))

    panel_win = panel.loc[dates]
    fwd = wb_features.forward_open_returns(open_win, horizon)
    y_rank = fwd.rank(axis=1, pct=True) - 0.5
    y_arr = y_rank.to_numpy(dtype=float)                     # (T, N), NaN where fwd missing

    # Precompute 3D feature tensor (T, N, P) of cross-sectional centred ranks
    n_days, n_codes, n_feats = len(dates), len(codes), len(chosen)
    X_tensor = np.empty((n_days, n_codes, n_feats), dtype=float)
    for j, fname in enumerate(chosen):
        block = panel_win.xs(fname, axis=1, level=1).reindex(columns=codes)
        X_tensor[:, :, j] = _rank_centred(block)

    # Walk-forward refit schedule
    cuts = list(range(train_days + gap, n_days, step_days))
    if not cuts:
        raise ValueError("未能生成任何滚动前推窗口，请缩短训练窗或加长数据区间")

    scores = np.full((n_days, n_codes), np.nan, dtype=float)
    periods = []
    weights_history = []

    for p_idx, cut in enumerate(cuts):
        if progress:
            progress(p_idx, len(cuts), str(dates[cut].date()))
        tr_end = cut - gap                                    # inclusive index of last training day
        tr_start = max(0, tr_end - train_days + 1)
        te_start = cut
        te_end = min(cut + step_days, n_days)                 # exclusive

        X_tr = X_tensor[tr_start:tr_end + 1].reshape(-1, n_feats)
        y_tr = y_arr[tr_start:tr_end + 1].reshape(-1)
        valid = np.isfinite(y_tr)
        w = _fit_ridge(X_tr[valid], y_tr[valid], cfg["alpha"])
        weights_history.append(w)

        # Predict strictly out-of-sample for [te_start, te_end)
        preds = np.tensordot(X_tensor[te_start:te_end], w, axes=([2], [0]))
        scores[te_start:te_end] = preds

        # Compute OOS Spearman IC on this test slice
        pred_df = pd.DataFrame(preds, index=dates[te_start:te_end], columns=codes)
        ic_slice = wb_features._cross_sectional_rank_ic(pred_df, fwd.iloc[te_start:te_end])
        periods.append(dict(
            period=p_idx + 1,
            train_start=str(dates[tr_start].date()),
            train_end=str(dates[tr_end].date()),
            test_start=str(dates[te_start].date()),
            test_end=str(dates[te_end - 1].date()),
            train_obs=int(valid.sum()),
            oos_days=int(len(ic_slice)),
            oos_ic=round(float(ic_slice.mean()), 5) if len(ic_slice) else None,
            weights={fname: round(float(val), 6) for fname, val in zip(chosen, w)},
        ))

    score_df = pd.DataFrame(scores, index=dates, columns=codes)
    # Mask scores where stock has no valid close on that date
    close_win = loaded["close"].loc[dates, codes]
    score_df = score_df.where(close_win.notna())

    # Overall OOS IC across all walk-forward prediction days
    oos_ic = wb_features._cross_sectional_rank_ic(score_df, fwd)
    if len(oos_ic) >= 5:
        ic_mean = float(oos_ic.mean())
        se_h = float(nw_se(oos_ic.to_numpy(), horizon))
        nw_t = float(ic_mean / se_h) if (np.isfinite(se_h) and se_h > 0) else None
        ic_m = oos_ic.groupby(oos_ic.index.to_period("M").astype(str)).mean()
        ic_series = dict(
            dates=list(ic_m.index),
            values=[round(float(v), 5) for v in ic_m.values],
            cum=[round(float(v), 5) for v in ic_m.cumsum().values],
        )
    else:
        ic_mean = nw_t = None
        ic_series = dict(dates=[], values=[], cum=[])

    mean_w = np.mean(np.stack(weights_history, axis=0), axis=0)
    last_w = weights_history[-1]
    model_id = "m_" + uuid.uuid4().hex[:10]
    folder = paths.writable(Path(root) / MODEL_DIR / model_id, root)
    folder.mkdir(parents=True, exist_ok=True)

    meta = dict(
        id=model_id,
        name=cfg["name"],
        kind="ridge_walkforward",
        dataset=resolved_dataset,
        dataset_label=ds_name,
        features=chosen,
        horizon=horizon,
        train_years=cfg["train_years"],
        retrain_months=cfg["retrain_months"],
        gap_sessions=gap,
        alpha=cfg["alpha"],
        start=str(req_start.date()),
        end=str(req_end.date()),
        oos_start=periods[0]["test_start"],
        oos_end=periods[-1]["test_end"],
        windows=windows,
        note=clip_note,
        oos_days=int(len(oos_ic)),
        oos_ic_mean=round(ic_mean, 5) if ic_mean is not None else None,
        oos_ic_nw_t=round(nw_t, 3) if nw_t is not None else None,
        ic_series=ic_series,
        mean_weights={fname: round(float(val), 6) for fname, val in zip(chosen, mean_w)},
        last_weights={fname: round(float(val), 6) for fname, val in zip(chosen, last_w)},
        periods=periods,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    score_df.to_parquet(paths.writable(folder / "scores.parquet", root))
    paths.write_atomic(folder / "model.json", json.dumps(meta, ensure_ascii=False, indent=2), root)

    trials.record(
        kind="搜索",
        what=cfg["name"],
        detail="线性模型 %s（%s, h=%d, α=%g, OOS IC=%s）" % (
            model_id, ds_name, horizon, cfg["alpha"],
            "%.4f" % ic_mean if ic_mean is not None else "—",
        ),
        windows=windows,
        root=root,
    )
    if progress:
        progress(len(cuts), len(cuts), "done")
    return meta


def listing(root=ROOT) -> list[dict]:
    folder = Path(root) / MODEL_DIR
    if not folder.exists():
        return []
    out = []
    for path in folder.glob("m_*/model.json"):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return out


def get(model_id: str, root=ROOT) -> dict:
    if not (isinstance(model_id, str) and MODEL_ID.match(model_id)):
        raise ValueError("无效模型 ID：%r" % (model_id,))
    path = Path(root) / MODEL_DIR / model_id / "model.json"
    if not path.exists():
        raise KeyError(model_id)
    return json.loads(path.read_text(encoding="utf-8"))


def load_scores(model_id: str, root=ROOT) -> pd.DataFrame:
    if not (isinstance(model_id, str) and MODEL_ID.match(model_id)):
        raise ValueError("无效模型 ID：%r" % (model_id,))
    path = Path(root) / MODEL_DIR / model_id / "scores.parquet"
    if not path.exists():
        raise ValueError("找不到模型 %s 的预测分数文件" % model_id)
    return pd.read_parquet(path)


def score_panel_with_weights(panel: pd.DataFrame, codes: list[str], weights: dict[str, float]) -> pd.DataFrame:
    """Apply saved linear weights to a feature panel (used for today's live/forward signal)."""
    dates = panel.index
    acc = np.zeros((len(dates), len(codes)), dtype=float)
    used = 0
    for fname, coef in weights.items():
        try:
            block = panel.xs(fname, axis=1, level=1).reindex(columns=codes)
        except KeyError:
            continue
        acc += float(coef) * _rank_centred(block)
        used += 1
    if used == 0:
        raise ValueError("特征面板缺少模型所需的特征列")
    return pd.DataFrame(acc, index=dates, columns=codes)


def delete(model_id: str, root=ROOT) -> dict:
    if not (isinstance(model_id, str) and MODEL_ID.match(model_id)):
        raise ValueError("无效模型 ID：%r" % (model_id,))
    folder = paths.writable(Path(root) / MODEL_DIR / model_id, root)
    if folder.exists():
        for child in folder.iterdir():
            child.unlink()
        folder.rmdir()
    return dict(deleted=model_id)
