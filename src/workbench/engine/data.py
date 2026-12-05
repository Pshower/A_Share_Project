"""Price panels for a spec, read from the local caches only.

Allocation (ETF) data reuses the repaired-series rules of ``tools.plan_backtest`` -- a gap is a
split only on a simple ratio, distributions only from the published table -- through the same
offline readers ``tools.equity_bond_tail`` uses.  Selection data is a feature panel loaded with
``tools.e1_topk.load``, which already normalises the three dataset layouts the repo ships.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.preprocess import ROOT


def etf_share_panel(codes, include_manual=False):
    """Traded prices (split-repaired) plus per-unit cash payouts, on the codes' common dates."""
    from tools import equity_bond_tail as ebt
    from tools import plan_backtest as pb
    prices, payouts, repairs = {}, {}, {}
    for code in codes:
        raw = ebt.local_history(code)
        paid = ebt.payout_table(code, include_manual=include_manual)
        prices[code], payouts[code], repairs[code] = pb.price_and_payouts(raw, paid)
    frame = pd.DataFrame(prices).sort_index().dropna()
    return dict(prices=frame, payouts=payouts, repairs=repairs)


def etf_index_panel(codes, include_manual=False):
    """Split-repaired, distribution-reinvested total-return indices on the common dates."""
    from tools import equity_bond_tail as ebt
    from tools import plan_backtest as pb
    index, repairs = {}, {}
    for code in codes:
        index[code], repairs[code] = pb.total_return(ebt.local_history(code),
                                                     ebt.payout_table(code, include_manual=include_manual))
    return dict(index=pd.DataFrame(index).sort_index().dropna(), repairs=repairs)


def selection_panel(dataset, root=ROOT):
    from tools import e1_topk
    path = Path(dataset)
    if not path.is_absolute():
        path = Path(root) / "data" / "clean" / dataset
    return e1_topk.load(path)


def load(spec, root=ROOT):
    if spec["kind"] == "allocation":
        codes = list(spec["universe"]["codes"])
        if spec["trading"]["fidelity"] == "share":
            return etf_share_panel(codes, spec.get("include_manual_payouts", False))
        return etf_index_panel(codes, spec.get("include_manual_payouts", False))
    panel_data = selection_panel(spec["universe"]["dataset"], root)
    if (spec.get("signal") or {}).get("type") == "linear":
        from .. import models
        mid = spec["signal"]["model_id"]
        panel_data["model_scores"] = models.load_scores(mid, root)
        panel_data["model_meta"] = models.get(mid, root)
    return panel_data


def last_date(data):
    for key in ("prices", "index", "close"):
        if key in data:
            return pd.Timestamp(data[key].index.max())
    raise ValueError("unknown data shape")
