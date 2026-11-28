"""Every look the workbench takes at the data, counted.

A feature diagnostic or a backtest is a trial: it spends a little of the sample.  Each one is
appended to ``.workbench/trials.jsonl`` and, as one line, to the "工作台自动记录" appendix of
``doc/trial_ledger.md`` -- the repository's standing answer to "how many configurations were
searched before this one" (row 4 of the six-line standard).  The main table stays hand-kept.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.data.preprocess import ROOT

from . import paths

STORE = Path(".workbench") / "trials.jsonl"
LEDGER = Path("doc") / "trial_ledger.md"
APPENDIX = "## 工作台自动记录"
APPENDIX_INTRO = ("由工作台自动追加（`src/workbench/trials.py`），只增不改；每行一次查看或回测。"
                  "类别：诊断 = 特征诊断，搜索 = 开发段回测，留出检验 = 解封留出段。")


def record(kind, what, detail="", windows=(), spec_hash=None, root=ROOT):
    entry = dict(at=datetime.now(timezone.utc).isoformat(), kind=kind, what=what, detail=detail,
                 windows=list(windows), spec_hash=spec_hash)
    store = paths.writable(Path(root) / STORE, root)
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _append_ledger(entry, root)
    return entry


def _append_ledger(entry, root):
    """One line under the appendix heading; the only write the workbench makes under doc/."""
    ledger = Path(root) / LEDGER
    if not ledger.exists():
        return
    ledger = paths.appendable(ledger, root)
    text = ledger.read_text(encoding="utf-8")
    line = "| %s | %s | %s | %s | %s |" % (entry["at"][:16].replace("T", " "), entry["kind"], entry["what"],
                                          entry["detail"].replace("|", "/"), "、".join(entry["windows"]) or "—")
    if APPENDIX not in text:
        text = text.rstrip("\n") + "\n\n%s\n\n%s\n\n| 时间（UTC） | 类别 | 对象 | 内容 | 样本窗 |\n| --- | --- | --- | --- | --- |\n" \
            % (APPENDIX, APPENDIX_INTRO)
    ledger.write_text(text.rstrip("\n") + "\n" + line + "\n", encoding="utf-8")


def count(what=None, root=ROOT):
    path = Path(root) / STORE
    if not path.exists():
        return 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return len([row for row in rows if what is None or row["what"] == what])
