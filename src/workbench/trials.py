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


def entries(root=ROOT):
    path = Path(root) / STORE
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def count(what=None, root=ROOT):
    rows = entries(root)
    return len([row for row in rows if what is None or row["what"] == what])


def ledger_rows(root=ROOT):
    """Count recorded data rows in doc/trial_ledger.md (manual main table + auto appendix)."""
    ledger = Path(root) / LEDGER
    if not ledger.exists():
        return 0
    total = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells or all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        if cells[0] in ("日期", "时间（UTC）", "#"):
            continue
        total += 1
    return total


def summary(names=None, spec_hashes=None, root=ROOT):
    """Summary of trial counts for the comparison header and pre-registration drafts."""
    rows = entries(root)
    names_set = set(names or [])
    hashes_set = set(spec_hashes or [])
    matched = [
        row for row in rows
        if (not names_set and not hashes_set)
        or (row.get("what") in names_set)
        or (row.get("spec_hash") and row.get("spec_hash") in hashes_set)
    ]
    by_kind = {}
    by_window = {}
    for row in rows:
        kind = row.get("kind") or "其他"
        by_kind[kind] = by_kind.get(kind, 0) + 1
        for win in row.get("windows") or []:
            by_window[win] = by_window.get(win, 0) + 1
    return dict(
        workbench_total=len(rows),
        matched_total=len(matched),
        ledger_total=ledger_rows(root),
        by_kind=by_kind,
        by_window=by_window,
        recent=list(reversed(rows[-30:])),
    )
