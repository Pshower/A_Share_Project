"""Where the workbench may write, and the one check every writer goes through.

A page can start a download, build a feature set or run a backtest.  It must never touch the
account books (``reports/account``) or the shadow ledgers (``reports/shadow``): those are the
repository's only sources of truth and are written by the fixed scheduled jobs alone.  Rather than
trusting each writer to remember that, every path a task writes is resolved here first.
"""
from __future__ import annotations

from pathlib import Path

from src.data.preprocess import ROOT

# Relative to the project root.  Anything else -- in particular reports/account and reports/shadow
# -- is refused.
WRITABLE = ("data", "configs/features", "configs/strategies", "reports/runs/backtests",
            "reports/runs/models", ".workbench")
FORBIDDEN = ("reports/account", "reports/shadow")
# Files the workbench may extend but never rewrite: the trial ledger's automatic appendix.
APPEND_ONLY = ("doc/trial_ledger.md",)


def appendable(path, root=ROOT) -> Path:
    """Return ``path`` resolved if it is one of the append-only files, else raise."""
    root = Path(root).resolve()
    target = Path(path)
    target = (target if target.is_absolute() else root / target).resolve()
    if not target.is_relative_to(root) or target.relative_to(root).as_posix() not in APPEND_ONLY:
        raise PermissionError("not an append-only workbench file: %s" % target)
    return target


def writable(path, root=ROOT) -> Path:
    """Return ``path`` resolved, or raise if a workbench task may not write there."""
    root = Path(root).resolve()
    target = Path(path)
    target = (target if target.is_absolute() else root / target).resolve()
    if not target.is_relative_to(root):
        raise PermissionError("workbench writes must stay inside the project: %s" % target)
    relative = target.relative_to(root).as_posix()
    if any(relative == item or relative.startswith(item + "/") for item in FORBIDDEN):
        raise PermissionError("the workbench never writes %s" % relative)
    if not any(relative == item or relative.startswith(item + "/") for item in WRITABLE):
        raise PermissionError("not a workbench output location: %s" % relative)
    return target


def write_atomic(path, text: str, root=ROOT) -> Path:
    """Write text through a temporary sibling so a crash never leaves half a file."""
    target = writable(path, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(target)
    return target
