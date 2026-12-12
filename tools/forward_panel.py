"""Extend the E1 pool to the present so the shadow run can decide on live data.

``research_v3`` stops at 2024-12-31 and must not be rewritten -- ``run_suite`` verifies
its artifact hashes.  The E1 construction is frozen, so the only thing that needs to
move is the data underneath it.  This tool moves that data: download the same pool's
bars to the requested end date, then rebuild the panel with the repository's own
``DataPreprocessor`` under a new name.

Two deliberate choices:

* the whole history is downloaded again rather than the missing tail appended, because
  the forward-adjusted series is rebased to the newest date and splicing two captures
  leaves a dividend gap in the middle of the feature window;
* the split dates are copied from ``research_v3`` so the twenty features are defined
  identically -- a different split would mean a different dataset, not an extension.

This tool never touches the shadow ledger or the recorder state.  Opening the forward
book is a protocol step, taken by hand, not a build step.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

from src.data.online import download_history
from src.data.preprocess import DataPreprocessor, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POOL_MANIFEST = PROJECT_ROOT / "data" / "clean" / "research_v3" / "manifest.json"
STOCK_LIST_DIR = PROJECT_ROOT / "data" / "stock_list"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
HISTORY_DIR = PROJECT_ROOT / "data" / "online" / "history"
START = "2017-01-01"
TRAIN_END, VAL_END = "2022-08-05", "2023-10-20"


def pool_codes(path=POOL_MANIFEST):
    """The frozen E1 pool, in the order ``research_v3`` recorded it."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    codes = [str(code) for code in manifest["stock_codes"]]
    if len(codes) != len(set(codes)):
        raise ValueError("Pool contains duplicate codes")
    return codes


def write_stock_list(codes, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(codes) + "\n", encoding="utf-8")
    return path


CAPTURE_BUDGET = 5400


def find_resumable(codes, end, root=HISTORY_DIR):
    """Latest partial snapshot for the exact same (sina, codes, START, end, hfq) request."""
    wanted = dict(provider="sina", codes=list(codes), start_date=START, end_date=str(end), bases=["hfq"])
    best = None
    for path in Path(root).glob("h_*/manifest.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if manifest.get("request") != wanted:
            continue
        ready = sum(1 for e in manifest.get("entries") or [] if e.get("status") == "ready")
        if ready <= 0:
            continue
        key = (ready, manifest.get("created_at") or "")
        if best is None or key > best[0]:
            best = (key, manifest["id"], ready)
    return (best[1], best[2]) if best else (None, 0)


def capture(codes, end, log=print, resume_id="auto"):
    """Download one clean capture of the pool (resuming any partial capture for the same end date)."""
    reused = 0
    if resume_id == "auto":
        resume_id, reused = find_resumable(codes, end)
        if resume_id:
            log("resuming from partial snapshot %s (%d codes already ready)" % (resume_id, reused))
    elif resume_id in (None, "", "none"):
        resume_id = None
    result = download_history(codes, START, end, ["hfq"], allow_network=True,
                              resume_id=resume_id, time_budget=CAPTURE_BUDGET)
    identifier = result["id"]
    directory = HISTORY_DIR / identifier
    ready = [entry["code"] for entry in result["entries"] if entry["status"] == "ready"]
    missing = [code for code in codes if code not in set(ready)]
    log("captured %s: %d ready, %d missing" % (identifier, len(ready), len(missing)))
    if missing:
        log("missing: %s" % ",".join(missing))
    return directory, set(ready), missing


def build(snapshot, codes, version, end, log=print):
    """Rebuild the panel from one capture, restricted to the codes it returned."""
    clean = CLEAN_DIR / version
    if clean.exists():
        raise ValueError("Refusing to rewrite an existing dataset: %s" % clean)
    stock_list = write_stock_list(codes, STOCK_LIST_DIR / ("%s.txt" % version))
    processor = DataPreprocessor(
        raw_dir=Path(snapshot) / "hfq", clean_dir=clean, stock_list_path=stock_list,
        start_date=START, end_date=end, train_end=TRAIN_END, val_end=VAL_END,
        train_codes=None, volume_multiplier=1, raw_pattern="{code}.csv", version=version)
    processor.process_all_stocks_and_save_scaler()
    manifest_path = clean / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["forward"] = dict(
        purpose="forward extension of the frozen E1 pool for the S2 shadow run",
        pool_source=str(POOL_MANIFEST.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        snapshot=Path(snapshot).name, capture_end=end, rebuilt_full_history=True,
        construction="e1 reversal v1 (unchanged)")
    write_json(manifest_path, manifest)
    log("built %s: %d codes, %d sessions, ends %s" % (
        version, len(manifest["stock_codes"]), manifest["n_dates"], manifest["end_date"]))
    return manifest


def prune(keep=3, root=CLEAN_DIR, log=print):
    """Delete all but the newest ``keep`` forward panels.

    A daily panel is 488 MB, most of it per-code and split files the recorder never reads.
    Keeping every day would cost ~180 GB a year for data that is reproducible from the
    capture snapshot in ``data/online/history``, which is the immutable one.  The panels
    are caches; the captures are the record.  Three is the default so the steady state is
    about 1.4 GB: the newest panel the recorder reads, plus two days of history to compare
    against when a decision looks wrong.
    """
    root = Path(root)
    directories = sorted((d for d in root.glob("forward_pool_*") if d.is_dir()), key=lambda d: d.name)
    doomed = directories[:-keep] if keep > 0 else []
    for directory in doomed:
        if directory.resolve().parent != root.resolve() or not directory.name.startswith("forward_pool_"):
            raise ValueError("Refusing to delete outside the forward panel root: %s" % directory)
        shutil.rmtree(directory)
    if doomed:
        log("pruned %d old panel(s): %s" % (len(doomed), ", ".join(d.name for d in doomed)))
    return [d.name for d in doomed]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild the E1 pool panel up to a given date.")
    parser.add_argument("--end", default=str(date.today()), help="Last date to capture (YYYY-MM-DD).")
    parser.add_argument("--version", default=None, help="Dataset name; defaults to forward_pool_<end>.")
    parser.add_argument("--snapshot", default=None, help="Reuse an existing capture instead of downloading.")
    parser.add_argument("--resume", default="auto", help="Resume snapshot id, 'auto' (default), or 'none'.")
    parser.add_argument("--keep", type=int, default=3, help="How many dated panels to keep; 0 keeps all.")
    args = parser.parse_args(argv)
    version = args.version or "forward_pool_%s" % args.end.replace("-", "")
    codes = pool_codes()
    if args.snapshot:
        snapshot, ready = Path(args.snapshot), set()
        directory = HISTORY_DIR / snapshot.name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        ready = {e["code"] for e in manifest["entries"] if e["status"] == "ready"}
        missing = [code for code in codes if code not in ready]
    else:
        directory, ready, missing = capture(codes, args.end, resume_id=args.resume)
    kept = [code for code in codes if code in ready]
    # A truncated capture must not cost the good panels: prune runs only after a build whose coverage
    # is high enough for the recorder to accept it (the recorder refuses below 90% as well).
    coverage = len(kept) / max(len(codes), 1)
    if coverage < 0.9:
        print(json.dumps(dict(error="capture coverage too low; nothing built or pruned",
                              codes=len(kept), pool=len(codes), coverage=round(coverage, 4),
                              missing=missing), ensure_ascii=False, indent=2))
        return 2
    manifest = build(directory, kept, version, args.end)
    pruned = prune(args.keep)
    print(json.dumps(dict(version=version, codes=len(kept), skipped=missing,
                          end=manifest["end_date"], dataset=str(CLEAN_DIR / version),
                          pruned=pruned),
                     ensure_ascii=False, indent=2))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
