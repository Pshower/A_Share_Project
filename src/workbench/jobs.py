"""One background job at a time: downloads, builds and backtests started from a page.

Each job is a subprocess (``python -m src.workbench.tasks --job-dir <dir>``) so a crash, a hung
socket or a long download never takes the web server down with it.  Its whole record lives in one
directory under ``.workbench/jobs/<id>/``:

    job.json      kind, params, status, timestamps, exit code, result summary
    log.txt       everything the task printed
    events.jsonl  progress events (``src.runtime.events``)
    stop          created by the stop button; tasks check it cooperatively

Jobs run strictly one after another (FIFO).  A job left ``running`` by a server that died is
marked ``interrupted`` on the next start -- never silently resumed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.data.preprocess import ROOT

from . import paths

TERMINAL = {"done", "failed", "stopped", "interrupted"}
STOP_GRACE_SECONDS = 15


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobQueue:
    def __init__(self, root=ROOT, python=None, autostart=True):
        self.root = Path(root).resolve()
        self.directory = paths.writable(self.root / ".workbench" / "jobs", self.root)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.python = python or sys.executable
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._process = None
        self._recover()
        if autostart:
            threading.Thread(target=self._loop, name="workbench-jobs", daemon=True).start()

    # ---- records -----------------------------------------------------------------------------
    def _path(self, identifier):
        if not (isinstance(identifier, str) and identifier.startswith("j_") and identifier[2:].isalnum()):
            raise ValueError("invalid job id")
        return self.directory / identifier

    def _read(self, identifier):
        path = self._path(identifier) / "job.json"
        if not path.exists():
            raise KeyError(identifier)
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, record):
        paths.write_atomic(self._path(record["id"]) / "job.json",
                           json.dumps(record, ensure_ascii=False, indent=2), self.root)

    def _recover(self):
        for path in self.directory.glob("j_*/job.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if record.get("status") == "running":
                record.update(status="interrupted", ended_at=now(),
                              error="the workbench server stopped while this job was running")
                self._write(record)

    # ---- public API --------------------------------------------------------------------------
    def submit(self, kind, params, label=None):
        from . import tasks
        tasks.validate(kind, params)
        identifier = "j_" + uuid.uuid4().hex[:12]
        self._path(identifier).mkdir(parents=True)
        record = dict(id=identifier, kind=kind, label=label or tasks.label(kind, params), params=params,
                      status="queued", created_at=now(), started_at=None, ended_at=None,
                      exit_code=None, result=None, error=None)
        self._write(record)
        self._wake.set()
        return record

    def list(self, limit=50):
        records = []
        for path in self.directory.glob("j_*/job.json"):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        records.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        return records[:limit]

    def get(self, identifier):
        record = self._read(identifier)
        record["progress"] = self._progress(identifier)
        return record

    def log(self, identifier, offset=0, limit=64_000):
        path = self._path(identifier) / "log.txt"
        if not path.exists():
            return dict(text="", offset=0)
        data = path.read_bytes()
        chunk = data[offset:offset + limit]
        return dict(text=chunk.decode("utf-8", errors="replace"), offset=offset + len(chunk))

    def stop(self, identifier):
        record = self._read(identifier)
        if record["status"] in TERMINAL:
            return record
        (self._path(identifier) / "stop").write_text(now(), encoding="utf-8")
        if record["status"] == "queued":
            record.update(status="stopped", ended_at=now(), error="stopped before it started")
            self._write(record)
        return record

    # ---- worker ------------------------------------------------------------------------------
    def _progress(self, identifier):
        path = self._path(identifier) / "events.jsonl"
        if not path.exists():
            return None
        last = None
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                last = json.loads(line)
            except ValueError:
                continue
        return last

    def _next(self):
        queued = [row for row in self.list(limit=1000) if row["status"] == "queued"]
        return min(queued, key=lambda row: row["created_at"]) if queued else None

    def _loop(self):
        while True:
            record = self._next()
            if record is None:
                self._wake.wait(timeout=2.0)
                self._wake.clear()
                continue
            self.run_one(record)

    def run_one(self, record):
        directory = self._path(record["id"])
        record.update(status="running", started_at=now())
        self._write(record)
        command = [self.python, "-B", "-m", "src.workbench.tasks", "--job-dir", str(directory),
                   "--root", str(self.root)]
        with (directory / "log.txt").open("ab") as log:
            process = subprocess.Popen(command, cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                                       env=_child_env())
            self._process = process
            stop_seen = None
            while process.poll() is None:
                if (directory / "stop").exists():
                    stop_seen = stop_seen or time.monotonic()
                    if time.monotonic() - stop_seen > STOP_GRACE_SECONDS:
                        process.terminate()
                time.sleep(0.5)
            self._process = None
        result_path = directory / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        stopped = (directory / "stop").exists()
        record = self._read(record["id"])
        record.update(ended_at=now(), exit_code=process.returncode, result=result,
                      status="stopped" if stopped else ("done" if process.returncode == 0 else "failed"))
        if record["status"] == "failed" and not record.get("error"):
            record["error"] = (result or {}).get("error") or "exit code %s; see the log" % process.returncode
        self._write(record)
        return record


def _child_env():
    import os
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # The task module is imported from this checkout even when the queue serves another root
    # (tests use a temporary one).
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


_queues = {}
_queue_lock = threading.Lock()


def queue(root=ROOT):
    """One queue per project root, created on first use so importing never starts a thread."""
    key = str(Path(root).resolve())
    with _queue_lock:
        if key not in _queues:
            _queues[key] = JobQueue(root)
        return _queues[key]
