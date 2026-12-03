"""The adaptive pacer backs off on failures -- and forgets an old bad evening."""
from __future__ import annotations

import time

from src.data.rate_limit import AdaptivePacer
from src.runtime.sqlite_connection import connection


def _throttle(pacer):
    with connection(pacer.path) as conn:
        return conn.execute("SELECT interval,cooldown,successes FROM throttle WHERE id=1").fetchone()


def test_failures_double_the_interval_up_to_the_ceiling(tmp_path):
    pacer = AdaptivePacer(tmp_path)
    for _ in range(8):
        pacer.failure(0)
    assert _throttle(pacer)[0] == 30.0


def test_a_throttle_left_idle_for_an_hour_is_reset_on_the_next_start(tmp_path):
    pacer = AdaptivePacer(tmp_path)
    for _ in range(6):
        pacer.failure(0)
    with connection(pacer.path) as conn:
        stale = time.time() - 2 * AdaptivePacer.IDLE_RESET_SECONDS
        conn.execute("UPDATE throttle SET cooldown=? WHERE id=1", (stale,))
        conn.execute("INSERT OR REPLACE INTO clock VALUES(1,?)", (stale,))
    assert _throttle(AdaptivePacer(tmp_path))[0] == 1.0


def test_a_recent_throttle_is_kept(tmp_path):
    pacer = AdaptivePacer(tmp_path)
    pacer.failure(0)
    with connection(pacer.path) as conn:
        conn.execute("INSERT OR REPLACE INTO clock VALUES(1,?)", (time.time(),))
    assert _throttle(AdaptivePacer(tmp_path))[0] == 2.0
