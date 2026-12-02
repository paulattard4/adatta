"""P4-f (D86): the model operations view: champions, score trends, alerts and quota."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from test_dashboard_api import NOW, ctx
from test_serve import AS_OF, PROD, World

from adatta.api import ops
from adatta.db import models


@pytest.fixture(autouse=True)
def _no_trend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trend part refits Phase 1a over live data; covered by tests/test_monitors.py."""
    monkeypatch.setattr(ops, "trends", lambda session, c, now: [])


def _log(w: World, job: str, at_hours: float, outcome: str = "ok", requests: int = 0,
         detail: str = "", scope: str = "all") -> None:  # fmt: skip
    w.s.add(models.CaptureLog(job=job, scope=scope, run_at=NOW - timedelta(hours=at_hours),
                              outcome=outcome, requests=requests, detail=detail))  # fmt: skip
    w.s.flush()


def test_champions_show_each_bundles_latest_refit(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.refit(AS_OF - timedelta(days=7))
    w.refit(AS_OF, status="failed")
    rows = ops.champions(w.s, ctx(w), NOW)
    five = [r for r in rows if r.area == "five"]
    assert [r.bundle for r in five] == ["england"] and five[0].model == PROD
    assert five[0].refit_as_of == AS_OF and five[0].refit_status == "failed"
    assert five[0].refit_age_days == pytest.approx(2.0)
    assert five[0].champion_since == AS_OF  # the World's champion row
    assert {r.area for r in rows} >= {"five", "C2", "national", "half split"}
    assert all(r.model == "not served" for r in rows if r.area == "national")


def test_alerts_feed_and_open_problems(tmp_path: Path) -> None:
    w = World(tmp_path)
    _log(w, "monitor_alert", 30, detail="fresh overdue: 1 match(es): 7", scope="fresh overdue")
    _log(w, "odds", 2, outcome="missed", detail="match 5 kickoff ...: close missed")
    _log(w, "results", 1, outcome="error", detail="results all: ReadTimeout")
    _log(w, "odds", 1)  # an ordinary ok row is not an alert
    _log(w, "monitor_alert", 24 * (ops.ALERT_DAYS + 1), detail="old")  # past the window
    _log(w, "monitor", 7, detail="['old problem']")
    _log(w, "monitor", 1, detail="['shape /odds: missing response[].bookmakers']")
    feed, current, at = ops.alerts(w.s, NOW)
    assert [a.kind for a in feed] == ["error", "missed", "alert"]  # newest first
    assert current == ["shape /odds: missing response[].bookmakers"]
    assert at == NOW - timedelta(hours=1)


def test_quota_per_day_against_the_limit(tmp_path: Path) -> None:
    w = World(tmp_path)
    _log(w, "odds", 1, requests=1500)
    _log(w, "squads", 2, requests=750)
    _log(w, "odds", 30, requests=100)
    _log(w, "odds", 24 * (ops.QUOTA_DAYS + 2), requests=9999)  # outside the window
    q = ops.quota(w.s, 7500, NOW)
    assert sum(d.requests for d in q) == 2350 and all(d.limit == 7500 for d in q)
    assert max(d.share for d in q) <= 0.31


def test_the_view_assembles_and_serves_over_http(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.refit(AS_OF)
    v = ops.ops_view(w.s, ctx(w), NOW, 7500)
    assert v.upgrade_trigger == ops.UPGRADE_TRIGGER and v.trends == [] and v.open_problems == []
    assert v.monitor_at is None and any(c.area == "five" for c in v.champions)
