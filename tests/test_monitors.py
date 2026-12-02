"""P4-b (D86): each data-quality monitor fires on an injected fault and is silent on clean rows."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.db.models import Base
from adatta.monitor import data_quality as dq
from adatta.monitor import shapes as sh

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
LEAGUE = 39


class World:
    def __init__(self) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.s = Session(self.engine)
        self.s.add(models.Source(source_id="api_football"))
        comp = models.Competition(source_id="api_football", source_ref=str(LEAGUE), name="L",
                                  country="X")  # fmt: skip
        self.s.add(comp)
        self.s.flush()
        season = models.Season(competition_id=comp.competition_id, year=2026)
        home = models.Team(source_id="api_football", source_ref="1", name="A")
        away = models.Team(source_id="api_football", source_ref="2", name="B")
        self.s.add_all([season, home, away])
        self.s.flush()
        self.season, self.home, self.away = season.season_id, home.team_id, away.team_id
        self.n = 100

    def match(self, kickoff: datetime, status: str = "FT", **score: Any) -> int:
        self.n += 1
        m = models.Match(source_id="api_football", source_ref=str(self.n), season_id=self.season,
                         home_team_id=self.home, away_team_id=self.away, kickoff_time=kickoff,
                         status=status)  # fmt: skip
        self.s.add(m)
        self.s.flush()
        if score:
            self.result(m.match_id, kickoff + timedelta(hours=2), **score)
        return self.n

    def result(self, match_id: int, at: datetime, **score: Any) -> None:
        base = {"home_goals_ht": 0, "away_goals_ht": 0, "home_goals_nt": 1, "away_goals_nt": 0}
        row = models.MatchResult(
            match_id=match_id, source_id="api_football", observed_at=at, ingested_at=at,
            **(base | score),
        )  # fmt: skip
        self.s.add(row)
        self.s.flush()

    def calendar(self, at: datetime, scope: str = str(LEAGUE)) -> None:
        self.s.add(models.CaptureLog(job="calendar", scope=scope, run_at=at, outcome="ok",
                                     requests=1, detail=""))  # fmt: skip
        self.s.flush()


@pytest.fixture
def w() -> World:
    world = World()
    world.calendar(NOW - timedelta(hours=3))
    return world


def _checks(w: World) -> dict[str, tuple[str, ...]]:
    return {f.check: f.refs for f in dq.score_findings(w.s, since=NOW - timedelta(days=30))}


def test_clean_rows_raise_nothing(w: World) -> None:
    w.match(NOW - timedelta(days=1), home_goals_nt=2, away_goals_nt=1)
    w.match(NOW - timedelta(days=2), "AET", home_goals_nt=1, away_goals_nt=1,
            home_goals_et=1, away_goals_et=0)  # fmt: skip
    w.match(NOW - timedelta(days=2), "PEN", home_goals_nt=0, away_goals_nt=0,
            home_goals_et=0, away_goals_et=0, home_pens=4, away_pens=3)  # fmt: skip
    w.match(NOW + timedelta(days=1), "NS")
    w.match(NOW - timedelta(hours=3), "NS")  # not yet overdue
    w.match(NOW - timedelta(days=1), "PST")
    assert dq.problems(w.s, [LEAGUE], NOW) == []


def test_an_overdue_result_is_raised(w: World) -> None:
    ref = w.match(NOW - dq.RESULT_OVERDUE - timedelta(minutes=5), "NS")
    w.match(NOW - dq.OVERDUE_LOOKBACK - timedelta(hours=1), "NS")  # too old: not watched
    w.match(NOW - timedelta(days=1), "2H")
    found = dq.overdue_results(w.s, [LEAGUE], NOW)
    assert len(found) == 1 and str(ref) in found[0].refs and len(found[0].refs) == 2
    assert dq.overdue_results(w.s, [999], NOW) == []  # another league's matches are not ours


def test_a_stale_or_missing_calendar_is_raised(w: World) -> None:
    assert dq.stale_calendars(w.s, [LEAGUE], NOW) == []
    late = NOW + dq.CALENDAR_STALE
    assert [f.check for f in dq.stale_calendars(w.s, [LEAGUE], late)] == ["fresh calendar"]
    assert [f.check for f in dq.stale_calendars(w.s, [61], NOW)] == ["fresh calendar never"]


@pytest.mark.parametrize(
    ("check", "status", "score"),
    [
        ("sanity negative", "FT", {"home_goals_ht": -1}),
        ("sanity half", "FT", {"home_goals_ht": 2, "home_goals_nt": 1}),
        ("sanity et", "FT", {"home_goals_et": 1, "away_goals_et": 0}),
        (
            "sanity pens",
            "AET",
            {"home_goals_et": 1, "away_goals_et": 0, "home_pens": 4, "away_pens": 3},
        ),  # fmt: skip
        ("sanity aet", "AET", {"home_goals_nt": 1, "away_goals_nt": 1}),
        ("sanity unplayed", "NS", {}),
    ],
)
def test_each_sanity_fault_is_raised(w: World, check: str, status: str,
                                     score: dict[str, int]) -> None:  # fmt: skip
    ref = w.match(NOW - timedelta(days=1), status, **(score or {"home_goals_nt": 1}))
    assert _checks(w) == {check: (str(ref),)}


def test_missing_results_versions_and_unknown_statuses_are_raised(w: World) -> None:
    missing = w.match(NOW - timedelta(days=1), "FT")
    twice = w.match(NOW - timedelta(days=1), "FT", home_goals_nt=1, away_goals_nt=0)
    w.result(twice - 100 + 0, NOW - timedelta(hours=1))  # match_id = ref - 100 here
    w.match(NOW - timedelta(days=1), "XYZ")
    got = _checks(w)
    assert got["sanity missing"] == (str(missing),)
    assert got["sanity versions"] == (str(twice),)
    assert got["sanity status"] == ("XYZ",)


def test_provider_gaps_are_counted_not_raised(w: World) -> None:
    w.match(NOW - timedelta(days=1), "PEN", home_goals_nt=0, away_goals_nt=0,
            home_goals_et=0, away_goals_et=0)  # PEN with "penalty": null  # fmt: skip
    w.match(NOW - timedelta(days=1), "FT", home_goals_nt=None, away_goals_nt=None,
            home_goals_ht=None, away_goals_ht=None)  # no score at all  # fmt: skip
    assert _checks(w) == {}
    assert dq.provider_gaps(w.s) == {"noscore": 1, "nopens": 1}


def test_old_faults_are_left_to_the_replay(w: World) -> None:
    w.match(NOW - timedelta(days=90), "FT", home_goals_ht=-1)
    assert _checks(w) == {}
    assert [f.check for f in dq.score_findings(w.s)] == ["sanity negative"]


def test_the_replays_count_late_results_and_calendar_gaps(w: World) -> None:
    k = NOW - timedelta(days=3)
    ref = w.match(k, "FT")
    w.result(ref - 100, k + dq.RESULT_OVERDUE + timedelta(hours=1))
    w.match(k, "FT", home_goals_nt=1)  # first result 2 h after kickoff: on time
    assert sum(dq.replay_overdue(w.s, [LEAGUE], NOW - timedelta(days=7), NOW).values()) == 1
    w.calendar(NOW - timedelta(days=5))
    w.calendar(NOW - timedelta(days=4, hours=20))
    gaps = dq.replay_calendar(w.s, [LEAGUE], NOW - timedelta(days=7), NOW)
    assert gaps == {str(LEAGUE): 1}  # the 4 days 17 h gap; 4 h is fine


# --------------------------------------------------------------------------- shapes

FIXTURE = {"fixture": {"id": 1, "status": {"short": "FT", "elapsed": 90}},
           "goals": {"home": 1, "away": 0}, "score": {"penalty": {"home": None}}}  # fmt: skip


def _payload(*items: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"get": "fixtures", "parameters": params or {"league": "39"}, "errors": [],
            "results": len(items), "response": list(items)}  # fmt: skip


def test_a_shape_merges_list_items_and_skips_the_request_echo() -> None:
    s = sh.shape(_payload(FIXTURE, {"fixture": {"id": 2, "venue": {"id": 5}}},
                          params={"ids": "1-2"}))  # fmt: skip
    assert s is not None
    assert "response[].fixture.status.short" in s and "response[].fixture.venue.id" in s
    assert not any("parameters" in p or "ids" in p for p in s)
    assert sh.shape(_payload()) is None  # an empty response has no shape
    assert sh.shape({"latitude": 1.0, "hourly": {"time": []}}) == {"latitude", "hourly",
                                                                    "hourly.time"}  # fmt: skip


def test_a_missing_or_new_key_is_drift() -> None:
    base = sh.build({"/fixtures": [sh.shape(_payload(FIXTURE)) or set()] * sh.MIN_SAMPLES})
    same = sh.shape(_payload(FIXTURE)) or set()
    assert not sh.compare("/fixtures", base["/fixtures"], same).any
    renamed = {**FIXTURE, "goals": {"home": 1, "away": 0}, "fixture": {"id": 1, "state": {}}}
    d = sh.compare("/fixtures", base["/fixtures"], sh.shape(_payload(renamed)) or set())
    assert "response[].fixture.status" in d.missing and "response[].fixture.state" in d.new
    assert d.line().startswith("shape /fixtures: missing ")


def test_a_thin_baseline_only_flags_new_keys() -> None:
    base = sh.build({"/coachs": [{"response[].id", "response[].name"}]})
    d = sh.compare("/coachs", base["/coachs"], {"response[].id", "response[].age"})
    assert d.missing == () and d.new == ("response[].age",)


def test_the_live_check_reads_each_endpoints_newest_payload(tmp_path: Path) -> None:
    w = World()
    store = LocalStore(tmp_path)
    good, bad = _payload(FIXTURE), _payload({"fixture": {"id": 3}})
    for i, (body, at) in enumerate([(good, NOW - timedelta(hours=2)),
                                    (bad, NOW - timedelta(hours=1))]):  # fmt: skip
        key = f"api_football/fixtures/x/{i}.json.gz"
        store.put(key, gzip.compress(json.dumps(body).encode()))
        w.s.add(models.RawPayload(source_id="api_football", endpoint="/fixtures", params={},
                                  storage_key=key, content_hash=str(i), fetched_at=at))  # fmt: skip
    w.s.flush()
    base = sh.build({"/fixtures": [sh.shape(good) or set()] * sh.MIN_SAMPLES})
    got = sh.problems(w.s, store, NOW - timedelta(hours=6), base)
    assert len(got) == 1 and got[0].startswith("shape /fixtures: missing response[].fixture.status")
    assert sh.problems(w.s, store, NOW - timedelta(minutes=30), base) == []  # nothing newer


# --------------------------------------------------------------------------- capture wiring


def test_the_capture_tick_runs_monitors_every_6_hours_and_alerts_only_when_on(
    tmp_path: Path,
) -> None:
    from test_capture import T0, Harness

    from adatta.capture.jobs import MONITOR_EVERY

    calls: list[datetime] = []

    def monitor(now: datetime) -> list[str]:
        calls.append(now)
        return ["fresh overdue: 1 match(es): 7"]

    h = Harness(tmp_path)
    r = h.tick(T0, monitor=monitor)  # off: logged, not alerted, never a failed run
    assert calls == [T0] and r.warnings == [] and r.ok and r.actions["monitor_problems"] == 1
    r = h.tick(T0 + timedelta(minutes=15), monitor=monitor)
    assert len(calls) == 1  # not again until MONITOR_EVERY has passed
    t = T0 + MONITOR_EVERY + timedelta(minutes=1)
    r = h.tick(t, monitor=monitor, monitor_alerts=True)
    assert r.warnings == ["fresh overdue: 1 match(es): 7"] and r.ok
    r = h.tick(t + MONITOR_EVERY + timedelta(minutes=1), monitor=monitor, monitor_alerts=True)
    assert len(calls) == 3 and r.warnings == []  # the same problem alerts once a day
