"""Snapshot capture against a fake API-Football, driven through a simulated poll timeline."""

import ast
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session

from adatta.adapters.api_football import ApiFootballClient
from adatta.adapters.quota import QuotaPlanner
from adatta.adapters.storage import LocalStore
from adatta.capture import alert, jobs
from adatta.capture.jobs import run_capture, squads_due
from adatta.cli import CAPTURE_FILES
from adatta.config import Competition, Settings, load_competitions
from adatta.db import models
from adatta.db.models import Base

COMP = Competition(
    name="Test League", country="X", league_id=999, level="senior", tier=1, priority=1,
    seasons=[2026], squads=True,
)  # fmt: skip
T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
K = datetime(2026, 11, 10, 20, 0, tzinfo=UTC)  # kickoff of fixture 1 (9+ days after T0)


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.injury_reason = "Knee Injury"
        self.injured = True
        self.lineups_published = True
        self.odds_offered = True
        self.n_fixtures = 1
        self.season_dates: tuple[str, str] | None = None  # (start, end) on /leagues
        # /players/squads?team: (id, number, position) per team
        self.squads: dict[int, list[tuple[int, int | None, str]]] = {
            1: [(501, 1, "Goalkeeper"), (502, 5, "Defender")], 2: [(601, 9, "Attacker")],
        }  # fmt: skip

    def fixture(self, fid: int, kickoff: datetime) -> dict[str, Any]:
        return {
            "fixture": {"id": fid, "date": kickoff.isoformat(), "referee": None,
                        "status": {"short": "NS"}, "venue": {"id": 5, "name": "V", "city": "C"}},
            "league": {"id": 999, "round": "Regular Season - 11"},
            "teams": {"home": {"id": 1, "name": "H"}, "away": {"id": 2, "name": "A"}},
            "goals": {"home": None, "away": None},
            "score": {"halftime": {"home": None, "away": None}},
        }  # fmt: skip

    def handler(self, req: httpx.Request, now: datetime) -> httpx.Response:
        self.calls.append(f"{req.url.path}?{req.url.query.decode()}")
        q = req.url.params
        body: Any
        if req.url.path == "/leagues":
            cur: dict[str, Any] = {"year": 2026, "current": not getattr(self, "no_current", False)}
            if self.season_dates:
                cur |= {"start": self.season_dates[0], "end": self.season_dates[1]}
            body = [{"seasons": [{"year": 2025, "current": False}, cur]}]
        elif req.url.path == "/fixtures" and "ids" in q:
            body = []
            for fid in q["ids"].split("-"):
                fx = self.fixture(int(fid), K)
                if self.lineups_published and now >= K - timedelta(minutes=60):
                    xi = [{"player": {"id": i, "name": f"P{i}", "grid": "1:1"}} for i in range(11)]
                    fx["lineups"] = [
                        {"team": {"id": t}, "formation": "4-4-2", "coach": {"id": 9, "name": "C"},
                         "startXI": xi, "substitutes": []} for t in (1, 2)
                    ]  # fmt: skip
                body.append(fx)
        elif req.url.path == "/fixtures":
            body = [self.fixture(i, K) for i in range(1, self.n_fixtures + 1)]
        elif req.url.path == "/injuries":
            body = []
            if self.injured:
                body = [{
                    "player": {"id": 77, "name": "Hurt", "type": "Missing Fixture",
                               "reason": self.injury_reason},
                    "team": {"id": 1, "name": "H"},
                    "fixture": {"id": 1, "date": K.isoformat()},
                    "league": {"id": 999, "season": 2026},
                }]  # fmt: skip
        elif req.url.path == "/players/squads":
            team = int(q["team"])
            players = [{"id": i, "name": f"S{i}", "age": 25, "number": n, "position": pos}
                       for i, n, pos in self.squads.get(team, [])]  # fmt: skip
            body = [{"team": {"id": team}, "players": players}] if players else []
        elif req.url.path == "/odds":
            body = []
            if self.odds_offered and now >= K - timedelta(days=8):
                body = [{
                    "update": (now - timedelta(minutes=3)).isoformat(),
                    "bookmakers": [{"name": "Pinnacle", "bets": [
                        {"name": "Match Winner", "values": [
                            {"value": "Home", "odd": "2.10"}, {"value": "Draw", "odd": "3.40"},
                            {"value": "Away", "odd": "3.60"}]},
                        {"name": "Goals Over/Under", "values": [
                            {"value": "Over 2.5", "odd": "1.90"},
                            {"value": "Under 2.5", "odd": "1.95"},
                            {"value": "Over 3.5", "odd": "3.10"}]},
                        {"name": "Exact Score", "values": [{"value": "1:0", "odd": "8.0"}]},
                    ]}],
                }]  # fmt: skip
        else:
            return httpx.Response(404)
        return httpx.Response(200, json={"response": body})


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.api = FakeApi()
        self.now = T0
        self.tmp_path = tmp_path
        self.daily_limit = 7500
        self.fetch_delay = timedelta(0)  # how long after the tick's start each response arrives

    def tick(self, now: datetime, comps: list[Competition] | None = None, **kwargs: Any) -> Any:
        self.now = now
        http = httpx.Client(
            base_url="https://example.test",
            transport=httpx.MockTransport(lambda r: self.api.handler(r, self.now)),
        )
        client = ApiFootballClient(
            Settings(), LocalStore(self.tmp_path), QuotaPlanner(self.daily_limit, 300), http=http,
            clock=lambda: self.now + self.fetch_delay,
        )  # fmt: skip
        with Session(self.engine) as s:
            return run_capture(s, client, comps or [COMP], now=now, **kwargs)

    def captures(self) -> dict[str, str]:
        with Session(self.engine) as s:
            rows = s.scalars(select(models.OddsCapture)).all()
            return {r.snapshot_kind: r.status for r in rows}

    def count(self, model: Any) -> int:
        with Session(self.engine) as s:
            return int(s.scalar(select(func.count()).select_from(model)) or 0)


def full_timeline() -> list[datetime]:
    return [
        T0,                                          # calendar, status; no market yet
        K - timedelta(days=6, hours=12),             # T-7d (+ initial, first market)
        K - timedelta(hours=22),                     # T-24h (next daily jobs too)
        K - timedelta(minutes=70),                   # lineup poll: not out yet
        K - timedelta(minutes=55),                   # T-60m; lineups out -> lineup kind
        K - timedelta(minutes=10),                   # close
        K + timedelta(hours=2),                      # after kickoff: nothing missed
    ]  # fmt: skip


def test_full_timeline_captures_every_milestone(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    reports = [h.tick(t) for t in full_timeline()]
    assert all(r.ok for r in reports), [(r.missed, r.errors) for r in reports]
    assert h.captures() == {k: "captured" for k in
                            ("initial", "T-7d", "T-24h", "T-60m", "lineup", "close")}  # fmt: skip
    assert h.count(models.LineupSnapshot) == 2
    # normalised subset only: 1X2 (3) + OU 2.5 (2); Exact Score and OU 3.5 stay in raw payload
    with Session(h.engine) as s:
        rows = s.scalars(
            select(models.OddsSnapshot).where(models.OddsSnapshot.snapshot_kind == "close")
        ).all()
        assert sorted((r.market, r.line, r.selection) for r in rows) == [
            ("1X2", None, "Away"), ("1X2", None, "Draw"), ("1X2", None, "Home"),
            ("OU", 2.5, "Over"), ("OU", 2.5, "Under"),
        ]  # fmt: skip
        cap = s.scalar(
            select(models.OddsCapture).where(models.OddsCapture.snapshot_kind == "close")
        )
        assert cap is not None and cap.storage_key and cap.published_at is not None


def test_rerunning_a_tick_is_idempotent(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    t = K - timedelta(days=6, hours=12)
    h.tick(T0)
    h.tick(t)
    calls_before = len(h.api.calls)
    snapshot_rows = h.count(models.OddsSnapshot)
    again = h.tick(t)
    assert again.ok and again.requests == 0 and len(h.api.calls) == calls_before
    assert h.count(models.OddsSnapshot) == snapshot_rows


def test_skipped_poll_is_reported_missed(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    for t in full_timeline()[:4]:
        h.tick(t)
    # scheduler outage: no tick inside the T-60m window [K-60m, K-40m)
    r = h.tick(K - timedelta(minutes=30))
    assert len(r.missed) == 1 and "T-60m missed" in r.missed[0]
    assert h.captures()["T-60m"] == "missed"
    assert h.tick(K - timedelta(minutes=29)).missed == []  # reported once, not every tick


def test_unpublished_lineup_and_absent_market_are_not_alerts(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.api.lineups_published = False
    h.api.odds_offered = False
    reports = [h.tick(t) for t in full_timeline()]
    assert all(r.ok for r in reports)
    caps = h.captures()
    assert caps["lineup"] == "not_published" and caps["initial"] == "no_market"
    assert caps["T-24h"] == "no_market"


def test_status_snapshots_version_and_clear(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0)
    h.api.injury_reason = "Hamstring Injury"
    h.tick(T0 + timedelta(days=1))
    h.api.injured = False
    h.tick(T0 + timedelta(days=2))
    with Session(h.engine) as s:
        rows = s.scalars(
            select(models.PlayerStatusSnapshot).order_by(models.PlayerStatusSnapshot.status_id)
        ).all()
        assert [r.reason for r in rows] == ["Knee Injury", "Hamstring Injury"]
        assert rows[0].superseded_at is not None  # changed
        assert rows[1].valid_to is not None and rows[1].superseded_at is None  # cleared
        assert all(r.expected_return is None for r in rows)  # not provided by the source


def test_daily_jobs_run_once_per_day(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0)
    n = sum(c.startswith("/leagues") for c in h.api.calls)
    h.tick(T0 + timedelta(hours=1))
    assert sum(c.startswith("/leagues") for c in h.api.calls) == n == 1
    assert h.count(models.FixtureSnapshot) == 1  # unchanged fixture: no new snapshot
    h.tick(T0 + timedelta(hours=21))
    assert sum(c.startswith("/leagues") for c in h.api.calls) == 2


def test_injury_feed_is_read_about_every_6_hours(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0)
    n = sum(c.startswith("/injuries") for c in h.api.calls)
    assert n == 1
    h.tick(T0 + timedelta(hours=3))  # too soon: not again
    assert sum(c.startswith("/injuries") for c in h.api.calls) == 1
    h.tick(T0 + timedelta(hours=6))
    assert sum(c.startswith("/injuries") for c in h.api.calls) == 2
    assert sum(c.startswith("/leagues") for c in h.api.calls) == 1  # calendar stays daily


def test_time_critical_work_runs_before_daily_jobs(tmp_path: Path) -> None:
    """2026-11-06: overdue daily jobs used a whole 10-minute run and odds were never reached."""
    h = Harness(tmp_path)
    h.tick(T0)
    h.tick(K - timedelta(days=6, hours=12))
    n = sum(c.startswith("/leagues") for c in h.api.calls)
    r = h.tick(K - timedelta(hours=22), daily_budget_s=0)  # daily jobs overdue, no time left
    assert h.captures()["T-24h"] == "captured"
    assert r.actions["daily_deferred"] == 1 and r.ok
    assert sum(c.startswith("/leagues") for c in h.api.calls) == n
    h.tick(K - timedelta(hours=21, minutes=45))  # the next tick picks the daily jobs up
    assert sum(c.startswith("/leagues") for c in h.api.calls) == n + 1


def test_odds_already_fetched_survive_a_later_failure(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.api.n_fixtures = 2
    h.tick(T0)
    h.daily_limit = 1  # the second fixture's odds request is refused
    r = h.tick(K - timedelta(hours=22))
    assert r.errors
    with Session(h.engine) as s:
        rows = s.scalars(select(models.OddsCapture)).all()
    assert sum(r.snapshot_kind == "T-24h" for r in rows) == 1


def _naive(dt: datetime) -> datetime:
    return dt.replace(tzinfo=None)  # SQLite returns naive UTC


def test_rows_carry_the_response_time_not_the_tick_start(tmp_path: Path) -> None:
    """A busy tick can fetch minutes after it starts; stamping the start would claim the data
    was known before it was (principle 2)."""
    h = Harness(tmp_path)
    h.fetch_delay = timedelta(minutes=3)
    h.tick(T0)
    h.tick(K - timedelta(hours=22))
    with Session(h.engine) as s:
        fixture = s.scalars(select(models.FixtureSnapshot)).one()
        status = s.scalars(select(models.PlayerStatusSnapshot)).first()
        t24 = s.scalars(
            select(models.OddsCapture).where(models.OddsCapture.snapshot_kind == "T-24h")
        ).one()
        prices = s.scalars(
            select(models.OddsSnapshot).where(models.OddsSnapshot.capture_id == t24.capture_id)
        ).all()
    delay = timedelta(minutes=3)
    assert _naive(fixture.observed_at) == _naive(T0 + delay)
    assert status is not None
    assert _naive(status.observed_at) == _naive(status.valid_from) == _naive(T0 + delay)
    assert _naive(t24.observed_at) == _naive(K - timedelta(hours=22) + delay)
    assert prices and {_naive(p.observed_at) for p in prices} == {_naive(t24.observed_at)}


def test_window_closing_during_the_tick_is_not_labelled(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    for t in full_timeline()[:4]:
        h.tick(t)
    h.fetch_delay = timedelta(minutes=2)
    h.tick(K - timedelta(minutes=41))  # T-60m closes at K-40m; the response arrives at K-39m
    assert "T-60m" not in h.captures()
    assert h.captures()["lineup"] == "captured"  # untimed: still before kickoff
    h.fetch_delay = timedelta(0)
    r = h.tick(K - timedelta(minutes=30))
    assert len(r.missed) == 1 and "T-60m missed" in r.missed[0]


def test_kickoff_during_the_tick_records_no_close(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    for t in full_timeline()[:5]:
        h.tick(t)
    h.fetch_delay = timedelta(minutes=2)
    h.tick(K - timedelta(minutes=1))  # the response arrives after kickoff
    assert "close" not in h.captures()
    h.fetch_delay = timedelta(0)
    r = h.tick(K + timedelta(minutes=5))
    assert len(r.missed) == 1 and "close missed" in r.missed[0]


def test_alert_keeps_match_detail_out_of_public_logs(capsys: pytest.CaptureFixture[str]) -> None:
    sent: list[bytes] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req.content)
        return httpx.Response(200)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(alert_webhook_url="https://example.test/hook")
    assert alert.send(settings, "adatta capture: 1 problem(s)\nmatch 123: close missed", http)
    assert capsys.readouterr().err == "ALERT adatta capture: 1 problem(s)\n"
    assert "match 123" in json.loads(sent[0])["text"]


def _statements_per_tick(tmp_path: Path, n_fixtures: int) -> int:
    h = Harness(tmp_path / str(n_fixtures))
    h.api.n_fixtures = n_fixtures
    h.api.odds_offered = False  # odds calls are per match by design; count DB work only
    count = 0

    def on_execute(_conn: Any, _cur: Any, statement: str, *_: Any) -> None:
        nonlocal count
        sql = statement.lstrip().upper()
        # raw_payload lookups are one per API request (storage dedupe), not per fixture
        count += sql.startswith("SELECT") and "FROM RAW_PAYLOAD" not in sql

    event.listen(h.engine, "before_cursor_execute", on_execute)
    for t in (T0, K - timedelta(minutes=55), K + timedelta(hours=2)):
        h.tick(t)
    return count


def test_lookups_do_not_scale_with_fixture_count(tmp_path: Path) -> None:
    """Against a remote Postgres each statement is a network round trip; per-fixture lookups
    made one season's calendar take minutes. Lookups must be batched. (Counts SELECTs only:
    inserts are batched by the driver; storage lookups scale with API requests.)"""
    few, many = _statements_per_tick(tmp_path, 2), _statements_per_tick(tmp_path, 60)
    assert many - few <= 5, (few, many)


def test_odds_are_never_imported_by_model_feature_or_sim_code() -> None:
    """Principle 1: odds are evaluation-only, downstream of the model."""
    forbidden = {"OddsSnapshot", "OddsCapture", "odds_snapshot", "odds_capture"}
    pkg = Path(__file__).resolve().parents[1] / "adatta"
    offenders = []
    for sub in ("model", "eval", "sim", "features"):
        for path in (pkg / sub).rglob("*.py") if (pkg / sub).exists() else []:
            names = {
                n.id if isinstance(n, ast.Name) else n.attr
                for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.Name | ast.Attribute)
            }
            text_hits = {f for f in forbidden if f in path.read_text()}
            if names & forbidden or text_hits:
                offenders.append(str(path))
    assert offenders == []


NATIONAL = Competition(
    name="Nations", country="World", league_id=999, level="senior", tier="national",
    priority=5, seasons=[2026], national=True,
)  # fmt: skip


def test_national_competition_outside_its_window_costs_one_request(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.api.season_dates = ("2026-06-01", "2026-07-01")  # ended months before T0
    report = h.tick(T0, comps=[NATIONAL])
    assert not report.errors
    assert [c.split("?")[0] for c in h.api.calls] == ["/leagues"]
    assert h.count(models.Match) == 0


def test_national_competition_in_its_window_is_captured_as_national(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.api.season_dates = ("2026-11-05", "2026-11-18")  # T0 is within the 30-day lead
    report = h.tick(T0, comps=[NATIONAL])
    assert not report.errors
    assert any(c.startswith("/fixtures") for c in h.api.calls)
    with Session(h.engine) as s:
        comp = s.scalars(select(models.Competition)).one()
        teams = s.scalars(select(models.Team)).all()
    assert comp.is_national
    assert teams and all(t.is_national and t.country == t.name for t in teams)


def test_national_window_bounds() -> None:
    from adatta.capture.jobs import national_active

    seasons: list[dict[str, Any]] = [
        {"year": 2026, "current": True, "start": "2026-09-24", "end": "2026-11-17"}
    ]

    def at(d: str) -> datetime:
        return datetime.fromisoformat(d).replace(tzinfo=UTC)

    assert national_active(seasons, 2026, at("2026-08-26"))  # 29 days before the start
    assert not national_active(seasons, 2026, at("2026-08-24"))
    assert national_active(seasons, 2026, at("2026-12-01"))  # 13 days after the end
    assert not national_active(seasons, 2026, at("2026-12-03"))
    assert national_active([{"year": 2026, "current": True}], 2026, at("2030-01-01"))


def test_network_blip_alerts_only_when_it_persists(tmp_path: Path) -> None:
    """A transient network error is logged and retried by the next tick; it alerts once the
    same step has failed on TRANSIENT_TICKS ticks in a row. Other errors alert at once."""
    from adatta.capture.jobs import TRANSIENT_TICKS

    def handshake_timeout(now: datetime) -> Any:
        raise httpx.ConnectTimeout("The handshake operation timed out")

    h = Harness(tmp_path)
    tick = T0
    for i in range(TRANSIENT_TICKS - 1):
        tick += timedelta(minutes=15)
        r = h.tick(tick, projector=handshake_timeout)
        assert not r.errors and r.actions["project_transient"] == 1, i
    tick += timedelta(minutes=15)
    r = h.tick(tick, projector=handshake_timeout)  # third in a row: a real outage
    assert len(r.errors) == 1 and "ConnectTimeout" in r.errors[0]
    h.tick(tick + timedelta(minutes=15), projector=lambda now: None)  # recovers: streak resets
    r = h.tick(tick + timedelta(minutes=30), projector=handshake_timeout)
    assert not r.errors and r.actions["project_transient"] == 1

    def server_error(now: datetime) -> Any:
        req = httpx.Request("GET", "https://example.test")
        raise httpx.HTTPStatusError("503", request=req, response=httpx.Response(503, request=req))

    r = h.tick(tick + timedelta(minutes=45), projector=server_error)  # second failure in a row
    assert not r.errors and r.actions["project_transient"] == 1

    def bug(now: datetime) -> Any:
        raise ValueError("not a network problem")

    h2 = Harness(tmp_path / "b")
    r = h2.tick(T0, projector=bug)
    assert len(r.errors) == 1 and "ValueError" in r.errors[0]


def _spells(h: Harness) -> list[tuple[str, int | None, str | None, bool, bool]]:
    """(player ref, number, position, open, superseded) per registration row, in order."""
    with Session(h.engine) as s:
        R, P = models.PlayerRegistration, models.Player
        rows = s.execute(select(P.source_ref, R.shirt_number, R.position, R.valid_to,
                                R.superseded_at).join(P, P.player_id == R.player_id)
                         .order_by(R.registration_id)).all()  # fmt: skip
        return [(r, n, pos, vt is None, sup is not None) for r, n, pos, vt, sup in rows]


def test_squad_lists_version_registrations(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0)
    assert sum(c.startswith("/players/squads") for c in h.api.calls) == 2  # one per team
    assert _spells(h) == [("501", 1, "Goalkeeper", True, False),
                          ("502", 5, "Defender", True, False),
                          ("601", 9, "Attacker", True, False)]  # fmt: skip
    h.tick(T0 + timedelta(hours=1))  # daily: not asked again
    assert sum(c.startswith("/players/squads") for c in h.api.calls) == 2
    h.api.squads[1] = [(502, 6, "Defender"), (503, None, "Midfielder")]  # 501 left, 502 #6
    h.tick(T0 + timedelta(days=1))
    assert _spells(h) == [("501", 1, "Goalkeeper", False, False),  # closed, not superseded
                          ("502", 5, "Defender", False, True),  # superseded by the change
                          ("601", 9, "Attacker", True, False),
                          ("502", 6, "Defender", True, False),
                          ("503", None, "Midfielder", True, False)]  # fmt: skip
    before = _spells(h)
    h.api.squads = {}  # the provider answers with no squad: no spell ends
    h.tick(T0 + timedelta(days=2))
    assert _spells(h) == before


def test_squads_are_captured_only_for_leagues_marked_for_them(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0, comps=[COMP.model_copy(update={"squads": False})])  # tier 1, not marked
    assert not any(c.startswith("/players/squads") for c in h.api.calls)


def test_only_the_five_bundles_leagues_are_marked_for_squads() -> None:
    comps = [c for path in CAPTURE_FILES for c in load_competitions(path)]
    marked = {c.league_id for c in comps if squads_due(c)}
    assert marked == {39, 40, 140, 141, 135, 136, 78, 79, 61, 62}


def test_national_squads_are_read_daily_around_a_match(tmp_path: Path) -> None:
    """D115: from March 2027, each senior side with a match within 10 days, by confederation."""
    h = Harness(tmp_path)
    ko = datetime(2027, 3, 25, 19, tzinfo=UTC)

    def asked(now: datetime) -> list[str]:
        h.api.calls.clear()
        report = h.tick(now)
        assert not report.errors
        return sorted(c.split("team=")[1] for c in h.api.calls if c.startswith("/players/squads"))

    h.tick(T0)  # the league's own teams, 1 and 2
    with Session(h.engine) as s:

        def add(row: Any) -> Any:
            s.add(row)
            s.flush()
            return row

        src = s.scalars(select(models.Team.source_id)).first()

        def side(ref: str, **kw: Any) -> int:
            got = add(models.Team(source_id=src, source_ref=ref, name=ref, is_national=True,
                                  **{"gender": "men", "team_level": "senior", **kw}))  # fmt: skip
            return int(got.team_id)

        a, b, c, u = side("71"), side("72"), side("73"), side("74", team_level="u21")
        for lg, pairs in (("32", [(a, b)]), ("30", [(c, u)])):  # UEFA and AFC qualifiers
            comp = add(models.Competition(source_id=src, source_ref=lg, name=lg, country="World",
                                          is_national=True))  # fmt: skip
            season = add(models.Season(competition_id=comp.competition_id, year=2027))
            for i, (x, y) in enumerate(pairs):
                add(
                    models.Match(
                        source_id=src,
                        source_ref=f"{lg}{i}",
                        season_id=season.season_id,
                        kickoff_time=ko,
                        home_team_id=x,
                        away_team_id=y,
                        status="NS",
                    )
                )
        s.commit()
    h.api.squads |= {71: [(901, 1, "Goalkeeper"), (902, 9, "Attacker")]}
    league = {"1", "2"}
    assert set(asked(ko - timedelta(days=11))) <= league  # too early
    day = ko - timedelta(days=9)
    assert set(asked(day)) - league == {"71", "72", "73"}  # not the under-21s
    assert set(asked(day + timedelta(hours=1))) <= league  # once a day
    assert {"901", "902"} <= {r for r, *_ in _spells(h)}
    h.api.squads[71] = [(902, 9, "Attacker")]  # 901 drops out
    assert set(asked(day + timedelta(days=1))) - league == {"71", "72", "73"}
    assert [x[3] for x in _spells(h) if x[0] == "901"] == [False]
    assert set(asked(ko + timedelta(hours=1))) <= league  # nothing ahead


def test_national_squads_wait_for_march_2027(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.tick(T0)
    with Session(h.engine) as s:
        L = models.CaptureLog
        assert not s.scalars(select(L).where(L.job == "squads_due")).all()


# ------------------------------------------------------------------ D124: first odds to Discord


def _odds_calls(h: Harness) -> int:
    return sum(c.startswith("/odds") for c in h.api.calls)


def test_a_fixture_without_a_market_is_asked_every_3_hours_within_8_days(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.api.odds_offered = False
    h.tick(K - timedelta(days=13))  # the calendar job loads the fixture (after the odds step)
    seen = []
    for t in (K - timedelta(days=12), K - timedelta(days=12, hours=-4),  # beyond 8 days: daily
              K - timedelta(days=5), K - timedelta(days=5, hours=-1),  # within: every 3 hours
              K - timedelta(days=5, hours=-3, minutes=-1)):  # fmt: skip
        before = _odds_calls(h)
        h.tick(t)
        seen.append(_odds_calls(h) - before)
    assert seen == [1, 0, 1, 0, 1]
    h.api.odds_offered = True  # once a market is found, no more first-market tries
    h.tick(K - timedelta(days=4))
    before = _odds_calls(h)
    h.tick(K - timedelta(days=3, hours=20))
    assert _odds_calls(h) == before and h.captures()["initial"] == "captured"


def _forecast(h: Harness, home: float, draw: float, over: float) -> None:
    with Session(h.engine) as s:
        mid = s.scalar(select(models.Match.match_id))
        run = models.ProjectionRun(
            generated_at=T0, as_of=T0, git_commit="x", lockfile_hash="x", config_hash="x",
            component_versions={}, training_snapshot_hash="x", override_set_hash="x", seed=1,
        )  # fmt: skip
        s.add(run)
        s.flush()
        rows = [("1X2", None, "home", home), ("1X2", None, "draw", draw),
                ("1X2", None, "away", 1 - home - draw), ("OU", 2.5, "over", over),
                ("OU", 2.5, "under", 1 - over)]  # fmt: skip
        s.add_all(
            models.MarketProjection(
                projection_run_id=run.projection_run_id,
                match_id=mid,
                milestone="initial",
                market_type=m,
                line=ln,
                selection=sel,
                probability=p,
            )  # fmt: skip
            for m, ln, sel, p in rows
        )
        s.commit()


def test_first_odds_are_posted_once_with_our_forecast(tmp_path: Path) -> None:
    from adatta.capture import odds_alert

    h = Harness(tmp_path)
    posts: list[dict[str, Any]] = []

    def got(r: httpx.Request) -> httpx.Response:
        posts.append(json.loads(r.content))
        return httpx.Response(204)

    hook = httpx.Client(transport=httpx.MockTransport(got))
    on = Settings(odds_webhook_url="https://discord.test/hook", dashboard_tz="Europe/London")
    h.tick(K - timedelta(days=12))  # loads the fixture
    h.tick(K - timedelta(days=11))  # no market yet (the fake opens 8 days out)
    _forecast(h, 0.50, 0.26, 0.55)
    with Session(h.engine) as s:
        assert odds_alert.post(s, on, K - timedelta(days=12), http=hook)["posted"] == 0
    t = K - timedelta(days=5)
    h.tick(t)  # the first market, after a try that found none
    with Session(h.engine) as s:
        assert odds_alert.post(s, Settings(), t, http=hook) == {}  # no webhook: nothing
        assert posts == [] and odds_alert.pending(s, t)  # ... and nothing marked
        assert odds_alert.post(s, on, t, http=hook) == {"posted": 1, "failed": 0}
        assert odds_alert.post(s, on, t + timedelta(minutes=15), http=hook)["posted"] == 0
    assert len(posts) == 1 and posts[0]["allowed_mentions"] == {"parse": []}
    (embed,) = posts[0]["embeds"]
    assert embed["title"] == "🏳️  X · Test League" and embed["description"] == "**Tier 1**"
    assert embed["color"] == odds_alert.COLOURS["1"] and embed["footer"]["text"]
    (field,) = embed["fields"]
    assert field["name"] == "H v A"
    assert field["value"].startswith("🕒 Tue 10 Nov · 20:00 · 1 bookmaker\n```")
    rows = field["value"].split("\n")
    assert rows[2:6] == [
        "1X2     Home   Draw   Away ",
        "best    2.10*  3.40   3.60 ",  # 2.10 x 0.50 > 1: above our fair price
        "at      Pinn   Pinn   Pinn ",
        "fair    2.00   3.85   4.17 ",
    ]
    assert "O/U2.5  Over  Under " in rows and "BTTS" not in field["value"]  # no BTTS offered


def test_the_log_counts_each_request_once(tmp_path: Path) -> None:
    """The capture log's requests add up to the requests sent, a first-odds try that finds no
    market included (it was counted twice until 2026-12-11)."""
    h = Harness(tmp_path)
    sent: list[str] = []
    handler = h.api.handler

    def counted(r: httpx.Request, now: datetime) -> httpx.Response:
        sent.append(r.url.path)
        return handler(r, now)

    h.api.handler = counted  # type: ignore[method-assign,assignment]
    for t in (K - timedelta(days=12), K - timedelta(days=11), K - timedelta(days=5)):
        before = len(sent)
        h.tick(t)
        with Session(h.engine) as s:
            logged = s.scalar(select(func.sum(models.CaptureLog.requests))
                              .where(models.CaptureLog.run_at == t))  # fmt: skip
            tries = s.scalar(select(func.count()).select_from(models.CaptureLog)
                             .where(models.CaptureLog.job == "odds_initial"))  # fmt: skip
        assert logged == len(sent) - before
    assert tries and "/odds" in sent


def test_a_market_open_when_first_seen_is_not_announced_as_new(tmp_path: Path) -> None:
    from adatta.capture import odds_alert

    h = Harness(tmp_path)
    h.tick(K - timedelta(days=5))  # loads the fixture; its market is already open
    t = K - timedelta(days=5, minutes=-15)
    h.tick(t)
    with Session(h.engine) as s:
        assert h.captures()["initial"] == "captured" and odds_alert.pending(s, t) == []


def test_a_failed_post_is_retried_briefly_and_messages_keep_to_discords_limits(
    tmp_path: Path,
) -> None:
    from adatta.capture import odds_alert

    h = Harness(tmp_path)
    h.tick(K - timedelta(days=12))
    h.tick(K - timedelta(days=11))  # no market yet
    t = K - timedelta(days=5)
    h.tick(t)
    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    on = Settings(odds_webhook_url="https://discord.test/hook")
    with Session(h.engine) as s:
        assert odds_alert.post(s, on, t, http=down) == {"posted": 0, "failed": 1}
        assert len(odds_alert.pending(s, t)) == 1  # still to post
        late = t + odds_alert.LOOKBACK + timedelta(minutes=1)
        assert odds_alert.pending(s, late) == []  # never posted late
    # 30 matches in one league, 12 in eleven others: 25 fields an embed, 10 embeds a message
    ms = [odds_alert.Match(i, "Italy", "Serie A", "1", "senior", "A", "B", K) for i in range(30)]
    ms += [odds_alert.Match(100 + i, "World" if i == 0 else f"C{i:02}", "L", "2", "u21", "A",
                            "B", K) for i in range(11)]  # fmt: skip
    fields = {m.match_id: {"name": "A v B", "value": "x" * 100, "inline": False} for m in ms}
    items = odds_alert.embeds(ms, fields)
    assert len(items) == 13 and [len(e["fields"]) for e, _ in items[:4]] == [1, 1, 1, 1]
    italy = [e for e, _ in items if "Italy" in e["title"]]
    assert [len(e["fields"]) for e in italy] == [25, 5] and italy[1]["title"].endswith("(cont.)")
    assert italy[0]["title"] == "🇮🇹  Italy · Serie A"
    assert items[-1][0]["title"].startswith("🌍  World") and "U21" in items[-1][0]["description"]
    out = odds_alert.payloads(items)
    assert sorted(i for _, ids in out for i in ids) == sorted(m.match_id for m in ms)
    for p, _ in out:
        assert len(p["embeds"]) <= 10 and sum(map(odds_alert._size, p["embeds"])) <= 6000
        assert "footer" in p["embeds"][-1]
    england = "\U0001f3f4" + "".join(chr(0xE0000 + ord(c)) for c in "gbeng") + "\U000e007f"
    assert odds_alert.flag("England") == england and odds_alert.flag("Atlantis") == "🏳️"
    assert odds_alert.flag("Macedonia") == "🇲🇰" and odds_alert.flag("Andorra") == "🇦🇩"  # wave B
    assert odds_alert.flag("El-Salvador") == "🇸🇻" and odds_alert.flag("Honduras") == "🇭🇳"


def test_every_configured_country_has_a_flag() -> None:
    """A league in any config file posts with its country's flag, never the white flag."""
    from pathlib import Path

    from adatta.capture import odds_alert

    files = sorted(Path("config").glob("*competitions.yml")) + sorted(
        Path("config").glob("*history.yml"))  # fmt: skip
    countries = {c.country for f in files for c in load_competitions(str(f))}
    assert {c for c in countries if odds_alert.flag(c) == "🏳️"} == set()


def test_only_the_captured_leagues_are_polled_for_odds_and_lineups(tmp_path: Path) -> None:
    """A league whose fixture list is loaded but which is not in this tick's competitions (a
    wave waiting for its quota week, or history) gets no odds or lineup requests."""
    h = Harness(tmp_path)
    h.tick(T0)  # loads fixture 1 under league 999
    other = Competition(
        name="Other League", country="Y", league_id=998, level="senior", tier=1, priority=1,
        seasons=[2026],
    )  # fmt: skip
    h.api.calls.clear()
    h.tick(K - timedelta(minutes=30), comps=[other])
    assert not [c for c in h.api.calls if c.startswith("/odds") or "ids=" in c]
    assert h.captures() == {}
    h.tick(K - timedelta(minutes=20))  # league 999 captured again: polled
    assert [c for c in h.api.calls if c.startswith("/odds")]
    assert "lineup" in h.captures()


def test_a_results_only_league_gets_its_calendar_and_results_alone(tmp_path: Path) -> None:
    """D152 (2)(a): the second divisions are captured for fixtures and results only: no odds,
    lineups, injuries, post-match detail or squads, even with squads marked."""
    only = COMP.model_copy(update={"results_only": True})
    h = Harness(tmp_path)
    h.tick(T0, comps=[only])
    assert [c for c in h.api.calls if c.startswith("/fixtures")]  # the calendar
    assert not [
        c
        for c in h.api.calls
        if c.startswith(("/odds", "/injuries", "/players/squads", "/fixtures/statistics"))
    ]
    h.api.calls.clear()
    h.tick(K - timedelta(minutes=30), comps=[only])
    assert not [c for c in h.api.calls if c.startswith("/odds") or "ids=" in c]
    assert h.captures() == {}
    h.api.calls.clear()
    h.tick(K + timedelta(hours=3), comps=[only])  # after kickoff: the results job asks for it
    assert [c for c in h.api.calls if "ids=" in c]


def test_a_results_only_league_with_odds_gets_odds_but_no_lineups(tmp_path: Path) -> None:
    """Owner, 2026-12-24: the second divisions' odds are captured at every milestone, still with
    no lineups, injuries, detail or squads, and no lineup-confirmed snapshot is called missed."""
    only = COMP.model_copy(update={"results_only": True, "odds": True})
    h = Harness(tmp_path)
    reports = [h.tick(t, comps=[only]) for t in full_timeline()]
    assert all(r.ok for r in reports), [(r.missed, r.errors) for r in reports]
    assert [c for c in h.api.calls if c.startswith("/odds")]
    assert not [
        c
        for c in h.api.calls
        if c.startswith(("/injuries", "/players/squads", "/fixtures/statistics"))
    ]
    got = h.captures()
    assert {"initial", "T-7d", "T-24h", "T-60m", "close"} <= set(got)
    assert "lineup" not in got and all(v == "captured" for v in got.values())


def test_only_the_second_divisions_and_wave_d_second_half_are_results_only() -> None:
    from adatta.eval import p6e
    from adatta.model import tier2_live

    comps = load_competitions("config/tier2_competitions.yml")
    assert {c.league_id for c in comps} == set(tier2_live.passed_leagues())
    assert all(c.results_only and c.odds and not c.squads for c in comps)  # odds: 2026-12-24
    assert "config/tier2_competitions.yml" in CAPTURE_FILES  # switched on 2026-12-23
    # D158, 2026-12-25: wave D second half's 25 top flights, results and odds only
    second_half = load_competitions("config/p6e_capture.yml")
    assert {c.league_id for c in second_half} == {
        lg for b in p6e.load_config().bundles for lg in p6e.load_config().targets_of(b)
    }
    assert all(c.results_only and c.odds and not c.squads for c in second_half)
    assert "config/p6e_capture.yml" in CAPTURE_FILES
    # D158 parts 3-4, 2026-12-27: the failed second divisions, results only, no odds yet
    failed = load_competitions("config/tier2_failed_capture.yml")
    from adatta.model import blend

    fam = blend.families()["tier2"]
    assert {c.league_id for c in failed} == set(fam.failed(fam.conf()))
    assert all(c.results_only and not c.odds and not c.squads for c in failed)
    assert "config/tier2_failed_capture.yml" in CAPTURE_FILES
    # 2026-12-26: the 78 baseline cups and D160's youth internationals, the same way
    for path in ("config/cups_capture.yml", "config/youth_national_competitions.yml"):
        assert path in CAPTURE_FILES
        assert all(c.results_only and c.odds and not c.squads for c in load_competitions(path))
    cups = {c.league_id for c in load_competitions("config/cups_capture.yml")}
    assert cups == {c.league_id for c in load_competitions("config/baseline_cups.yml")}
    lite = ("tier2", "p6e_capture", "cups_capture", "youth_national")
    others = [c for path in CAPTURE_FILES if not any(x in path for x in lite)
              for c in load_competitions(path)]  # fmt: skip
    assert not any(c.results_only for c in others)


def test_a_league_between_editions_is_skipped_not_failed(tmp_path: Path) -> None:
    """No current season listed: with no stored fixture still to come the league is between
    editions (Paraguay's Clausura, 2026-12-23) and the calendar is skipped for the day; with
    fixtures still to come it is an error, as before."""
    h = Harness(tmp_path)
    h.tick(T0)  # loads fixture 1 (kickoff K, still to come)
    h.api.no_current = True  # type: ignore[attr-defined]
    late = K + timedelta(days=2)
    with Session(h.engine) as s:
        assert jobs._fixtures_to_come(s, COMP.league_id, T0)
        assert not jobs._fixtures_to_come(s, COMP.league_id, late)
    h.tick(T0 + timedelta(days=1))
    with Session(h.engine) as s:
        L = models.CaptureLog
        got = s.scalars(select(L.outcome).where(L.job == "calendar").order_by(L.run_at)).all()
    assert got[-1] == "error"
    h.tick(late)
    with Session(h.engine) as s:
        got = s.scalars(select(L.outcome).where(L.job == "calendar").order_by(L.run_at)).all()
    assert got[-1] == "ok"


def test_late_prices_are_recorded_apart_and_never_read_as_pre_match(tmp_path: Path) -> None:
    """Owner, 2026-12-24 ("Record as late prices"): a match that kicked off with no pre-match
    price gets the provider's last one, stored as late: the played page's labelled fallback,
    never in the pre-match market (Edge, CLV, the market-moved check)."""
    from adatta.api import market

    only = COMP.model_copy(update={"results_only": True})  # its odds were never polled
    h = Harness(tmp_path)
    h.tick(T0, comps=[only])
    later = K + timedelta(hours=3)
    with Session(h.engine) as s:
        mid = s.scalars(select(models.Match.match_id)).one()
        h.now = later
        http = httpx.Client(
            base_url="https://example.test",
            transport=httpx.MockTransport(lambda r: h.api.handler(r, h.now)),
        )
        client = ApiFootballClient(Settings(), LocalStore(tmp_path), QuotaPlanner(7500, 300),
                                   http=http, clock=lambda: h.now)  # fmt: skip
        early = jobs.capture_late(s, client, [mid], K - timedelta(minutes=5))
        assert early == {mid: "refused: not kicked off"}
        assert jobs.capture_late(s, client, [mid], later) == {mid: "captured"}
        cap = s.scalars(select(models.OddsCapture)).one()
        assert cap.snapshot_kind == jobs.LATE and cap.observed_at.replace(tzinfo=UTC) == later
        assert cap.published_at is not None and s.scalar(
            select(func.count()).select_from(models.OddsSummary)) == 0  # fmt: skip
        assert market.price_rows(s, [mid]) == []  # never a pre-match price
        assert market.market_view(s, {mid: later + timedelta(days=1)}) == {}
        got = market.late_market(s, [mid])
        assert set(got) == {mid} and got[mid][1] == cap.published_at.replace(tzinfo=UTC)
        assert jobs.capture_late(s, client, [mid], later) == {mid: "refused: already recorded"}
