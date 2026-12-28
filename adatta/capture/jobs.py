"""Snapshot capture (Phase 0 task 5; spec §7.1, §12.2–12.3, §15.2, §19.2 step 4).

`run_capture` is idempotent and safe to run on any schedule (designed for a ~15-minute
poller). Each run does only what is due, time-critical work first, because a missed window
can't be recovered and a daily job can simply run on the next tick:

  every run              lineups   fixtures within LINEUP_POLL_FROM of kickoff with no lineup
                         odds      milestone kinds that are due (capture.snapshots)
                         missed    milestone windows that passed uncaptured -> alert
                         results   final score + detail (xG) for matches that kicked off
                                    RESULT_WAIT to RESULT_WINDOW ago and aren't final (D33)
                         refits    dispatch serve.yml when a live refit is due (D33)
                         weather   Open-Meteo forecasts for upcoming matches (capture.weather);
                                    no API-Football quota
  daily per competition  calendar  current-season fixtures -> match rows, results, and a
                                    fixture_snapshot whenever kickoff/status/referee/venue
                                    changes
                         status    /injuries -> player_status_snapshot for unplayed fixtures
                         detail    post-match detail + team stats for newly finished matches
                         squads    squad lists: tier 1-2 leagues' teams, and the national
                                    sides with a match soon (D115)

A results-only competition (D152, the second divisions) gets the calendar and results jobs only.

Rows are stamped with the time the API response arrived (client.last_response_at), not the
tick's start, which can be minutes earlier on a busy run: an earlier stamp would claim the data
was known before it was. Windows and filters still use the tick's `now`.

Daily jobs stop starting once a run has used DAILY_BUDGET_S, so a backlog spreads over several
ticks and the run still finishes inside the workflow's timeout.

Odds are written only to odds_capture / odds_snapshot. They are evaluation data and are
never read by model, feature or simulation code (principle 1; enforced by a test).
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.adapters import api_football_capture as afc
from adatta.adapters import backfill, normalize
from adatta.adapters.api_football import IDS_BATCH_MAX, SOURCE_ID, ApiFootballClient
from adatta.adapters.open_meteo import OpenMeteoClient
from adatta.adapters.quota import QuotaExceeded
from adatta.capture import odds_summary, snapshots
from adatta.capture.weather import capture_weather
from adatta.config import Competition
from adatta.db import models

DAILY = timedelta(hours=20)  # "daily" jobs re-run once this long has passed since the last ok
# the injury feed is read about every 6 hours (owner, 2026-11-21): the squad panel's out
# rule reads it as the page stands; the first 15-minute tick past this re-runs it
STATUS_EVERY = timedelta(hours=5, minutes=45)
MISSED_LOOKBACK = timedelta(days=2)
DAILY_BUDGET_S = 480.0  # no new competition's daily jobs after this much of a run (timeout 14 min)
RESULT_WAIT = timedelta(hours=2)  # a result is first asked for this long after kickoff
RESULT_WINDOW = timedelta(days=3)  # and asked for again each tick until final, this long
# The 5-minute results run (owner, 2026-12-26: "aim is faster results"): results.yml asks from
# FAST_RESULT_WAIT, as a typical match ends 1h52-1h55 after kickoff; the 15-minute tick's own
# results step stays the backstop. One advisory lock keeps the two from writing the same
# match's result at once (Postgres only; a test database needs none).
FAST_RESULT_WAIT = timedelta(minutes=110)
RESULTS_LOCK = 72017334
DISPATCH_EVERY = timedelta(hours=1)  # a due refit is dispatched again after this long
# A national-team competition is captured from this long before its current season's start
# to this long after its end; outside that, only the daily /leagues check is made (D35).
# A network failure (timeout, dropped connection, 5xx after the client's retries) alerts only
# when the same step has failed on this many ticks in a row (~45 min at 15-minute ticks): a
# lone blip is retried by the next tick, which re-plans what is due. Missed milestones still
# alert through detect_missed, and any other error alerts at once.
TRANSIENT_TICKS = 3
MONITOR_EVERY = timedelta(hours=6)  # P4-b (D86): the data-quality monitors
NATIONAL_LEAD = timedelta(days=30)
NATIONAL_TAIL = timedelta(days=14)
# D115: each national side's squad list, daily while it has a match this soon
NATIONAL_SQUADS = timedelta(days=10)
NATIONAL_SQUADS_FROM = datetime(2027, 3, 1, tzinfo=UTC)


@dataclass
class CaptureReport:
    started_at: datetime
    requests: int = 0
    actions: Counter[str] = field(default_factory=Counter)
    missed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # P4 monitors: alert, never fail

    @property
    def ok(self) -> bool:
        return not self.missed and not self.errors


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _observed(client: ApiFootballClient) -> datetime:
    """Arrival time of the client's last response."""
    if client.last_response_at is None:
        raise RuntimeError("no response received yet")
    return client.last_response_at


def _log(
    session: Session, job: str, scope: str, now: datetime, outcome: str, requests: int,
    detail: str = "",
) -> None:  # fmt: skip
    session.add(
        models.CaptureLog(
            job=job, scope=scope, run_at=now, outcome=outcome, requests=requests,
            detail=detail[:500],
        )
    )  # fmt: skip


def _ran_recently(session: Session, job: str, scope: str, now: datetime,
                  within: timedelta = DAILY) -> bool:  # fmt: skip
    L = models.CaptureLog
    return (
        session.scalar(
            select(L.log_id).where(
                L.job == job, L.scope == scope, L.outcome == "ok", L.run_at > now - within
            )
        )
        is not None
    )


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500


def _error_streak(session: Session, job: str, scope: str, now: datetime) -> int:
    """How many of the step's runs just before `now` ended in an error, in a row."""
    L = models.CaptureLog
    last = session.scalars(
        select(L.outcome)
        .where(L.job == job, L.scope == scope, L.run_at < now)
        .order_by(L.run_at.desc())
        .limit(TRANSIENT_TICKS)
    ).all()
    n = 0
    for outcome in last:
        if outcome != "error":
            break
        n += 1
    return n


def _season(session: Session, comp: Competition, year: int) -> models.Season:
    db_comp = normalize.ensure_competition(
        session, league_id=comp.league_id, name=comp.name, country=comp.country,
        level=comp.level, tier=str(comp.tier), is_national=comp.national, gender=comp.gender,
    )  # fmt: skip
    return normalize.ensure_season(session, db_comp.competition_id, year)


def _current_season_row(session: Session, comp: Competition) -> models.Season | None:
    C, S = models.Competition, models.Season
    return session.scalar(
        select(S)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref == str(comp.league_id))
        .order_by(S.year.desc())
    )


def _done_by_match(session: Session, ids: list[int]) -> dict[int, set[str]]:
    """Snapshot kinds already recorded, for many matches in one query per 500 ids."""
    oc = models.OddsCapture
    out: dict[int, set[str]] = {i: set() for i in ids}
    for part in normalize.chunks(ids):
        for mid, kind in session.execute(
            select(oc.match_id, oc.snapshot_kind).where(oc.match_id.in_(part))
        ):
            out[mid].add(kind)
    return out


def _logged(session: Session, job: str, ids: list[int], since: datetime | None = None) -> set[int]:
    """Match ids that have a capture_log row for `job` (optionally since a time)."""
    L = models.CaptureLog
    out: set[int] = set()
    for part in normalize.chunks([str(i) for i in ids]):
        q = select(L.scope).where(L.job == job, L.scope.in_(part))
        if since is not None:
            q = q.where(L.run_at > since)
        out.update(int(scope) for scope in session.scalars(q))
    return out


def _alert_once(session: Session, job: str, problems: list[str], now: datetime) -> list[str]:
    """Problems not already alerted in the last day (a stale refit would otherwise fail every
    15-minute tick until the next refit). Keyed by the text before the first colon."""
    out = []
    for msg in problems:
        scope = msg.split(":")[0][:64]
        if not _ran_recently(session, job, scope, now):
            _log(session, job, scope, now, "ok", 0, msg)
            out.append(msg)
    session.commit()
    return out


# --------------------------------------------------------------------------- daily jobs


def _fixtures_to_come(session: Session, league_id: int, now: datetime) -> bool:
    """Any stored match of this provider league kicking off after `now`."""
    M, S, C = models.Match, models.Season, models.Competition
    return (
        session.scalar(
            select(M.match_id)
            .join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(C.source_ref == str(league_id), M.kickoff_time > now)
            .limit(1)
        )
        is not None
    )


def capture_calendar(
    session: Session, client: ApiFootballClient, comp: Competition, now: datetime
) -> int:
    """Refresh the current season's calendar; return fixture_snapshot rows added. A
    national-team competition outside its season's window is skipped (one request), and so
    is a league between editions: no current season listed and no stored fixture still to
    come (Paraguay's Clausura, filed under its own id, from its end to the next one's listing;
    2026-12-23). A league with fixtures still to come and no current season is an error."""
    seasons = client.league_seasons(session, comp.league_id, live=True)
    year = afc.current_season(seasons)
    if year is None:
        if not _fixtures_to_come(session, comp.league_id, now):
            return 0
        raise RuntimeError(f"/leagues reports no current season for league {comp.league_id}")
    if comp.national and not national_active(seasons, year, now):
        return 0
    fixtures = client.fixtures(session, comp.league_id, year, live=True)
    observed = _observed(client)
    season = _season(session, comp, year)
    normalize.ingest_fixtures(session, season, fixtures, comp.country)
    added = 0
    F = models.FixtureSnapshot
    states = [afc.fixture_state(fx) for fx in fixtures]
    matches = normalize.matches_by_ref(session, (str(st.fixture_id) for st in states))
    latest: dict[int, models.FixtureSnapshot] = {}
    for part in normalize.chunks([m.match_id for m in matches.values()]):
        newest = (
            select(F.match_id, func.max(F.observed_at).label("at"))
            .where(F.match_id.in_(part))
            .group_by(F.match_id)
            .subquery()
        )
        latest.update(
            (f.match_id, f)
            for f in session.scalars(
                select(F).join(
                    newest, (F.match_id == newest.c.match_id) & (F.observed_at == newest.c.at)
                )
            )
        )
    for st in states:
        match = matches.get(str(st.fixture_id))
        if match is None:
            continue
        last = latest.get(match.match_id)
        new = (st.kickoff, st.status, st.referee, st.venue_ref, st.round)
        if last is not None:
            old = (_utc(last.kickoff_time), last.status, last.referee, last.venue_ref, last.round)
            if old == new:
                continue
        session.add(
            F(
                match_id=match.match_id, source_id=SOURCE_ID, observed_at=observed,
                kickoff_time=st.kickoff, status=st.status, referee=st.referee,
                venue_ref=st.venue_ref, round=st.round,
            )
        )  # fmt: skip
        added += 1
    session.flush()
    return added


def national_active(seasons: list[dict[str, Any]], year: int, now: datetime) -> bool:
    """The current season of a national-team competition is within its capture window."""
    cur = next((x for x in seasons if int(x["year"]) == year), None)
    if cur is None or not cur.get("start") or not cur.get("end"):
        return True  # no dates given: capture rather than miss it
    start = datetime.fromisoformat(cur["start"]).replace(tzinfo=UTC)
    end = datetime.fromisoformat(cur["end"]).replace(tzinfo=UTC) + timedelta(days=1)
    return start - NATIONAL_LEAD <= now <= end + NATIONAL_TAIL


def _nothing_ahead(session: Session, season: models.Season, now: datetime) -> bool:
    M = models.Match
    return (
        session.scalar(
            select(M.match_id).where(M.season_id == season.season_id, M.kickoff_time > now)
        )
        is None
    )


def capture_status(
    session: Session, client: ApiFootballClient, comp: Competition, now: datetime
) -> Counter[str]:
    """Availability snapshot (about every 6 hours) for unplayed fixtures of the current season. A
    national-team competition with no season loaded or nothing ahead is skipped."""
    season = _current_season_row(session, comp)
    if comp.national and (season is None or _nothing_ahead(session, season, now)):
        return Counter()
    if season is None:
        raise RuntimeError("no season row yet: calendar must run first")
    # The feed can list the same player and fixture more than once; keep the last entry so
    # one run can't flip-flop a status.
    latest = {
        (a.player_ref, a.fixture_id): a
        for a in afc.parse_injuries(client.injuries(session, comp.league_id, season.year))
        if a.fixture_kickoff > now
    }
    observed = _observed(client)
    absences = list(latest.values())
    P, M = models.PlayerStatusSnapshot, models.Match
    matches = normalize.matches_by_ref(session, (str(a.fixture_id) for a in absences))
    players = normalize.players_by_ref(session, {a.player_ref: a.player_name for a in absences})
    teams = normalize.teams_by_ref(
        session, {a.team_ref: a.team_name for a in absences}, comp.country
    )
    # Every open spell for an upcoming fixture of this season, loaded once.
    open_rows = session.scalars(
        select(P)
        .join(M, M.match_id == P.match_id)
        .where(P.valid_to.is_(None), M.season_id == season.season_id, M.kickoff_time > now)
    ).all()
    open_by_key = {(r.player_id, r.match_id): r for r in open_rows}
    counts: Counter[str] = Counter()
    seen: set[tuple[int, int]] = set()
    for a in absences:
        match = matches.get(str(a.fixture_id))
        if match is None:
            counts["unknown_fixture"] += 1
            continue
        player, team = players[a.player_ref], teams[a.team_ref]
        seen.add((player.player_id, match.match_id))
        cur = open_by_key.get((player.player_id, match.match_id))
        if cur is not None and (cur.status, cur.reason) == (a.status, a.reason):
            counts["unchanged"] += 1
            continue
        if cur is not None:
            cur.valid_to = observed
            cur.superseded_at = observed
            counts["changed"] += 1
        else:
            counts["new"] += 1
        session.add(
            P(
                player_id=player.player_id, team_id=team.team_id, match_id=match.match_id,
                source_id=SOURCE_ID, observed_at=observed, valid_from=observed, status=a.status,
                reason=a.reason,
            )
        )  # fmt: skip
    # Players no longer listed for an upcoming fixture of this season: their spell has ended.
    for row in open_rows:
        if row.match_id is not None and (row.player_id, row.match_id) not in seen:
            row.valid_to = observed
            counts["cleared"] += 1
    session.flush()
    return counts


def squads_due(comp: Competition) -> bool:
    """Daily squad lists only for the leagues marked `squads` (P3-a: the five bundles'). A
    league that loses the mark keeps its open spells, current only as of its last read."""
    return comp.squads and not comp.national and comp.detail


def apply_squad(
    session: Session, team_id: int, entries: list[afc.SquadEntry], observed: datetime
) -> Counter[str]:
    """Version one team's registrations against its squad list: a listed player without an
    open spell gets one, a changed number or position supersedes the spell, an open spell
    whose player is no longer listed closes. An empty list changes nothing (a provider
    gap must not end every spell)."""
    counts: Counter[str] = Counter()
    if not entries:
        counts["empty"] += 1
        return counts
    R = models.PlayerRegistration
    players = normalize.players_by_ref(session, {e.player_ref: e.player_name for e in entries})
    open_rows = {
        r.player_id: r
        for r in session.scalars(select(R).where(R.team_id == team_id, R.valid_to.is_(None)))
    }
    listed: set[int] = set()
    for e in entries:
        pid = players[e.player_ref].player_id
        if pid in listed:  # listed twice: keep the first
            continue
        listed.add(pid)
        cur = open_rows.get(pid)
        if cur is not None and (cur.shirt_number, cur.position) == (e.number, e.position):
            counts["unchanged"] += 1
            continue
        if cur is not None:
            cur.valid_to = cur.superseded_at = observed
            counts["changed"] += 1
        else:
            counts["new"] += 1
        session.add(R(player_id=pid, team_id=team_id, source_id=SOURCE_ID, observed_at=observed,
                      valid_from=observed, shirt_number=e.number, position=e.position))  # fmt: skip
    for pid, row in open_rows.items():
        if pid not in listed:
            row.valid_to = observed
            counts["left"] += 1
    return counts


def capture_squads(
    session: Session, client: ApiFootballClient, comp: Competition, now: datetime
) -> Counter[str]:
    """Daily squad list of every team in a `squads` league's current season (Phase 3, P3-a):
    one request per team, through the quota planner like every request."""
    season = _current_season_row(session, comp)
    if season is None:
        raise RuntimeError("no season row yet: calendar must run first")
    M = models.Match
    ids = {
        t
        for h, a in session.execute(
            select(M.home_team_id, M.away_team_id).where(M.season_id == season.season_id)
        )
        for t in (h, a)
    }
    return read_squads(session, client, ids)


def read_squads(session: Session, client: ApiFootballClient, ids: Iterable[int]) -> Counter[str]:
    """These teams' squad lists, one request each. A national side's are read only around its
    matches (D115), so its spells stay open in between: a list is current only where one was
    read within the day. No model reads them."""
    T = models.Team
    counts: Counter[str] = Counter()
    for team in session.scalars(select(T).where(T.team_id.in_(list(ids))).order_by(T.team_id)):
        if not team.source_ref.isdigit():
            counts["no_provider_id"] += 1
            continue
        entries = afc.parse_squad(client.squad(session, int(team.source_ref)))
        counts.update(apply_squad(session, team.team_id, entries, _observed(client)))
        counts["teams"] += 1
    return counts


def national_squads_due(session: Session, now: datetime) -> dict[str, list[int]]:
    """By confederation, the senior men's national sides with a match within NATIONAL_SQUADS,
    for the confederations whose squad lists haven't been read today (D115)."""
    from adatta.model import national

    M, S, C = models.Match, models.Season, models.Competition
    soon = session.execute(
        select(M.home_team_id, M.away_team_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.is_national, M.kickoff_time > now, M.kickoff_time <= now + NATIONAL_SQUADS)
    ).all()  # fmt: skip
    todo = [c for c in national.CONFS if not _ran_recently(session, "squads", _conf(c), now)]
    if not soon or not todo:
        return {}
    side = national.sides(session)
    out: dict[str, list[int]] = {}
    for t in sorted({t for pair in soon for t in pair}):
        if side.get(t) in todo:
            out.setdefault(side[t], []).append(t)
    return out


def _conf(confederation: str) -> str:
    return f"national {confederation}"  # the squads step's scope


def capture_detail(session: Session, client: ApiFootballClient, comp: Competition) -> int:
    """Daily: post-match detail (lineups, events, statistics incl. xG) for finished matches of
    the current season that lack it, 20 per request; team stats are parsed as they arrive."""
    season = _current_season_row(session, comp)
    if season is None and comp.national:
        return 0  # not in its capture window yet
    if season is None:
        raise RuntimeError("no season row yet: calendar must run first")
    return backfill.fetch_detail(session, client, season, lambda: None)


# --------------------------------------------------------------------------- per-match jobs


def results_lock(session: Session, wait: bool) -> bool:
    """Take the results lock for this transaction (released at commit); `wait=False` gives up
    at once and says so. Only on Postgres."""
    from sqlalchemy import text

    if session.get_bind().dialect.name != "postgresql":
        return True
    if wait:
        session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": RESULTS_LOCK})
        return True
    got = session.scalar(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": RESULTS_LOCK})
    return bool(got)


def capture_results(
    session: Session, client: ApiFootballClient, comps: list[Competition], now: datetime,
    wait: timedelta = RESULT_WAIT,
) -> int:  # fmt: skip
    """Every tick: the final score and detail (team stats incl. xG, coaches) of matches that
    kicked off RESULT_WAIT to RESULT_WINDOW ago and aren't final yet, 20 per /fixtures?ids
    request, so a results-triggered refit (D33) has them within the hour. The daily calendar
    refresh stays the backstop. Returns the number of matches that are now final. `wait`:
    the 5-minute results run asks from FAST_RESULT_WAIT."""
    M, S, C, D = models.Match, models.Season, models.Competition, models.MatchDetail
    country = {str(c.league_id): c.country for c in comps}
    rows = session.execute(
        select(M, S, C.source_ref)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_id == SOURCE_ID, C.source_ref.in_(list(country)),
               M.kickoff_time <= now - wait, M.kickoff_time >= now - RESULT_WINDOW)
    ).all()  # fmt: skip
    open_ = {int(m.source_ref): (m, season, ref) for m, season, ref in rows
             if m.status not in normalize.FINISHED and m.status not in afc.NO_MATCH}  # fmt: skip
    refs = sorted(open_)
    got: list[tuple[dict[str, Any], str, datetime]] = []  # (fixture, storage key, observed)
    for i in range(0, len(refs), IDS_BATCH_MAX):
        batch = client.fixtures_by_ids(session, refs[i : i + IDS_BATCH_MAX], live=True)
        key, observed = client.last_storage_key or "", _observed(client)
        got += [(f, key, observed) for f in batch if int(f["fixture"]["id"]) in open_]
    by_season: dict[int, list[dict[str, Any]]] = {}
    for f, _, _ in got:
        by_season.setdefault(open_[int(f["fixture"]["id"])][1].season_id, []).append(f)
    for fxs in by_season.values():  # one batched upsert per season, not per fixture
        _, season, league = open_[int(fxs[0]["fixture"]["id"])]
        normalize.ingest_fixtures(session, season, fxs, country[league])
    done = [(f, k, o) for f, k, o in got if f["fixture"]["status"]["short"] in normalize.FINISHED]
    ids = [open_[int(f["fixture"]["id"])][0].match_id for f, _, _ in done]
    have = set(session.scalars(select(D.match_id).where(D.match_id.in_(ids)))) if ids else set()
    for f, key, observed in done:
        m = open_[int(f["fixture"]["id"])][0]
        if m.match_id not in have:
            backfill.record_detail(session, m.match_id, f, key, observed)
    session.flush()
    return len(done)


def dispatch_refits(
    session: Session, now: datetime, refits_due: Callable[[datetime], list[str]],
    dispatch: Callable[[], None], job: str = "refit_dispatched",
) -> str:  # fmt: skip
    """Start serve.yml when a live refit is due (D33), at most once per DISPATCH_EVERY: the
    serve run refits everything due, so one dispatch covers every bundle. National trigger
    refits (D78) dispatch national_serve.yml the same way, logged under their own `job`."""
    todo = refits_due(now)
    if not todo:
        return "nothing due"
    L = models.CaptureLog
    last = session.scalar(select(func.max(L.run_at)).where(L.job == job, L.outcome == "ok"))
    if last is not None and _utc(last) > now - DISPATCH_EVERY:
        return f"due, dispatched at {_utc(last):%H:%M}: {', '.join(todo)}"
    dispatch()
    _log(session, job, "all", now, "ok", 0, ", ".join(todo))
    return f"dispatched: {', '.join(todo)}"


def _with_lineup(session: Session, ids: list[int]) -> set[int]:
    L = models.LineupSnapshot
    out: set[int] = set()
    for part in normalize.chunks(ids):
        out.update(session.scalars(select(L.match_id).where(L.match_id.in_(part))))
    return out


def _upcoming(session: Session, now: datetime, until: timedelta,
              leagues: Iterable[int] | None = None) -> list[models.Match]:  # fmt: skip
    """Matches kicking off in (now, now + until], in `leagues` (provider league ids) if given.
    The capture tick passes its captured leagues: a league whose fixture list is loaded ahead
    of its live capture (history, or a wave waiting for its quota week) is not polled."""
    M = models.Match
    q = _in_leagues(select(M).where(M.kickoff_time > now, M.kickoff_time <= now + until), leagues)
    rows = session.scalars(q.order_by(M.kickoff_time)).all()
    return [m for m in rows if m.status not in afc.NO_MATCH]


def _in_leagues(q: Any, leagues: Iterable[int] | None) -> Any:
    """`q` (a select of matches) limited to `leagues` (provider league ids); None keeps all."""
    if leagues is None:
        return q
    M, S, C = models.Match, models.Season, models.Competition
    return (q.join(S, S.season_id == M.season_id)
            .join(C, C.competition_id == S.competition_id)
            .where(C.source_ref.in_(sorted({str(x) for x in leagues}))))  # fmt: skip


def capture_lineups(session: Session, client: ApiFootballClient, now: datetime,
                    leagues: Iterable[int] | None = None) -> list[int]:  # fmt: skip
    """Poll fixtures close to kickoff that have no lineup yet; return match ids newly confirmed."""
    soon = [m for m in _upcoming(session, now, snapshots.LINEUP_POLL_FROM, leagues)
            if m.status != "TBD"]  # fmt: skip
    have = _with_lineup(session, [m.match_id for m in soon])
    pending = [m for m in soon if m.match_id not in have]
    by_ref = {int(m.source_ref): m for m in pending}
    confirmed: list[int] = []
    refs = sorted(by_ref)
    found: list[tuple[models.Match, list[afc.Lineup], datetime]] = []
    for i in range(0, len(refs), IDS_BATCH_MAX):
        batch = client.fixtures_by_ids(session, refs[i : i + IDS_BATCH_MAX], live=True)
        observed = _observed(client)
        for fx in batch:
            match = by_ref.get(afc.fixture_state(fx).fixture_id)
            lineups = afc.parse_lineups(fx)
            if match is not None and lineups:
                found.append((match, lineups, observed))
    teams = normalize.teams_by_ref(
        session, {lu.team_ref: lu.team_ref for _, lus, _ in found for lu in lus}
    )
    for match, lineups, observed in found:
        for lu in lineups:
            team = teams[lu.team_ref]
            session.add(
                models.LineupSnapshot(
                    match_id=match.match_id, team_id=team.team_id, source_id=SOURCE_ID,
                    observed_at=observed, formation=lu.formation, coach_ref=lu.coach_ref,
                    coach_name=lu.coach_name, starters=lu.starters,
                    substitutes=lu.substitutes,
                )
            )  # fmt: skip
        confirmed.append(match.match_id)
    for m in pending:
        _log(session, "lineups", str(m.match_id), now, "ok", 0,
             "confirmed" if m.match_id in confirmed else "not yet")  # fmt: skip
    session.flush()
    return confirmed


def _record_capture(
    session: Session, match_id: int, kinds: Iterable[str], odds: dict[str, Any] | None,
    key: str | None, now: datetime,
) -> None:  # fmt: skip
    published = afc.odds_published_at(odds) if odds else None
    prices = afc.parse_odds(odds) if odds else []
    for kind in kinds:
        cap = models.OddsCapture(
            match_id=match_id, source_id=SOURCE_ID, snapshot_kind=kind,
            status="captured" if odds else "no_market", observed_at=now,
            published_at=published, storage_key=key, n_bookmakers=afc.n_bookmakers(odds),
        )  # fmt: skip
        session.add(cap)
        session.flush()
        session.add_all(
            models.OddsSnapshot(
                match_id=match_id, source_id=SOURCE_ID, capture_id=cap.capture_id,
                bookmaker=p.bookmaker, market=p.market, line=p.line, selection=p.selection,
                decimal_odds=p.decimal_odds, snapshot_kind=kind, observed_at=now,
                published_at=published,
            )
            for p in prices
        )  # fmt: skip
        if odds:  # D81: every other served market, summarised per selection
            session.add_all(odds_summary.rows_for(odds, cap, match_id, kind, now))


LATE = "late"  # a price fetched after kickoff (owner, 2026-12-24); never a capture milestone


def capture_late(session: Session, client: ApiFootballClient, match_ids: Iterable[int],
                 now: datetime) -> dict[int, str]:  # fmt: skip
    """Owner, 2026-12-24 ("Record as late prices"): the provider's last pre-match prices of
    matches that kicked off with no pre-match market captured, fetched now. Stored as LATE
    (observed_at now, published_at the provider's update time): every reader that takes prices
    at or before kickoff, Edge and CLV among them, never sees one, and they get no odds_summary
    rows. Returns {match: "captured" | "no market" | "refused: why"}."""
    out: dict[int, str] = {}
    for mid in match_ids:
        m = session.get(models.Match, mid)
        if m is None or _utc(m.kickoff_time) > now or m.status in afc.NO_MATCH:
            out[mid] = "refused: not kicked off"
            continue
        pre = session.scalars(select(models.OddsCapture.capture_id).where(
            models.OddsCapture.match_id == mid, models.OddsCapture.status == "captured",
            models.OddsCapture.observed_at < m.kickoff_time)).first()  # fmt: skip
        if pre is not None:
            out[mid] = "refused: a pre-match price was captured"
            continue
        if session.scalars(select(models.OddsCapture.capture_id).where(
                models.OddsCapture.match_id == mid,
                models.OddsCapture.snapshot_kind == LATE)).first() is not None:  # fmt: skip
            out[mid] = "refused: already recorded"
            continue
        odds = client.odds(session, int(m.source_ref))
        if odds is None or afc.n_bookmakers(odds) == 0:
            out[mid] = "no market"
            continue
        published = afc.odds_published_at(odds)
        cap = models.OddsCapture(
            match_id=mid, source_id=SOURCE_ID, snapshot_kind=LATE, status="captured",
            observed_at=now, published_at=published, storage_key=client.last_storage_key,
            n_bookmakers=afc.n_bookmakers(odds),
        )  # fmt: skip
        session.add(cap)
        session.flush()
        session.add_all(
            models.OddsSnapshot(
                match_id=mid, source_id=SOURCE_ID, capture_id=cap.capture_id,
                bookmaker=p.bookmaker, market=p.market, line=p.line, selection=p.selection,
                decimal_odds=p.decimal_odds, snapshot_kind=LATE, observed_at=now,
                published_at=published,
            )
            for p in afc.parse_odds(odds)
        )  # fmt: skip
        session.commit()
        out[mid] = "captured"
    return out


def capture_odds(
    session: Session,
    client: ApiFootballClient,
    now: datetime,
    lineup_confirmed: set[int],
    leagues: Iterable[int] | None = None,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    # Plain values: the per-match commit below expires ORM objects, and reloading them would
    # cost a database round trip per fixture.
    upcoming = [
        (m.match_id, int(m.source_ref), m.status, _utc(m.kickoff_time))
        for m in _upcoming(session, now, snapshots.INITIAL_HORIZON, leagues)
    ]
    ids = [match_id for match_id, *_ in upcoming]
    done_by = _done_by_match(session, ids)
    tried = _logged(session, "odds_initial", ids, since=now - DAILY)
    tried_lately = _logged(session, "odds_initial", ids, since=now - snapshots.INITIAL_RECHECK)
    for match_id, fixture_ref, status, kickoff in upcoming:
        done = done_by[match_id]
        kinds = [] if status == "TBD" else snapshots.due_kinds(kickoff, now, done)
        if match_id in lineup_confirmed and "lineup" not in done:
            kinds.append("lineup")
        soon = kickoff - now <= snapshots.INITIAL_SOON  # D124: rechecked every 3 hours
        want_initial = "initial" not in done and match_id not in (tried_lately if soon else tried)
        if not kinds and not want_initial:
            continue
        odds = client.odds(session, fixture_ref)
        observed = _observed(client)
        if observed >= kickoff:
            continue  # kicked off while this tick ran: no pre-match label fits; next tick reports
        # A window can close between the tick's start and the response: never label late.
        still_open = set(snapshots.due_kinds(kickoff, observed, done))
        kinds = [k for k in kinds if k in still_open or k not in snapshots.TIMED]
        has_market = afc.n_bookmakers(odds) > 0
        if "initial" not in done and has_market:
            kinds.insert(0, "initial")
        elif want_initial:
            # 0 requests: this one is already in the "odds" step's count (it was counted twice
            # until 2026-12-11, so the ops quota page read about a fifth high)
            _log(session, "odds_initial", str(match_id), now, "ok", 0, "no market yet")
        if kinds:
            _record_capture(
                session, match_id, kinds, odds if has_market else None, client.last_storage_key,
                observed,
            )  # fmt: skip
            for k in kinds:
                counts[f"{k}:{'captured' if has_market else 'no_market'}"] += 1
        session.commit()  # a later failure or a timeout must not lose this window
    session.flush()
    return counts


def detect_missed(session: Session, now: datetime, leagues: Iterable[int] | None = None,
                  lineups: bool = True) -> list[str]:  # fmt: skip
    """Record and return milestones whose window passed without a capture row, in `leagues`
    if given (the captured leagues: an uncaptured one is never polled, so never missed).
    `lineups` False: those leagues' lineups are not polled (results-only leagues with odds),
    so no lineup-confirmed snapshot was expected."""
    M, F = models.Match, models.FixtureSnapshot
    matches = session.scalars(
        _in_leagues(select(M).where(
            M.kickoff_time > now - MISSED_LOOKBACK, M.kickoff_time <= now + timedelta(days=8)
        ), leagues)
    ).all()  # fmt: skip
    matches = [m for m in matches if m.status not in afc.NO_MATCH and m.status != "TBD"]
    ids = [m.match_id for m in matches]
    first_seen_by: dict[int, datetime] = {}
    for part in normalize.chunks(ids):
        first_seen_by.update(
            (mid, at)
            for mid, at in session.execute(
                select(F.match_id, func.min(F.observed_at))
                .where(F.match_id.in_(part))
                .group_by(F.match_id)
            )
        )
    done_by = _done_by_match(session, ids)
    polled_lineups = _logged(session, "lineups", ids)
    out: list[str] = []
    for match in matches:
        first_seen = first_seen_by.get(match.match_id)
        if first_seen is None:
            continue  # not captured through the calendar job; nothing was expected
        kickoff = _utc(match.kickoff_time)
        done = done_by[match.match_id]
        for kind in snapshots.missed_kinds(kickoff, now, done, _utc(first_seen)):
            if kind == "lineup" and not lineups:
                continue
            if kind == "initial":
                status = "no_market"  # no capture ever found a market before kickoff
            elif kind == "lineup":
                polled = match.match_id in polled_lineups
                status = "not_published" if polled else "missed"
            else:
                status = "missed"
            session.add(
                models.OddsCapture(
                    match_id=match.match_id, source_id=SOURCE_ID, snapshot_kind=kind,
                    status=status, observed_at=now, n_bookmakers=0,
                )
            )  # fmt: skip
            if status == "missed":
                msg = f"match {match.source_ref} kickoff {kickoff:%Y-%m-%d %H:%M}Z: {kind} missed"
                _log(session, "odds", str(match.match_id), now, "missed", 0, msg)
                out.append(msg)
    session.flush()
    return out


# --------------------------------------------------------------------------- orchestration


def run_capture(
    session: Session, client: ApiFootballClient, comps: list[Competition],
    now: datetime | None = None, daily_budget_s: float = DAILY_BUDGET_S,
    clock: Callable[[], float] = time.monotonic, weather: OpenMeteoClient | None = None,
    projector: Callable[[datetime], Any] | None = None,
    refits_due: Callable[[datetime], list[str]] | None = None,
    dispatch: Callable[[], None] | None = None,
    national: Callable[[datetime], Any] | None = None,
    c2: Callable[[datetime], Any] | None = None,
    lineup_j: Callable[[datetime], Any] | None = None,
    cards: Callable[[datetime], Any] | None = None,
    national_travel: Callable[[datetime], Any] | None = None,
    national_regulars: Callable[[datetime], Any] | None = None,
    c2_laplace: Callable[[datetime], Any] | None = None,
    goal_walk: Callable[[datetime], Any] | None = None,
    uefa: Callable[[datetime], Any] | None = None,
    playoffs: Callable[[datetime], Any] | None = None,
    tie_trial: Callable[[datetime], Any] | None = None,
    national_refits_due: Callable[[datetime], list[str]] | None = None,
    national_dispatch: Callable[[], None] | None = None,
    monitor: Callable[[datetime], list[str]] | None = None,
    monitor_alerts: bool = False,
    odds_post: Callable[[datetime], dict[str, int]] | None = None,
) -> CaptureReport:  # fmt: skip
    now = now or datetime.now(UTC)
    started = clock()
    report = CaptureReport(started_at=now)
    start_requests = client.requests_made

    def step(job: str, scope: str, fn: Any) -> Any:
        before = client.requests_made
        try:
            result = fn()
            _log(session, job, scope, now, "ok", client.requests_made - before, str(result))
            session.commit()
            return result
        except QuotaExceeded as exc:
            session.rollback()
            report.errors.append(f"{job} {scope}: quota: {exc}")
            raise
        except Exception as exc:  # one failing competition must not stop the others
            session.rollback()
            streak = _error_streak(session, job, scope, now) + 1
            _log(session, job, scope, now, "error", client.requests_made - before, str(exc))
            session.commit()
            if _transient(exc) and streak < TRANSIENT_TICKS:
                report.actions[f"{job}_transient"] += 1  # the next tick retries it
            else:
                report.errors.append(f"{job} {scope}: {type(exc).__name__}: {exc}")
            return None

    try:
        # only the captured leagues are polled; a results-only league (D152) for its results,
        # and for odds where marked (2026-12-24), never for lineups
        leagues = {c.league_id for c in comps if not c.results_only}
        odds_only = {c.league_id for c in comps if c.results_only and c.odds}
        confirmed = step("lineups", "all",
                         lambda: capture_lineups(session, client, now, leagues)) or []  # fmt: skip
        odds = step(
            "odds",
            "all",
            lambda: capture_odds(session, client, now, set(confirmed), leagues | odds_only),
        )
        report.actions.update(odds or {})
        report.actions["lineups_confirmed"] += len(confirmed)
        report.missed = step("missed", "all", lambda: detect_missed(session, now, leagues)) or []
        if odds_only:
            report.missed += (
                step(
                    "missed",
                    "odds_only",
                    lambda: detect_missed(session, now, odds_only, lineups=False),
                )
                or []
            )
        final = step("results", "all", lambda: results_lock(session, True)
                     and capture_results(session, client, comps, now))  # fmt: skip
        report.actions["results_final"] += final or 0
        if refits_due is not None and dispatch is not None:
            step("refits", "all", lambda: dispatch_refits(session, now, refits_due, dispatch))
        if national_refits_due is not None and national_dispatch is not None:  # D78
            step("national_refits", "all", lambda: dispatch_refits(
                session, now, national_refits_due, national_dispatch,
                job="national_refit_dispatched"))  # fmt: skip
        if projector is not None:  # milestone projections (adatta.sim.serve): no API requests
            proj = step("project", "all", lambda: projector(now))
            if proj is not None:
                report.actions.update({f"projected_{k}": v for k, v in proj.written.items()})
                report.actions["projected_no_refit"] += proj.no_refit
                report.errors += _alert_once(session, "serve_alert", proj.problems, now)
        if national is not None:  # Stage D v1 (adatta.sim.national_serve): no API requests
            nat = step("project_national", "all", lambda: national(now))
            if nat is not None:
                report.actions.update({f"national_{k}": v for k, v in nat.written.items()})
                report.actions["national_no_refit"] += nat.no_refit
                report.errors += _alert_once(session, "national_alert", nat.problems, now)
        if c2 is not None:  # C2 step 3 (adatta.sim.c2_serve, D54): no API requests
            c2r = step("project_c2", "all", lambda: c2(now))
            if c2r is not None:
                report.actions.update({f"c2_{k}": v for k, v in c2r.written.items()})
                report.actions["c2_no_refit"] += c2r.no_refit
                report.errors += _alert_once(session, "c2_alert", c2r.problems, now)
        if lineup_j is not None:  # P3-j step 3 (adatta.sim.lineup_j_shadow): shadow, no API
            lj = step("lineup_j_shadow", "all", lambda: lineup_j(now))
            if lj is not None:
                report.actions.update({f"lineup_j_{k}": v for k, v in lj.written.items()})
                report.actions["lineup_j_no_pair"] += lj.no_pair
                report.errors += _alert_once(session, "lineup_j_alert", lj.problems, now)
        if cards is not None:  # P3b-6 / D74 revised (adatta.sim.cards_shadow): shadow, no API
            cs = step("cards_shadow", "all", lambda: cards(now))
            if cs is not None:
                report.actions.update({f"cards_{k}": v for k, v in cs.written.items()})
                report.actions["cards_no_refit"] += cs.no_refit
                report.errors += _alert_once(session, "cards_alert", cs.problems, now)
        if national_travel is not None:  # D126 (adatta.sim.national_travel_shadow): shadow
            nts = step("national_travel_shadow", "all", lambda: national_travel(now))
            if nts is not None:
                report.actions.update({f"national_travel_{k}": v for k, v in nts.written.items()})
                report.actions["national_travel_no_pair"] += nts.no_pair
                report.errors += _alert_once(session, "national_travel_alert", nts.problems, now)
        if national_regulars is not None:  # D115 (adatta.sim.national_regulars_shadow): shadow
            nrs = step("national_regulars_shadow", "all", lambda: national_regulars(now))
            if nrs is not None:
                report.actions.update({f"national_regulars_{k}": v for k, v in nrs.written.items()})
                report.actions["national_regulars_no_pair"] += nrs.no_pair
                report.errors += _alert_once(session, "national_regulars_alert", nrs.problems, now)
        if c2_laplace is not None:  # D125 (adatta.sim.c2_laplace_shadow): shadow, no API
            cls = step("c2_laplace_shadow", "all", lambda: c2_laplace(now))
            if cls is not None:
                report.actions.update({f"c2_laplace_{k}": v for k, v in cls.written.items()})
                report.actions["c2_laplace_no_pair"] += cls.no_pair
                report.errors += _alert_once(session, "c2_laplace_alert", cls.problems, now)
        if goal_walk is not None:  # D137 (adatta.sim.goal_walk_shadow): shadow, no API
            gws = step("goal_walk_shadow", "all", lambda: goal_walk(now))
            if gws is not None:
                report.actions.update({f"goal_walk_{k}": v for k, v in gws.written.items()})
                report.actions["goal_walk_no_pair"] += gws.no_pair
                report.errors += _alert_once(session, "goal_walk_alert", gws.problems, now)
        if uefa is not None:  # D111 (adatta.sim.uefa_trial): trial forecasts, no API requests
            ut = step("uefa_trial", "all", lambda: uefa(now))
            if ut is not None:
                report.actions.update({f"uefa_trial_{k}": v for k, v in ut.written.items()})
                report.actions["uefa_trial_no_refit"] += ut.no_refit
                report.errors += _alert_once(session, "uefa_trial_alert", ut.problems, now)
        if playoffs is not None:  # D129 (adatta.sim.playoff_trial): trial forecasts, no API
            pt = step("playoff_trial", "all", lambda: playoffs(now))
            if pt is not None:
                report.actions.update({f"playoff_trial_{k}": v for k, v in pt.written.items()})
                report.actions["playoff_trial_no_refit"] += pt.no_refit
                report.errors += _alert_once(session, "playoff_trial_alert", pt.problems, now)
        if tie_trial is not None:  # D131 (adatta.sim.tie_trial): club ties' P(advance), no API
            tt = step("tie_trial", "all", lambda: tie_trial(now))
            if tt is not None:
                report.actions.update({f"tie_trial_{k}": v for k, v in tt.written.items()})
                report.errors += _alert_once(session, "tie_trial_alert", tt.problems, now)
        if odds_post is not None:  # D124: first markets to Discord, after the projections above
            posted = step("odds_alert_post", "all", lambda: odds_post(now))
            report.actions.update({f"odds_alert_{k}": v for k, v in (posted or {}).items()})
        if monitor is not None and not _ran_recently(session, "monitor", "all", now, MONITOR_EVERY):
            # P4-b (D86): logged every run; alerted (once a day per problem) when switched on
            found = step("monitor", "all", lambda: monitor(now)) or []
            report.actions["monitor_problems"] += len(found)
            if monitor_alerts:
                report.warnings += _alert_once(session, "monitor_alert", found, now)
        if weather is not None:
            w = step("weather", "all", lambda: capture_weather(session, weather, now))
            report.actions.update({f"weather_{k}": v for k, v in (w or {}).items()})
        for comp in comps:
            scope = str(comp.league_id)
            if clock() - started >= daily_budget_s:
                report.actions["daily_deferred"] += 1  # picked up by the next tick
                continue
            if not _ran_recently(session, "calendar", scope, now):
                n = step(
                    "calendar", scope, lambda c=comp: capture_calendar(session, client, c, now)
                )
                report.actions["calendar"] += 1 if n is not None else 0
            if comp.results_only:  # D152 (2)(a): the calendar and the results job only
                continue
            if not _ran_recently(session, "status", scope, now, STATUS_EVERY):
                step("status", scope, lambda c=comp: capture_status(session, client, c, now))
            if not _ran_recently(session, "detail", scope, now):
                step("detail", scope, lambda c=comp: capture_detail(session, client, c))
            if squads_due(comp) and not _ran_recently(session, "squads", scope, now):
                step("squads", scope, lambda c=comp: capture_squads(session, client, c, now))
        if now >= NATIONAL_SQUADS_FROM:
            due = step("squads_due", "national", lambda: national_squads_due(session, now)) or {}
            for conf, ids in due.items():
                if clock() - started >= daily_budget_s:
                    report.actions["daily_deferred"] += 1
                    continue
                step("squads", _conf(conf), lambda i=ids: read_squads(session, client, i))
    except QuotaExceeded:
        pass
    report.requests = client.requests_made - start_requests
    return report


def run_results(
    session: Session, client: ApiFootballClient, comps: list[Competition],
    now: datetime | None = None,
) -> tuple[str, int]:  # fmt: skip
    """The 5-minute results run (results.yml): only the results step, from FAST_RESULT_WAIT,
    logged as `results_fast`. Skips when the full tick holds the lock. Returns (what it did,
    requests); raises on quota or a job error, so the workflow fails visibly."""
    now = now or datetime.now(UTC)
    before = client.requests_made
    try:
        if not results_lock(session, wait=False):
            session.rollback()
            return "busy: the full tick is writing results", 0
        final = capture_results(session, client, comps, now, wait=FAST_RESULT_WAIT)
        _log(session, "results_fast", "all", now, "ok", client.requests_made - before,
             str(final))  # fmt: skip
        session.commit()
    except Exception as exc:
        session.rollback()
        _log(session, "results_fast", "all", now, "error", client.requests_made - before,
             str(exc))  # fmt: skip
        session.commit()
        raise
    return f"{final} final", client.requests_made - before
