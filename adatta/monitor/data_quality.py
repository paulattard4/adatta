"""P4-b (D86; spec §4.5): freshness and score-sanity checks over stored rows. 0 API requests.

Each check returns problem lines "<key>: <detail>". The key (the text before the first colon)
is what `capture.jobs._alert_once` deduplicates on, so one ongoing problem alerts at most once
a day. Details name provider ids (fixture, league), never team or player names, and go to the
webhook only; the public Actions log carries the summary line.

Freshness
  overdue    a captured league's match kicked off more than RESULT_OVERDUE ago, within
             OVERDUE_LOOKBACK, and is still not final (status not started or in play)
  calendar   a captured league whose daily calendar refresh last succeeded more than
             CALENDAR_STALE ago (the calendar loads next week's fixtures, so this is also
             "next week's fixture calendar is not loaded")
Score sanity, on current result rows (superseded_at is null)
  negative   a goal count below 0
  half       half-time goals above normal-time goals for a side
  et         extra-time goals on a match whose status says it ended in normal time (FT)
  pens       a shoot-out on a match whose status is not PEN
  aet        status AET without extra-time goals, where the normal-time score is stored
Provider gaps, counted by the replay and never alerted (early cup rounds, mostly the Coupe
de France: the provider sends a PEN status with `"penalty": null`, or no score at all):
  noscore    a final match whose current result has no normal-time score
  nopens     status PEN with a normal-time score but no shoot-out score
Not checked: "extra time only when level". Second legs of two-legged ties go to extra time
on a level aggregate, so it isn't an invariant of one match.
  missing    a final status (FT, AET, PEN) with no current result
  unplayed   a current result on a match whose status is not started or not played
  versions   more than one current result row for a match
  status     a status code outside the provider's documented set
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import ColumnElement, Select, func, or_, select, true
from sqlalchemy.orm import Session

from adatta.db import models

FINAL = ("FT", "AET", "PEN")
PENDING = ("TBD", "NS", "1H", "HT", "2H", "ET", "BT", "P", "SUSP", "INT", "LIVE")
NOT_PLAYED = ("PST", "CANC", "Canc")  # "Canc" is a provider variant (features.context)
# API-Football's documented short statuses, plus the provider's "Canc" variant
KNOWN_STATUSES = frozenset(FINAL + PENDING + NOT_PLAYED + ("ABD", "AWD", "WO"))

# A result is overdue only for a match with a fixed kickoff: "TBD" (time to be defined) carries
# a placeholder date, and the provider can flip a postponed match between PST and TBD
AWAITING_RESULT = tuple(s for s in PENDING if s != "TBD")

RESULT_OVERDUE = timedelta(hours=6)
OVERDUE_LOOKBACK = timedelta(days=7)
CALENDAR_STALE = timedelta(hours=36)
SANITY_LOOKBACK = timedelta(days=30)  # the live check: problems on recent matches only
SHOW = 10  # ids listed per problem line


@dataclass(frozen=True)
class Finding:
    check: str
    refs: tuple[str, ...]  # provider ids (fixture or league)

    def line(self, noun: str = "match") -> str:
        shown = ", ".join(self.refs[:SHOW]) + (" ..." if len(self.refs) > SHOW else "")
        return f"{self.check}: {len(self.refs)} {noun}(es): {shown}"


def _refs(rows: Iterable[object]) -> tuple[str, ...]:
    return tuple(sorted({str(r) for r in rows}))


def _league_matches(league_ids: Iterable[int]) -> Select[Any]:
    C, S, M = models.Competition, models.Season, models.Match
    ids = [str(i) for i in league_ids]
    return (
        select(M.source_ref)
        .join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_(ids))
    )


# --------------------------------------------------------------------------- freshness


def overdue_results(session: Session, league_ids: Iterable[int], now: datetime) -> list[Finding]:
    M = models.Match
    q = _league_matches(league_ids).where(
        M.status.in_(AWAITING_RESULT),
        M.kickoff_time < now - RESULT_OVERDUE,
        M.kickoff_time >= now - OVERDUE_LOOKBACK,
    )
    refs = _refs(session.scalars(q))
    return [Finding("fresh overdue", refs)] if refs else []


def stale_calendars(session: Session, league_ids: Iterable[int], now: datetime) -> list[Finding]:
    L = models.CaptureLog
    ids = [str(i) for i in league_ids]
    last = dict(
        session.execute(
            select(L.scope, func.max(L.run_at))
            .where(L.job == "calendar", L.outcome == "ok", L.scope.in_(ids))
            .group_by(L.scope)
        ).all()
    )
    stale = [i for i in ids if i in last and _aware(last[i]) < now - CALENDAR_STALE]
    never = [i for i in ids if i not in last]
    out = []
    if stale:
        out.append(Finding("fresh calendar", _refs(stale)))
    if never:
        out.append(Finding("fresh calendar never", _refs(never)))
    return out


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- score sanity


def score_findings(session: Session, since: datetime | None = None) -> list[Finding]:
    """Every sanity check; `since` limits them to matches kicking off from then (the live
    check), None to all of history (the replay)."""
    M, R = models.Match, models.MatchResult
    cur = R.superseded_at.is_(None)
    when: ColumnElement[bool] = M.kickoff_time >= since if since is not None else true()

    def matches(*conds: ColumnElement[bool]) -> tuple[str, ...]:
        q = select(M.source_ref).join(R, R.match_id == M.match_id).where(cur, when, *conds)
        return _refs(session.scalars(q))

    checks: dict[str, tuple[str, ...]] = {
        "sanity negative": matches(
            or_(
                R.home_goals_nt < 0,
                R.away_goals_nt < 0,
                R.home_goals_ht < 0,
                R.away_goals_ht < 0,
                R.home_goals_et < 0,
                R.away_goals_et < 0,
            )  # fmt: skip
        ),
        "sanity half": matches(
            or_(R.home_goals_ht > R.home_goals_nt, R.away_goals_ht > R.away_goals_nt)
        ),
        "sanity et": matches(
            or_(R.home_goals_et.is_not(None), R.away_goals_et.is_not(None)), M.status == "FT"
        ),
        "sanity pens": matches(R.home_pens.is_not(None), M.status != "PEN"),
        "sanity aet": matches(
            M.status == "AET", R.home_goals_nt.is_not(None), R.home_goals_et.is_(None)
        ),
        "sanity unplayed": matches(M.status.in_(PENDING + NOT_PLAYED)),
    }
    has_current = select(R.result_id).where(R.match_id == M.match_id, cur).exists()
    checks["sanity missing"] = _refs(
        session.scalars(select(M.source_ref).where(M.status.in_(FINAL), when, ~has_current))
    )
    multi = select(R.match_id).where(cur).group_by(R.match_id).having(func.count() > 1).subquery()
    checks["sanity versions"] = _refs(
        session.scalars(
            select(M.source_ref).join(multi, multi.c.match_id == M.match_id).where(when)
        )
    )
    checks["sanity status"] = _refs(
        session.scalars(select(M.status).where(when, M.status.not_in(KNOWN_STATUSES)))
    )
    return [Finding(k, v) for k, v in checks.items() if v]


def provider_gaps(session: Session, since: datetime | None = None) -> dict[str, int]:
    """Counts of the provider gaps above (`noscore`, `nopens`), for the replay only."""
    M, R = models.Match, models.MatchResult
    base = (
        select(func.count())
        .select_from(M)
        .join(R, R.match_id == M.match_id)
        .where(R.superseded_at.is_(None), M.status.in_(FINAL))
    )
    if since is not None:
        base = base.where(M.kickoff_time >= since)
    noscore = base.where(R.home_goals_nt.is_(None))
    nopens = base.where(M.status == "PEN", R.home_goals_nt.is_not(None), R.home_pens.is_(None))
    return {
        "noscore": int(session.scalar(noscore) or 0),
        "nopens": int(session.scalar(nopens) or 0),
    }


def problems(session: Session, league_ids: Iterable[int], now: datetime) -> list[str]:
    """The live P4-b check: freshness on the captured leagues, sanity on recent matches."""
    ids = list(league_ids)
    out = [f.line() for f in overdue_results(session, ids, now)]
    out += [f.line("league") for f in stale_calendars(session, ids, now)]
    out += [f.line("status" if f.check == "sanity status" else "match")
            for f in score_findings(session, since=now - SANITY_LOOKBACK)]  # fmt: skip
    return out


# --------------------------------------------------------------------------- replay


def replay_overdue(session: Session, league_ids: Iterable[int], since: datetime,
                   until: datetime) -> dict[str, int]:  # fmt: skip
    """How often the overdue check would have fired: finished matches of the captured leagues
    kicking off in [since, until) whose first result row arrived more than RESULT_OVERDUE after
    kickoff, by ISO week. (A match still not final today is counted by the live check.)"""
    M, R = models.Match, models.MatchResult
    first = (
        select(R.match_id, func.min(R.ingested_at).label("first_at"))
        .group_by(R.match_id)
        .subquery()
    )
    q = (
        _league_matches(league_ids)
        .add_columns(M.kickoff_time, first.c.first_at)
        .join(first, first.c.match_id == M.match_id)
        .where(M.kickoff_time >= since, M.kickoff_time < until, M.status.in_(FINAL))
    )
    weeks: dict[str, int] = {}
    for _, kickoff, first_at in session.execute(q):
        if _aware(first_at) - _aware(kickoff) > RESULT_OVERDUE:
            wk = _aware(kickoff).strftime("%G-W%V")
            weeks[wk] = weeks.get(wk, 0) + 1
    return weeks


def replay_calendar(session: Session, league_ids: Iterable[int], since: datetime,
                    until: datetime) -> dict[str, int]:  # fmt: skip
    """Gaps longer than CALENDAR_STALE between successful calendar refreshes, per league."""
    L = models.CaptureLog
    ids = [str(i) for i in league_ids]
    rows = session.execute(
        select(L.scope, L.run_at)
        .where(
            L.job == "calendar",
            L.outcome == "ok",
            L.scope.in_(ids),
            L.run_at >= since,
            L.run_at < until,
        )  # fmt: skip
        .order_by(L.scope, L.run_at)
    ).all()
    gaps: dict[str, int] = {}
    prev: dict[str, datetime] = {}
    for scope, at in rows:
        at = _aware(at)
        if scope in prev and at - prev[scope] > CALENDAR_STALE:
            gaps[scope] = gaps.get(scope, 0) + 1
        prev[scope] = at
    return gaps
