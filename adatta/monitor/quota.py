"""API-Football requests per day by league group, for reading a quota week (owner, 2026-12-21:
"Build the quota report"). 0 API requests: it reads `capture_log` and the stored rows.

Jobs that log a league id as their scope (calendar, status, squads, detail) are counted for
that league's group directly. Jobs that log "all" (odds, lineups, results) are split by each
group's share of what the job stored that day: distinct odds calls (a match at one observed
time, a stored market or a "no market" answer), lineups seen and results stored. That split is
an estimate; the report says which part is exact and which estimated.

Groups are the Coverage page's (`api.coverage.configs`): the config file that first lists a
league. A league in no config counts as "Not in a config".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from adatta.db import models

SHARED = ("odds", "lineups", "results")  # jobs logged with scope "all"
NO_GROUP = "Not in a config"


@dataclass
class DayReport:
    day: date
    exact: dict[str, int] = field(default_factory=dict)  # group -> requests, scoped jobs
    shared: dict[str, float] = field(default_factory=dict)  # group -> estimated requests
    unattributed: int = 0  # a shared job's requests on a day it stored nothing

    def total(self, group: str) -> float:
        return self.exact.get(group, 0) + self.shared.get(group, 0.0)

    def all_requests(self) -> float:
        return sum(self.exact.values()) + sum(self.shared.values()) + self.unattributed


def split(requests: int, weights: Mapping[str, int]) -> dict[str, float]:
    """`requests` divided in proportion to `weights` (an empty or all-zero mapping: none)."""
    n = sum(weights.values())
    return {g: requests * w / n for g, w in weights.items() if w} if n else {}


def attribute(scoped: Iterable[tuple[date, str, str, int]],
              shared: Iterable[tuple[date, str, int]],
              weights: Mapping[tuple[date, str], Mapping[str, int]],
              group_of: Mapping[str, str]) -> list[DayReport]:  # fmt: skip
    """Per-day reports from (day, job, league scope, requests) rows, (day, shared job,
    requests) rows and each (day, shared job)'s weights by group."""
    days: dict[date, DayReport] = {}

    def day(d: date) -> DayReport:
        return days.setdefault(d, DayReport(d))

    for d, _job, scope, n in scoped:
        g = group_of.get(scope, NO_GROUP)
        rep = day(d)
        rep.exact[g] = rep.exact.get(g, 0) + n
    for d, job, n in shared:
        rep = day(d)
        parts = split(n, weights.get((d, job), {}))
        if not parts:
            rep.unattributed += n
        for g, x in parts.items():
            rep.shared[g] = rep.shared.get(g, 0.0) + x
    return [days[d] for d in sorted(days)]


def collect(session: Session, start: date, end: date,
            group_of: Mapping[str, str]) -> list[DayReport]:  # fmt: skip
    """Days start..end inclusive (UTC)."""
    L, M, S, C = models.CaptureLog, models.Match, models.Season, models.Competition
    lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
    hi = datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=1)
    day_of = func.date(L.run_at)
    rows = session.execute(
        select(day_of, L.job, L.scope, func.sum(L.requests))
        .where(L.run_at >= lo, L.run_at < hi, L.requests > 0)
        .group_by(day_of, L.job, L.scope)
    ).all()
    scoped = [(_day(d), j, s, int(n)) for d, j, s, n in rows if s != "all"]
    shared = [(_day(d), j, int(n)) for d, j, s, n in rows if s == "all" and j in SHARED]
    other = [(_day(d), j, s, int(n)) for d, j, s, n in rows if s == "all" and j not in SHARED]
    scoped += [(d, j, "", n) for d, j, _s, n in other]  # unknown shared job: no group

    weights: dict[tuple[date, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # (job, table, its time column, what makes one unit: a match at one time for odds calls,
    # a match for lineups and results)
    OC, LS, R = models.OddsCapture, models.LineupSnapshot, models.MatchResult
    for job, table, at, per_time, cond in (
        ("odds", OC, OC.observed_at, True, OC.status != "missed"),
        ("lineups", LS, LS.observed_at, False, None),
        ("results", R, R.observed_at, False, None),
    ):
        q = (select(table.match_id, at, C.source_ref)
             .join(M, M.match_id == table.match_id)
             .join(S, S.season_id == M.season_id)
             .join(C, C.competition_id == S.competition_id)
             .where(at >= lo, at < hi))  # fmt: skip
        if cond is not None:
            q = q.where(cond)
        units = {(_day(t), mid, t if per_time else None, ref) for mid, t, ref in session.execute(q)}
        for d, _mid, _t, ref in units:
            weights[(d, job)][group_of.get(str(ref), NO_GROUP)] += 1
    return attribute(scoped, shared, weights, group_of)


def _day(d: object) -> date:
    """A UTC day from a date, a datetime (stored in UTC) or an ISO string."""
    if isinstance(d, datetime):
        return d.date()
    return d if isinstance(d, date) else date.fromisoformat(str(d)[:10])


def markdown(reports: list[DayReport], groups: Iterable[str] | None = None) -> str:
    """A table: one row per day, one column per group with any requests (largest first),
    then the mean."""
    if not reports:
        return "No capture requests in the window.\n"
    totals: dict[str, float] = defaultdict(float)
    for r in reports:
        for g in {*r.exact, *r.shared}:
            totals[g] += r.total(g)
    used = sorted((g for g in totals if round(totals[g])), key=lambda g: -totals[g])
    cols = list(groups) if groups is not None else used
    head = "| day | all | " + " | ".join(cols) + " | unattributed |"
    lines = [head, "|" + "---|" * (len(cols) + 3)]
    for r in reports:
        cells = [f"{r.total(g):.0f}" for g in cols]
        lines.append(f"| {r.day} | {r.all_requests():.0f} | " + " | ".join(cells)
                     + f" | {r.unattributed} |")  # fmt: skip
    n = len(reports)
    mean = [f"{totals[g] / n:.0f}" for g in cols]
    allm = sum(r.all_requests() for r in reports) / n
    una = sum(r.unattributed for r in reports) / n
    lines.append(f"| mean | {allm:.0f} | " + " | ".join(mean) + f" | {una:.0f} |")
    note = ("\nCalendar, injuries (status), squads and detail are counted by league; odds, "
            "lineups and results are split by each group's share of what the job stored that "
            "day (an estimate). Days in UTC.\n")  # fmt: skip
    return "\n".join(lines) + "\n" + note
