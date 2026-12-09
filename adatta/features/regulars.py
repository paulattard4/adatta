"""D115: how much of a national side's usual team starts a match (docs/BEYOND_LEAGUES_PLAN.md
"National teams: missing regulars"). Lineups only: no result is read.

For a side's match with a known lineup (11 starters):
- a player's regularity: how many of the side's last HISTORY competitive matches they started
  (lineup known, within WINDOW, at least MIN_HISTORY such matches);
- P: the 11 starters' regularity over that of the 11 most regular, so 1 is the usual team;
- x: P less the side's mean P over its last HISTORY matches that have one (at least
  MIN_HISTORY), so a side that always rotates is judged against itself.
A match counts as earlier once it is final (kickoff + RESULT_LAG) by this one's kickoff.
Without a lineup or enough history, x is missing and the model adds nothing (principle 8).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl

from adatta.features.referees import RESULT_LAG

HISTORY, MIN_HISTORY = 10, 3
WINDOW = timedelta(days=730)
XI = 11
SCHEMA: dict[str, Any] = {"match_id": pl.Int64, "team_id": pl.Int64, "p": pl.Float64,
                          "x": pl.Float64, "regulars": pl.Int64}  # fmt: skip


@dataclass(frozen=True)
class TeamMatch:
    match_id: int
    team_id: int
    kickoff: datetime
    competitive: bool
    starters: frozenset[int]  # player ids


def measure(rows: Iterable[TeamMatch]) -> pl.DataFrame:
    """SCHEMA rows, one per team-match with a lineup and enough history for P; x is null until
    the side has enough earlier P. `regulars` counts the starters among the 11 most regular
    (reported only)."""
    sides: dict[int, list[TeamMatch]] = defaultdict(list)
    for r in rows:
        if len(r.starters) == XI:
            sides[r.team_id].append(r)
    out = []
    for team, matches in sides.items():
        matches.sort(key=lambda r: (r.kickoff, r.match_id))
        earlier: list[tuple[TeamMatch, float]] = []
        for r in matches:
            before = [m for m in matches if m.competitive and m.kickoff >= r.kickoff - WINDOW
                      and m.kickoff + RESULT_LAG <= r.kickoff][-HISTORY:]  # fmt: skip
            if len(before) < MIN_HISTORY:
                continue
            starts = Counter(p for m in before for p in m.starters)
            latest = {p: i for i, m in enumerate(before) for p in m.starters}
            order = sorted(starts, key=lambda q: (-starts[q], -latest[q], q))
            usual = order[:XI]
            p = sum(starts[q] for q in r.starters) / sum(starts[q] for q in usual)
            past = [v for m, v in earlier if m.kickoff + RESULT_LAG <= r.kickoff][-HISTORY:]
            x = p - sum(past) / len(past) if len(past) >= MIN_HISTORY else None
            out.append({"match_id": r.match_id, "team_id": team, "p": p, "x": x,
                        "regulars": len(r.starters & set(usual))})  # fmt: skip
            earlier.append((r, p))
    return pl.DataFrame(out, schema=SCHEMA).sort("match_id", "team_id")


def load(session: Any, store: Any, upto: datetime) -> list[TeamMatch]:
    """The senior men's national sides' team-matches with a stored lineup, kickoff before
    `upto` (appearances, P3-0; stored after the match, read as announced before it, as D98)."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import appearances as ap
    from adatta.model import national as nt

    M, S, C = models.Match, models.Season, models.Competition
    side = nt.sides(session)
    rows: Any = session.execute(
        select(M.match_id, M.kickoff_time, M.home_team_id, M.away_team_id, C.source_ref, S.year)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.is_national, C.source_ref.in_(nt.training_comps()),  # D116
               M.status.in_(ap.FINISHED), M.kickoff_time < upto)
    ).all()  # fmt: skip
    rows = [r for r in rows if r[2] in side or r[3] in side]
    groups = sorted({(str(r[4]), int(r[5])) for r in rows})
    xi = ap.load(store, groups).filter("started").group_by("match_id", "team_id").agg(
        pl.col("player_id").unique())  # fmt: skip
    started = {(m, t): frozenset(ps) for m, t, ps in xi.iter_rows()}
    return [TeamMatch(m, t, _utc(k), str(lg) != nt.FRIENDLY, started[(m, t)])
            for m, k, h, a, lg, _ in rows for t in (h, a)
            if t in side and (m, t) in started]  # fmt: skip


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)
