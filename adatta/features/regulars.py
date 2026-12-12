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


LOOKBACK = 2 * WINDOW + timedelta(days=60)  # P of each of the last 10 matches needs their own 10


def side_rows(session: Any, store: Any, teams: Iterable[int], now: datetime
              ) -> tuple[list[TeamMatch], int]:  # fmt: skip
    """D115 live: these sides' team-matches final by now (kickoff + RESULT_LAG), within
    LOOKBACK, with their starters: from the stored appearances, else (a match not rebuilt yet)
    from the XI announced before kickoff. Returns the rows and how many came from announced
    XIs (reported)."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import appearances as ap
    from adatta.model import national as nt

    want = set(teams)
    M, S, C, L = models.Match, models.Season, models.Competition, models.LineupSnapshot
    rows: Any = session.execute(
        select(M.match_id, M.kickoff_time, M.home_team_id, M.away_team_id, C.source_ref, S.year)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.is_national, C.source_ref.in_(nt.training_comps()),  # D116
               M.status.in_(ap.FINISHED), M.kickoff_time >= now - LOOKBACK,
               M.kickoff_time <= now - RESULT_LAG,
               (M.home_team_id.in_(want)) | (M.away_team_id.in_(want)))
    ).all()  # fmt: skip
    groups = sorted({(str(r[4]), int(r[5])) for r in rows})
    xi = ap.load(store, groups).filter("started").group_by("match_id", "team_id").agg(
        pl.col("player_id").unique())  # fmt: skip
    started = {(m, t): frozenset(ps) for m, t, ps in xi.iter_rows()}
    kick = {int(r[0]): _utc(r[1]) for r in rows}
    missing = [m for m, _, h, a, *_ in rows
               for t in (h, a) if t in want and (m, t) not in started]  # fmt: skip
    fallback = 0
    if missing:
        snaps = session.scalars(select(L).where(L.match_id.in_(sorted(set(missing))))).all()
        for snap in snaps:
            k = (snap.match_id, snap.team_id)
            if snap.team_id in want and k not in started and _utc(snap.observed_at) < kick[k[0]]:
                xi_ = announced_starters(session, snap.starters)
                if len(xi_) == XI:
                    started[k] = xi_
                    fallback += 1
    out = [TeamMatch(m, t, _utc(k), str(lg) != nt.FRIENDLY, started[(m, t)])
           for m, k, h, a, lg, _ in rows for t in (h, a)
           if t in want and (m, t) in started]  # fmt: skip
    return out, fallback


def announced_starters(session: Any, starters: list[dict[str, Any]]) -> frozenset[int]:
    """Player ids of an announced XI; a player not registered yet has no starts, so a stand-in
    id (minus the provider id) keeps the 11."""
    from sqlalchemy import select

    from adatta.adapters.normalize import SOURCE_ID
    from adatta.db import models

    refs = [str(x["player_ref"]) for x in starters if x.get("player_ref") is not None]
    P = models.Player
    known = dict(session.execute(
        select(P.source_ref, P.player_id).where(P.source_id == SOURCE_ID, P.source_ref.in_(refs))
    ).all()) if refs else {}  # fmt: skip
    return frozenset(int(known[r]) if r in known else -int(r) for r in refs if r.isdigit())


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)
