"""D150: how strong a UEFA national side's recent squads are, by their clubs, against its own
usual (docs/BEYOND_LEAGUES_PLAN.md "National squad offset: the dev build"). Club results and
lineups only: no international result is read, and no odds.

- Club strength, in goals: the level of the club's league plus its Elo against its league's
  average. A league's level is learned each 1 July from the earlier matches between clubs of
  different leagues (UEFA competitions, domestic cups): a ridge regression on goal difference.
- S of a lineup as of T: the mean strength of its starters' clubs, over the starters rated
  (`squad_coverage.Clubs`), at least BAR_STARTERS of them.
- S now: the mean of the S, as of T, of the side's last XIS competitive lineups within WINDOW.
- x: S now less the mean, over the side's earlier matches, of the S each lineup had then (at
  least MIN_OWN). Missing where any part is unknown, and the model adds nothing (principle 8).
T is kickoff - LEAD; a match counts once final (kickoff + RESULT_LAG) by T.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from adatta.features import squad_coverage as sq
from adatta.features.referees import RESULT_LAG
from adatta.model import continental as ct

CONF = "UEFA"
XIS, WINDOW, MIN_OWN = 5, timedelta(days=730), 5
RIDGE, MAX_DIFF = 4.0, 4  # on a league's level; goal differences are cut at +-MAX_DIFF
FIRST_LEVELS = 2017  # the first 1 July with a season of European matches behind it
SCHEMA: dict[str, Any] = {"match_id": pl.Int64, "team_id": pl.Int64, "s": pl.Float64,
                          "x": pl.Float64, "xis": pl.Int64}  # fmt: skip


@dataclass(frozen=True)
class Cross:
    """A match between clubs of two leagues, with each club's Elo less its league's average."""

    kickoff: datetime
    league_home: str
    league_away: str
    above_home: float
    above_away: float
    diff: int


@dataclass(frozen=True)
class Levels:
    level: dict[str, float]  # goals
    slope: float  # goals per 100 Elo points above the league's average


def fit_levels(rows: Sequence[Cross]) -> Levels:
    leagues = sorted({r.league_home for r in rows} | {r.league_away for r in rows})
    ix, n = {lg: i for i, lg in enumerate(leagues)}, len(leagues)
    a: NDArray[np.float64] = np.zeros((len(rows), n + 2))
    y = np.zeros(len(rows))
    for i, r in enumerate(rows):
        a[i, ix[r.league_home]] += 1
        a[i, ix[r.league_away]] -= 1
        a[i, n], a[i, n + 1] = (r.above_home - r.above_away) / 100, 1.0
        y[i] = np.clip(r.diff, -MAX_DIFF, MAX_DIFF)
    penalty = np.diag([RIDGE] * n + [0.01, 0.01])
    b = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return Levels({lg: float(b[ix[lg]]) for lg in leagues}, float(b[n]))


@dataclass
class Scale:
    """Club strengths as of any time, from `continental_wide.elo_history` rows."""

    states: dict[int, list[tuple[datetime, str, float]]] = field(default_factory=dict)
    levels: dict[int, Levels] = field(default_factory=dict)  # 1 July of the year -> the levels
    _times: dict[int, list[datetime]] = field(default_factory=dict)

    @staticmethod
    def build(hist: pl.DataFrame, years: Iterable[int]) -> Scale:
        states, cross = club_elo(hist)
        out = Scale(states, {}, {c: [s[0] for s in v] for c, v in states.items()})
        for y in years:
            before = [r for r in cross if r.kickoff + RESULT_LAG <= datetime(y, 7, 1, tzinfo=UTC)]
            if y >= FIRST_LEVELS and before:
                out.levels[y] = fit_levels(before)
        return out

    def strength(self, club: int, t: datetime) -> float | None:
        i = bisect_right(self._times.get(club, []), t - RESULT_LAG) - 1
        levels = self.levels.get(t.year if t >= datetime(t.year, 7, 1, tzinfo=UTC) else t.year - 1)
        if i < 0 or levels is None:
            return None
        _, league, above = self.states[club][i]
        level = levels.level.get(league)
        return None if level is None else level + levels.slope * above / 100


def club_elo(hist: pl.DataFrame,
             ) -> tuple[dict[int, list[tuple[datetime, str, float]]], list[Cross]]:  # fmt: skip
    """`continental.elo_at`'s Elo, kept after every match as (kickoff, league, Elo less the
    league's average), and the matches between leagues as they stood before kickoff."""
    rating: dict[int, float] = {}
    league: dict[int, str] = {}
    total: dict[str, float] = defaultdict(float)
    count: dict[str, int] = defaultdict(int)
    states: dict[int, list[tuple[datetime, str, float]]] = defaultdict(list)
    cross: list[Cross] = []

    def above(c: int) -> float:
        return rating[c] - total[league[c]] / count[league[c]]

    for r in hist.sort("kickoff", "match_id").iter_rows(named=True):
        h, a, lg = r["home"], r["away"], r["league"]
        for c in (h, a):
            if c not in rating:
                known = lg is not None and count[lg]
                rating[c] = total[lg] / count[lg] if known else ct.ELO_START
            old = league.get(c)
            if lg is not None and old != lg:
                if old is not None:
                    total[old] -= rating[c]
                    count[old] -= 1
                league[c] = lg
                total[lg] += rating[c]
                count[lg] += 1
        if lg is None and h in league and a in league and league[h] != league[a]:
            cross.append(Cross(r["kickoff"], league[h], league[a], above(h), above(a),
                               r["hg"] - r["ag"]))  # fmt: skip
        e = 1 / (1 + 10 ** (-(rating[h] + ct.ELO_HOME - rating[a]) / 400))
        won = 1.0 if r["hg"] > r["ag"] else 0.5 if r["hg"] == r["ag"] else 0.0
        for c, d in ((h, ct.ELO_K * (won - e)), (a, -ct.ELO_K * (won - e))):
            rating[c] += d
            if c in league:
                total[league[c]] += d
        for c in (h, a):
            if c in league:
                states[c].append((r["kickoff"], league[c], above(c)))
    return dict(states), cross


@dataclass
class Squads:
    """What `measure` reads, players as the provider's ids."""

    targets: list[sq.Target]
    side_matches: sq.SideMatches
    starters: sq.Starters
    clubs: sq.Clubs
    scale: Scale
    friendlies: frozenset[int]  # match ids

    def lineup(self, match_id: int, team: int, t: datetime) -> float | None:
        """S of one stored lineup, its players' clubs as of t."""
        got = []
        for p in self.starters.get((match_id, team), []):
            club = self.clubs.club(p, t)
            if club is None or not self.clubs.rated(club, t):
                continue
            s = self.scale.strength(club, t)
            if s is not None:
                got.append(s)
        return float(np.mean(got)) if len(got) >= sq.BAR_STARTERS else None


def measure(d: Squads, only: set[int] | None = None) -> pl.DataFrame:
    """SCHEMA rows, one per UEFA side's match with an S now; x is null until the side has
    MIN_OWN earlier lineups with an S. `only` keeps those matches' rows."""
    sides: dict[int, list[sq.Target]] = defaultdict(list)
    for g in d.targets:
        if g.conf == CONF:
            sides[g.team_id].append(g)
    wanted = {g.team_id for g in d.targets if only is None or g.match_id in only}
    out = []
    for team, matches in sides.items():
        if team not in wanted:
            continue
        matches.sort(key=lambda g: (g.kickoff, g.match_id))
        own = [(g.kickoff, d.lineup(g.match_id, team, g.kickoff - sq.LEAD)) for g in matches]
        played = sorted(d.side_matches.get(team, []))
        for g in matches:
            if only is not None and g.match_id not in only:
                continue
            t = g.kickoff - sq.LEAD
            recent = [m for k, m in played if m not in d.friendlies
                      and t - WINDOW <= k <= t - RESULT_LAG][-XIS:]  # fmt: skip
            now = [s for s in (d.lineup(m, team, t) for m in recent) if s is not None]
            if not now:
                continue
            s_now = float(np.mean(now))
            before = [s for k, s in own if s is not None and k + RESULT_LAG <= t]
            x = s_now - float(np.mean(before)) if len(before) >= MIN_OWN else None
            out.append({"match_id": g.match_id, "team_id": team, "s": s_now, "x": x,
                        "xis": len(now)})  # fmt: skip
    return pl.DataFrame(out, schema=SCHEMA).sort("match_id", "team_id")


# ------------------------------------------------------------------------------ loading


@dataclass
class Raw:
    """The rows behind `Squads`, so the leakage check can cut them at a time."""

    targets: list[sq.Target]
    side_matches: sq.SideMatches
    starters: sq.Starters
    apps: list[tuple[int, datetime, int]]  # player, kickoff, club
    fixtures: list[tuple[int, datetime]]  # club, kickoff, on the scale's leagues
    hist: pl.DataFrame
    friendlies: frozenset[int]

    def squads(self) -> Squads:
        years = range(FIRST_LEVELS, max(g.kickoff.year for g in self.targets) + 1)
        return Squads(self.targets, self.side_matches, self.starters,
                      sq.Clubs(self.apps, self.fixtures), Scale.build(self.hist, years),
                      self.friendlies)  # fmt: skip

    def until(self, t: datetime, match_id: int, teams: set[int]) -> Raw:
        """Only what was final by t, for these sides: their matches, their players' clubs,
        every club result. The match itself stays a target (its lineup is not read)."""
        end = t - RESULT_LAG
        side = {k: [z for z in v if z[0] <= end] for k, v in self.side_matches.items()
                if k in teams}  # fmt: skip
        known = {(m, k) for k, v in side.items() for _, m in v}
        starters = {k: v for k, v in self.starters.items() if k in known}
        players = {p for v in starters.values() for p in v}
        return Raw([g for g in self.targets if g.team_id in teams
                    and (g.match_id == match_id or g.kickoff <= end)],
                   side, starters, [a for a in self.apps if a[0] in players and a[1] <= end],
                   [f for f in self.fixtures if f[1] <= t],  # kickoffs, not results
                   self.hist.filter(pl.col("kickoff") <= end), self.friendlies)  # fmt: skip


def load(session: Any, store: Any, upto: datetime) -> Raw:
    """Every UEFA side's match before `upto`, with D149's lineups, club appearances and
    leagues, and the club results of `continental_wide.elo_history` (dev seasons)."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import squad_coverage_again as again
    from adatta.model import continental_wide as cw
    from adatta.model import national as nt

    data, ls = again.load(session, store)
    hist = cw.elo_history(session)
    M, S, C = models.Match, models.Season, models.Competition
    friendly = session.scalars(
        select(M.match_id).join(S, S.season_id == M.season_id)
        .join(C, C.competition_id == S.competition_id)
        .where(C.is_national, C.source_ref == nt.FRIENDLY)).all()  # fmt: skip
    session.rollback()
    return Raw([g for g in data["targets"] if g.conf == CONF and g.kickoff < upto],
               data["side_matches"], data["starters"],
               [(p, k, c) for p, k, c, _ in data["old_apps"] + data["new_apps"]],
               [(c, k) for c, k, lg in data["fixtures"]
                if lg in ls.scale and k >= data["scale_from"]],
               hist, frozenset(int(m) for m in friendly))  # fmt: skip
