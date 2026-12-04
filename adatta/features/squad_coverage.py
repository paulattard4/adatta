"""National squad offset, the data check (D98; docs/BEYOND_LEAGUES_PLAN.md "National squad
offset: the data check"). Counts only: no model is fitted, no result is read, no holdout is
opened; 0 API requests.

For each senior men's national team-match (a side with a confederation, `national.sides`)
from 2016 on, how many of its starters play at a club we rate, as known before kickoff:

- **Squad (choice 1 (a)).** At the forecast time T = kickoff - 24 h: the starters of the
  side's latest national matchday squad final by then (kickoff <= T - RESULT_LAG), within
  SQUAD_WINDOW. At the close milestone ("close"): the match's own announced XI.
- **Club.** Each player's club as of T: the team of their latest club appearance final by
  then, within CLUB_WINDOW; none is "no recent club".
- **Rated (choice 2 (a)).** A club is rated at T when it played a match in a modelled league
  (the five bundles' top two tiers, the eight C2 top flights) in the CLUB_WINDOW before T.
  Nothing is imputed for the rest (principle 8).
- **Bar (choice 3 (a), fixed before counting).** Per confederation, at least BAR_SHARE of its
  dev team-matches (2016-2023; an unusable one counts as below) have BAR_STARTERS or more of
  11 starters at a rated club. Meeting it sends that confederation to a dev build; the check
  itself changes nothing served.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from statistics import median, pstdev
from typing import Any

import polars as pl

from adatta.features.referees import RESULT_LAG

SINCE = datetime(2016, 1, 1, tzinfo=UTC)
DEV_YEARS = range(2016, 2024)
LEAD = timedelta(hours=24)  # the forecast time before kickoff
SQUAD_WINDOW = timedelta(days=365)
CLUB_WINDOW = timedelta(days=365)
BAR_STARTERS, BAR_SHARE = 7, 0.70


@dataclass(frozen=True)
class Target:
    match_id: int
    team_id: int
    conf: str
    kickoff: datetime


@dataclass(frozen=True)
class Row:
    """One side's squad coverage at one match."""

    match_id: int
    team_id: int
    conf: str
    year: int
    prev_match_id: int | None  # the squad used at T (None: none in the window)
    starters: int  # in that squad
    rated: int
    no_club: int
    close_starters: int  # the match's own XI
    close_rated: int


class Clubs:
    """Club appearances and modelled-league fixtures, with as-of lookups."""

    def __init__(self, appearances: Iterable[tuple[int, datetime, int]],
                 rated_fixtures: Iterable[tuple[int, datetime]]) -> None:  # fmt: skip
        """`appearances`: (player, kickoff, club) of club matches; `rated_fixtures`: (club,
        kickoff) of the modelled leagues' matches."""
        by: dict[int, list[tuple[datetime, int]]] = defaultdict(list)
        for p, k, c in appearances:
            by[p].append((k, c))
        self.player = {p: sorted(v) for p, v in by.items()}
        self.times = {p: [k for k, _ in v] for p, v in self.player.items()}
        rated: dict[int, list[datetime]] = defaultdict(list)
        for c, k in rated_fixtures:
            rated[c].append(k)
        self.rated_at = {c: sorted(v) for c, v in rated.items()}

    def club(self, player: int, t: datetime) -> int | None:
        """The club of the player's latest club appearance final by t, within CLUB_WINDOW."""
        ks = self.times.get(player)
        if not ks:
            return None
        i = bisect.bisect_right(ks, t - RESULT_LAG) - 1
        if i < 0 or ks[i] < t - CLUB_WINDOW:
            return None
        return self.player[player][i][1]

    def rated(self, club: int, t: datetime) -> bool:
        ks = self.rated_at.get(club, [])
        i = bisect.bisect_right(ks, t) - 1
        return i >= 0 and ks[i] > t - CLUB_WINDOW


SideMatches = dict[int, list[tuple[datetime, int]]]  # team -> (kickoff, match), in order
Starters = dict[tuple[int, int], list[int]]  # (match, team) -> starters


def squads(national: Iterable[tuple[int, int, datetime, int, bool]]
           ) -> tuple[SideMatches, Starters]:  # fmt: skip
    """From national appearances (match, team, kickoff, player, started): each side's
    matches in time order, and each (match, team)'s starters."""
    starters: dict[tuple[int, int], list[int]] = defaultdict(list)
    times: dict[int, set[tuple[datetime, int]]] = defaultdict(set)
    for m, team, k, p, s in national:
        times[team].add((k, m))
        if s:
            starters[(m, team)].append(p)
    return {t: sorted(v) for t, v in times.items()}, dict(starters)


def coverage(targets: list[Target], side_matches: SideMatches, starters: Starters,
             clubs: Clubs) -> list[Row]:  # fmt: skip
    out = []
    for g in targets:
        t = g.kickoff - LEAD
        seq = side_matches.get(g.team_id, [])
        i = bisect.bisect_right(seq, (t - RESULT_LAG, 1 << 62)) - 1
        prev = seq[i] if i >= 0 and seq[i][0] >= t - SQUAD_WINDOW else None
        xi = starters.get((prev[1], g.team_id), []) if prev else []
        found = [clubs.club(p, t) for p in xi]
        close = starters.get((g.match_id, g.team_id), [])
        tc = g.kickoff - timedelta(hours=1)  # the announced XI, about an hour before
        close_clubs = [clubs.club(p, tc) for p in close]
        out.append(Row(
            match_id=g.match_id, team_id=g.team_id, conf=g.conf, year=g.kickoff.year,
            prev_match_id=prev[1] if prev else None, starters=len(xi),
            rated=sum(1 for c in found if c is not None and clubs.rated(c, t)),
            no_club=sum(1 for c in found if c is None), close_starters=len(close),
            close_rated=sum(1 for c in close_clubs if c is not None and clubs.rated(c, tc)),
        ))  # fmt: skip
    return out


def summary(rows: list[Row], key: str = "year") -> list[dict[str, Any]]:
    """Per confederation and year (or "dev"): counts and shares, metrics only."""
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        k = str(r.year) if key == "year" else "dev" if r.year in DEV_YEARS else ""
        if k:
            groups[(r.conf, k)].append(r)
    out = []
    for (conf, k), rs in sorted(groups.items()):
        usable = [r for r in rs if r.starters]
        rated = [r.rated for r in usable]
        players = sum(r.starters for r in usable)
        out.append({
            "conf": conf, "period": k, "team_matches": len(rs), "usable": len(usable),
            "starters_rated_share": round(sum(rated) / players, 3) if players else None,
            "median_rated": median(rated) if rated else None,
            "sd_rated": round(pstdev(rated), 2) if len(rated) > 1 else None,
            "share_7plus": round(sum(1 for x in rated if x >= BAR_STARTERS) / len(rs), 3),
            "share_7plus_usable": round(sum(1 for x in rated if x >= BAR_STARTERS)
                                        / len(usable), 3) if usable else None,
            "no_club_share": round(sum(r.no_club for r in usable) / players, 3)
            if players else None,
            "close_share_7plus": round(sum(1 for r in rs if r.close_rated >= BAR_STARTERS)
                                       / len(rs), 3),
        })  # fmt: skip
    return out


def verdict(rows: list[Row]) -> dict[str, bool]:
    """Choice 3 (a): per confederation, whether its dev team-matches meet the bar."""
    return {s["conf"]: s["share_7plus"] >= BAR_SHARE for s in summary(rows, key="dev")}


# --------------------------------------------------------------------------- loading


def rated_leagues() -> list[str]:
    from adatta.eval import c2, harness

    five = [str(lg) for ls in harness.load_config().bundles.values() for lg in ls]
    return five + [str(ls[0]) for ls in c2.load_config().bundles.values()]


def load(session: Any, store: Any) -> tuple[list[Target], SideMatches, Starters, Clubs]:
    """Targets, side matches, starters and clubs from the database and the stored
    appearances (P3-0). Reads no result."""
    from sqlalchemy import select

    from adatta.db import models
    from adatta.features import appearances as ap
    from adatta.model import national

    sides = national.sides(session)
    M, S, C = models.Match, models.Season, models.Competition
    nat_refs = set(session.scalars(select(C.source_ref).where(C.is_national)))
    rows = session.execute(
        select(M.match_id, M.kickoff_time, M.home_team_id, M.away_team_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.is_national, M.kickoff_time >= SINCE, M.status.in_(ap.FINISHED))
    ).all()  # fmt: skip
    targets = [Target(m, t, sides[t], _utc(k)) for m, k, h, a in rows for t in (h, a)
               if t in sides]  # fmt: skip
    groups = sorted(ap.targets(session))
    frame = ap.load(store, groups).select("match_id", "team_id", "player_id", "league_ref",
                                          "kickoff", "started")  # fmt: skip
    nat = frame.filter(pl.col("league_ref").is_in(list(nat_refs)))
    club = frame.filter(~pl.col("league_ref").is_in(list(nat_refs)))
    side_matches, starters = squads(
        (r[0], r[1], _utc(r[4]), r[2], bool(r[5])) for r in nat.iter_rows())  # fmt: skip
    rated = session.execute(
        select(M.home_team_id, M.away_team_id, M.kickoff_time)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_(rated_leagues()), C.source_id == "api_football")
    ).all()  # fmt: skip
    clubs = Clubs(((r[2], _utc(r[4]), r[1]) for r in club.iter_rows()),
                  ((t, _utc(k)) for h, a, k in rated for t in (h, a)))  # fmt: skip
    return targets, side_matches, starters, clubs


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- leakage


def leakage_sample(session: Any, store: Any, rows: list[Row], side_matches: SideMatches,
                   starters: Starters, clubs: Clubs, n: int = 50,
                   seed: int = 0) -> dict[str, int]:  # fmt: skip
    """Acceptance 5: n sampled team-matches re-derived from the raw payloads. The squad's
    match is read again from its stored detail payload and parsed afresh; it must be final
    by T, with no later national match of the side final by T in the database; each
    starter's club appearance must be final by T and within the window."""
    import gzip
    import json
    import random

    from sqlalchemy import or_, select

    from adatta.adapters import api_football_stats as st
    from adatta.db import models

    M, D, P = models.Match, models.MatchDetail, models.Player
    sample = random.Random(seed).sample([r for r in rows if r.prev_match_id], n)
    bad: dict[str, int] = {"checked": 0, "squad_mismatch": 0, "late_squad": 0,
                           "skipped_newer": 0, "late_club": 0}  # fmt: skip
    for r in sample:
        assert r.prev_match_id is not None
        bad["checked"] += 1
        m = session.get(M, r.match_id)
        t = _utc(m.kickoff_time) - LEAD
        prev = session.get(M, r.prev_match_id)
        if _utc(prev.kickoff_time) > t - RESULT_LAG:
            bad["late_squad"] += 1
        newer = session.scalars(select(M.match_id).join(D, D.match_id == M.match_id).where(
            or_(M.home_team_id == r.team_id, M.away_team_id == r.team_id),
            M.kickoff_time > prev.kickoff_time, M.kickoff_time <= t - RESULT_LAG,
            M.match_id.in_([x[1] for x in side_matches.get(r.team_id, [])]))).all()  # fmt: skip
        bad["skipped_newer"] += bool(newer)
        key = session.scalar(select(D.storage_key).where(D.match_id == r.prev_match_id))
        payload = json.loads(gzip.decompress(store.get(key)))
        fx = next(x for x in payload["response"] if str(x["fixture"]["id"]) == prev.source_ref)
        side_ref = session.get(models.Team, r.team_id).source_ref
        parsed, _ = st.player_appearances(fx)
        refs = sorted(p["player_ref"] for p in parsed if p["team_ref"] == side_ref
                      and p.get("started"))  # fmt: skip
        ids = starters.get((r.prev_match_id, r.team_id), [])
        have = sorted(session.scalars(select(P.source_ref).where(P.player_id.in_(ids))).all())
        bad["squad_mismatch"] += refs != have
        for p in ids:
            ks = clubs.times.get(p, [])
            i = bisect.bisect_right(ks, t - RESULT_LAG) - 1
            if i >= 0 and ks[i] > t - RESULT_LAG:
                bad["late_club"] += 1
    return bad
