"""D126: how far each national side travels to a match (docs/BEYOND_LEAGUES_PLAN.md "National
travel"). A side's home base is the placed ground it has hosted most often, counting only matches
final by the as-of (the match's Monday, the time of its dev forecast). A trip is the great-circle
distance from the side's base to the match's ground. The match's travel is the away side's trip
less the home side's, in units of 1,000 km. It is 0 where the ground or either base is unknown.

Grounds are placed from `config/national_grounds.yml` (D113): only the auto, elsewhere and
reviewed entries, by owner choice D126 (2) (a). Ambiguous and unresolved grounds count as unknown.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from adatta.features import national_grounds as ng
from adatta.features.travel import haversine_km

PLACED = ("auto", "elsewhere", "reviewed")
UNIT_KM = 1000.0
LAG = timedelta(hours=3)  # a match is final this long after kickoff (the national model's LAG)
Point = tuple[float, float]  # latitude, longitude
SCHEMA: dict[str, Any] = {"match_id": pl.Int64, "trip_home": pl.Float64, "trip_away": pl.Float64,
                          "travel": pl.Float64, "has_trip": pl.Boolean}  # fmt: skip


def km(a: Point, b: Point) -> float:
    return haversine_km(a[0], a[1], b[0], b[1])


def placed(grounds: Mapping[tuple[str, str], ng.Ground]) -> dict[tuple[str, str], Point]:
    """(name, city) -> point, for the grounds placed well enough to use."""
    return {k: (float(g.latitude), float(g.longitude)) for k, g in grounds.items()
            if g.status in PLACED and g.latitude is not None
            and g.longitude is not None}  # fmt: skip


def match_grounds(session: Any, match_ids: Iterable[int],
                  grounds: Mapping[tuple[str, str], ng.Ground] | None = None
                  ) -> dict[int, Point]:  # fmt: skip
    """match_id -> its ground's point, for the matches whose ground is placed."""
    from sqlalchemy import select

    from adatta.adapters import normalize
    from adatta.db import models

    where = placed(ng.load() if grounds is None else grounds)
    M, V = models.Match, models.Venue
    out: dict[int, Point] = {}
    for part in normalize.chunks(sorted(set(match_ids))):
        q = (select(M.match_id, V.name, V.city).join(V, V.venue_id == M.venue_id)
             .where(M.match_id.in_(part)))  # fmt: skip
        for m, name, city in session.execute(q):
            p = where.get((name, city))
            if p is not None:
                out[int(m)] = p
    return out


def _base(c: Counter[Point], last: dict[Point, datetime]) -> Point:
    """The ground hosted most often; a tie goes to the one hosted most recently."""
    return max(c, key=lambda p: (c[p], last[p], p))


def trips(tg: pl.DataFrame, where: Mapping[int, Point]) -> pl.DataFrame:
    """SCHEMA rows, one per row of `tg` (match_id, kickoff, monday, home, away, role). A side
    hosts a match when the role is home (the listed home side) or swapped (the listed away side).
    A side's base for a match counts only the matches final by that match's Monday."""
    hosted = sorted(
        (r["kickoff"], r["home"] if r["role"] == "home" else r["away"], where[r["match_id"]])
        for r in tg.iter_rows(named=True)
        if r["role"] in ("home", "swapped") and r["match_id"] in where
    )  # fmt: skip
    count: dict[int, Counter[Point]] = defaultdict(Counter)
    last: dict[int, dict[Point, datetime]] = defaultdict(dict)
    base: dict[int, Point] = {}
    i, out = 0, []
    for r in tg.sort("monday", "match_id").iter_rows(named=True):
        while i < len(hosted) and hosted[i][0] + LAG <= r["monday"]:
            k, side, at = hosted[i]
            count[side][at] += 1
            last[side][at] = k
            base[side] = _base(count[side], last[side])
            i += 1
        p = where.get(r["match_id"])
        bh, ba = base.get(r["home"]), base.get(r["away"])
        th = None if p is None or bh is None else km(bh, p)
        ta = None if p is None or ba is None else km(ba, p)
        out.append({"match_id": r["match_id"], "trip_home": th, "trip_away": ta,
                    "travel": 0.0 if th is None or ta is None else (ta - th) / UNIT_KM,
                    "has_trip": th is not None and ta is not None})  # fmt: skip
    return pl.DataFrame(out, schema=SCHEMA)


def with_travel(tg: pl.DataFrame, where: Mapping[int, Point]) -> pl.DataFrame:
    """The targets with each match's trips and travel, in their own order."""
    return tg.join(trips(tg, where), on="match_id", how="left").sort("kickoff", "match_id")
