"""D149: the national squad offset's data check again (docs/BEYOND_LEAGUES_PLAN.md "National
squad offset: the data check again"). D98's rules and bar (`squad_coverage`), with the leagues
served since, and a second count: starters whose club is also on one common scale (the club Elo
of `continental_wide`). Counts only: no model is fitted, no result is read; 0 API requests.

The club appearances of waves A and B (and their second tiers) are parsed from the stored
detail payloads into this check's own files, `PREFIX`, never into `players/appearances/v1`:
the served lineup projections load every table there, and nothing served may change. Players
are the provider's ids, so no player is registered in the database.
"""

from __future__ import annotations

import gzip
import io
import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import polars as pl

from adatta.features import squad_coverage as sq
from adatta.features.referees import RESULT_LAG

App = tuple[int, datetime, int, str]  # provider's player id, kickoff, club, league

PREFIX = "national/squad_coverage_d149/v1"
EXTRA_FILES = ("p6a_competitions.yml", "p6a_history.yml", "p6b_competitions.yml",
               "p6b_history.yml")  # fmt: skip
D98_UEFA, D98_TOLERANCE = 0.510, 0.005  # acceptance 2: the run stops outside it
SCHEMA: Any = {"match_id": pl.Int64, "team_id": pl.Int64, "player_ref": pl.Int64,
          "league_ref": pl.Utf8, "kickoff": pl.Datetime("us", "UTC")}  # fmt: skip


def key(league_ref: str, season: int) -> str:
    return f"{PREFIX}/{league_ref}/{season}.parquet"


def extra_leagues() -> set[str]:
    from adatta.config import load_competitions

    return {str(c.league_id) for f in EXTRA_FILES for c in load_competitions(f"config/{f}")}


# ------------------------------------------------------------------------- the leagues


@dataclass(frozen=True)
class Leagues:
    d98: frozenset[str]  # D98's: the five bundles' top two tiers, the eight C2 top flights
    served: frozenset[str]  # choice 2 (a): D98's and the targets of waves A, B and C served
    failed: frozenset[str]  # the waves' targets that failed their holdout (printed only)
    scale: frozenset[str]  # choice 3 (a): served and in the club Elo


def leagues(champions: set[str]) -> Leagues:
    """`champions`: the model names of the served champions (phase1a_<wave>_<league>)."""
    from adatta.eval import p6a, p6b, p6c
    from adatta.model import continental as ct
    from adatta.model import continental_wide as cw

    d98 = frozenset(sq.rated_leagues())
    served, failed = set(d98), set[str]()
    for wave, mod in (("p6a", p6a), ("p6b", p6b), ("p6c", p6c)):
        c = mod.load_config()
        for bundle, ls in c.bundles.items():
            targets = [int(x) for x in c.targets.get(bundle, ls[:1])]
            for lg in targets:
                # a tier of several groups is one champion, under its first group's id
                names = {f"phase1a_{wave}_{lg}"}
                if wave == "p6c":
                    names.add(f"phase1a_{wave}_{targets[0]}")
                (served if names & champions else failed).add(str(lg))
    elo = {str(x) for ls in ct.bundles().values() for x in ls}
    elo |= {str(x) for g in cw.groups() for x in cw.leagues_of(g)}
    return Leagues(d98, frozenset(served), frozenset(failed), frozenset(served & elo))


# ----------------------------------------------------------------------------- building


def parse(fixtures: dict[str, dict[str, Any]], targets: list[Any],
          league_ref: str) -> tuple[pl.DataFrame, Counter[str]]:  # fmt: skip
    """One row per player in a stored lineup, under the match's own team ids."""
    from adatta.adapters import api_football_stats as st

    rows, c = [], Counter[str]()
    for t in targets:
        fx = fixtures.get(t.fixture_ref)
        if fx is None:
            c["no_fixture"] += 1
            continue
        side = {str(fx["teams"]["home"]["id"]): t.home_team_id,
                str(fx["teams"]["away"]["id"]): t.away_team_id}  # fmt: skip
        got = [{"match_id": t.match_id, "team_id": side[p["team_ref"]], "kickoff": t.kickoff,
                "player_ref": int(p["player_ref"]), "league_ref": league_ref}
               for p in st.player_appearances(fx)[0] if p["team_ref"] in side]  # fmt: skip
        c["matches" if got else "no_lineup"] += 1
        rows += got
    return pl.DataFrame(rows, schema=SCHEMA), c


def _build_one(job: tuple[str, int, list[Any]]) -> dict[str, int]:
    from adatta.adapters.storage import make_store
    from adatta.config import get_settings

    lg, yr, targets = job
    store = make_store(get_settings())
    want = {t.fixture_ref for t in targets}

    def fetch(k: str) -> dict[str, dict[str, Any]]:
        p = json.loads(gzip.decompress(store.get(k)))
        return {str(f["fixture"]["id"]): f for f in p.get("response", [])
                if str(f["fixture"]["id"]) in want}  # fmt: skip

    fixtures: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(6) as pool:
        for got in pool.map(fetch, sorted({t.storage_key for t in targets})):
            fixtures |= got
    frame, c = parse(fixtures, targets, lg)
    buf = io.BytesIO()
    frame.write_parquet(buf, compression="zstd")
    store.put(key(lg, yr), buf.getvalue())
    return {**c, "files": 1, "rows": frame.height}


def build(session: Any, store: Any, workers: int = 4) -> dict[str, int]:
    """Parse waves A and B's stored payloads into this check's files. Resumable."""
    from adatta.adapters.storage import try_get
    from adatta.features import appearances as ap

    extra = extra_leagues()
    groups = {g: ts for g, ts in ap.targets(session).items() if g[0] in extra}
    session.rollback()  # end the read transaction before the slow store reads
    with ThreadPoolExecutor(16) as pool:
        have = dict(zip(groups, pool.map(lambda g: try_get(store, key(*g)) is not None, groups),
                        strict=True))  # fmt: skip
    jobs = [(lg, yr, ts) for (lg, yr), ts in sorted(groups.items()) if not have[(lg, yr)]]
    total = Counter[str]({"files_skipped": sum(have.values())})
    with ProcessPoolExecutor(workers) as procs:
        for c in procs.map(_build_one, jobs):
            total.update(c)
    return dict(total)


# ------------------------------------------------------------------------------ counting


@dataclass(frozen=True)
class Check:
    old: list[sq.Row]  # D98's leagues and tables, to reproduce it
    rated: list[sq.Row]  # a served club model (the bar)
    scale: list[sq.Row]  # and on the club Elo (the second bar)
    with_failed: list[sq.Row]  # also the leagues that failed their holdout (printed only)
    unrated_at: dict[str, Counter[str]]  # confederation -> league of unrated dev starters


def check(targets: list[sq.Target], side_matches: sq.SideMatches, starters: sq.Starters,
          old_apps: list[App],
          new_apps: list[App],
          fixtures: Iterable[tuple[int, datetime, str]], ls: Leagues,
          scale_from: datetime) -> Check:  # fmt: skip
    """Appearances are (player, kickoff, club, league); fixtures (club, kickoff, league)."""
    fixtures = list(fixtures)

    def rows(apps: list[App], leagues: frozenset[str],
             since: datetime | None = None) -> list[sq.Row]:  # fmt: skip
        clubs = sq.Clubs(((p, k, c) for p, k, c, _ in apps),
                         ((c, k) for c, k, lg in fixtures
                          if lg in leagues and (since is None or k >= since)))  # fmt: skip
        return sq.coverage(targets, side_matches, starters, clubs)

    every = old_apps + new_apps
    return Check(rows(old_apps, ls.d98), rows(every, ls.served),
                rows(every, ls.scale, scale_from), rows(every, ls.served | ls.failed),
                _unrated(targets, side_matches, starters, every, fixtures, ls))  # fmt: skip


def _unrated(targets: list[sq.Target], side_matches: sq.SideMatches,
             starters: sq.Starters, apps: list[App],
             fixtures: list[tuple[int, datetime, str]],
             ls: Leagues) -> dict[str, Counter[str]]:  # fmt: skip
    """The league of each dev starter's latest club appearance, where that club is unrated."""
    clubs = sq.Clubs(((p, k, c) for p, k, c, _ in apps),
                     ((c, k) for c, k, lg in fixtures if lg in ls.served))  # fmt: skip
    league = {(p, k): lg for p, k, _, lg in apps}
    out: dict[str, Counter[str]] = {}
    for g, r in zip(targets, sq.coverage(targets, side_matches, starters, clubs), strict=True):
        if g.kickoff.year not in sq.DEV_YEARS or r.prev_match_id is None:
            continue
        t = g.kickoff - sq.LEAD
        for p in starters.get((r.prev_match_id, g.team_id), []):
            club = clubs.club(p, t)
            if club is not None and not clubs.rated(club, t):
                k = max(x for x in clubs.times[p] if x <= t - RESULT_LAG)
                out.setdefault(g.conf, Counter())[league[(p, k)]] += 1
    return out


def reproduces(old: list[sq.Row]) -> tuple[float, bool]:
    """Acceptance 2: UEFA's dev share with D98's own leagues and tables."""
    got = next(s["share_7plus"] for s in sq.summary(old, key="dev") if s["conf"] == "UEFA")
    return got, abs(got - D98_UEFA) <= D98_TOLERANCE + 1e-9


def verdict(c: Check) -> bool:
    """Choices 1 (a) and 3 (a): UEFA meets the bar on both counts."""
    return sq.verdict(c.rated)["UEFA"] and sq.verdict(c.scale)["UEFA"]


# ------------------------------------------------------------------------------ loading


def load(session: Any, store: Any) -> tuple[dict[str, Any], Leagues]:
    """Everything `check` needs, players as the provider's ids. Reads no result."""
    from sqlalchemy import select

    from adatta.adapters.storage import try_get
    from adatta.db import models
    from adatta.features import appearances as ap
    from adatta.model import continental as ct
    from adatta.model import national

    sides = national.sides(session)
    MR, M, S, C = models.ModelRun, models.Match, models.Season, models.Competition
    ls = leagues(set(session.scalars(select(MR.model_name).where(MR.status == "champion"))))
    nat = set(session.scalars(select(C.source_ref).where(C.is_national)))
    rows = session.execute(
        select(M.match_id, M.kickoff_time, M.home_team_id, M.away_team_id)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.is_national, M.kickoff_time >= sq.SINCE, M.status.in_(ap.FINISHED))
    ).all()  # fmt: skip
    fixtures = session.execute(
        select(M.home_team_id, M.away_team_id, M.kickoff_time, C.source_ref)
        .join(S, S.season_id == M.season_id).join(C, C.competition_id == S.competition_id)
        .where(C.source_ref.in_(ls.served | ls.failed), C.source_id == "api_football")
    ).all()  # fmt: skip
    groups, extra = sorted(ap.targets(session)), extra_leagues()
    session.rollback()

    def one(g: tuple[str, int]) -> pl.DataFrame:
        cols = ["match_id", "team_id", "player_ref", "league_ref", "kickoff", "started"]
        return ap.load(store, [g]).select(cols).with_columns(pl.col("player_ref").cast(pl.Int64))

    def new(g: tuple[str, int]) -> pl.DataFrame:
        raw = try_get(store, key(*g))
        if raw is None:
            raise RuntimeError(f"{g} is not built: run squad-coverage-again --build first")
        return pl.read_parquet(io.BytesIO(raw))

    with ThreadPoolExecutor(16) as pool:
        frame = pl.concat(pool.map(one, [g for g in groups if g[0] not in extra]))
        more = pl.concat(pool.map(new, [g for g in groups if g[0] in extra]))
    is_nat = pl.col("league_ref").is_in(list(nat))
    side_matches, starters = sq.squads(
        (r[0], r[1], sq._utc(r[4]), r[2], bool(r[5]))
        for r in frame.filter(is_nat).iter_rows())  # fmt: skip
    capped = {p for xi in starters.values() for p in xi}  # only players some side has started

    def apps(df: pl.DataFrame) -> list[App]:
        df = df.filter(~is_nat & pl.col("player_ref").is_in(list(capped)))
        cols = df.select("player_ref", "kickoff", "team_id", "league_ref")
        return [(p, sq._utc(k), c, lg) for p, k, c, lg in cols.iter_rows()]

    return {
        "targets": [sq.Target(m, t, sides[t], sq._utc(k)) for m, k, h, a in rows
                    for t in (h, a) if t in sides],
        "side_matches": side_matches, "starters": starters,
        "old_apps": apps(frame), "new_apps": apps(more),
        "fixtures": [(t, sq._utc(k), lg) for h, a, k, lg in fixtures for t in (h, a)],
        "scale_from": ct.ELO_FROM,
    }, ls  # fmt: skip


def leakage_sample(session: Any, store: Any, rows: list[sq.Row], data: dict[str, Any],
                   n: int = 50, seed: int = 0) -> dict[str, int]:  # fmt: skip
    """Acceptance 6: n sampled team-matches; the squad's match and each starter's club match
    are read again from their raw payloads. The squad must match, both must be final by T, no
    later match of the side with a lineup may be, and the player must be in the club's lineup."""
    import random

    from adatta.db import models

    apps = data["old_apps"] + data["new_apps"]
    clubs = sq.Clubs(((p, k, c) for p, k, c, _ in apps), [])
    M, D = models.Match, models.MatchDetail
    bad = Counter[str](checked=0, squad_mismatch=0, late_squad=0, skipped_newer=0, late_club=0,
                       club_not_in_payload=0, clubs_checked=0)  # fmt: skip
    from sqlalchemy import or_, select

    from adatta.adapters import api_football_stats as st

    cache: dict[str, Any] = {}

    def lineup(match_id: int) -> tuple[datetime, dict[int, dict[int, bool]]]:
        """(kickoff, team -> {player ref: started}) of a match, from its raw payload."""
        m = session.get(M, match_id)
        k = session.scalar(select(D.storage_key).where(D.match_id == match_id))
        if k not in cache:
            cache[k] = json.loads(gzip.decompress(store.get(k)))["response"]
        fx = next(x for x in cache[k] if str(x["fixture"]["id"]) == m.source_ref)
        side = {str(fx["teams"]["home"]["id"]): m.home_team_id,
                str(fx["teams"]["away"]["id"]): m.away_team_id}  # fmt: skip
        out: dict[int, dict[int, bool]] = {}
        for p in st.player_appearances(fx)[0]:
            if p["team_ref"] in side:
                out.setdefault(side[p["team_ref"]], {})[int(p["player_ref"])] = bool(p["started"])
        return sq._utc(m.kickoff_time), out

    pool = [r for r in rows if r.prev_match_id is not None]
    for i, r in enumerate(random.Random(seed).sample(pool, n)):
        assert r.prev_match_id is not None
        bad["checked"] += 1
        t = sq._utc(session.get(M, r.match_id).kickoff_time) - sq.LEAD
        ko, got = lineup(r.prev_match_id)
        bad["late_squad"] += ko > t - RESULT_LAG
        xi = {p for p, started in got.get(r.team_id, {}).items() if started}
        bad["squad_mismatch"] += xi != set(data["starters"][(r.prev_match_id, r.team_id)])
        seen = [m for _, m in data["side_matches"][r.team_id]]
        newer = session.scalars(select(M.match_id).where(
            or_(M.home_team_id == r.team_id, M.away_team_id == r.team_id),
            M.kickoff_time > ko, M.kickoff_time <= t - RESULT_LAG,
            M.match_id.in_(seen))).all()  # fmt: skip
        bad["skipped_newer"] += bool(newer)
        known = sorted(p for p in xi if clubs.club(p, t) is not None)
        for p in known[i % 3 :: 4]:  # about three of the eleven, enough to read in a minute
            club = clubs.club(p, t)
            k = max(x for x in clubs.times[p] if x <= t - RESULT_LAG)
            at_k = or_(M.home_team_id == club, M.away_team_id == club), M.kickoff_time == k
            mid = session.scalar(select(M.match_id).join(D, D.match_id == M.match_id).where(*at_k))
            when, line = lineup(mid)
            bad["clubs_checked"] += 1
            bad["late_club"] += when > t - RESULT_LAG
            bad["club_not_in_payload"] += p not in line.get(int(club or 0), {})
    return dict(bad)
