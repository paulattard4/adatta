"""Competition coverage (D92): the grid shows only open capability rows and says "not
audited" where there is none; bridges count UEFA matches between clubs of different leagues;
stored counts are counts of rows; every config file the capture or backfill loads is a group."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from adatta.api import coverage as cv
from adatta.db import models
from adatta.db.models import Base

T0 = datetime(2025, 9, 1, tzinfo=UTC)
_ids = count(1)


def world() -> Session:
    eng = create_engine("sqlite://")
    Base.metadata.create_all(eng)
    s = Session(eng)
    s.add(models.Source(source_id="api_football"))
    comps = {"39": ("Premier League", "England", "1"), "140": ("La Liga", "Spain", "1"),
             "2": ("UEFA Champions League", "Europe", "cup"),
             "41": ("League One", "England", "3")}  # fmt: skip
    for i, (ref, (name, country, tier)) in enumerate(comps.items(), start=1):
        s.add(models.Competition(competition_id=i, source_id="api_football", source_ref=ref,
                                 name=name, country=country, tier=tier))  # fmt: skip
        for y in (2024, 2025):
            s.add(models.Season(season_id=i * 10 + y - 2024, competition_id=i, year=y))
    for t in range(1, 7):
        s.add(models.Team(team_id=t, source_id="api_football", source_ref=str(t), name=f"T{t}"))
    s.flush()
    return s


def match(s: Session, season_id: int, h: int, a: int, status: str = "FT") -> int:
    mid = next(_ids)
    s.add(models.Match(match_id=mid, source_id="api_football", source_ref=str(mid),
                       season_id=season_id, home_team_id=h, away_team_id=a,
                       kickoff_time=T0 + timedelta(days=mid), status=status))  # fmt: skip
    return mid


def cap(s: Session, comp: int, season: int, name: str, status: str, ratio: float,
        closed: bool = False) -> None:  # fmt: skip
    s.add(models.CompetitionSourceCapability(
        competition_id=comp, season_id=season, source_id="api_football", capability=name,
        coverage_ratio=ratio, status=status, valid_from=T0 if closed else T0 + timedelta(days=30),
        valid_to=T0 + timedelta(days=30) if closed else None,
        last_audited_at=T0 + timedelta(days=60)))  # fmt: skip


def test_the_grid_is_the_open_rows_and_says_not_audited() -> None:
    s = world()
    cap(s, 1, 11, "has_xg", "absent", 0.0, closed=True)  # superseded by the next row
    cap(s, 1, 11, "has_xg", "available", 0.99)
    s.flush()
    rows = cv.capability_rows(s)
    assert rows == [(1, 2025, "has_xg", "available", 0.99, rows[0][5])]
    d = {"comps": [], "caps": {(1, 2025): {"has_xg": ("available", 0.99, T0)}},
         "stored": {(1, 2025): {"matches": 3, "finished": 2}, (2, 2025): {"matches": 1}},
         "configs": {}, "champs": {}, "c2": {}, "appearances": set(), "bridges": {},
         "bridge_years": []}  # fmt: skip
    pl = cv.Comp(1, "39", "Premier League", "England", "1", "senior", False)
    r = cv._row(pl, d, {})
    xg = next(c for c in r.latest if c.capability == "has_xg")
    assert (xg.cell.status, xg.cell.ratio) == ("available", 0.99)
    assert next(c for c in r.latest if c.capability == "has_lineups").cell.status == "not audited"
    assert (r.matches, r.finished, r.audited_seasons) == (3, 2, [2025])
    liga = cv._row(cv.Comp(2, "140", "La Liga", "Spain", "1", "senior", False), d, {})
    assert liga.last_audited is None and all(c.cell.status == "not audited" for c in liga.latest)
    assert liga.group == "Not in a config"


def test_bridges_are_matches_against_other_leagues() -> None:
    s = world()
    for _ in range(3):  # league membership in 2025: teams 1-2 England, 3-4 Spain, 5 League One
        match(s, 11, 1, 2)
        match(s, 21, 3, 4)
        match(s, 41, 5, 6)
    match(s, 31, 1, 3)  # Champions League 2025: England v Spain, a bridge for both
    match(s, 31, 4, 2)  # and again
    match(s, 31, 1, 2)  # England v England: not a bridge
    match(s, 31, 5, 6)  # League One v League One: not a bridge
    s.flush()
    got, years = cv.bridges(s)
    assert got == {1: 2, 2: 2} and years == [2025]


def test_stored_counts_count_rows() -> None:
    s = world()
    a = match(s, 11, 1, 2)
    match(s, 11, 2, 1, status="NS")
    s.add(models.MatchResult(match_id=a, source_id="api_football", home_goals_nt=1,
                             away_goals_nt=0, observed_at=T0, valid_from=T0))  # fmt: skip
    s.flush()
    got = cv.stored_counts(s)[(1, 2025)]
    assert (got["matches"], got["finished"], got["results"]) == (2, 1, 1)
    assert got.get("odds", 0) == 0


def test_every_loading_config_is_a_group() -> None:
    files = {f for f, _, _ in cv.GROUPS}
    loaded = {p.as_posix() for p in Path("config").glob("*competitions.yml")} | {
        "config/c2_history.yml", "config/p6a_history.yml", "config/wclub_history.yml"}  # fmt: skip
    assert loaded <= files
    got = cv.configs()
    assert got["39"][0] == "Five bundles" and got["2"][0] == "UEFA"
    assert got["45"][0] == "Domestic cups"
