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
from adatta.api import schemas as sc
from adatta.audit.capability import newest_unaudited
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


def _champion(refit: datetime | None) -> sc.OpsChampion:
    return sc.OpsChampion(area="p6c", bundle="italy_3", model="phase1a_p6c_138", champion_since=T0,
                          refit_as_of=refit, refit_status="ok" if refit else None,
                          refit_age_days=1.0 if refit else None)  # fmt: skip


def _steps(ref: str, champion: sc.OpsChampion | None, members: dict[int, str]
           ) -> tuple[sc.CoverageRow, dict[str, sc.CoverageStep]]:  # fmt: skip
    group, _, conf = cv.configs()[ref]
    c = cv.Comp(1, ref, conf.name, conf.country, str(conf.tier), "senior", False)
    d = {"configs": cv.configs(), "stored": {}, "caps": {}, "c2": {}, "champs": {}, "bridges": {},
         "bridge_years": [], "members": members, "tier2": cv.tier2_leagues(),
         "waves": {int(ref): ("italy_3", champion)} if champion else {}}  # fmt: skip
    row = cv._row(c, d, {})
    assert row.group == group
    return row, {s.step: s for s in cv._checklist(row)}


def test_every_family_that_serves_a_league_earns_its_ticks() -> None:
    _, s = _steps("138", _champion(T0), {138: "italy_3"})
    assert all(s[k].done for k in ("Initial prior", "Refit tier", "Bundle"))


def test_a_champion_without_a_live_refit_waits() -> None:
    # Serie C (138) is captured live: it waits for its first Monday refit
    row, s = _steps("138", _champion(None), {138: "italy_3"})
    assert s["Initial prior"].done and not s["Refit tier"].done
    assert s["Refit tier"].state == "waiting for its first Monday refit"
    assert row.serves == cv.LIVE_WAITING.format(model="phase1a_p6c_138")
    # a league whose config the capture does not load yet waits for its live capture
    ref = next(
        r
        for r in cv.configs()
        if r not in cv.captured_leagues() and int(r) not in cv.tier2_leagues()
    )
    row, s = _steps(ref, _champion(None), {int(ref): "italy_3"})
    assert s["Refit tier"].state == "waiting for its live capture"
    assert row.serves == cv.WAITING.format(model="phase1a_p6c_138")


def test_audited_seasons_with_nothing_stored_are_counted_apart() -> None:
    row = sc.CoverageRow(
        competition_id=1, league_id="143", name="Copa del Rey", country="Spain", tier="cup",
        level="senior", is_national=False, group="Domestic cups", config="config/competitions.yml",
        seasons=[2024, 2025], audited_seasons=[2023, 2024, 2025], last_audited=T0,
        latest_audited_season=2025, latest=[], matches=0, finished=0, bundle="spain",
        serves="", champion=None, bridge=None)  # fmt: skip
    audit = next(s for s in cv._checklist(row) if s.step == "Capability audit")
    assert audit.state == (
        "2 of 2 stored seasons audited (and 1 more with none stored), last on 2025-09-01"
    )


def test_history_needs_no_model_and_a_failed_league_still_does() -> None:
    from adatta.eval import p6a

    hist = next(
        r
        for r, (g, _, _) in cv.configs().items()
        if g == "Phase 6 wave A second tiers" and int(r) not in cv.tier2_leagues()
    )
    _, s = _steps(hist, None, {int(hist): "x"})
    assert s["Bundle"].done and not s["Refit tier"].needed and not s["Refit tier"].done
    row, s = _steps("494", None, {494: "greece"})  # Greece's second tier failed D152's holdout
    assert s["Refit tier"].needed and "D152" in s["Refit tier"].state
    assert row.serves == cv.TIER2_FAILED
    assert p6a.load_config().bundles  # the bundles the page reads history from
    row, s = _steps("42", None, {42: "england_lower"})  # League Two failed its holdout
    assert s["Refit tier"].needed and not s["Refit tier"].done and row.bundle == "england_lower"


def test_regional_cups_and_play_offs_say_what_serves_them() -> None:
    cup = next(r for r, (g, _, _) in cv.configs().items() if g == "Regional cups")
    row, _ = _steps(cup, None, {})
    assert row.bundle == "national"  # served since their reading passed (D116)
    offs = [r for r, (g, _, c) in cv.configs().items()
            if g == "Third tiers" and "play" in c.name.lower()]  # fmt: skip
    got = {r: _steps(r, None, {})[0] for r in offs}
    assert got["1006"].serves == cv.PLAY_OFFS  # Primera RFEF's: no group has passed
    for r in ("975", "976"):  # D155: Serie C's, trial forecasts once Serie C is served
        assert got[r].serves == cv.APART_WAITING and got[r].bundle == "italy_3"


def test_the_newest_finished_season_without_an_audit_is_picked() -> None:
    s = world()
    comps = [c for _, _, c in cv.configs().values()]
    for season in (10, 11, 20, 30):  # 39: 2024 and 2025, 140: 2024, UEFA: 2024
        match(s, season, 1, 2)
    match(s, 21, 1, 2, status="NS")  # not started: nothing to sample yet
    cap(s, 1, 10, "has_xg", "available", 1.0)
    cap(s, 3, 30, "has_xg", "available", 1.0)
    s.flush()
    assert newest_unaudited(s, comps) == {39: 2025, 140: 2024}


def _forecast(s: Session, mid: int, status: str | None) -> None:
    pr = models.ProjectionRun(generated_at=T0, as_of=T0, git_commit="x", lockfile_hash="x",
                              config_hash="x", component_versions={},
                              training_snapshot_hash="x", source_snapshot_ids={},
                              override_set_hash="x", seed=0)  # fmt: skip
    s.add(pr)
    s.flush()
    for sel, p in (("home", 0.5), ("draw", 0.3), ("away", 0.2)):
        s.add(models.MarketProjection(projection_run_id=pr.projection_run_id, match_id=mid,
                                      milestone="initial", market_type="1X2", line=None,
                                      selection=sel, probability=p, status=status))  # fmt: skip
    s.flush()


def test_projected_is_read_from_the_next_fixtures_stored_labels() -> None:
    """D158 part 8: the label the next fixtures' 1X2 was written with, and how many have one;
    a null label is a checked market from before D158; finished or far matches don't count."""
    s = world()
    now = T0 + timedelta(days=100)
    ids = [match(s, 11, 1, 2, status="NS") for _ in range(3)]  # Premier League 2025
    lg = [match(s, 21, 3, 4, status="NS") for _ in range(2)]  # La Liga 2025
    one = match(s, 41, 5, 6, status="NS")  # League One 2025: a fixture, no forecast
    s.flush()
    for mid in [*ids, *lg, one]:
        m = s.get(models.Match, mid)
        assert m is not None
        m.kickoff_time = now + timedelta(days=2)
    late = match(s, 11, 2, 1, status="NS")
    m = s.get(models.Match, late)
    assert m is not None
    m.kickoff_time = now + timedelta(days=30)  # beyond the window
    _forecast(s, ids[0], None)
    _forecast(s, ids[1], "checked")
    _forecast(s, lg[0], "failed")
    _forecast(s, lg[1], "not_checked")
    _forecast(s, late, "failed")
    got = cv.projections(s, now)
    assert (got[1].status, got[1].fixtures, got[1].forecast) == ("checked", 3, 2)
    assert (got[2].status, got[2].fixtures, got[2].forecast) == ("failed", 2, 2)  # tie: weaker
    assert (got[4].status, got[4].fixtures, got[4].forecast) == ("none", 1, 0)
    assert 3 not in got  # no fixture in the window
