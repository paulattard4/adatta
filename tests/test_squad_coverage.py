"""National squad offset data check (D98): the squad is the side's last national XI final by
the forecast time, each player's club is their latest club appearance final by then, a club
is rated only through a modelled league's fixture in the window, and the bar counts an
unusable team-match as below. Counts only: no result is read."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adatta.features import squad_coverage as sq
from adatta.features.referees import RESULT_LAG

T0 = datetime(2019, 6, 1, 18, 0, tzinfo=UTC)
D = timedelta(days=1)


def test_club_is_the_latest_final_appearance_in_the_window() -> None:
    clubs = sq.Clubs(
        [(7, T0 - 100 * D, 70), (7, T0 - 10 * D, 71), (7, T0 - RESULT_LAG / 2, 72),
         (8, T0 - 400 * D, 80)],
        [(71, T0 - 3 * D), (80, T0 - 2 * D), (72, T0 - 500 * D)],
    )  # fmt: skip
    # a match kicking off within the result lag of t is not final yet
    assert clubs.club(7, T0) == 71
    assert clubs.club(7, T0 + RESULT_LAG) == 72
    assert clubs.club(8, T0) is None  # last club appearance older than the window
    assert clubs.club(9, T0) is None
    assert clubs.rated(71, T0) and not clubs.rated(70, T0)
    assert not clubs.rated(72, T0)  # its modelled-league fixture is outside the window
    assert not clubs.rated(71, T0 - 4 * D)  # nothing known yet


def world() -> tuple[list[sq.Target], sq.SideMatches, sq.Starters, sq.Clubs]:
    # side 1: matches 1 (T0 - 30 d), 2 (T0 - 20 h: not final at T = kickoff - 24 h), and the
    # target 3 at T0; side 2: its only earlier match is 400 days back
    nat = [(1, 1, T0 - 30 * D, p, p <= 11) for p in range(1, 14)]
    nat += [(2, 1, T0 - 20 * timedelta(hours=1), p, True) for p in range(20, 31)]
    nat += [(3, 1, T0, p, True) for p in range(1, 12)]
    nat += [(4, 2, T0 - 400 * D, p, True) for p in range(40, 51)]
    nat += [(3, 2, T0, p, True) for p in range(40, 51)]
    side_matches, starters = sq.squads(nat)
    # players 1-8 at rated club 100, 9-11 at unrated club 101, 40-50 at rated 100
    apps = [(p, T0 - 5 * D, 100) for p in range(1, 9)]
    apps += [(p, T0 - 5 * D, 101) for p in range(9, 12)]
    apps += [(p, T0 - 5 * D, 100) for p in range(40, 51)]
    clubs = sq.Clubs(apps, [(100, T0 - 4 * D)])
    targets = [sq.Target(3, 1, "UEFA", T0), sq.Target(3, 2, "CAF", T0)]
    return targets, side_matches, starters, clubs


def test_the_squad_is_the_last_one_final_by_the_forecast_time() -> None:
    targets, side_matches, starters, clubs = world()
    a, b = sq.coverage(targets, side_matches, starters, clubs)
    # match 2 kicked off 20 h before: not final at T = kickoff - 24 h, so match 1's XI
    assert a.prev_match_id == 1 and a.starters == 11  # the bench (12, 13) is not counted
    assert a.rated == 8 and a.no_club == 0
    assert a.close_starters == 11 and a.close_rated == 8  # the announced XI is players 1-11
    # side 2's previous squad is older than the window: unusable at T, the close XI counts
    assert b.prev_match_id is None and b.starters == 0 and b.rated == 0
    assert b.close_rated == 11


def test_the_bar_counts_unusable_team_matches_as_below() -> None:
    def row(conf: str, year: int, rated: int, starters: int = 11) -> sq.Row:
        return sq.Row(match_id=0, team_id=0, conf=conf, year=year,
                      prev_match_id=1 if starters else None, starters=starters, rated=rated,
                      no_club=0, close_starters=11, close_rated=rated)  # fmt: skip

    rows = [row("UEFA", 2019, 8)] * 7 + [row("UEFA", 2019, 3)] * 2 + [row("UEFA", 2019, 0, 0)]
    rows += [row("UEFA", 2025, 0)] * 50  # outside the dev years: never in the bar
    rows += [row("CAF", 2018, 9)] * 6 + [row("CAF", 2018, 2)] * 4
    dev = {s["conf"]: s for s in sq.summary(rows, key="dev")}
    assert dev["UEFA"]["team_matches"] == 10 and dev["UEFA"]["usable"] == 9
    assert dev["UEFA"]["share_7plus"] == 0.7 and dev["UEFA"]["share_7plus_usable"] == 0.778
    assert dev["CAF"]["share_7plus"] == 0.6
    assert sq.verdict(rows) == {"CAF": False, "UEFA": True}
    years = {(s["conf"], s["period"]) for s in sq.summary(rows)}
    assert ("UEFA", "2025") in years and ("UEFA", "dev") not in years


def test_reads_no_result_and_fits_nothing() -> None:
    tree = ast.parse(Path("adatta/features/squad_coverage.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"MatchResult", "home_goals", "away_goals", "hg", "ag"} & names
    assert not {"pymc", "pm", "fit"} & names  # nothing is fitted
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {m for m in mods if m and (m.startswith("adatta.eval.holdout")
                                         or "odds" in m)}  # fmt: skip
