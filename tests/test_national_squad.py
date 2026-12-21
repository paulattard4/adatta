"""D150: the national squad offset. The club scale, the squad measure as of a match, its
leakage check, where it enters the national model, and the dev verdict. Synthetic data only."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from adatta.features import squad_coverage as sq
from adatta.features import squad_offset as so
from adatta.model import continental as ct
from adatta.model import national as nt
from adatta.model import national_squad as ns
from adatta.model.national_regulars import OUTCOMES

D = timedelta(days=1)
T0 = datetime(2019, 6, 1, 18, tzinfo=UTC)
STRONG, WEAK = range(100, 106), range(200, 206)  # clubs of league A and league B


def history(shift: int = 0) -> pl.DataFrame:
    """Two leagues that beat only their own, and A's clubs beating B's 3-0 in Europe."""
    rows, k = [], datetime(2016, 8, 1, 15, tzinfo=UTC)
    rng = np.random.default_rng(3)
    for i in range(1100):
        if i % 5 == 4:
            h, a = int(rng.choice(STRONG)), int(rng.choice(WEAK))
            row: tuple[Any, ...] = (h, a, None, 3, 0) if i % 2 else (a, h, None, 0, 3)
        else:
            side = STRONG if i % 2 else WEAK
            h, a = (int(c) for c in rng.choice(side, 2, replace=False))
            row = (h, a, "A" if side is STRONG else "B", 1, 1)
        rows.append((i, k + i * D + timedelta(hours=shift), *row))
    schema: Any = {"match_id": pl.Int64, "kickoff": pl.Datetime("us", "UTC"), "home": pl.Int64,
              "away": pl.Int64, "league": pl.Utf8, "hg": pl.Int64, "ag": pl.Int64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema, orient="row")


def test_the_elo_is_continentals_own() -> None:
    # within a league the average never moves, so the gaps between its clubs must be the same
    hist = history().filter(pl.col("league").is_not_null()).with_columns(hg=pl.col("home") % 3)
    states, cross = so.club_elo(hist)
    t = datetime(2019, 1, 7, tzinfo=UTC)
    above = {c: [s[2] for s in v if s[0] + ct.LAG <= t][-1] for c, v in states.items()}
    pairs = [(a, b) for side in (STRONG, WEAK) for a in side for b in side if a < b]
    want = ct.elo_at(hist, [(i, t, a, b) for i, (a, b) in enumerate(pairs)],
                     neutral=set(range(len(pairs))))  # fmt: skip
    got = {i: above[a] - above[b] for i, (a, b) in enumerate(pairs)}
    assert got == pytest.approx(want) and max(abs(v) for v in want.values()) > 50
    assert not cross


def test_league_levels_separate_what_the_elo_starts_level() -> None:
    scale = so.Scale.build(history(), range(2017, 2020))
    a, b = scale.strength(100, T0), scale.strength(200, T0)
    assert a is not None and b is not None and a - b > 1.5  # they win 3-0
    assert scale.strength(100, datetime(2017, 5, 1, tzinfo=UTC)) is None  # no levels yet
    assert scale.strength(999, T0) is None


def test_levels_use_only_matches_before_their_july() -> None:
    hist = history()
    cut = hist.filter(pl.col("kickoff") < datetime(2018, 7, 1, tzinfo=UTC) - timedelta(hours=3))
    whole, part = (so.Scale.build(h, [2018]).levels[2018] for h in (hist, cut))
    assert whole == part


def world(changed: bool = False) -> so.Raw:
    """One side whose eleven play in league A, until its last five competitive lineups, when
    (if `changed`) they come from league B."""
    kick = [T0 - 30 * D * (14 - i) for i in range(14)] + [T0]
    side, starters, apps = [], {}, []
    for i, k in enumerate(kick):
        weak = changed and i >= 9
        ps = [(50 if weak else 0) + p for p in range(11)]
        side.append((k, i))
        starters[(i, 1)] = ps
        apps += [(p, k - 5 * D, (200 if weak else 100) + p % 6) for p in ps]
    fixtures = [(c, k - 5 * D) for k in kick for c in (*STRONG, *WEAK)]
    return so.Raw([sq.Target(i, 1, "UEFA", k) for i, k in enumerate(kick)], {1: side}, starters,
                  apps, fixtures, history(), frozenset())  # fmt: skip


def test_x_is_the_recent_squads_against_the_sides_own_usual() -> None:
    same = so.measure(world().squads(), {14}).row(0, named=True)
    weaker = so.measure(world(changed=True).squads(), {14}).row(0, named=True)
    assert same["xis"] == 5 and abs(same["x"]) < 0.3
    assert weaker["x"] < -1.0  # goals: clubs of the league that loses 3-0
    early = so.measure(world().squads(), {3})
    assert early["x"].to_list() == [None] or early.is_empty()  # fewer than MIN_OWN before it


def test_friendlies_say_nothing_about_the_squad_to_expect() -> None:
    raw = world(changed=True)
    raw.friendlies = frozenset(range(9, 14))  # the weak lineups were all friendlies
    x = so.measure(raw.squads(), {14}).row(0, named=True)
    assert x["s"] > so.measure(world(changed=True).squads(), {14}).row(0, named=True)["s"] + 1


def test_nothing_after_the_as_of_time_moves_x() -> None:
    raw = world(changed=True)
    t = T0 - sq.LEAD
    before = so.measure(raw.squads(), {14}).row(0, named=True)
    assert so.measure(raw.until(t, 14, {1}).squads(), {14}).row(0, named=True) == before
    raw.starters[(14, 1)] = [999] * 11  # the match's own lineup
    raw.apps += [(p, t - timedelta(hours=2), 100) for p in range(50, 61)]  # not final by t
    assert so.measure(raw.squads(), {14}).row(0, named=True) == before


def test_seven_rated_starters_are_needed() -> None:
    raw = world()
    raw.starters = {k: v[:6] for k, v in raw.starters.items()}
    assert so.measure(raw.squads()).is_empty()


def targets(n: int) -> pl.DataFrame:
    rows = []
    for i in range(n):
        k = datetime(2019, 3, 1, 19, tzinfo=UTC) + i * D
        rows.append({"match_id": i, "league_id": "32", "type": ("qualifier", "friendly")[i % 2],
                     "comp_conf": "UEFA", "kickoff": k, "monday": ct.monday(k), "home": 1,
                     "away": 2, "conf_home": "UEFA", "conf_away": "UEFA", "role": "home",
                     "hg": (2, 0, 1)[i % 3], "ag": (0, 1, 1)[i % 3]})  # fmt: skip
    return pl.DataFrame(rows, schema=nt.TARGET_SCHEMA)


def test_a_side_without_an_x_counts_as_its_usual() -> None:
    x = pl.DataFrame([{"match_id": 0, "team_id": 1, "s": 1.0, "x": 0.2, "xis": 5},
                      {"match_id": 1, "team_id": 2, "s": 1.0, "x": 0.3, "xis": 5},
                      {"match_id": 1, "team_id": 1, "s": 1.0, "x": 0.1, "xis": 5},
                      {"match_id": 2, "team_id": 1, "s": 1.0, "x": None, "xis": 5}],
                     schema=so.SCHEMA)  # fmt: skip
    got = ns.with_x(targets(3), x)
    assert got["x"].to_list() == pytest.approx([0.2, -0.2, 0.0])
    assert got["has_x"].to_list() == [True, True, False]
    assert got["both_x"].to_list() == [False, True, False]


def verdict(better: bool = True, beta_lo: float = 0.1, changed: int = 0) -> dict[str, Any]:
    """600 matches whose outcomes follow the truth: the new forecast is the truth and the served
    one is flattened from it, or the other way round."""
    n, rng = 600, np.random.default_rng(1)
    draw, win = rng.uniform(0.2, 0.3, n), rng.uniform(0.2, 0.8, n)
    truth = np.stack([(1 - draw) * win, draw, (1 - draw) * (1 - win)], axis=1)
    out = np.array([rng.choice(3, p=p) for p in truth])
    flat = truth + 0.8 * (truth.mean(axis=0) - truth)
    hg, ag = (pl.Series(np.where(out == k, 2, 1), dtype=pl.Int64) for k in (0, 2))
    tg = targets(n).with_columns(hg=hg, ag=ag)
    x = [{"match_id": i, "team_id": t, "s": 1.0, "x": 0.1, "xis": 5} for i in range(n)
         for t in ((1, 2) if i % 3 else (1,))]  # fmt: skip
    tg = ns.with_x(tg, pl.DataFrame(x, schema=so.SCHEMA))

    def named(prefix: str, a: Any) -> dict[str, pl.Series]:
        return {f"{prefix}_{o}": pl.Series(a[:, k]) for k, o in enumerate(OUTCOMES)}

    new, served = (truth, flat) if better else (flat, truth)
    mine = tg.with_columns(has_regulars=pl.col("match_id") % 2 == 0, **named("b", new))
    diag = {"as_of": "2023-12-01", "beta": [0.4, 0.1], "beta_95": [beta_lo, 0.7],
            "gates_ok": True, "failed": [], "rhat": 1.001}  # fmt: skip
    leak = {"n": 50, "changed": changed, "ok": changed == 0}
    text, rep = ns.judge(mine, tg.with_columns(**named("base", served)), [diag],
                         {"0.25": [0.38, 0.1], "1": [0.41, 0.1]}, leak)  # fmt: skip
    assert ("PASSES" in text) is rep["passed"]
    return rep


def failed(rep: dict[str, Any]) -> list[str]:
    return [k[0] for k, ok in rep["checks"].items() if not ok]


def test_the_verdict_needs_a_better_score_and_an_effect_above_zero() -> None:
    good = verdict()
    assert good["passed"] and good["proven"]
    assert good["segments"]["both sides"]["n"] == 400 and good["segments"]["one side"]["n"] == 200
    assert failed(verdict(beta_lo=-0.01)) == ["2"]
    assert failed(verdict(changed=1)) == ["6"]
    assert "1" in failed(verdict(better=False))


def test_the_measure_reads_no_international_result_or_odds() -> None:
    tree = ast.parse(Path("adatta/features/squad_offset.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"MatchResult", "home_goals_nt", "away_goals_nt", "OddsSnapshot"} & names
    assert not any("odds" in n.lower() for n in names)
