"""D130 Part A and Part B step 1 (docs/BEYOND_LEAGUES_PLAN.md "More cups")."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_backtest import LEAGUES
from test_serve import AS_OF, PROD, K, World

from adatta.api import views
from adatta.config import load_competitions
from adatta.db import models
from adatta.eval import more_cups as mc
from adatta.features import cup_ties, knockout
from adatta.model import continental as ct
from adatta.sim import uefa_trial as ut

FIVE = {45, 143, 137, 81, 66}


def _played(mid: int, home: int, away: int, status: str, nt: tuple[int, int],
            et: tuple[int | None, int | None] = (None, None),
            pens: tuple[int | None, int | None] = (None, None)) -> knockout.Played:  # fmt: skip
    return knockout.Played(mid, cup_ties.SINGLE, home, away, datetime(2019, 9, 1, tzinfo=UTC),
                           status, nt, et, pens)  # fmt: skip


def _tie(cup: int, season: int, rnd: str, p: knockout.Played) -> knockout.Tie:
    ties, _ = knockout.group(
        [(cup_ties.CupMatch(p.match_id, cup, season, rnd, p.home, p.away, p.kickoff), p)],
        cup_ties.load_formats(mc.PATH),
    )
    return ties[0]


def test_every_cup_has_rules_and_is_captured_live_not_as_a_calendar() -> None:
    rules = mc.load_rules()
    assert set(rules) == set(mc.cups())
    live = {c.league_id for c in load_competitions("config/competitions.yml")}
    calendar = {c.league_id for c in load_competitions("config/calendar_competitions.yml")}
    assert set(mc.cups()) | {ut.SUPER_CUP} <= live
    assert not (set(mc.cups()) | {ut.SUPER_CUP}) & calendar
    assert set(mc.status().values()) <= {mc.PENDING, mc.SERVED, mc.TRIAL}
    for cup in mc.cups():  # a rule for every season's final
        for season in (2016, 2019, 2023, 2026):
            rnd = "Finals" if (cup, season) == (556, 2016) else "Final"
            assert knockout.rule_for(rules, cup, season, rnd) is not None, (cup, season)


def test_the_rules_know_each_cups_extra_time() -> None:
    rules = mc.load_rules()
    level_pens = _played(1, 1, 2, "PEN", (1, 1), pens=(4, 3))
    after_et = _played(2, 1, 2, "AET", (1, 1), et=(1, 0))
    # the EFL Cup: straight to penalties before the final from 2018/19, extra time until then
    for season, rnd, p, ok in ((2019, "1st Round", level_pens, True),
                               (2019, "1st Round", after_et, False),
                               (2019, "Final", after_et, True),
                               (2016, "1st Round", after_et, True)):  # fmt: skip
        why = knockout.check(_tie(48, season, rnd, p), knockout.rule_for(rules, 48, season, rnd))
        assert (why is None) == ok, (season, rnd, p.status)
    # the Supercoppa: no extra time in the four-club seasons, extra time again from 2026/27
    for season, ok in ((2023, False), (2026, True), (2021, True)):
        why = knockout.check(_tie(547, season, "Final", after_et),
                             knockout.rule_for(rules, 547, season, "Final"))  # fmt: skip
        assert (why is None) == ok, season


def test_a_pending_cup_is_not_served_and_the_served_cups_stay_the_five(tmp_path: Path) -> None:
    assert set(cup_ties.cup_bundles()) == FIVE  # the European model's Elo history is unchanged
    # the six passed their pooled dev check (2026-12-17, CI run 50081463963)
    assert mc.served() == mc.cups() and len(mc.served()) == 6
    assert mc.pending_reason(48) is None
    pending = tmp_path / "more_cups.yml"
    pending.write_text(mc.PATH.read_text().replace("status: served", "status: pending"))
    assert mc.served(pending) == {}  # nothing is served before its dev check
    why = mc.pending_reason(48, pending)
    assert why is not None and "EFL Cup" in why
    assert mc.pending_reason(45) is None  # not one of D130's cups
    assert set(ct.COMPS) == {"2", "3", "848"}  # C1's inputs are unchanged
    assert ut.SUPER_CUP in ut.LEAGUES  # the UEFA Super Cup is the European trial's


def test_the_dev_verdict_pools_the_cups_against_the_noise_floor() -> None:
    rng = np.random.default_rng(7)
    p = rng.dirichlet([4, 2.5, 3], size=196)
    y = (rng.random(196)[:, None] > p.cumsum(axis=1)).sum(axis=1)  # drawn from the forecast
    hg, ag = np.where(y == 0, 1, 0), np.where(y == 2, 1, 0)
    pred = pl.DataFrame({"p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2],
                         "hg": hg, "ag": ag})  # fmt: skip
    v = mc.verdict(pred)
    assert v["n"] == 196 and v["pass"]  # a calibrated forecast passes
    bad = pred.with_columns(hg=pl.lit(1), ag=pl.lit(0))  # every tie a home win
    assert not mc.verdict(bad)["pass"]


def test_the_baseline_cups_are_calendar_only_and_never_a_modelled_competition() -> None:
    comps = load_competitions(str(mc.BASELINE_CUPS))
    assert comps and all(not c.detail and c.tier == "cup" for c in comps)
    assert not {c.country for c in comps} & set(mc.FIVE_COUNTRIES)
    others = {c.league_id for f in ("config/competitions.yml", *mc.BASELINE_FILES,
                                    "config/calendar_competitions.yml")
              for c in load_competitions(f)}  # fmt: skip
    assert others.isdisjoint(c.league_id for c in comps)
    assert {c.country for c in comps} <= set(mc.baseline_countries())


class CWorld(World):
    """test_serve's world with an EFL Cup season and a refit."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.refit(AS_OF)
        c = models.Competition(source_id="api_football", source_ref="48", name="EFL Cup",
                               country="England", tier="cup")  # fmt: skip
        self.s.add(c)
        self.s.flush()
        se = models.Season(competition_id=c.competition_id, year=2026)
        self.s.add(se)
        self.s.flush()
        self.season[48] = se.season_id
        for h, a, lg in ((1, 2, 39), (3, 4, 39), (5, 6, 40)):
            self.fixture(AS_OF - timedelta(days=3), league=lg, home=h, away=a, status="FT")
        self.s.flush()


def test_a_pending_cups_tie_is_listed_with_why_it_has_no_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = CWorld(tmp_path)
    mid = w.fixture(K, league=48, home=1, away=5, rnd="3rd Round")
    ctx = views.Context(bundles={"england": LEAGUES}, model_name=PROD, max_goals=10,
                        store=w.store)  # fmt: skip
    assert 48 in ctx.cups and 48 not in ctx.pending_cups  # served since 2026-12-17
    pending = {k: mc.PENDING for k in mc.cups()}
    monkeypatch.setattr(mc, "status", lambda path=mc.PATH: pending)
    assert 48 not in ctx.cups and ctx.pending_cups[48] == "england"
    now = K - timedelta(days=2)
    fl = views.fixture_list(w.s, ctx, now)
    rows = {f.match_id: f for g in fl.competitions for f in g.fixtures}
    assert rows[mid].headline is None
    assert rows[mid].no_projection_reason == mc.pending_reason(48)
    v = views.match_view(w.s, ctx, mid, now)
    assert v.matrix is None and v.no_projection_reason == mc.pending_reason(48)
