"""D155: Serie C's play-offs as trials. The rules file's competitions stored apart, the trial's
scope for them (only once their bundle is served, scored as the home side's group), D141's look
kept to D129's families, and the look's locks. Synthetic data only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from test_playoff_trial import PWorld
from test_serve import K

from adatta.adapters.storage import LocalStore
from adatta.db import models
from adatta.eval import playoffs as po
from adatta.eval import playoffs_look as pl_look
from adatta.eval import playoffs_seriec as ev
from adatta.eval.selection import HoldoutRefused
from adatta.features import knockout
from adatta.features import playoff_apart as pa
from adatta.sim import c2_serve
from adatta.sim import playoff_trial as pt

PARENT = (138, 942, 943)


def test_the_rules_file_maps_serie_cs_play_offs_to_their_league() -> None:
    a = po.apart()
    assert set(a) == {975, 976} and all(x == pa.Apart("p6c", "italy_3", PARENT) for x in a.values())
    assert 975 not in po.leagues() and 976 not in po.leagues()  # D129's five are unchanged
    rules = po.load_rules()
    first = knockout.rule_for(rules, 976, 2026, "Promotion Play-offs - 1st Round")
    third = knockout.rule_for(rules, 976, 2023, "Promotion Play-offs - 3rd Round")
    final = knockout.rule_for(rules, 976, 2022, "Promotion Play-offs - Finals")
    out = knockout.rule_for(rules, 975, 2022, "Relegation Play-offs - Finals")
    assert first is not None and first.legs == 1 and first.level == knockout.SEED
    assert not first.extra_time
    assert third is not None and third.legs == 2 and third.level == knockout.SEED
    assert final is not None and final.extra_time and final.level == knockout.PENALTIES
    assert out is not None and out.legs == 2 and out.level == knockout.SEED
    assert po.status_fixes()["1029768"] == "PEN"
    assert 1580 in po.seed_exceptions()[(976, 2023)]  # Catania, the cup winner
    assert po.seed_exceptions().keys() <= {(c, y) for c in a for y in range(2022, 2100)}


def test_p6c_is_not_in_d129s_population() -> None:
    assert "p6c" not in pt.TRIAL_FAMILIES and "p6c" not in pl_look.FAMILIES
    assert (pt.FIVE, *pt.TRIAL_FAMILIES) == pl_look.FAMILIES


def _apart_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: bool) -> PWorld:
    """PWorld (teams 1-4 in league 39, 5-6 in 40) with a play-off competition 977 stored apart,
    whose bundle is a stub Phase 1a family's."""
    w = PWorld(tmp_path)
    c = models.Competition(source_id="api_football", source_ref="977", name="L977",
                           country="England", tier="2", level="senior")  # fmt: skip
    w.s.add(c)
    w.s.flush()
    se = models.Season(competition_id=c.competition_id, year=2026)
    w.s.add(se)
    w.s.flush()
    w.season[977] = se.season_id
    conf = SimpleNamespace(bundles={"england": [39, 40]},
                           rounds={39: {"Regular Season": "regular"},
                                   40: {"Regular Season": "regular"}})  # fmt: skip
    fam = SimpleNamespace(name="p6x", served=lambda s: (conf, {39: "england"} if served else {},
                                                        {}))  # fmt: skip
    monkeypatch.setattr(c2_serve, "families", lambda: [fam])
    monkeypatch.setattr(pt, "apart", lambda path=pa.RULES_PATH: {
        977: pa.Apart("p6x", "england", (39, 40))})  # fmt: skip
    return w


def test_an_apart_play_off_is_scored_as_the_home_sides_group(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch
                                                             ) -> None:  # fmt: skip
    w = _apart_world(tmp_path, monkeypatch, served=True)
    cross = w.fixture(K, league=977, home=5, away=1, rnd="Promotion Play-offs - 1st Round")
    outside = w.fixture(K, league=977, home=6, away=7, rnd="Promotion Play-offs - 1st Round")
    sc = pt.scope(w.s, {}, [models.Match.match_id.in_([cross, outside])])
    fx = sc[cross].fixture
    assert fx is not None and (fx.family, fx.bundle) == ("p6x", "england")
    assert fx.fx.league_id == 40 and (fx.fx.home, fx.fx.away) == (5, 1)
    assert sc[outside].fixture is None and sc[outside].reason == pt.OTHER_LEAGUE


def test_nothing_is_forecast_before_the_bundle_is_served(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch
                                                         ) -> None:  # fmt: skip
    w = _apart_world(tmp_path, monkeypatch, served=False)
    mid = w.fixture(K, league=977, home=5, away=1, rnd="Promotion Play-offs - 1st Round")
    assert pt.scope(w.s, {}, [models.Match.match_id == mid]) == {}


def test_d141s_look_reads_d129s_families_only(tmp_path: Path) -> None:
    w = PWorld(tmp_path)
    ids = [w.fixture(K - timedelta(days=d), league=40, home=5, away=1, status="FT",
                     rnd="Promotion Play-offs - Final") for d in (1, 2)]  # fmt: skip
    sels = [
        ["1X2", None, s, p, None, None] for s, p in (("home", 0.5), ("draw", 0.3), ("away", 0.2))
    ]
    for mid, fam in zip(ids, ("c2", "p6c"), strict=True):
        w.s.add(models.MatchResult(match_id=mid, source_id="api_football", home_goals_nt=1,
                                   away_goals_nt=0, observed_at=K, ingested_at=K))  # fmt: skip
        w.s.add(models.PlayoffTrial(
            match_id=mid, milestone="T-24h", generated_at=K - timedelta(days=4), family=fam,
            bundle="england", model_run_id=1, fit_as_of=K - timedelta(days=5), league_id=40,
            swapped=False, point=True, selections=sels, matrix={}))  # fmt: skip
    w.s.flush()
    d129, _ = pl_look.load_live(w.s, (2026,))
    mine, _ = pl_look.load_live(w.s, (2026,), families=("p6c",))
    assert d129["match_id"].to_list() == [ids[0]] and mine["match_id"].to_list() == [ids[1]]


def test_the_dev_reference_reads_dev_seasons_only() -> None:
    with pytest.raises(HoldoutRefused):
        ev.dev_matches(None, (2023, 2024))
    assert ev.DEV_SEASONS == (2022, 2023)


def test_monday_before_is_the_live_refits_as_of() -> None:
    sat = datetime(2027, 5, 15, 18, tzinfo=UTC)
    mon = datetime(2027, 5, 10, tzinfo=UTC)
    assert ev.monday_before(sat) == mon and ev.monday_before(mon + timedelta(hours=20)) == mon


def test_dev_scores_each_match_from_its_mondays_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from adatta.eval import ranges as rg
    from adatta.model import ranges

    asked: list[tuple[datetime, int]] = []

    class Fit:
        def __init__(self, as_of: datetime) -> None:
            self.as_of = as_of

        def matrix(self, h: int, a: int, lg: int, n: int) -> tuple[Any, float]:
            import numpy as np

            asked.append((self.as_of, lg))
            m = np.zeros((3, 3))
            m[1, 0], m[1, 1], m[0, 1] = 0.5, 0.3, 0.2
            return m, 0.0

    monkeypatch.setattr(
        rg, "scope", lambda f, b: (None, list(PARENT), SimpleNamespace(max_goals=2))
    )
    monkeypatch.setattr(ranges, "fit_as_of", lambda df, lgs, c, as_of, b, conf: Fit(as_of))
    k = [datetime(2023, 5, 13, 18, tzinfo=UTC), datetime(2023, 5, 14, 18, tzinfo=UTC),
         datetime(2023, 5, 17, 18, tzinfo=UTC)]  # fmt: skip
    m = pl.DataFrame({"match_id": [1, 2, 3], "kickoff": k, "round": ["r"] * 3,
                      "home": [1, 2, 3], "away": [4, 5, 6], "season": [2022] * 3,
                      "hg": [1, 0, 2], "ag": [0, 0, 2], "home_group": [138, 943, None],
                      "away_group": [942, 942, 942]})  # fmt: skip
    got = ev.dev(m, pl.DataFrame())
    assert got["match_id"].to_list() == [1, 2]  # a side not in the fit is left out
    assert asked == [(datetime(2023, 5, 8, tzinfo=UTC), 138), (datetime(2023, 5, 8, tzinfo=UTC),
                                                               943)]  # fmt: skip
    assert got.row(0, named=True)["p_home"] == pytest.approx(0.5)


def test_gate_file_and_the_looks_locks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g = ev.load_gate()
    assert g["decision"] == "D155" and g["register"] == "O50"
    assert tuple(g["competitions"]) == ev.COMPETITIONS and g["family"] == ev.FAMILY
    assert g["bundle"] == ev.BUNDLE and tuple(g["seasons"]) == ev.SEASONS
    assert g["opens_after"] == f"{ev.OPENS_AFTER:%Y-%m-%d}" and g["milestone"] == pl_look.MILESTONE
    for k, want in (("ece_bins", pl_look.ECE_BINS), ("floor_quantile", pl_look.FLOOR_QUANTILE),
                    ("n_sims", pl_look.N_SIMS), ("seed", pl_look.SEED)):  # fmt: skip
        assert g[k] == want, k  # D141's check, unchanged
    assert not g["dev_reference"]["gating"]
    with pytest.raises(SystemExit, match="opens after"):
        ev.main(["read"], now=datetime(2027, 7, 1, tzinfo=UTC))
    with pytest.raises(SystemExit, match="Monday"):
        ev.main(["dev"], now=datetime(2026, 12, 28, 9, tzinfo=UTC))
    from adatta.adapters import storage

    store = LocalStore(tmp_path)
    store.put(ev.VERDICT, json.dumps({"pass": True}).encode())
    monkeypatch.setattr(storage, "make_store", lambda _: store)
    with pytest.raises(SystemExit, match="read once"):
        ev.main(["read"], now=datetime(2027, 7, 2, tzinfo=UTC))


def test_the_verdict_is_d141s_check() -> None:
    import numpy as np

    rng = np.random.default_rng(3)
    n = 60
    p = rng.dirichlet([4, 3, 3], n)
    y = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    df = pl.DataFrame({"match_id": range(n), "season": 2026, "round": "r", "home": 1,
                       "away": 2, "hg": np.where(y == 0, 1, 0), "ag": np.where(y == 2, 1, 0),
                       "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2]})  # fmt: skip
    v = ev.verdict(df, 2)
    assert v["pass"] == pl_look.calibration(df)["pass"] and v["left_out"] == 2
    assert ev.lines(v)[0].startswith("n 60 (left out 2): home ECE")
    assert not ev.verdict(df.head(0), 0)["pass"]  # nothing to read: not a pass
