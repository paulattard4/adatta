"""Phase 6 wave B (D108 (g)): the live Phase 1a refit is the model the holdout scored (with
D109's fit for the no-home leagues), withheld goals markets are not served, only champions
count, and the retest gate matches the holdout's. Synthetic data only."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config
from test_c2_live import _one_week, _weeks

from adatta.eval import harness, p6a, p6b
from adatta.model import c2_live, p6b_live
from adatta.sim import p6b_serve, serve


def _conf(no_home: list[int]) -> p6b.P6bConfig:
    return p6b.P6bConfig(second_tier_available="07-01", second_tier_by_league={C2L[1]: "01-01"},
                         bundles={"x": C2L}, rounds={}, targets={}, no_home=no_home,
                         max_goals_by_bundle={})  # fmt: skip


def _frame(conf: p6b.P6bConfig) -> pl.DataFrame:
    return p6a.annotate(c2_matches().drop("target", "available_at"), "x", conf, 3.0)


@pytest.mark.parametrize("no_home", [[], [C2L[0]], list(C2L)])
def test_live_refit_reproduces_the_scored_phase1a_exactly(no_home: list[int]) -> None:
    conf = _conf(no_home)
    df = _frame(conf)
    cfg = config().model_copy(update={"max_goals": 20})
    for week in _weeks(df, cfg, 3):
        ref = p6b.predictions(_one_week(df, week), C2L, cfg, [2019], conf)
        ref = ref.filter(pl.col("model") == "dixon_coles")
        assert ref.height and ref["as_of"].unique().to_list() == [week]
        fit = p6b_live.fit_as_of(df, C2L, cfg, week, "x", conf)
        assert fit.n_train == int(ref["n_train"][0])
        for i in range(len(C2L)):
            assert (fit.params.home_league[i] == 0) == (C2L[i] in no_home)
        for r in ref.iter_rows(named=True):
            m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            a, b = np.indices(m.shape)
            got = (m[a > b].sum(), np.trace(m), m[a < b].sum())
            assert np.allclose(got, (r["p_home"], r["p_draw"], r["p_away"]), rtol=0, atol=1e-9)


def test_without_no_home_leagues_it_is_c2s_fit() -> None:
    conf = _conf([])
    df = _frame(conf)
    cfg = config().model_copy(update={"max_goals": 20})
    week = _weeks(df, cfg, 1)[0]
    a = p6b_live.fit_as_of(df, C2L, cfg, week, "x", conf)
    b = c2_live.fit_as_of(df, C2L, cfg, week, "x")
    assert a.training_hash == b.training_hash
    assert np.array_equal(a.params.attack, b.params.attack)


def _fit_and_fixture() -> tuple[c2_live.Fit, serve.Fixture]:
    conf = _conf([])
    df = _frame(conf)
    cfg = config().model_copy(update={"max_goals": 20})
    fit = p6b_live.fit_as_of(df, C2L, cfg, _weeks(df, cfg, 1)[0], "ukraine", conf)
    r = df.filter(pl.col("target")).row(0, named=True)
    return fit, serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"],
                              2019)  # fmt: skip


def test_withheld_goals_markets_are_not_served(monkeypatch: Any) -> None:
    fit, f = _fit_and_fixture()
    p6b_serve.withheld.cache_clear()
    monkeypatch.setattr(p6b_serve, "withheld", lambda: {f.league_id: frozenset({"BTTS"})})
    probs, tail = p6b_serve.markets(fit, f, 20)
    kinds = {k[0] for k in probs}
    assert kinds == {"1X2", "OU"} and tail < p6b_live.TAIL_MAX
    assert sum(probs[("1X2", None, k)] for k in serve.RESULTS) == pytest.approx(1.0, abs=1e-12)
    monkeypatch.setattr(p6b_serve, "withheld", lambda: {})
    assert {k[0] for k in p6b_serve.markets(fit, f, 20)[0]} == {"1X2", "OU", "BTTS"}


def test_the_holdout_verdict_sets_the_withheld_markets() -> None:
    p6b_serve.withheld.cache_clear()
    w = p6b_serve.withheld()
    assert len(w) == 25
    assert w[116] == {"OU", "BTTS"} and w[327] == {"OU", "BTTS"}  # Belarus, Georgia
    assert w[312] == w[389] == w[408] == {"BTTS"}  # Andorra, Kazakhstan, Northern Ireland
    assert w[333] == frozenset()  # Ukraine serves both


def test_wave_b_serves_its_champions_only() -> None:
    from adatta.sim import c2_serve as cs

    fam = next(f for f in cs.families() if f.name == "p6b")
    assert fam.model == p6b_live.MODEL and fam.label == p6b_serve.LABEL
    champs = {333: SimpleNamespace(), 312: SimpleNamespace()}
    fam = cs.Family(**{**fam.__dict__, "champions": lambda s: champs})
    _, bundle_of, _ = fam.served(None)  # type: ignore[arg-type]
    assert bundle_of == {333: "ukraine", 312: "andorra"}


def test_the_retest_gate_matches_the_holdout_gate() -> None:
    import json
    from pathlib import Path

    r, g = p6b_serve.retest_gate(), p6b.load_gate()
    for k in ("model", "comparator", "paired_interval", "metrics", "calibration",
              "market_metrics", "max_market_rel_worse"):  # fmt: skip
        assert r[k] == g[k], k
    assert r["end"] == g["retest_end"] == "2028-07-01T00:00:00Z"
    rejected = json.loads(Path(p6b_serve.VERDICT).read_text())["rejected"]
    assert sorted(r["leagues"]) == sorted(int(x) for x in rejected)
    assert r["start"] == "2026-12-14T00:00:00Z"
    from adatta.eval import holdout as ho

    assert ho._marker(r["opening"]).endswith("opened_p6b_retest.json")


def test_the_config_hash_covers_the_scope_and_the_fit_code() -> None:
    cfg = p6b_live.scoring_config()
    assert cfg.max_goals == 20 and len(p6b_live.config_hash(cfg)) == 16
    assert "adatta/eval/shared_grounds.py" in p6b_live.CODE
    assert set(c2_live.CODE) <= set(p6b_live.CODE)
    assert harness.load_config().max_goals != 0
