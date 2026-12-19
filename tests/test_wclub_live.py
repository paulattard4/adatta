"""Women's club leagues (D119 (g), D146): the live refit is the model the holdouts scored,
with NWSL's own settings, withheld goals markets are not served, only champions count, and
the women's family stays out of the play-off trial. Synthetic data only."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config
from test_c2_live import _one_week, _weeks

from adatta.eval import harness, p6a, p6b, wclub
from adatta.model import c2_live, wclub_live
from adatta.sim import serve, wclub_serve


def _conf(own: dict[str, Any] | None = None) -> wclub.WclubConfig:
    return wclub.WclubConfig(second_tier_available="07-01", second_tier_by_league={},
                             bundles={"x": C2L}, rounds={}, targets={}, no_home=[],
                             max_goals_by_bundle={"x": 30},
                             phase1a_by_bundle=own or {})  # fmt: skip


def _frame(conf: wclub.WclubConfig) -> pl.DataFrame:
    return p6a.annotate(c2_matches().drop("target", "available_at"), "x", conf, 3.0)


@pytest.mark.parametrize("own", [None, {"x": {"half_life_days": 180, "team_prior_sd": 0.2}}])
def test_live_refit_reproduces_the_scored_phase1a_with_the_bundles_settings(own: Any) -> None:
    conf = _conf(own)
    df = _frame(conf)
    base = config().model_copy(update={"max_goals": 30})
    cfg = wclub.settings_for(base, conf, "x")
    if own:
        assert cfg.phase1a_selected.half_life_days == 180 != base.phase1a_selected.half_life_days
    for week in _weeks(df, cfg, 2):
        ref = p6b.predictions(_one_week(df, week), C2L, cfg, [2019], conf)
        ref = ref.filter(pl.col("model") == "dixon_coles")
        fit = wclub_live.fit_as_of(df, C2L, base, week, "x", conf)  # base: settings applied
        assert fit.n_train == int(ref["n_train"][0])
        for r in ref.iter_rows(named=True):
            m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            a, b = np.indices(m.shape)
            got = (m[a > b].sum(), np.trace(m), m[a < b].sum())
            assert np.allclose(got, (r["p_home"], r["p_draw"], r["p_away"]), rtol=0, atol=1e-9)


def test_nwsl_has_its_own_live_settings_and_fit_key() -> None:
    usa, spain = wclub_live.scoring_config("usa"), wclub_live.scoring_config("spain")
    assert (usa.phase1a_selected.half_life_days, usa.phase1a_selected.team_prior_sd) == (180, 0.2)
    assert spain.phase1a_selected == harness.load_config().phase1a_selected
    assert usa.max_goals == spain.max_goals == 30
    assert wclub_live.config_hash(usa) != wclub_live.config_hash(spain)


def test_withheld_goals_markets_are_not_served(monkeypatch: Any) -> None:
    conf = _conf()
    df = _frame(conf)
    cfg = config().model_copy(update={"max_goals": 30})
    fit = wclub_live.fit_as_of(df, C2L, cfg, _weeks(df, cfg, 1)[0], "spain", conf)
    r = df.filter(pl.col("target")).row(0, named=True)
    f = serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"], 2019)
    monkeypatch.setattr(wclub_serve, "withheld", lambda: {f.league_id: frozenset({"BTTS"})})
    probs, tail = wclub_serve.markets(fit, f, 20)
    assert {k[0] for k in probs} == {"1X2", "OU"} and tail < c2_live.TAIL_MAX
    assert sum(probs[("1X2", None, k)] for k in serve.RESULTS) == pytest.approx(1.0, abs=1e-12)


def test_withheld_markets_come_from_both_verdicts() -> None:
    wclub_serve.withheld.cache_clear()
    w = wclub_serve.withheld()
    assert set(w) == {int(x) for x in wclub.load_gate()["targets"]} | {254}
    assert w[146] == {"OU"} and w[139] == {"BTTS"} and w[712] == {"OU", "BTTS"}
    assert w[254] == frozenset() and w[44] == frozenset()


def test_the_women_are_a_family_outside_the_playoff_trial() -> None:
    from adatta.sim import c2_serve as cs
    from adatta.sim import playoff_trial as pt

    fams = cs.families()
    assert [f.name for f in fams][:4] == ["c2", "p6a", "p6b", "wclub"]
    assert "wclub" not in pt.TRIAL_FAMILIES and fams[3].label == wclub_serve.LABEL
    conf = wclub.load_config()
    fam = cs.Family(**{**fams[3].__dict__, "champions": lambda s: {44: 1, 699: 1, 254: 1}})
    _, bundle_of, _ = fam.served(None)  # type: ignore[arg-type]
    assert bundle_of == {44: "england", 254: "usa"}  # 699, England's second tier, is history
    assert conf.targets_of("england") == [44]


def test_the_api_describes_the_womens_bundles() -> None:
    from adatta.api import c2 as api

    assert api.tiers("austria", "wclub") == "top flight"
    assert api.tiers("england", "wclub") == "top flight and second tier"
    assert api.tiers("austria") == "top flight and second tier"  # C2's Austria unchanged
    got = api.leagues()
    assert got[254] == "usa" and got[669] == "czech_republic"
