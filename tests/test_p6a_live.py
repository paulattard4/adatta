"""Phase 6 wave A (D103 (g)): the live Phase 1a refit is the model the holdout scored, under
wave A's availability rules, and only champion leagues count."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config
from test_c2_live import _one_week, _weeks

from adatta.eval import harness, p6a
from adatta.model import c2_live, p6a_live


def _p6a_frame() -> tuple[pl.DataFrame, p6a.P6aConfig]:
    """C2's synthetic two-tier bundle, re-scoped by wave A's rules (the second tier
    refreshed on 1 January, as Norway's and Sweden's)."""
    conf = p6a.P6aConfig(second_tier_available="07-01",
                         second_tier_by_league={C2L[1]: "01-01"},
                         bundles={"x": C2L}, rounds={}, targets={})  # fmt: skip
    df = c2_matches().drop("target", "available_at")
    return p6a.annotate(df, "x", conf, 3.0), conf


def test_live_refit_reproduces_the_scored_phase1a_to_1e9() -> None:
    df, _ = _p6a_frame()
    cfg = config().model_copy(update={"max_goals": 20})
    sel = cfg.phase1a_selected
    for week in _weeks(df, cfg, 3):
        ref = harness.walk_forward(_one_week(df, week), C2L, cfg, sel.half_life_days, [2019],
                                   ("dixon_coles",), sel.team_prior_sd)  # fmt: skip
        fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
        assert fit.n_train == int(ref["n_train"][0])
        for r in ref.iter_rows(named=True):
            m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
            i, j = np.indices(m.shape)
            got = (m[i > j].sum(), np.trace(m), m[i < j].sum())
            assert np.allclose(got, (r["p_home"], r["p_draw"], r["p_away"]), rtol=0, atol=1e-9)


def test_a_history_only_tier_trains_after_its_refresh() -> None:
    df, conf = _p6a_frame()
    second = df.filter(pl.col("league_id") == C2L[1])
    row = second.row(0, named=True)
    assert not row["target"]
    expect = max(row["kickoff"] + timedelta(hours=3), conf.loaded(C2L[1], row["season"]))
    assert row["available_at"] == expect
    assert conf.loaded(C2L[1], 2019) == datetime(2020, 1, 1, tzinfo=UTC)


def test_markets_are_the_ninety_minute_ones_only() -> None:
    from adatta.sim import p6a_serve, serve

    df, _ = _p6a_frame()
    cfg = config().model_copy(update={"max_goals": 20})
    week = _weeks(df, cfg, 1)[0]
    fit = c2_live.fit_as_of(df, C2L, cfg, week, "x")
    r = df.filter(pl.col("target")).row(0, named=True)
    f = serve.Fixture(r["match_id"], r["kickoff"], r["league_id"], r["home"], r["away"], 2019)
    probs, tail = p6a_serve.markets(fit, f, cfg.max_goals)
    assert {k[0] for k in probs} <= {"1X2", "OU", "BTTS"} and tail < p6a_live.TAIL_MAX
    assert sum(probs[("1X2", None, k)] for k in serve.RESULTS) == pytest.approx(1.0, abs=1e-12)
