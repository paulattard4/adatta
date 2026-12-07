"""D109: Phase 1a with no home advantage where stadiums are shared."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.eval import harness, p6a
from adatta.eval import holdout as ho
from adatta.eval import shared_grounds as sg
from adatta.model import dixon_coles as dc


def _data(weight: float = 1.0, n: int = 600, **over: Any) -> dc.MatchData:
    rng = np.random.default_rng(7)
    home = rng.integers(0, 12, n)
    away = (home + rng.integers(1, 12, n)) % 12
    att = np.linspace(-0.4, 0.4, 12)
    d: dict[str, Any] = dict(
        home=home, away=away, league=(home % 2).astype(np.int64),
        hg=rng.poisson(np.exp(0.35 + att[home] + 0.5 * att[away])),
        ag=rng.poisson(np.exp(0.05 + att[away])),
        weight=np.full(n, weight), n_teams=12, n_leagues=2, ridge=dc.ridge_for(0.5),
    )  # fmt: skip
    return dc.MatchData(**(d | over))


def test_no_home_equals_every_match_entered_both_ways_at_half_weight() -> None:
    d = _data()
    both = replace(
        d, home=np.concatenate([d.home, d.away]), away=np.concatenate([d.away, d.home]),
        hg=np.concatenate([d.hg, d.ag]), ag=np.concatenate([d.ag, d.hg]),
        league=np.concatenate([d.league, d.league]), weight=np.full(2 * len(d.home), 0.5),
    )  # fmt: skip
    tight = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 20_000}  # past the optimiser's own slack
    z, xz = sg.without_home([0, 1], **tight)(d, None)
    m, _ = sg.without_home([], **tight)(both, None)  # home terms free: symmetry makes them 0
    assert (z.home_league == 0).all()
    assert np.allclose(m.home_league, 0, atol=1e-6)
    assert dc.neg_loglik(xz, d)[0] == pytest.approx(dc.neg_loglik(xz, both)[0], abs=1e-9)
    for h, a, lg in ((0, 11, 0), (5, 6, 1), (11, 0, 1)):
        i = (np.array([h]), np.array([a]), np.array([lg]))
        got = []
        for p in (z, m):
            lam, mu = p.rates(*i)
            got.append(dc.score_matrix(float(lam[0]), float(mu[0]), p.rho, 20)[0])
        assert np.abs(got[0] - got[1]).max() < 1e-6


def test_swapping_the_sides_mirrors_the_forecast() -> None:
    z, _ = sg.without_home([0, 1])(_data(), None)
    lam, mu = z.rates(np.array([2, 9]), np.array([9, 2]), np.array([1, 1]))
    assert lam[0] == pytest.approx(mu[1]) and lam[1] == pytest.approx(mu[0])


def test_only_the_named_leagues_lose_their_home_term() -> None:
    d = _data()
    z, x = sg.without_home([1])(d, None)
    assert z.home_league[1] == 0 and z.home_league[0] > 0.1
    again, _ = sg.without_home([1])(d, x)  # warm start
    assert np.allclose(again.home_league, z.home_league, atol=1e-3)
    free, _ = sg.without_home([])(d, None)
    assert np.allclose(free.attack, dc.fit(d)[0].attack)


def test_predictions_hold_the_challenger_phase1a_and_the_base_rates() -> None:
    df = c2_matches()
    pred = sg.predictions(df, C2L, config(), [2019], phase1a=True)
    assert set(pred["model"].unique()) == {sg.Z, sg.PHASE1A, sg.BASE}
    n = pred.group_by("model").len()["len"].unique()
    assert len(n) == 1
    cfg = config().model_copy(update={"max_goals": 20, "refit_every_days": 7})
    sel = cfg.phase1a_selected
    plain = harness.walk_forward(df, C2L, cfg, sel.half_life_days, [2019], (sg.PHASE1A,),
                                 sel.team_prior_sd).sort("match_id")  # fmt: skip
    one = pred.filter(pl.col("model") == sg.PHASE1A).sort("match_id")
    assert np.allclose(one["p_home"], plain["p_home"], rtol=0, atol=1e-12)


def test_shared_counts_matches_at_a_ground_the_away_side_also_uses() -> None:
    rows = pl.DataFrame(
        [(1, 2025, 10, 20, "a"), (1, 2025, 10, 30, "a"), (1, 2025, 20, 10, "a"),
         (1, 2025, 20, 30, "a"), (1, 2025, 30, 10, "b"), (1, 2025, 30, 20, None)],
        schema=["league_id", "season", "home", "away", "ground"], orient="row",
    )  # fmt: skip
    t = sg.shared(rows).row(0, named=True)
    # 10 and 20 both use ground a (twice each): their two meetings there are shared
    assert (t["matches"], t["with_venue"], t["shared"]) == (6, 5, 2)
    assert sg.share(sg.shared(rows)) == pytest.approx(0.4)
    assert sg.ground("Hibernians Stadium (Corradino, Paola)") == "hibernians stadium"
    assert sg.ground(None) is None


def test_the_gate_is_d109s() -> None:
    g = sg.load_gate()
    assert g["leagues"] == p6a.load_config().bundles[g["bundle"]] == [393, 392]
    assert g["end"] == "2028-01-01T00:00:00Z" and g["paired_interval"] == 0.975
    assert g["opening"] in ho.MARKERS


def test_every_read_once_gate_has_a_marker() -> None:
    from adatta.sim import p6a_serve

    assert p6a_serve.retest_gate()["opening"] in ho.MARKERS


def test_read_refuses_before_the_window_ends(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="read once"):
        sg.read("x", tmp_path, now=datetime(2027, 12, 31, tzinfo=UTC))


def _scored(n: int, gain: float, ou: float) -> pl.DataFrame:
    """Calibrated forecasts with a chosen 1X2 gain over flat base rates."""
    rng = np.random.default_rng(3)
    rows = []
    for k in range(n):
        ph = float(rng.uniform(0.15, 0.6))
        p = np.array([ph, 0.25, 0.75 - ph])
        o = int(rng.choice(3, p=p))
        noise = float(rng.normal(0, 0.1))
        for model, pr, d in (
            (sg.Z, p, -gain + noise),
            (sg.BASE, np.array([0.375, 0.25, 0.375]), 0.0),
        ):
            rows.append({"match_id": k, "model": model, "hg": int(o == 0), "ag": int(o == 2),
                         "p_home": pr[0], "p_draw": pr[1], "p_away": pr[2],
                         "1X2:log_loss": 1.0 + d, "1X2:rps": 0.2 + d / 5,
                         "OU2.5:log_loss": 0.69 + (ou if model == sg.Z else 0.0),
                         "BTTS:log_loss": 0.69})  # fmt: skip
    return pl.DataFrame(rows)


def test_a_goals_market_over_the_limit_costs_the_market_not_the_league() -> None:
    v = sg.league_verdict(_scored(400, 0.06, 0.02), sg.load_gate())
    assert v["pass"]
    assert not v["markets"]["OU2.5:log_loss"]["served"] and v["markets"]["BTTS:log_loss"]["served"]
    assert not sg.league_verdict(_scored(400, 0.0, 0.0), sg.load_gate())["pass"]


def test_the_interval_is_the_level_asked_for() -> None:
    g = _scored(200, 0.05, 0.0)
    a, b = (sg.paired(g, "1X2:log_loss", sg.Z, sg.BASE, x) for x in (0.95, 0.975))
    assert b["hi"] > a["hi"]
    assert (b["hi"] - b["rel"]) / (a["hi"] - a["rel"]) == pytest.approx(2.2414 / 1.96, abs=1e-3)
