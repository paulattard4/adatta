"""P3b-8 (D87): half markets for the C2 top flights. The matrices are the served Phase 1a
fits and see nothing after their as-of (check 6), the window equals what was served, the
split stays coherent at C2's 20-goal cap, and the D85 and segment checks read B_clim."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from test_c2 import C2L, c2_matches, config

from adatta.eval import c2_half as ch
from adatta.eval import half_split as eh
from adatta.eval import harness
from adatta.model import c2_live
from adatta.model import dixon_coles as dc
from adatta.sim import half_split as hs


def cfg20() -> harness.EvalConfig:
    return config().model_copy(update={"max_goals": 20})


def with_half(df: pl.DataFrame) -> pl.DataFrame:
    rng = np.random.default_rng(5)
    xh = rng.binomial(df["hg"].to_numpy(), 0.44)
    xa = rng.binomial(df["ag"].to_numpy(), 0.44)
    return df.with_columns(xh=pl.Series(xh), xa=pl.Series(xa), ht_ok=pl.lit(True))


def test_matrices_are_the_served_fit_and_see_nothing_after_the_as_of() -> None:
    cfg = cfg20()
    df = c2_matches((2017, 2018, 2019))
    rows = ch.matrices(df, C2L, "portugal", cfg, window=False)
    assert rows.height and set(rows["league_id"].unique()) == {C2L[0]}  # top flight only
    assert (rows["as_of"].dt.weekday() == 1).all()  # Mondays
    week = rows["as_of"].unique().sort()[3]
    fit = c2_live.fit_as_of(df, C2L, cfg, week, "portugal")
    for r in rows.filter(pl.col("as_of") == week).iter_rows(named=True):
        m, _ = fit.matrix(r["home"], r["away"], r["league_id"], cfg.max_goals)
        assert np.abs(np.asarray(r["matrix"]).reshape(m.shape) - m).max() == 0.0
    later = ch.matrices(c2_matches((2017, 2018, 2019, 2020)), C2L, "portugal", cfg, False)
    later = later.filter(pl.col("season") == 2019).sort("match_id")
    a = rows.sort("match_id")
    assert a["match_id"].to_list() == later["match_id"].to_list()
    assert np.abs(np.array(a["matrix"].to_list()) - np.array(later["matrix"].to_list())).max() == 0


def test_matrices_refuse_the_five_cap() -> None:
    with pytest.raises(ValueError):
        ch.matrices(c2_matches(), C2L, "portugal", config(), window=False)


def test_the_window_must_equal_what_was_served() -> None:
    at = datetime(2026, 11, 23, tzinfo=UTC)
    rows = pl.DataFrame({"match_id": [1, 2], "as_of": [at, at], "p_home": [0.5, 0.4],
                         "p_draw": [0.3, 0.3], "p_away": [0.2, 0.3]})  # fmt: skip
    ok = ch.check_served(rows, {(1, at): [(0.5, 0.3, 0.2)]})
    assert ok["matches_served_from_their_monday"] == 1 and ok["max_abs_diff"] == 0.0
    later = at + timedelta(hours=40)  # a results-triggered refit is a different forecast
    assert ch.check_served(rows, {(1, later): [(0.6, 0.2, 0.2)]})[
        "matches_served_from_their_monday"] == 0  # fmt: skip
    with pytest.raises(SystemExit):
        ch.check_served(rows, {(2, at): [(0.4 + 1e-8, 0.3, 0.3 - 1e-8)]})


def test_share_plans_dev_every_28_days_and_the_window_stops_at_the_cutoff() -> None:
    cfg = cfg20()
    df = with_half(c2_matches((2017, 2018, 2019)).filter(pl.col("target")))
    dev = ch.share_plan(df, cfg, window=False)
    gaps = {(b - a).days for (a, _, _), (b, _, _) in zip(dev, dev[1:], strict=False)}
    assert dev and gaps == {28}
    lag = timedelta(hours=cfg.result_available_after_hours)
    for as_of, _, train in dev:
        assert (df[train]["kickoff"] + lag <= as_of).all()
    shifted = df.with_columns(season=pl.col("season") + 7,
                              kickoff=pl.col("kickoff") + timedelta(days=7 * 364))  # fmt: skip
    win = ch.share_plan(shifted, cfg, window=True)
    assert win and all(d < ch.WINDOW_END for d, _, _ in win)
    assert {(b - a).days for (a, _, _), (b, _, _) in zip(win, win[1:], strict=False)} == {7}


def test_the_split_is_coherent_at_the_c2_cap() -> None:
    m, _ = dc.score_matrix(1.7, 1.2, -0.06, 20)
    assert m.shape == (21, 21)
    mk = hs.markets(m, np.array([0.43, 0.45]), np.array([0.44, 0.46]))
    assert hs.coherence(mk, hs.result(m)) == []
    lvl, second = eh.level_2h(m, 0.44, 0.45)
    assert 0 < lvl < 1 and second > 0


def test_b_clim_over_and_the_registered_checks() -> None:
    train = pl.DataFrame({"league_id": [1, 1, 1, 2], "xh": [1, 0, 2, 3], "xa": [1, 0, 0, 0]})
    assert ch.clim_over(train, 1) == pytest.approx((2 + 0.5) / (3 + 1))
    rng = np.random.default_rng(3)
    n = 4000
    p = rng.dirichlet([4, 3, 3], n)
    y = np.array([rng.choice(3, p=q) for q in p])
    xh = np.where(y == 0, 1, 0)
    xa = np.where(y == 2, 1, 0)
    lg = rng.choice([1, 2], n)
    clim = np.where(lg[:, None] == 1, [0.42, 0.30, 0.28], [0.38, 0.31, 0.31])  # by league
    ou = rng.uniform(0.01, 0.05, n)  # no match here has two half-time goals
    t = pl.DataFrame({"league_id": lg, "xh": xh, "xa": xa, "ht_1x2": p.tolist(),
                      "clim_ht": clim.tolist(),
                      "ht_ou": np.stack([np.full(n, 0.6), ou], axis=1).tolist()})  # fmt: skip
    c4 = ch.d85(t, np.where(lg == 1, 0.02, 0.03))
    assert {"ht_home", "ht_draw", "ht_away"} == set(c4["checks"])  # over 1.5: not served
    o = c4["reported_over_1.5"]
    assert set(o) == {"d85", "logloss", "logloss_diff", "brier_diff", "deciles"}
    assert sum(n for _, _, n in o["deciles"]) == n
    assert all(c4["checks"][k]["passed"] for k in ("ht_home", "ht_draw", "ht_away"))
    seg = ch.segments(t)
    assert seg["passes"] and seg["worst"] < 0 and set(seg["leagues"]) == {"1", "2"}
    pw = ch.power(t)
    assert pw["n"] == n and pw["detectable"] == pytest.approx(2.8 * pw["sd_diff"] / np.sqrt(n))
