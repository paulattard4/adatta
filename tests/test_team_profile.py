"""Team profile (D89): the latest point is the match page's terms, the team order is right
or the refit is dropped, no hindsight, live wins over cache, ranks within a league."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from test_harness import league_df

from adatta.api import views
from adatta.eval import harness
from adatta.model import team_strength as ts
from adatta.sim import serve
from adatta.sim import team_profile as tp

CFG = harness.load_config()
AS_OF = datetime(2019, 3, 4, tzinfo=UTC)


def fake_draws(fd: ts.FitData, seed: int = 0, draws: int = 400) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(fd.team_ids)
    return {
        "attack_last": rng.normal(0, 0.3, (n, draws)),
        "defence_last": rng.normal(0, 0.3, (n, draws)),
        "mu_league": rng.normal(0.2, 0.05, (2, draws)),
        "h_league": rng.normal(0.2, 0.05, (2, draws)),
        "h_team": rng.normal(0, 1, (n, draws)), "sigma_home": np.abs(rng.normal(0.05, 0.01, draws)),
        "rho": np.zeros((2, draws)), "kappa": np.zeros((2, draws)),
    }  # fmt: skip


@pytest.fixture(scope="module")
def world() -> tuple[pl.DataFrame, ts.FitData, dict[str, np.ndarray]]:
    df = league_df(range(2016, 2020))
    fd = ts.prepare(df, [39, 40], AS_OF, CFG.lookback_days, CFG.result_available_after_hours)
    return df, fd, fake_draws(fd)


def test_the_point_is_the_match_pages_terms(world: tuple) -> None:  # type: ignore[type-arg]
    _, fd, d = world
    rows = tp.summarise(d, fd, "england", AS_OF, "live", 7)
    home, away = int(fd.team_ids[0]), int(fd.team_ids[1])
    fx = serve.Fixture(match_id=1, kickoff=AS_OF + timedelta(days=2), league_id=39,
                       home=home, away=away)  # fmt: skip
    parts = views.decompose(d, fd, fx)
    terms = {n: views._term(n, x) for n, x in parts["home"]}
    away_terms = {n: views._term(n, x) for n, x in parts["away"]}
    r = rows.filter(pl.col("team_id") == home).row(0, named=True)
    att = terms["Attack"]
    assert (r["attack"], r["attack_lo"], r["attack_hi"]) == pytest.approx(
        (att.mean, att.lo, att.hi), abs=1e-12
    )
    # the home side's defence is the away side's "Opponent defence", negated
    od = away_terms["Opponent defence"]
    assert (r["defence"], r["defence_lo"], r["defence_hi"]) == pytest.approx(
        (-od.mean, -od.hi, -od.lo), abs=1e-12
    )
    h = np.asarray(parts["home"][1][1]) + np.asarray(parts["home"][2][1])  # league + team
    lo, hi = np.quantile(h, serve.INTERVAL)
    assert (r["home"], r["home_lo"], r["home_hi"]) == pytest.approx((h.mean(), lo, hi), abs=1e-12)


def test_a_wrong_team_order_is_refused(world: tuple) -> None:  # type: ignore[type-arg]
    _, fd, d = world
    short = {k: (v[:-1] if k in ("attack_last", "defence_last", "h_team") else v)
             for k, v in d.items()}  # fmt: skip
    with pytest.raises(ValueError):
        tp.summarise(short, fd, "england", AS_OF, "cache")


def test_the_rebuilt_order_matches_a_live_refit_or_is_named(world: tuple) -> None:  # type: ignore[type-arg]
    df, fd, d = world
    live = serve.Refit(bundle="england", as_of=AS_OF, model_run_id=1, config_hash="",
                       training_hash="", draws=d, fd=fd)  # fmt: skip
    ok = tp.order_check([live], {"england": df}, {"england": [39, 40]}, CFG,
                        {"england": {AS_OF}})  # fmt: skip
    assert ok == {"checked": 1, "mismatched": []}
    swapped = fd.team_ids.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    bad = serve.Refit(bundle="england", as_of=AS_OF, model_run_id=1, config_hash="",
                      training_hash="", draws=d,
                      fd=ts.FitData(**{**fd.__dict__, "team_ids": swapped}))  # fmt: skip
    got = tp.order_check([bad], {"england": df}, {"england": [39, 40]}, CFG, {"england": {AS_OF}})
    assert got["mismatched"] == ["england 2019-03-04"]


def test_no_hindsight(world: tuple) -> None:  # type: ignore[type-arg]
    df, fd, d = world
    later = df.filter(pl.col("season") == 2019).with_columns(
        pl.col("kickoff") + pl.duration(days=400), pl.col("match_id") + 100_000,
        hg=pl.lit(9, pl.Int64), ag=pl.lit(0, pl.Int64))  # fmt: skip
    fd2 = ts.prepare(pl.concat([df, later]), [39, 40], AS_OF, CFG.lookback_days,
                     CFG.result_available_after_hours)  # fmt: skip
    assert np.array_equal(fd.team_ids, fd2.team_ids)
    a = tp.summarise(d, fd, "england", AS_OF, "cache")
    b = tp.summarise(d, fd2, "england", AS_OF, "cache")
    assert a.equals(b)


def test_ranks_are_within_a_league_and_live_wins(world: tuple) -> None:  # type: ignore[type-arg]
    _, fd, d = world
    rows = tp.summarise(d, fd, "england", AS_OF, "cache")
    for (_,), g in rows.filter(pl.col("active")).group_by(["league_id"]):
        assert sorted(g["rank_strength"].to_list()) == list(range(1, g.height + 1))
        best = g.sort("strength", descending=True)["team_id"][0]
        assert g.filter(pl.col("rank_strength") == 1)["team_id"][0] == best
    assert (rows["n_train"] > 0).all()
    live = tp.summarise(fake_draws(fd, seed=1), fd, "england", AS_OF, "live", 9)
    merged = tp.merge(rows, live)
    assert merged.height == rows.height and set(merged["source"]) == {"live"}
    other = rows.with_columns(as_of=pl.lit(AS_OF - timedelta(days=7)))
    assert tp.merge(pl.concat([other, rows]), live).height == 2 * rows.height


# ---------------------------------------------------------------- C2 and national (D93)


def test_c2_terms_are_the_fits_and_have_no_interval(world: tuple) -> None:  # type: ignore[type-arg]
    from adatta.model import c2_live

    df, _, _ = world
    cfg = c2_live.scoring_config()
    fit = c2_live.fit_as_of(df, [39, 40], cfg, AS_OF, "x")
    leagues = tp.team_leagues(df, AS_OF, cfg.result_available_after_hours)
    rows = tp.summarise_c2(fit, leagues, "cache")
    assert rows.height == len(fit.team_ids)
    for r in rows.iter_rows(named=True):
        i = int(np.flatnonzero(fit.team_ids == r["team_id"])[0])
        li = fit.leagues.index(r["league_id"])
        assert r["attack"] == fit.params.attack[i] and r["defence"] == fit.params.defence[i]
        assert r["home"] == fit.params.home_league[li]
        assert r["attack_lo"] is None and r["strength_hi"] is None  # a point fit (D54)
    # the match's rates are exactly these terms (dc.Params.rates)
    h, a = 0, 1
    lam, mu = fit.params.rates(np.array([h]), np.array([a]), np.array([0]))
    base = fit.params.mu + fit.params.mu_league[0]
    assert np.log(lam[0]) == pytest.approx(
        base + fit.params.home_league[0] + fit.params.attack[h] - fit.params.defence[a]
    )
    assert np.log(mu[0]) == pytest.approx(base + fit.params.attack[a] - fit.params.defence[h])


def test_c2_history_has_no_hindsight_and_the_check_names_a_mismatch(world: tuple) -> None:  # type: ignore[type-arg]
    from adatta.model import c2_live

    df, _, _ = world
    cfg = c2_live.scoring_config()
    later = df.filter(pl.col("season") == 2019).with_columns(
        pl.col("kickoff") + pl.duration(days=400), pl.col("match_id") + 100_000,
        hg=pl.lit(9, pl.Int64), ag=pl.lit(0, pl.Int64))  # fmt: skip
    a = c2_live.fit_as_of(df, [39, 40], cfg, AS_OF, "x")
    b = c2_live.fit_as_of(pl.concat([df, later]), [39, 40], cfg, AS_OF, "x")
    assert np.array_equal(a.params.attack, b.params.attack)
    assert tp.c2_check(df, [39, 40], "x", cfg, [a]) == {"checked": 1, "mismatched": []}
    off = dataclasses.replace(
        a, params=dataclasses.replace(a.params, attack=a.params.attack + 1e-6)
    )
    assert tp.c2_check(df, [39, 40], "x", cfg, [off])["mismatched"] == ["x 2019-03-04 00:00"]


def test_national_summaries_and_ranks() -> None:
    rng = np.random.default_rng(0)
    n, draws = 6, 400
    post = {"s_last": rng.normal(np.arange(n) / 5, 0.1, (draws, n)),
            "o_last": rng.normal(0, 0.1, (draws, n)), "teams": np.arange(100, 100 + n),
            "team_conf": np.array([0, 0, 0, 1, 1, 3])}  # fmt: skip
    got = tp.summarise_national(post, AS_OF, "cache")
    r = got.filter(pl.col("team_id") == 102).row(0, named=True)
    lo, hi = np.quantile(post["s_last"][:, 2], serve.INTERVAL)
    assert (r["strength"], r["strength_lo"], r["strength_hi"]) == pytest.approx(
        (post["s_last"][:, 2].mean(), lo, hi), abs=1e-12
    )
    assert r["confederation"] == "UEFA" and (r["rank_conf"], r["n_conf"]) == (1, 3)
    assert (r["rank_world"], r["n_world"]) == (4, 6)
    live = tp.summarise_national(post, AS_OF, "live", 5)
    other = got.with_columns(as_of=pl.lit(AS_OF - timedelta(days=7)))
    merged = tp.merge_on(pl.concat([other, got]), live, ["as_of"])
    assert merged.height == 2 * n
    assert set(merged.filter(pl.col("as_of") == AS_OF)["source"]) == {"live"}
