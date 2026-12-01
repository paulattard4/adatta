"""P3b-4 (D77): corners as a total and a territory split. The joint's margins, the split's
negative link, game state mixed over P's score matrix, the scores, climatology, the
training window, the fallback and the gate's variant choice. No PyMC (the model:
tests/test_corners_model.py)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import nbinom

from adatta.eval import corners as ek
from adatta.eval import corners_shrink as cs
from adatta.features import corners as fk
from adatta.model import corners as mk

K0 = datetime(2019, 8, 5, 15, tzinfo=UTC)


def _post(nd: int = 50, gamma: float | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {"c_league": np.full((1, nd), np.log(9.7)),
                         "c_ls": np.full((1, nd), np.log(9.7)), "s_league": np.full((1, nd), 0.18),
                         "phi": np.full(nd, 30.0), "omega": np.full(nd, 20.0)}  # fmt: skip
    if gamma is not None:
        p["gamma"] = np.full(nd, gamma)
    return p


def test_the_joint_has_the_nb_total_and_a_negative_link() -> None:
    post = _post()
    j = mk.match_joint(np.full(50, np.log(9.7)), np.full(50, 0.18), post)
    tot = j.sum(axis=1)
    assert np.allclose(tot, nbinom.pmf(np.arange(41), 30.0, 30.0 / 39.7), atol=1e-9)
    t, h = np.indices(j.shape)
    a = t - h
    eh, ea = (j * h).sum(), (j * np.where(h <= t, a, 0)).sum()
    cov = (j * h * np.where(h <= t, a, 0)).sum() - eh * ea
    assert cov < 0  # territory: one side's corners at the other's expense
    assert eh / (eh + ea) == pytest.approx(1 / (1 + np.exp(-0.18)), abs=1e-3)
    s = mk.score(j, 6, 4)
    assert s["p_h"] + s["p_d"] + s["p_a"] == pytest.approx(1.0)
    assert s["p_over_8.5"] > s["p_over_9.5"] > s["p_over_10.5"] and s["tail"] < 1e-6


def test_game_state_mixes_over_ps_margin() -> None:
    lm, lp = np.full(50, np.log(9.7)), np.full(50, 0.18)
    m = np.zeros((11, 11))
    m[3, 0], m[0, 0] = 0.7, 0.3  # home 3-0 (clipped to +2) or 0-0
    w = mk.margin_dist(list(m.ravel()))
    assert w.tolist() == pytest.approx([0, 0, 0.3, 0, 0.7])
    leading = mk.match_joint(lm, lp, _post(gamma=-0.2), w)
    level = mk.match_joint(lm, lp, _post(gamma=-0.2), mk.margin_dist([1.0] + [0.0] * 120))
    t, h = np.indices(leading.shape)
    assert (leading * h).sum() < (level * h).sum()  # a leading home side takes fewer
    assert np.allclose(leading.sum(axis=1), level.sum(axis=1))  # the total is unchanged


def _table(n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            "match_id": i,
            "league_id": 39,
            "season": 2019 if i < 80 else 2020,
            "kickoff": K0 + timedelta(days=7 * i),
            "bundle": "england",
            "home": 1 + i % 4,
            "away": 1 + (i + 1) % 4,
            "ch": int(rng.poisson(5.3)),
            "ca": int(rng.poisson(4.4)),
            "hg": int(rng.poisson(1.4)),
            "ag": int(rng.poisson(1.1)),
        }
        for i in range(n)
    ]
    return pl.DataFrame(rows).cast(fk.SCHEMA).select(list(fk.SCHEMA))


def test_training_is_final_by_the_as_of_within_the_window() -> None:
    t = _table()
    plans = mk.plan(t, "england", 2020)
    assert plans
    for as_of, tgt, train in plans:
        assert (train["kickoff"] + mk.LAG <= as_of).all()
        assert (train["kickoff"] > as_of - timedelta(days=mk.WINDOW_DAYS)).all()
        assert (tgt["kickoff"] >= as_of).all()
    with pytest.raises(ValueError):
        mk.run_part(t, None, [39], "england", 2024, None)  # holdout refused


def test_climatology_and_its_joint() -> None:
    c = mk.climatology(_table())
    pt, share = c[39]
    assert pt.sum() == pytest.approx(1.0) and 0.4 < share < 0.7
    j = mk.clim_joint(pt, share)
    assert j.sum() == pytest.approx(1.0) and np.allclose(j.sum(axis=1), pt)


def _pred(gain: dict[str, float], n: int = 400) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    rng = np.random.default_rng(4)
    rows, diags = [], []
    asof = datetime(2020, 1, 6, tzinfo=UTC)
    for i in range(n):
        ch, ca = int(rng.poisson(5)), int(rng.poisson(4))
        base = float(rng.uniform(1.0, 2.0))
        for model in ("B_clim", *ek.VARIANTS):
            g = gain.get(model, 0.0)
            p = float(rng.uniform(0.3, 0.7))
            rows.append({"match_id": i, "league_id": 39 if i % 2 else 140, "as_of": asof,
                         "model": model, "ch": ch, "ca": ca, "rps_total": base * (1 - g),
                         "logs_total": 2.0, "ll_over_9.5": 0.69 * (1 - g), "ll_1x2": 1.0,
                         "ll_team_4.5": 0.6, "tail": 0.0,
                         **{f"p_over_{x}": p for x in ek.LINES}})  # fmt: skip
    for v in ek.VARIANTS:
        diags.append(
            {
                "variant": v,
                "as_of": asof.isoformat(),
                "ok": True,
                "phi": 30.0,
                "omega": 20.0,
                "ppc": {"disp_total": {"q": 0.5}, "corr": {"q": 0.5}},
            }
        )
    return pl.DataFrame(rows), diags


def test_the_variant_steps_and_the_fallback() -> None:
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.06})
    g = ek.gate(pred, diags)
    assert g["chosen"] == "K2" and g["c3"]["passes"]
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.04})
    assert ek.gate(pred, diags)["chosen"] == "K1"
    pred, diags = _pred({"K0": 0.02, "K1": 0.04, "K2": 0.06})
    diags = [{**g, "ok": g["variant"] != "K2"} for g in diags]
    eff = ek.effective(pred, diags, "K2")
    k1 = pred.filter(pl.col("model") == "K1")
    assert sorted(eff["rps_total"].to_list()) == sorted(k1["rps_total"].to_list())
    assert mk.parse_only("K2@2020-01-06T00:00:00+00:00") == {"2020-01-06T00:00:00+00:00": {"K2"}}


# ------------------------------------------------------------------ D83: the shrink (P3b-4a)


def _stub_fit(d: mk.Design, v: str, prior_scale: float = 1.0, **_: Any) -> tuple[Any, Any]:
    rng = np.random.default_rng(len(d.total))
    nd, ix = 40, d.index
    post: dict[str, Any] = {
        "c_league": np.full((len(ix.leagues), nd), np.log(9.7)),
        "c_ls": np.log(9.7) + 0.05 * rng.standard_normal((len(ix.ls), nd)),
        "s_league": np.full((len(ix.leagues), nd), 0.18),
        "phi": np.full(nd, 60.0),
        "omega": np.full(nd, 20.0),
    }
    if v != "K0":
        post |= {"p": 0.1 * rng.standard_normal((len(ix.teams), nd)),
                 "t": 0.1 * rng.standard_normal((len(ix.teams), nd))}  # fmt: skip
    diag = {"rhat": 1.0, "ess_bulk": 1e3, "ess_tail": 1e3, "divergences": 0, "gates_ok": True}
    return post, diag


def test_the_draws_stage_keeps_k0_and_k1_draws_without_sensitivity() -> None:
    kept: dict[tuple[str, str], dict[str, Any]] = {}
    index: dict[str, mk.Index] = {}

    def keep(as_of: datetime, v: str, post: dict[str, Any], ix: mk.Index) -> None:
        kept[(as_of.isoformat(), v)], index[as_of.isoformat()] = post, ix

    rows, diags = mk.run_part(_table(), None, [39], "england", 2020, None, fitter=_stub_fit,
                              variants=mk.DRAWS_VARIANTS, sens=False, on_post=keep)  # fmt: skip
    assert {g["variant"] for g in diags} == {"K0", "K1"} and not any("sens" in g for g in diags)
    assert set(rows["model"]) == {"B_clim", "K0", "K1"}
    posts, ix = mk.unpack_posts(mk.pack_posts(kept, index))
    assert posts.keys() == kept.keys() and ix == index
    a, v = next(iter(kept))
    assert all(np.array_equal(posts[(a, v)][k], kept[(a, v)][k]) for k in kept[(a, v)])


def test_the_parts_sum_to_the_linear_predictor() -> None:
    t = _table()
    train, tgt = t.filter(pl.col("season") == 2019), t.filter(pl.col("season") == 2020)
    tgt = tgt.with_columns(home=pl.when(pl.col("match_id") == 80).then(99).otherwise("home"))
    d = mk.design(train)
    post, _ = _stub_fit(d, "K1")
    q = mk.target_parts(post, d.index, tgt)  # 2020 unseen: the season part is drawn
    lm, lp = mk.target_lin(post, d.index, tgt)
    assert np.allclose(q.league + q.season + q.pace, lm) and np.array_equal(q.lp, lp)
    assert q.season.std() > 0.05 and np.allclose(q.pace[0], post["p"][d.index.teams.index(2)])


def _refit(lam: tuple[float, float], n: int = 3000, seed: int = 1) -> cs.Refit:
    rng = np.random.default_rng(seed)
    nd = 20
    season = np.repeat(rng.normal(0, 0.1, (n // 100, 1)), 100, axis=0) * np.ones((1, nd))
    pace = rng.normal(0, 0.15, (n, 1)) * np.ones((1, nd))
    league = np.full((n, nd), np.log(9.7))
    mu = np.exp(league[:, 0] + lam[0] * season[:, 0] + lam[1] * pace[:, 0])
    phi = 60.0
    y = rng.negative_binomial(phi, phi / (phi + mu))
    ch = rng.binomial(y, 0.54)
    tg = pl.DataFrame({"match_id": np.arange(n), "league_id": 39, "season": 2022,
                       "ch": ch, "ca": y - ch})  # fmt: skip
    return cs.Refit("england", 2022, K0, "K1", mk.Parts(league, season, pace,
                    np.full((n, nd), 0.18)), np.full(nd, phi), np.full(nd, 20.0), tg)  # fmt: skip


def test_the_shrink_is_recovered_and_one_is_k1() -> None:
    r = _refit((0.5, 0.4))
    f = cs.fit([r])
    assert f["lam_p"] == pytest.approx(0.4, abs=0.12) and f["lam_s"] == pytest.approx(0.5, abs=0.25)
    assert f["lam_p_ci"][0] < f["lam_p"] < f["lam_p_ci"][1] < 1.0  # excludes 1: check 5
    small = cs.Refit(r.bundle, r.season, r.as_of, r.variant,
                     mk.Parts(*(x[:5] for x in (r.parts.league, r.parts.season, r.parts.pace,
                                                r.parts.lp))),
                     r.phi, r.omega, r.targets.head(5))  # fmt: skip
    got = cs.predict([small], (1.0, 1.0), "K1", workers=1)
    post = {"phi": r.phi, "omega": r.omega}
    lm = small.parts.league + small.parts.season + small.parts.pace
    for i, row in enumerate(got.iter_rows(named=True)):
        want = mk.score(mk.match_joint(lm[i], small.parts.lp[i], post), row["ch"], row["ca"])
        assert row["rps_total"] == pytest.approx(want["rps_total"], abs=1e-12)
    k0 = cs.Refit(**{**small.__dict__, "variant": "K0"})
    assert np.allclose(cs.log_mu(k0, (1.0, 0.0)), cs.log_mu(k0, (1.0, 5.0)))  # no pace in K0


def test_a_refit_serves_k1_else_k0_else_climatology() -> None:
    a = "2022-08-01T00:00:00+00:00"
    dg = [{"variant": "K1", "as_of": a, "ok": True}, {"variant": "K0", "as_of": a, "ok": True}]
    assert cs.served(dg, [], a) == "K1" and cs.served(dg, [], a, "K0") == "K0"
    base = [{"variant": "K1", "as_of": a, "sens_ok": False}]
    assert cs.served(dg, base, a) == "K0"  # K1's sensitivity failed in the base run
    assert cs.served([{**g, "ok": False} for g in dg], [], a) == "B_clim"
